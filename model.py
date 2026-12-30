"""The diagonal state-space model h[t] = A_bar h[t-1] + B_bar x[t], y_hat[t+1] = C h[t] + D x[t]."""

import torch
import torch.nn.functional as F
from torch import nn



def memory_step(h, x, a, b):
    """a * h + b * x; h [batch, N], x [batch, 1], a [N], b [N] -> [batch, N]."""
    return a * h + b * x



class DiagonalSSM(nn.Module):
    """Here a = sigmoid(theta) and A_bar = diag(a), B_bar = b, C = c, D = d."""


    def __init__(self, state_size=16, seed=42):
        """Trainable theta [N], b [N], c [N] and scalar d, with N = state_size."""
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        scale = state_size ** -0.5

        self.theta = nn.Parameter(torch.logit(torch.linspace(0.10, 0.95, state_size)))
        self.b = nn.Parameter(scale * torch.randn(state_size, generator=generator))
        self.c = nn.Parameter(scale * torch.randn(state_size, generator=generator))
        self.d = nn.Parameter(torch.zeros(()))


    @property
    def a(self):
        """Retention of each state [N], strictly inside (0, 1)."""
        # The sigmoid sits on theta, so no gradient step can push a retention out of (0, 1).
        return torch.sigmoid(self.theta).clamp(1e-6, 1 - 1e-6)


    def step(self, h, x):
        """h [batch, N], x [batch] -> new h [batch, N] and y_hat[t+1] [batch]."""
        h = memory_step(h, x[:, None], self.a, self.b)
        y_next = h @ self.c + self.d * x

        return h, y_next


    def forward(self, x, return_states=False):
        """x [batch, T] -> y_hat[1..T] [batch, T]; optionally also h [batch, T, N]."""
        h = x.new_zeros(x.shape[0], self.theta.numel())
        outputs, states = [], []

        for t in range(x.shape[1]):
            h, y_next = self.step(h, x[:, t])

            outputs.append(y_next)
            states.append(h)

        y = torch.stack(outputs, dim=1)

        if return_states:
            return y, torch.stack(states, dim=1)

        return y


    def kernel(self, length):
        """Impulse response g [length]: g[0] = C B + D and g[k] = C A^k B for k >= 1."""
        lags = torch.arange(length, dtype=self.theta.dtype)[:, None]

        # Row k of this [length, N] table is a ** k, so row k times c * b is C A^k B.
        g = (self.a ** lags) @ (self.c * self.b)

        return g + F.pad(self.d.reshape(1), (0, length - 1))


    def convolve(self, x):
        """Same outputs as forward, [batch, T] -> [batch, T], from one convolution."""
        length = x.shape[1]

        # conv1d correlates, so the kernel is flipped: index k then means "k steps back".
        weights = self.kernel(length).flip(0)[None, None, :]
        padded = F.pad(x[:, None, :], (length - 1, 0))

        return F.conv1d(padded, weights)[:, 0, :]


    def rollout(self, context, horizon=16):
        """context x[0..L-1] [batch, L] -> predictions of x[L..L+horizon-1] [batch, horizon]."""
        y, states = self(context, return_states=True)

        # The state is carried on, not reset: it is the only memory of the observed wave.
        h, prediction = states[:, -1], y[:, -1]
        forecasts = [prediction]

        for _ in range(horizon - 1):
            h, prediction = self.step(h, prediction)
            forecasts.append(prediction)

        return torch.stack(forecasts, dim=1)


    def closed_loop_matrix(self):
        """M [N+1, N+1] with z[t+1] = M z[t] during rollout, where z[t] = [h[t]; x[t]]."""
        a, b, c, d = (p.detach().double() for p in (self.a, self.b, self.c, self.d))

        state_rows = torch.cat([torch.diag(a) + torch.outer(b, c), (b * d)[:, None]], dim=1)
        input_row = torch.cat([c, d.reshape(1)])[None, :]

        return torch.cat([state_rows, input_row], dim=0)
