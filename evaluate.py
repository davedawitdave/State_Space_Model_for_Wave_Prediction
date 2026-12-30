"""Score the saved checkpoint, write results/metrics.json and ask plots.py to draw."""

import argparse
import csv
import json
import math

import torch
import torch.nn.functional as F

import plots
from data import make_split, sine_wave
from model import DiagonalSSM, memory_step
from train import RESULTS



CONTEXT = 32
HORIZON = 16

# Persistence: one-step predicts x[t+1] as x[t]; the 16-step baseline repeats x[31] for 32..47.



def load_checkpoint(path=RESULTS / "best_ssm.pt"):
    """Rebuild the trained 16-state model from the saved weights."""
    payload = torch.load(path, weights_only=True)
    config = payload["config"]

    model = DiagonalSSM(config["state_size"], config["seed"])
    model.load_state_dict(payload["weights"])

    return model.eval()



def forecasts(model, raw):
    """raw [N, L] -> the four predictions of x[32..47], each [N, 16]."""
    context = raw[:, :CONTEXT]

    return {
        "ssm_one_step": model(raw[:, :CONTEXT + HORIZON - 1])[:, CONTEXT - 1:],
        "ssm_rollout": model.rollout(context, HORIZON),
        "persistence_one_step": raw[:, CONTEXT - 1:CONTEXT + HORIZON - 1],
        "persistence_rollout": context[:, -1:].expand(-1, HORIZON),
    }



def future_of(raw):
    """The targets x[32..47] [N, 16] shared by every method."""
    return raw[:, CONTEXT:CONTEXT + HORIZON]



def fit_ar(train_raw, order):
    """Least-squares weights w [order]: x[t+1] = w[0] x[t] + ... + w[order-1] x[t-order+1]."""
    windows = train_raw.double().unfold(1, order + 1, 1).reshape(-1, order + 1)

    lags = windows[:, :order].flip(1)

    return torch.linalg.lstsq(lags, windows[:, order:], driver="gelsd").solution[:, 0]



def ar_rollout(context, weights):
    """context [N, 32] -> 16 predictions [N, 16], each fed back into the weights."""
    series = context.double()

    for _ in range(HORIZON):
        next_value = series[:, -len(weights):].flip(1) @ weights
        series = torch.cat([series, next_value[:, None]], dim=1)

    return series[:, -HORIZON:]



def linear_rollout(context):
    """context [N, 32] -> straight-line continuation [N, 16] of the last two values."""
    steps = torch.arange(1, HORIZON + 1, dtype=context.dtype)
    slope = context[:, -1:] - context[:, -2:-1]

    return context[:, -1:] + slope * steps



def pick_by_omega(split, quantiles=(0.1, 0.5, 0.9)):
    """Indices of a slow, a middle and a fast sequence, chosen by omega only."""
    order = torch.argsort(split.omega)

    return [int(order[int(q * (len(order) - 1))]) for q in quantiles]



def mse_by_band(per_sequence, values, edges):
    """Mean of per-sequence MSE [N] inside each [low, high) band of values [N]."""
    bands = {}

    for low, high in zip(edges[:-1], edges[1:]):
        inside = (values >= low) & (values < high)
        bands[f"{low:.2f}-{high:.2f}"] = per_sequence[inside].mean().item()

    return bands



def fit_sines(forecast):
    """Best pure sine for each forecast row [N, 16]: omega, amplitude, phase, each [N]."""
    time = torch.arange(CONTEXT, CONTEXT + HORIZON, dtype=torch.float64)
    grid = torch.linspace(0.01, 0.50, 491, dtype=torch.float64)
    values = forecast.double().T

    angles = grid[:, None] * time[None, :]
    design = torch.stack([torch.sin(angles), torch.cos(angles)], dim=2)

    weights = torch.linalg.pinv(design) @ values
    best = ((design @ weights - values) ** 2).mean(dim=1).argmin(dim=0)
    sine, cosine = weights[best, :, torch.arange(values.shape[1])].unbind(dim=1)

    return grid[best], torch.hypot(sine, cosine), torch.atan2(cosine, sine)



def tracking(test, rollout):
    """Median frequency, amplitude and phase errors of the fittable rollouts."""
    omega, amplitude, phase = fit_sines(rollout)

    difference = (omega * CONTEXT + phase) - (test.omega * CONTEXT + test.phase).double()
    wrapped = torch.remainder(difference + math.pi, 2 * math.pi) - math.pi

    # Below 0.04 rad/step, 16 points look like a straight line and the fit is meaningless.
    usable = omega >= 0.04

    return {
        "fittable_sequences": int(usable.sum()),
        "median_amplitude_ratio": (amplitude / test.amplitude)[usable].median().item(),
        "median_abs_phase_error": wrapped[usable].abs().median().item(),
        "median_abs_frequency_error": (omega - test.omega)[usable].abs().median().item(),
    }



def eigen_analysis(model):
    """Eigenvalues of M and each state's participation in the two strongest complex pairs."""
    values, right = torch.linalg.eig(model.closed_loop_matrix())
    left = torch.linalg.inv(right)

    upper = torch.nonzero(values.imag > 1e-7).flatten()
    strongest = upper[values[upper].abs().argsort(descending=True)][:2]

    pairs = []

    for index in strongest.tolist():
        # |u_i v_i| does not change when states are rescaled, unlike the eigenvector alone.
        share = (right[:, index] * left[index, :]).abs()

        pairs.append({
            "magnitude": values[index].abs().item(),
            "angle": values[index].angle().item(),
            "participation": share / share.sum(),
        })

    return values, pairs



@torch.no_grad()
def score(model):
    """Every reported number, from one checkpoint."""
    test = make_split("test")
    prediction = model(test.x)
    squared = (prediction - test.y) ** 2

    target = future_of(test.raw)
    predicted = forecasts(model, test.raw)
    by_index = {name: ((value - target) ** 2).mean(0).tolist() for name, value in predicted.items()}

    train_raw = make_split("train").raw
    context = test.raw[:, :CONTEXT]
    lengths = {}

    for name in ("len_32", "len_96"):
        split = make_split(name)
        lengths[name] = F.mse_loss(model(split.x), split.y).item()

    per_sequence = squared.mean(1)
    steady = squared[:, 8:].mean(1)
    rollout_error = ((predicted["ssm_rollout"] - target) ** 2).mean(1)
    repeat_error = ((predicted["persistence_rollout"] - target) ** 2).mean(1)

    omega_edges = [0.05, 0.10, 0.15, 0.20, 0.25]
    phase_edges = [k * math.pi / 2 for k in range(5)]
    pairs = eigen_analysis(model)[1]
    slow_states = model.a > 0.7

    return {
        "test_mse": F.mse_loss(prediction, test.y).item(),
        "persistence_test_mse": F.mse_loss(test.x, test.y).item(),
        "mse_from_step_8": F.mse_loss(prediction[:, 8:], test.y[:, 8:]).item(),
        "first_4_steps_share_of_squared_error": (squared[:, :4].sum() / squared.sum()).item(),
        "length_32_mse": lengths["len_32"],
        "length_96_mse": lengths["len_96"],
        "forecast_one_step_mse": F.mse_loss(predicted["ssm_one_step"], target).item(),
        "forecast_rollout_mse": F.mse_loss(predicted["ssm_rollout"], target).item(),
        "persistence_one_step_mse": F.mse_loss(predicted["persistence_one_step"], target).item(),
        "persistence_rollout_mse": F.mse_loss(predicted["persistence_rollout"], target).item(),
        "horizon_index": list(range(CONTEXT, CONTEXT + HORIZON)),
        "one_step_mse_by_index": by_index["ssm_one_step"],
        "rollout_mse_by_index": by_index["ssm_rollout"],
        "persistence_one_step_mse_by_index": by_index["persistence_one_step"],
        "persistence_rollout_mse_by_index": by_index["persistence_rollout"],
        "test_mse_by_omega": mse_by_band(per_sequence, test.omega, omega_edges),
        "test_mse_by_phase": mse_by_band(per_sequence, test.phase, phase_edges),
        "mse_from_step_8_by_phase": mse_by_band(steady, test.phase, phase_edges),
        "test_mse_by_amplitude": mse_by_band(
            per_sequence, test.amplitude, [0.50, 0.75, 1.00, 1.25, 1.50]
        ),
        "rollout_mse_by_omega": mse_by_band(rollout_error, test.omega, omega_edges),
        "persistence_rollout_mse_by_omega": mse_by_band(repeat_error, test.omega, omega_edges),
        "sequences_where_rollout_beats_persistence": int((rollout_error < repeat_error).sum()),
        "first_kernel_weight": model.kernel(1).item(),
        "ar2_rollout_mse": F.mse_loss(ar_rollout(context, fit_ar(train_raw, 2)).float(), target).item(),
        "ar8_rollout_mse": F.mse_loss(ar_rollout(context, fit_ar(train_raw, 8)).float(), target).item(),
        "linear_extrapolation_rollout_mse": F.mse_loss(linear_rollout(context), target).item(),
        "rollout_sine_fit": tracking(test, predicted["ssm_rollout"]),
        "closed_loop_pairs": [
            {
                "magnitude": pair["magnitude"],
                "angle": pair["angle"],
                "participation_of_states_with_a_above_0.7":
                    pair["participation"][:-1][slow_states].sum().item(),
            }
            for pair in pairs
        ],
    }



def example(model, amplitude, omega, phase, length=64):
    """One constructed wave: input, target, prediction [length] and its MSE."""
    raw = sine_wave(amplitude, omega, phase, length + 1)
    prediction = model(raw[None, :-1])[0]

    return {
        "amplitude": amplitude, "omega": omega, "phase": phase,
        "input": raw[:-1], "target": raw[1:], "prediction": prediction,
        "mse": F.mse_loss(prediction, raw[1:]).item(),
    }



def data_examples():
    """Constructed waves for the data figure, default amplitude 1 and phase 0."""
    frequencies = (0.06, 0.12, 0.24)
    phases = (0.0, 2 * math.pi / 3, 4 * math.pi / 3)

    return {
        "frequencies": {w: sine_wave(1.0, w, 0.0, 65) for w in frequencies},
        "phases": {p: sine_wave(1.0, 0.12, p, 65) for p in phases},
        "amplitudes": {s: sine_wave(s, 0.12, 0.0, 65) for s in (0.5, 1.0, 1.5)},
        "full": sine_wave(1.0, 0.12, 0.0, 65),
    }



def setting_examples(model):
    """3 x 3 constructed waves: one setting changes along each row."""
    third = 2 * math.pi / 3

    return [
        [example(model, 1.0, omega, 0.0) for omega in (0.06, 0.12, 0.24)],
        [example(model, 1.0, 0.12, phase) for phase in (0.0, third, 2 * third)],
        [example(model, size, 0.12, 0.0) for size in (0.5, 1.0, 1.5)],
    ]



def pulse_states(retention, steps=16, gain=0.5):
    """States of one cell for the input [1, 0, 0, ...]."""
    h, states = torch.zeros(()), []

    for t in range(steps):
        h = memory_step(h, torch.tensor(1.0 if t == 0 else 0.0), retention, gain)
        states.append(h.item())

    return states



def test_examples(model, test):
    """The three test sequences chosen by omega, with predictions and forecasts."""
    chosen = pick_by_omega(test)
    prediction = model(test.x[chosen])
    predicted = forecasts(model, test.raw[chosen])

    return [
        {
            "omega": test.omega[i].item(), "amplitude": test.amplitude[i].item(),
            "phase": test.phase[i].item(), "raw": test.raw[i],
            "input": test.x[i], "target": test.y[i], "prediction": prediction[row],
            "mse": F.mse_loss(prediction[row], test.y[i]).item(),
            "one_step": predicted["ssm_one_step"][row], "rollout": predicted["ssm_rollout"][row],
        }
        for row, i in enumerate(chosen)
    ]



def length_examples(model):
    """For lengths 32 and 96: the middle-omega sequence and the MSE at every time step."""
    result = []

    for name in ("len_32", "len_96"):
        split = make_split(name)
        i = pick_by_omega(split)[1]
        prediction = model(split.x)

        result.append({
            "name": name, "length": split.x.shape[1], "omega": split.omega[i].item(),
            "input": split.x[i], "target": split.y[i], "prediction": prediction[i],
            "mse": F.mse_loss(prediction, split.y).item(),
            "mse_per_step": ((prediction - split.y) ** 2).mean(0),
        })

    return result



def animation_examples(model, frequencies=(0.06, 0.12, 0.18, 0.24)):
    """Four constructed waves with forecasts and running MSE for the animation."""
    result = []

    for omega in frequencies:
        raw = sine_wave(1.0, omega, 0.0, CONTEXT + HORIZON)[None, :]
        predicted = {k: v[0] for k, v in forecasts(model, raw).items() if k != "persistence_one_step"}
        steps = torch.arange(1, HORIZON + 1)

        result.append({
            "omega": omega, "raw": raw[0], "forecasts": predicted,
            "running_mse": {
                name: ((value - future_of(raw)[0]) ** 2).cumsum(0) / steps
                for name, value in predicted.items()
            },
        })

    return result



def inside_example(model, test):
    """Input, sorted states [16, T], retentions and output for the middle test sequence."""
    i = pick_by_omega(test)[1]
    prediction, states = model(test.x[i:i + 1], return_states=True)
    order = torch.argsort(model.a)

    return {
        "omega": test.omega[i].item(), "input": test.x[i], "target": test.y[i],
        "prediction": prediction[0], "states": states[0][:, order].T,
        "retention": model.a[order],
    }



def eigen_data(model):
    """Eigenvalues of A_bar and M, with participation ordered by retention."""
    values, pairs = eigen_analysis(model)
    order = torch.argsort(model.a)
    columns = torch.cat([order, torch.tensor([len(order)])])

    for pair in pairs:
        pair["participation"] = pair["participation"][columns]

    return {"a": model.a, "a_sorted": model.a[order], "m": values, "pairs": pairs}



def read_comparison():
    """Rows of the saved validation comparison, or None when it was never run."""
    path = RESULTS / "validation_comparison.csv"

    if not path.exists():
        return None

    with open(path) as file:
        return [
            {**row, "lr": float(row["lr"]), "val_mse": float(row["val_mse"])}
            for row in csv.DictReader(file)
        ]



@torch.no_grad()
def draw_figures(model, metrics):
    """Prepare the arrays of every figure and pass them to plots.py."""
    test = make_split("test")
    examples = test_examples(model, test)
    history = json.loads((RESULTS / "history.json").read_text())
    rows = read_comparison()

    plots.data_figure(data_examples(), RESULTS / "data.png")
    plots.memory_cell({a: pulse_states(a) for a in (0.5, 0.9)}, RESULTS / "memory_cell.png")
    plots.one_step_test(examples, RESULTS / "one_step.png")
    plots.one_step_settings(setting_examples(model), RESULTS / "one_step_settings.png")
    plots.mse_by_setting(metrics, RESULTS / "mse_by_setting.png")
    plots.lengths(length_examples(model), RESULTS / "lengths.png")
    plots.forecast_error(metrics, RESULTS / "forecast_error.png")
    plots.forecast_examples(examples, RESULTS / "forecast_examples.png")
    plots.inside(inside_example(model, test), RESULTS / "inside.png")
    plots.eigenvalues(eigen_data(model), RESULTS / "eigenvalues.png")
    plots.loss(history, RESULTS / "loss.png")

    if rows:
        plots.validation_comparison(rows, RESULTS / "validation_comparison.png")



def print_summary(metrics):
    """Print the required test numbers."""
    rows = (
        ("test MSE, SSM", "test_mse"),
        ("test MSE, persistence", "persistence_test_mse"),
        ("length 32 MSE", "length_32_mse"),
        ("length 96 MSE", "length_96_mse"),
        ("x[32..47] one-step, SSM", "forecast_one_step_mse"),
        ("x[32..47] rollout, SSM", "forecast_rollout_mse"),
        ("x[32..47] one-step, persistence", "persistence_one_step_mse"),
        ("x[32..47] rollout, persistence", "persistence_rollout_mse"),
    )

    for label, key in rows:
        print(f"{label:<34}{metrics[key]:.5f}")



def main():
    """Full run: metrics.json and figures. With --demo: the numbers and the animation only."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", help="print results and write the GIF")
    args = parser.parse_args()

    torch.set_num_threads(1)
    model = load_checkpoint()
    metrics = score(model)

    if not args.demo:
        (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
        draw_figures(model, metrics)

    with torch.no_grad():
        plots.forecast_animation(animation_examples(model), RESULTS / "forecast.gif")

    print_summary(metrics)
    print(f"animation: {(RESULTS / 'forecast.gif').relative_to(RESULTS.parent)}")



if __name__ == "__main__":
    main()
