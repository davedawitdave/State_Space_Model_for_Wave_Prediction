"""Checks of the data, the model, the rollout and checkpoint selection."""


import pytest
import torch
import torch.nn.functional as F

from data import AMPLITUDE, OMEGA, PHASE, SPLITS, make_split, shift_by_one
from evaluate import load_checkpoint
from model import DiagonalSSM, memory_step
from train import RESULTS, Config, train



@pytest.fixture
def model():
    return DiagonalSSM(seed=3).double()



@pytest.fixture
def x():
    return torch.randn(4, 40, dtype=torch.float64, generator=torch.Generator().manual_seed(0))




def test_pulse_recurrence():
    h, states = torch.zeros(()), []

    for value in (1.0, 0.0, 0.0):
        h = memory_step(h, torch.tensor(value), 0.5, 0.5)
        states.append(h.item())

    assert states == [0.5, 0.25, 0.125]



def test_input_target_alignment():
    inputs, targets = shift_by_one(torch.arange(5.0)[None, :])

    assert inputs.tolist() == [[0, 1, 2, 3]]
    assert targets.tolist() == [[1, 2, 3, 4]]

    split = make_split("test")

    assert torch.equal(split.x[:, 1:], split.y[:, :-1])



def test_split_counts_ranges_and_independent_seeds():
    for name, spec in SPLITS.items():
        split = make_split(name)

        assert split.x.shape == split.y.shape == (spec["count"], spec["length"])

        for values, (low, high) in zip(
            (split.amplitude, split.omega, split.phase), (AMPLITUDE, OMEGA, PHASE)
        ):
            assert low - 1e-6 <= values.min() and values.max() <= high + 1e-6

    assert len({spec["seed"] for spec in SPLITS.values()}) == len(SPLITS)
    assert not torch.equal(make_split("val").raw, make_split("test").raw)



@pytest.mark.parametrize("length", [1, 32, 64, 96])
def test_shapes_at_lengths_1_32_64_96(model, length):
    y, states = model(torch.ones(3, length, dtype=torch.float64), return_states=True)

    assert y.shape == (3, length)
    assert states.shape == (3, length, 16)
    assert sum(p.numel() for p in model.parameters()) == 49



def test_retention_strictly_between_0_and_1():
    extreme = DiagonalSSM()

    with torch.no_grad():
        extreme.theta[:8] = -1000.0
        extreme.theta[8:] = 1000.0

    assert extreme.a.min() > 0
    assert extreme.a.max() < 1



def test_zero_state_independent_per_sequence(model, x):
    alone = torch.cat([model(row[None, :]) for row in x])

    assert torch.allclose(model(x), alone)
    assert torch.allclose(model(x)[:, 0], (model.c @ model.b + model.d) * x[:, 0])



def test_convolution_matches_recurrence(model, x):
    assert torch.allclose(model(x), model.convolve(x), atol=1e-10)



def test_finite_output_and_loss(model, x):
    output = model(x)
    loss = F.mse_loss(output, x)
    loss.backward()

    assert torch.isfinite(output).all()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())



def test_rollout_returns_16_and_ignores_future():
    model = DiagonalSSM()
    raw = make_split("test").raw[:5].clone()
    raw[:, 32:48] = float("nan")

    predictions = model.rollout(raw[:, :32])

    assert predictions.shape == (5, 16)
    assert torch.isfinite(predictions).all()



def test_rollout_carries_state(model, x):
    series = x[:, :32]

    for _ in range(16):
        series = torch.cat([series, model(series)[:, -1:]], dim=1)

    assert torch.allclose(model.rollout(x[:, :32]), series[:, -16:])



def test_train_selects_best_validation_epoch():
    splits = make_split("train"), make_split("val")
    model, history = train(Config(epochs=4, lr=0.1), *splits)

    with torch.no_grad():
        kept = F.mse_loss(model(splits[1].x), splits[1].y).item()

    assert history["best_val_mse"] == min(history["val"])
    assert history["val"][history["best_epoch"] - 1] == history["best_val_mse"]
    assert kept == pytest.approx(history["best_val_mse"])



@pytest.mark.skipif(not (RESULTS / "best_ssm.pt").exists(), reason="no checkpoint yet")
def test_checkpoint_reproduces_test_mse():
    split = make_split("test")

    with torch.no_grad():
        value = F.mse_loss(load_checkpoint()(split.x), split.y).item()

    assert value == pytest.approx(0.002418, abs=2e-6)
