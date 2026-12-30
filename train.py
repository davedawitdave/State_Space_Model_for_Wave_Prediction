"""Train on the training split and keep the epoch with the lowest validation MSE."""

import argparse
import csv
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import torch
import torch.nn.functional as F

from data import make_split
from model import DiagonalSSM



RESULTS = Path(__file__).resolve().parent / "results"


OPTIMIZERS = {
    "adam": torch.optim.Adam,
    "rmsprop": torch.optim.RMSprop,
    "sgd": lambda parameters, lr: torch.optim.SGD(parameters, lr=lr, momentum=0.9),
}

LEARNING_RATES = (1e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1)

SEED_PAIRS = ((42, 77), (1, 1), (2, 2), (3, 3), (4, 4))



@dataclass(frozen=True)
class Config:
    """The selected training recipe."""

    optimizer: str = "sgd"
    lr: float = 3e-2
    batch_size: int = 64
    epochs: int = 100
    clip: float = 1.0

    state_size: int = 16
    seed: int = 42
    shuffle_seed: int = 77



def train(config, train_split, val_split):
    """Return the model [16 states] at its best validation epoch, and the loss history."""
    model = DiagonalSSM(config.state_size, config.seed)
    optimizer = OPTIMIZERS[config.optimizer](model.parameters(), lr=config.lr)
    shuffler = torch.Generator().manual_seed(config.shuffle_seed)

    history = {"train": [], "val": [], "best_epoch": 0, "best_val_mse": float("inf")}
    best_weights = None

    for epoch in range(1, config.epochs + 1):
        order = torch.randperm(len(train_split.x), generator=shuffler)
        losses = []

        for batch in order.split(config.batch_size):
            loss = F.mse_loss(model(train_split.x[batch]), train_split.y[batch])

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.clip)
            optimizer.step()

            losses.append(loss.item())

        with torch.no_grad():
            val_mse = F.mse_loss(model(val_split.x), val_split.y).item()

        history["train"].append(sum(losses) / len(losses))
        history["val"].append(val_mse)

        if val_mse < history["best_val_mse"]:
            history.update(best_val_mse=val_mse, best_epoch=epoch)
            best_weights = {name: value.clone() for name, value in model.state_dict().items()}

    model.load_state_dict(best_weights)

    return model, history



def save_checkpoint(model, config, path):
    """Store the recipe together with theta [16], b [16], c [16] and d []."""
    torch.save({"config": asdict(config), "weights": model.state_dict()}, path)



def comparison_runs():
    """Every (study, Config) of the validation comparison: one grid, then five seeds."""
    grid = [
        ("grid", Config(optimizer=name, lr=lr))
        for name in OPTIMIZERS for lr in LEARNING_RATES
    ]
    seeds = [
        ("seeds", replace(leader, seed=seed, shuffle_seed=shuffle))
        for leader in (Config(optimizer="adam", lr=1e-2), Config())
        for seed, shuffle in SEED_PAIRS
    ]

    return grid + seeds



def compare(runs, train_split, val_split):
    """Train every run and return one row with its best validation MSE."""
    rows = []

    for study, config in runs:
        history = train(config, train_split, val_split)[1]

        rows.append({
            "study": study, "optimizer": config.optimizer, "lr": config.lr,
            "seed": config.seed, "val_mse": history["best_val_mse"],
        })
        print(f"{study:<6}{config.optimizer:<8}lr={config.lr:<8g}seed={config.seed:<4}"
              f"validation MSE {history['best_val_mse']:.5f}")

    return rows



def write_rows(rows, path):
    """Save the comparison table as CSV."""
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)



def winner_of(rows):
    """Config with the lowest validation MSE in the grid rows."""
    best = min((row for row in rows if row["study"] == "grid"), key=lambda row: row["val_mse"])

    return Config(optimizer=best["optimizer"], lr=best["lr"])



def main():
    """Train and save the checkpoint; with --compare, choose the recipe first."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", action="store_true",
                        help="run the optimizer x learning-rate comparison (a few minutes)")
    args = parser.parse_args()

    torch.set_num_threads(1)
    RESULTS.mkdir(exist_ok=True)

    splits = make_split("train"), make_split("val")
    config = Config()

    if args.compare:
        rows = compare(comparison_runs(), *splits)
        write_rows(rows, RESULTS / "validation_comparison.csv")
        config = winner_of(rows)

    model, history = train(config, *splits)

    save_checkpoint(model, config, RESULTS / "best_ssm.pt")
    (RESULTS / "history.json").write_text(json.dumps(history))

    print(config)
    print(f"best epoch {history['best_epoch']}  validation MSE {history['best_val_mse']:.6f}")



if __name__ == "__main__":
    main()
