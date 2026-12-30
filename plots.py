"""Draw the figures from arrays and numbers prepared by evaluate.py."""

import io
import math

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import torch
from matplotlib.colors import Normalize
from PIL import Image



INK, BLUE, TEAL, AMBER, RED, GREY = (
    "#1f2a44", "#2f6fde", "#0f9d8a", "#e08a00", "#d1495b", "#8a94a6"
)

INPUT = "input x[t]"
TARGET = "target x[t+1]"
PREDICTION = "prediction y_hat[t+1] = C h[t] + D x[t]"
WAVE = "x[t] = amplitude · sin(ω t + φ)"


plt.rcParams.update({
    "axes.grid": True, "grid.alpha": 0.25, "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 10, "savefig.dpi": 110,
})



def canvas(rows=1, columns=1, size=(9, 4), **options):
    """New figure with a rows x columns grid of axes."""
    return plt.subplots(rows, columns, figsize=size, layout="constrained", **options)



def finish(figure, path, title):
    """Add the title, save and close."""
    figure.suptitle(title, fontweight="bold", fontsize=12)
    figure.savefig(path)
    plt.close(figure)



def signals(axis, entry):
    """Input, target and prediction on the same time index."""
    axis.plot(entry["input"], color=GREY, linestyle=":", linewidth=1.8, label=INPUT)
    axis.plot(entry["target"], color=INK, linewidth=2.2, label=TARGET)
    axis.plot(entry["prediction"], color=BLUE, linestyle="--", label=PREDICTION)



def legend_below(figure, axis, columns=3):
    """One shared legend under the figure."""
    figure.legend(*axis.get_legend_handles_labels(), loc="outside lower center", ncol=columns)



def data_figure(examples, path):
    """Four panels: frequencies, phases, amplitudes and one input/target pair."""
    figure, axes = canvas(2, 2, size=(12, 7))
    panels = (
        (axes[0, 0], "frequencies", "ω = {:.2f}", "frequency ω  (amplitude 1, φ = 0)"),
        (axes[0, 1], "phases", "φ = {:.2f}", "phase φ  (amplitude 1, ω = 0.12)"),
        (axes[1, 0], "amplitudes", "amplitude = {:.1f}", "amplitude  (ω = 0.12, φ = 0)"),
    )

    for axis, key, label, title in panels:
        for (value, wave), color in zip(examples[key].items(), (BLUE, TEAL, RED)):
            axis.plot(wave[:64], color=color, label=label.format(value))

        axis.set_title(title)
        axis.set_ylim(-1.7, 2.4)
        axis.legend(ncol=3, loc="upper center", fontsize=8)

    pair = axes[1, 1]
    pair.plot(examples["full"][:64], "o-", color=BLUE, markersize=3, label="input x[0..63]")
    pair.plot(examples["full"][1:65], "s--", color=AMBER, markersize=3, label="target x[1..64]")
    pair.set_title("one example: at time t the target is x[t+1]")
    pair.set_ylim(-1.3, 1.9)
    pair.legend(ncol=2, loc="upper center", fontsize=8)

    for axis in axes.flat:
        axis.set_xlabel("time step t")

    finish(figure, path, f"Constructed examples of  {WAVE}")



def memory_cell(cells, path):
    """Pulse response of one cell for each retention."""
    figure, axis = canvas(size=(9, 3.6))

    for (a, states), color in zip(cells.items(), (BLUE, AMBER)):
        axis.plot(states, "o-", color=color, label=f"a = {a}:  h[t] = 0.5 · {a}^t")

    for t, value in enumerate(cells[0.5][:3]):
        axis.annotate(f"{value:g}", (t, value), xytext=(7, 0), textcoords="offset points")

    axis.set_xlabel("time step t  (input is 1 at t = 0, then 0)")
    axis.set_ylabel("state h[t]")
    axis.legend()

    finish(figure, path, "h[t] = a · h[t-1] + 0.5 · x[t]")



def one_step_test(examples, path):
    """Three test sequences: input, target and prediction."""
    figure, axes = canvas(3, 1, size=(11, 7.5), sharex=True)

    for axis, entry in zip(axes, examples):
        signals(axis, entry)
        axis.set_title(f"ω = {entry['omega']:.3f}, amplitude = {entry['amplitude']:.2f}, "
                       f"φ = {entry['phase']:.2f}      MSE = {entry['mse']:.5f}")

    axes[-1].set_xlabel("time step t")
    legend_below(figure, axes[0])

    finish(figure, path, "Test sequences: x[t], x[t+1] and y_hat[t+1]")



def one_step_settings(grid, path):
    """3 x 3 constructed waves with their MSE."""
    figure, axes = canvas(3, 3, size=(13, 8), sharex=True)
    changes = ("ω changes", "φ changes", "amplitude changes")

    for row, (entries, change) in enumerate(zip(grid, changes)):
        for axis, entry in zip(axes[row], entries):
            signals(axis, entry)
            axis.set_title(f"ω={entry['omega']:.2f}  φ={entry['phase']:.2f}  "
                           f"amplitude={entry['amplitude']:.1f}\nMSE = {entry['mse']:.5f}")

        axes[row, 0].set_ylabel(change)

    for axis in axes[-1]:
        axis.set_xlabel("time step t")

    legend_below(figure, axes[0, 0])

    finish(figure, path, "Constructed waves: expected x[t+1] against predicted y_hat[t+1]")



def mse_by_setting(metrics, path):
    """Test MSE grouped by frequency, phase and amplitude."""
    figure, axes = canvas(1, 3, size=(12.5, 3.6), sharey=True)
    panels = (("test_mse_by_omega", "frequency ω band", BLUE),
              ("test_mse_by_phase", "phase φ band (rad)", TEAL),
              ("test_mse_by_amplitude", "amplitude band", AMBER))

    for axis, (key, label, color) in zip(axes, panels):
        bars = axis.bar(list(metrics[key]), list(metrics[key].values()), color=color)

        axis.bar_label(bars, fmt="%.4f", fontsize=8, padding=6)
        axis.axhline(metrics["test_mse"], color=INK, linestyle="--", label="mean of all 200")
        axis.set_xlabel(label)
        axis.tick_params(axis="x", labelsize=8)
        axis.margins(y=0.3)

    axes[0].set_ylabel("MSE(y_hat[t+1], x[t+1])")
    legend_below(figure, axes[0])

    finish(figure, path, "Test MSE by wave setting")



def lengths(entries, path):
    """One sequence per length, then MSE at every time step."""
    figure, axes = plt.subplot_mosaic(
        [["len_32", "len_96"], ["step_32", "step_96"]], figsize=(12, 6.5), layout="constrained"
    )
    highest = max(entry["mse_per_step"].max().item() for entry in entries)

    for entry in entries:
        wave = axes[entry["name"]]
        step = axes[f"step_{entry['length']}"]

        signals(wave, entry)
        wave.set_title(f"{entry['length']} input steps, ω = {entry['omega']:.3f}, "
                       f"mean MSE = {entry['mse']:.5f}")
        wave.set_xlabel("time step t")

        step.plot(entry["mse_per_step"], color=RED)
        step.set_ylim(0, highest * 1.1)
        step.set_xlim(-2, 98)
        step.set_title(f"MSE at each time step, split {entry['name']} (200 sequences)")
        step.set_xlabel("time step t")

    legend_below(figure, axes["len_32"])

    finish(figure, path, "Same weights on 32 and 96 input steps")



def forecast_error(metrics, path):
    """MSE at every time index 32..47, full range and one-step zoom, linear axes."""
    figure, (full, zoom) = canvas(1, 2, size=(13, 4.8), width_ratios=(1.4, 1))
    index = metrics["horizon_index"]

    curves = (
        ("one_step_mse_by_index", "SSM one-step", TEAL, "o-"),
        ("rollout_mse_by_index", "SSM rollout", BLUE, "s-"),
        ("persistence_one_step_mse_by_index", "persistence one-step (x[t])", AMBER, "^--"),
        ("persistence_rollout_mse_by_index", "persistence rollout (x[31])", RED, "D--"),
    )

    for key, label, color, style in curves:
        full.plot(index, metrics[key], style, color=color, label=label, markersize=4)

        if "one_step" in key:
            zoom.plot(index, metrics[key], style, color=color, markersize=4)

    for axis in (full, zoom):
        axis.set_xticks(index[::3] + [index[-1]])
        axis.set_ylim(bottom=0)
        axis.set_xlabel("time index of the predicted value")

    full.set_title("all four methods")
    zoom.set_title("the two one-step curves, enlarged")
    full.set_ylabel("MSE over 200 test sequences")
    legend_below(figure, full, columns=4)

    finish(figure, path, "MSE of x[32] through x[47]")



def forecast_examples(examples, path):
    """Observed values, then actual, one-step and rollout for three test sequences."""
    figure, axes = canvas(3, 1, size=(11, 7.5), sharex=True)
    future = range(32, 48)

    for axis, entry in zip(axes, examples):
        axis.axvspan(0, 31.5, color="#eef2f8", label="observed x[0..31]")
        axis.plot(entry["raw"][:48], color=INK, linewidth=2.2, label="actual x[t]")
        axis.plot(future, entry["one_step"], "o--", color=TEAL, markersize=4,
                  label="one-step y_hat (true x[t-1] given)")
        axis.plot(future, entry["rollout"], "s-", color=RED, markersize=4,
                  label="rollout y_hat (own predictions fed back)")
        axis.set_title(f"ω = {entry['omega']:.3f}, amplitude = {entry['amplitude']:.2f}, "
                       f"φ = {entry['phase']:.2f}")

    axes[-1].set_xlabel("time step t")
    legend_below(figure, axes[0], columns=4)

    finish(figure, path, "x[32]..x[47]: actual, one-step and rollout")



def animation_frame(entries, active, step):
    """One frame: earlier panels complete, the active one drawn up to step."""
    figure, axes = canvas(2, 2, size=(10, 6.6))
    styles = (("ssm_one_step", "one-step y_hat", TEAL, "o"),
              ("ssm_rollout", "rollout y_hat", RED, "s"),
              ("persistence_rollout", "persistence: x[31]", AMBER, "^"))

    for panel, (axis, entry) in enumerate(zip(axes.flat, entries)):
        shown = 16 if panel < active else step if panel == active else 0

        axis.axvspan(16, 31.5, color="#eef2f8")
        axis.plot(range(16, 48), entry["raw"][16:48], color=INK, linewidth=2, label="actual x[t]")

        for key, label, color, marker in styles:
            axis.plot(range(32, 32 + shown), entry["forecasts"][key][:shown], marker=marker,
                      color=color, markersize=3, label=label)

        if shown:
            text = "\n".join(
                f"{label.split(':')[0]:<16} MSE {entry['running_mse'][key][shown - 1]:.4f}"
                for key, label, _, _ in styles
            )
            axis.text(0.02, 0.03, text, transform=axis.transAxes, fontsize=7.5,
                      family="monospace", bbox={"facecolor": "white", "alpha": 0.85, "lw": 0})

        axis.set_title(f"ω = {entry['omega']:.2f}, amplitude = 1, φ = 0")
        axis.set_xlim(16, 47.5)
        axis.set_ylim(-2.6, 1.8)

    legend_below(figure, axes[0, 0], columns=4)
    figure.suptitle("x[32]..x[47] at four frequencies  (MSE: average over the values drawn)",
                    fontsize=11, fontweight="bold")

    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=90)
    plt.close(figure)

    return Image.open(buffer).convert("P", palette=Image.Palette.ADAPTIVE)



def forecast_animation(entries, path):
    """2 x 2 GIF that fills one frequency after another, then holds the last frame."""
    frames = [
        animation_frame(entries, active, step)
        for active in range(len(entries)) for step in range(1, 17)
    ]
    durations = [150] * (len(frames) - 1) + [3000]

    frames[0].save(path, save_all=True, append_images=frames[1:], duration=durations, loop=0)



def inside(entry, path):
    """Input, 16 states beside their retentions, and output."""
    figure, axes = plt.subplot_mosaic(
        [["input", "."], ["states", "retention"], ["output", "."]],
        figsize=(12, 8), layout="constrained",
        width_ratios=(5, 1), height_ratios=(1, 2.4, 1.2),
    )
    length = len(entry["input"])

    axes["input"].plot(entry["input"], color=GREY, label=INPUT)
    axes["input"].legend(loc="upper right")
    axes["input"].set_xlim(-0.5, length - 0.5)

    limit = entry["states"].abs().max().item()
    image = axes["states"].imshow(entry["states"], aspect="auto", cmap="RdBu_r",
                                  vmin=-limit, vmax=limit,
                                  extent=(-0.5, length - 0.5, 15.5, -0.5))
    axes["states"].set_title("h[t] = diag(a) h[t-1] + B x[t],  one row per state")
    axes["states"].set_ylabel("state (sorted by retention a)")
    axes["states"].set_yticks(range(16), [f"{a:.2f}" for a in entry["retention"]], fontsize=8)
    axes["states"].grid(False)
    figure.colorbar(image, ax=axes["states"], location="left", label="state value", pad=0.01)

    axes["retention"].barh(range(16), entry["retention"].detach(), color=TEAL)
    axes["retention"].set_ylim(15.5, -0.5)
    axes["retention"].set_xlim(0, 1)
    axes["retention"].set_yticks([])
    axes["retention"].set_title("retention a\n= eigenvalues of A_bar")

    output = axes["output"]
    output.plot(entry["target"], color=INK, linewidth=2.2, label=TARGET)
    output.plot(entry["prediction"], color=BLUE, linestyle="--", label=PREDICTION)
    output.set_xlim(-0.5, length - 0.5)
    output.set_xlabel("time step t")
    output.legend(loc="upper right", fontsize=8)

    finish(figure, path, f"Input, state and output for one test sequence (ω = {entry['omega']:.3f})")



def eigenvalues(data, path):
    """Unit circle, zoom near 1, and which states take part in each complex pair."""
    figure, axes = plt.subplot_mosaic(
        [["circle", "zoom"], ["share", "share"]], figsize=(11, 8), layout="constrained",
        height_ratios=(1.5, 1),
    )
    angle = torch.linspace(0, 2 * math.pi, 300)

    for name in ("circle", "zoom"):
        axis = axes[name]
        axis.plot(torch.cos(angle), torch.sin(angle), "--", color=GREY, label="unit circle")
        axis.scatter(data["a"].detach(), torch.zeros(len(data["a"])), marker="x", color=TEAL,
                     label="A_bar (observed inputs)")
        axis.scatter(data["m"].real, data["m"].imag, color=BLUE, s=28, label="M (rollout)")
        axis.set_aspect("equal")
        axis.set_xlabel("real part")
        axis.set_ylabel("imaginary part")

    axes["circle"].set_title("all eigenvalues")
    axes["circle"].legend(loc="lower left", fontsize=8)
    axes["zoom"].set_title("near 1")
    axes["zoom"].set_xlim(0.7, 1.1)
    axes["zoom"].set_ylim(-0.3, 0.3)

    positions = torch.arange(17)

    for offset, pair, color in zip((-0.2, 0.2), data["pairs"], (BLUE, RED)):
        axes["share"].bar(positions + offset, pair["participation"], 0.4, color=color,
                          label=f"|λ| = {pair['magnitude']:.3f}, angle = {pair['angle']:.3f} rad/step")

    labels = [f"{a:.2f}" for a in data["a_sorted"].detach()] + ["x"]
    axes["share"].set_xticks(positions, labels, fontsize=8)
    axes["share"].set_xlabel("state, labelled by its retention a  (x = the fed-back value)")
    axes["share"].set_ylabel("participation")
    axes["share"].set_title("from the eigenvectors of M:  p_i = |u_i v_i| / Σ |u_j v_j|")
    axes["share"].legend()

    finish(figure, path, "Eigenvalues and eigenvectors of A_bar and of the rollout matrix M")



def loss(history, path):
    """Training and validation MSE per epoch."""
    figure, (full, zoom) = canvas(1, 2, size=(11, 3.4))
    epochs = range(1, len(history["train"]) + 1)

    for axis in (full, zoom):
        axis.plot(epochs, history["train"], color=BLUE, label="training (mean over batches)")
        axis.plot(epochs, history["val"], color=AMBER, linestyle="--", label="validation")
        axis.scatter([history["best_epoch"]], [history["best_val_mse"]], color=RED, zorder=3,
                     label=f"saved epoch {history['best_epoch']}: {history['best_val_mse']:.5f}")
        axis.set_xlabel("epoch")
        axis.set_ylim(bottom=0)

    full.set_title("all epochs")
    full.set_ylabel("MSE")
    full.legend()
    zoom.set_title("enlarged: MSE from 0 to 0.008")
    zoom.set_ylim(0, 0.008)

    finish(figure, path, "Training curves: training and validation MSE")



def validation_comparison(rows, path):
    """Optimizer x learning-rate table, then five seeds of the two leaders."""
    grid = [row for row in rows if row["study"] == "grid"]
    seeds = [row for row in rows if row["study"] == "seeds"]
    names = list(dict.fromkeys(row["optimizer"] for row in grid))
    rates = list(dict.fromkeys(row["lr"] for row in grid))

    values = torch.tensor([row["val_mse"] for row in grid]).reshape(len(names), len(rates))
    figure, (table, spread) = canvas(1, 2, size=(13, 3.8), width_ratios=(1.9, 1))

    scale = Normalize(vmin=values.min().item(), vmax=0.006)
    image = table.imshow(values, cmap="YlGnBu_r", norm=scale, aspect="auto")
    table.grid(False)
    table.set_xticks(range(len(rates)), [f"{rate:g}" for rate in rates])
    table.set_yticks(range(len(names)), names)
    table.set_xlabel("learning rate")
    table.set_title("validation MSE, one seed")
    figure.colorbar(image, ax=table, extend="max", label="validation MSE (arrow: above 0.006)")

    for i, row in enumerate(values):
        for j, value in enumerate(row):
            red, green, blue, _ = image.cmap(scale(value.item()))
            color = "white" if 0.3 * red + 0.6 * green + 0.1 * blue < 0.55 else INK
            table.text(j, i, f"{value:.5f}", ha="center", va="center", color=color, fontsize=8.5)

    leaders = list(dict.fromkeys((row["optimizer"], row["lr"]) for row in seeds))

    for x, (name, rate) in enumerate(leaders):
        scores = [row["val_mse"] for row in seeds if (row["optimizer"], row["lr"]) == (name, rate)]
        mean = sum(scores) / len(scores)

        spread.scatter([x] * len(scores), scores, color=BLUE, label="one seed" if x == 0 else None)
        spread.hlines(mean, x - 0.2, x + 0.2, color=RED, label="mean" if x == 0 else None)
        spread.annotate(f"{mean:.5f}", (x, mean), xytext=(24, -3), textcoords="offset points")

    spread.set_xticks(range(len(leaders)), [f"{name} {rate:g}" for name, rate in leaders])
    spread.set_xlim(-0.5, len(leaders) - 0.2)
    spread.set_title("five seeds each")
    spread.legend()

    finish(figure, path, "Validation MSE by optimizer and learning rate")
