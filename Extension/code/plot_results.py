"""Draw paper-style diagnostics from completed grid and official-test experiments."""

import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import gaussian_kde

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "Replication/code"))

from evaluate import calculate_saved_metrics, pool_words, score_arrays


FIGURES = PROJECT / "Extension/reports/figures"
GRID_ROOT = PROJECT / "Extension/runs/gaussian-grid"
FULL_ROOT = PROJECT / "Extension/runs/gaussian-full"
METRICS = {"phone_mse": "Phone MSE (lower is better)", "phone_pcc": "Phone accuracy PCC",
           "word_accuracy_pcc": "Word accuracy PCC", "word_stress_pcc": "Word stress PCC",
           "word_total_pcc": "Word total PCC", "utterance_accuracy_pcc": "Utterance accuracy PCC",
           "utterance_completeness_pcc": "Completeness PCC", "utterance_fluency_pcc": "Fluency PCC",
           "utterance_prosody_pcc": "Prosody PCC", "utterance_total_pcc": "Utterance total PCC"}
SYSTEMS = [("sb_num", "SB_num", "#555555"),
           ("sigma-1.5-window-11", "sigma 1.5 / window 11", "#2478a8"),
           ("sigma-1-window-5", "sigma 1 / window 5", "#d9862b")]


def read_json(path):
    """Read one saved comparison or summary."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_figure(figure, name):
    """Export a raster preview and a vector copy, then release the figure."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURES / f"{name}.png", dpi=180)
    figure.savefig(FIGURES / f"{name}.svg")
    plt.close(figure)


def verify_grid(comparison):
    """Check every stored grid metric against its saved validation predictions."""
    for row in comparison["runs"] + [comparison["control"]]:
        folder = PROJECT / row["path"]
        with np.load(folder / "final_predictions.npz") as saved:
            predictions, targets = {}, {}
            for level in ("phone", "word", "utterance"):
                predictions[level] = saved[f"predicted_{level}"]
                targets[level] = saved[f"target_{level}"]
        assert score_arrays(predictions, targets) == row["final_validation_metrics"]


def plot_sigma_sweep(grid):
    """Show every metric against bandwidth, with one line per fixed window size."""
    figure, axes = plt.subplots(2, 5, figsize=(17, 7), layout="constrained")
    sigmas, windows = grid["sigmas"], grid["windows"]
    colors = ["#7758a6", "#2478a8", "#279b72", "#d9862b"]
    for axis, (metric, label) in zip(axes.flat, METRICS.items()):
        for width, color in zip(windows, colors):
            values = []
            for sigma in sigmas:
                row = next(row for row in grid["runs"] if row["sigma"] == sigma and row["window_size"] == width)
                values.append(row["final_validation_metrics"][metric])
            axis.plot(sigmas, values, marker="o", markersize=3, color=color, label=f"window {width}")
        axis.axhline(grid["control"]["final_validation_metrics"][metric], color="#555555", linestyle="--", linewidth=1, label="SB_num control")
        axis.set(title=label, xlabel="Gaussian sigma (bins)", xticks=sigmas)
        axis.tick_params(labelsize=8)
        axis.ticklabel_format(axis="y", style="plain", useOffset=False)
        axis.grid(alpha=.2)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncol=5, fontsize=10)
    figure.suptitle("Gaussian hyperparameters: epoch-100 validation scores, seed 0\n"
                    "Each line fixes the window; dashed line is the same-split unsmoothed control", fontsize=13)
    save_figure(figure, "gaussian-sigma-sweep")


def plot_all_metric_heatmaps(grid):
    """Show the complete two-parameter surface separately for all ten metrics."""
    figure, axes = plt.subplots(2, 5, figsize=(19, 8), layout="constrained")
    sigmas, windows = grid["sigmas"], grid["windows"]
    for axis, (metric, label) in zip(axes.flat, METRICS.items()):
        values = np.empty((len(sigmas), len(windows)))
        for row in grid["runs"]:
            values[sigmas.index(row["sigma"]), windows.index(row["window_size"])] = row["final_validation_metrics"][metric]
        lower_is_better = metric == "phone_mse"
        shown = axis.imshow(values, aspect="auto", cmap="viridis_r" if lower_is_better else "viridis")
        midpoint = (values.min() + values.max()) / 2
        for y in range(len(sigmas)):
            for x in range(len(windows)):
                light = values[y, x] < midpoint if lower_is_better else values[y, x] > midpoint
                axis.text(x, y, f"{values[y, x]:.4f}", ha="center", va="center", fontsize=8,
                          color="black" if light else "white")
        axis.set_xticks(range(len(windows)), windows)
        axis.set_yticks(range(len(sigmas)), [f"{sigma:g}" for sigma in sigmas])
        axis.set(title=label, xlabel="Window size (bins)", ylabel="Sigma (bins)")
        axis.tick_params(labelsize=8)
        figure.colorbar(shown, ax=axis, shrink=.8, pad=.02).ax.tick_params(labelsize=8)
    figure.suptitle("Full validation grid: all ten metrics, 100 epochs, seed 0\n"
                    "Yellow is better; color scales are separate for each metric", fontsize=13)
    save_figure(figure, "gaussian-grid-all-metrics")


def run_folder(condition, seed):
    """Locate the existing baseline or final extension run for one seed."""
    if condition == "sb_num":
        return PROJECT / f"Replication/runs/full/sb_num/seed-{seed}"
    return FULL_ROOT / condition / f"seed-{seed}"


def plot_learning_curves():
    """Plot all logged metrics as five-seed means with population-SD bands."""
    figure, axes = plt.subplots(2, 5, figsize=(17, 7), layout="constrained")
    for condition, label, color in SYSTEMS:
        logs = []
        for seed in range(5):
            with (run_folder(condition, seed) / "epochs.csv").open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            assert [int(row["epoch"]) for row in rows] == list(range(1, 101))
            logs.append(rows)
        for axis, (metric, title) in zip(axes.flat, METRICS.items()):
            values = np.array([[float(row[f"test_{metric}"]) for row in rows] for rows in logs])
            for seed, rows in enumerate(logs):
                recorded = read_json(run_folder(condition, seed) / "summary.json")["final_test_metrics"][metric]
                assert values[seed, -1] == recorded
            mean, std = values.mean(axis=0), values.std(axis=0, ddof=0)
            epochs = np.arange(1, 101)
            axis.plot(epochs, mean, label=label, color=color, linewidth=1.5)
            axis.fill_between(epochs, mean - std, mean + std, color=color, alpha=.12)
            axis.set(title=title, xlabel="Epoch")
            axis.tick_params(labelsize=8)
            axis.grid(alpha=.2)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncol=3, fontsize=10)
    figure.suptitle("Official-test learning curves: five-seed mean +/- one run SD\n"
                    "Both candidates fixed before these runs; reported models remain epoch 100", fontsize=13)
    save_figure(figure, "gaussian-learning-curves")


def distribution_arrays(folder):
    """Read word-pooled stress and utterance completeness without mixing recordings."""
    archive = folder / "final_predictions.npz"
    assert calculate_saved_metrics(archive) == read_json(folder / "summary.json")["final_test_metrics"]
    with np.load(archive) as saved:
        predicted_word, target_word = pool_words(saved["predicted_word"], saved["target_word"])
        return {"ids": saved["recording_ids"].tolist(),
                "stress": (predicted_word[:, 1], target_word[:, 1]),
                "completeness": (saved["predicted_utterance"][:, 1], saved["target_utterance"][:, 1])}


def plot_distributions():
    """Compare fixed seed-0 score distributions and record summaries for every seed."""
    data = [distribution_arrays(run_folder(condition, 0)) for condition, _, _ in SYSTEMS]
    figure, axes = plt.subplots(2, 4, figsize=(15, 6.5), layout="constrained")
    for row_index, aspect in enumerate(("stress", "completeness")):
        arrays = [item[aspect][0] for item in data] + [data[0][aspect][1]]
        for item in data[1:]:
            assert item["ids"] == data[0]["ids"]
            np.testing.assert_array_equal(item[aspect][1], data[0][aspect][1])
        lower = min(0.0, *(float(values.min()) for values in arrays)) - .05
        upper = max(2.0, *(float(values.max()) for values in arrays)) + .05
        grid = np.linspace(lower, upper, 1800)
        labels = [label for _, label, _ in SYSTEMS] + ["Human targets"]
        colors = [color for _, _, color in SYSTEMS] + ["#404040"]
        for axis, values, label, color in zip(axes[row_index], arrays, labels, colors):
            density = gaussian_kde(values)(grid)
            axis.plot(grid, density, color=color)
            axis.fill_between(grid, density, color=color, alpha=.18)
            mean, std = float(values.mean()), float(values.std(ddof=0))
            axis.axvline(mean, color=color, linewidth=1)
            axis.axvspan(mean - std, mean + std, color=color, alpha=.12)
            axis.set(title=f"{aspect.capitalize()}: {label}", xlabel="Score (0-2)", xlim=(lower, upper))
            axis.tick_params(labelsize=8)
        axes[row_index, 0].set_ylabel("KDE density")
    figure.suptitle("Official-test score distributions: fixed seed 0\n"
                    "Vertical line = mean; shaded score band = one SD; same x-range within each row", fontsize=13)
    save_figure(figure, "gaussian-score-distributions")
    statistics = []
    for condition, _, _ in SYSTEMS:
        for seed in range(5):
            arrays = distribution_arrays(run_folder(condition, seed))
            for aspect in ("stress", "completeness"):
                predicted, target = arrays[aspect]
                statistics.append({"condition": condition, "seed": seed, "aspect": aspect,
                                   "n": len(predicted), "minimum": float(predicted.min()),
                                   "maximum": float(predicted.max()), "mean": float(predicted.mean()),
                                   "std": float(predicted.std(ddof=0)), "target_mean": float(target.mean()),
                                   "target_std": float(target.std(ddof=0))})
    (PROJECT / "Extension/reports/gaussian-distribution-statistics.json").write_text(json.dumps(statistics, indent=2))


def main():
    """Read completed experiments and export figures without updating model weights."""
    grid = read_json(GRID_ROOT / "comparison.json")
    assert len(grid["runs"]) == 20
    verify_grid(grid)
    plot_sigma_sweep(grid)
    plot_all_metric_heatmaps(grid)
    plot_learning_curves()
    plot_distributions()
    print("Exported four PNG/SVG figure pairs from saved results; no training performed.")


if __name__ == "__main__":
    main()
