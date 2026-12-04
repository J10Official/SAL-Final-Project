"""Complete the fixed Gaussian grid, reusing compatible completed experiments."""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.ndimage import convolve1d

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "Replication/code"))

from data import count_scores, load_split
from smoothing import gaussian_kernel, smooth_counts
from train_smoothing import make_development_split, run_condition, write_json
from window_ablation import mean_pcc, verified_summary


SIGMAS = [0.5, 0.75, 1.0, 1.25, 1.5]
WINDOWS = [3, 5, 7, 11]
ROOT = PROJECT / "Extension/runs/gaussian-grid"
REPORT = PROJECT / "Extension/reports/gaussian-grid-results.md"
METRIC_LABELS = {"phone_mse": "Phone MSE (lower is better)", "phone_pcc": "Phone PCC",
                 "word_accuracy_pcc": "Word accuracy", "word_stress_pcc": "Word stress",
                 "word_total_pcc": "Word total", "utterance_accuracy_pcc": "Utterance accuracy",
                 "utterance_completeness_pcc": "Completeness", "utterance_fluency_pcc": "Fluency",
                 "utterance_prosody_pcc": "Prosody", "utterance_total_pcc": "Utterance total"}


def read_json(path):
    """Read a saved experiment record without changing its contents."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def check_compatibility(folder, settings, sigma, width):
    """Require identical fixed settings before a completed run can be reused."""
    stored = read_json(folder / "settings.json")
    names = ("seed", "epochs", "split_seed", "feature_root", "batch_size", "evaluation_batch_size",
             "embedding_size", "depth", "heads", "learning_rate", "weight_decay", "adam_betas",
             "beta", "warmup_steps", "decay_epochs", "decay_factor", "cpu_threads",
             "validation_speakers", "minimum_effective_count", "boundary")
    for name in names:
        if stored[name] != settings[name]:
            raise ValueError(f"Incompatible setting {name} in {folder}")
    assert stored["sigma"] == sigma and stored["kernel_radius"] == (width - 1) // 2
    for relative_path, expected in stored["source_sha256"].items():
        assert hashlib.sha256((PROJECT / relative_path).read_bytes()).hexdigest() == expected


def plan_grid(settings, training, validation, validation_ids):
    """Locate compatible completed runs and plan any missing grid combinations."""
    plan = []
    for sigma in SIGMAS:
        for width in WINDOWS:
            if width == 11:
                candidate = PROJECT / f"Extension/runs/gaussian-validation/sigma-{sigma:g}/seed-0"
            else:
                candidate = PROJECT / f"Extension/runs/gaussian-windows/window-{width}/sigma-{sigma:g}/seed-0"
            reused = (candidate / "summary.json").exists()
            if reused:
                check_compatibility(candidate, settings, sigma, width)
                summary = verified_summary(candidate, validation, validation_ids)
                # Reused models must also have counted only the same training partition.
                saved = read_json(candidate / "count_tables.json")["original"]
                expected_counts = count_scores(training, "cpu")
                for level, values in expected_counts.items():
                    np.testing.assert_array_equal(saved[level], values.numpy())
            else:
                candidate = ROOT / f"window-{width}/sigma-{sigma:g}/seed-0"
            plan.append({"sigma": sigma, "window_size": width, "reused": reused,
                         "path": str(candidate.relative_to(PROJECT)).replace("\\", "/")})
    assert len(plan) == 20
    return plan


def check_new_kernels(training, plan):
    """Verify new widths/bandwidths against independent reflection convolution."""
    checks = []
    for device in ("cpu", "cuda:0"):
        original = count_scores(training, device)
        for item in plan:
            if item["reused"]:
                continue
            radius = (item["window_size"] - 1) // 2
            kernel = gaussian_kernel(item["sigma"], radius)
            assert len(kernel) == item["window_size"]
            np.testing.assert_allclose(kernel.sum(), 1, atol=1e-14)
            smoothed, effective = smooth_counts(original, item["sigma"], radius)
            for level, values in original.items():
                reference = convolve1d(values.cpu().numpy().astype(np.float64), kernel, axis=0, mode="reflect")
                np.testing.assert_allclose(smoothed[level].cpu().numpy(), reference, rtol=2e-7, atol=1e-5)
                torch.testing.assert_close(smoothed[level].sum(dim=0), values.sum(dim=0))
                assert torch.isfinite(effective[level]).all() and effective[level].min() >= 1
            checks.append({"sigma": item["sigma"], "window_size": item["window_size"], "device": device})
    return checks


def draw_grid(rows, baseline):
    """Export two scientific heatmaps for the class presentation and report."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), layout="constrained")
    specifications = [("mean", "Mean of nine PCCs (descriptive)", mean_pcc(baseline)),
                      ("stress", "Word stress PCC", baseline["final_validation_metrics"]["word_stress_pcc"])]
    for axis, (metric, title, control) in zip(axes, specifications):
        values = np.empty((len(SIGMAS), len(WINDOWS)))
        for row in rows:
            value = mean_pcc(row) if metric == "mean" else row["final_validation_metrics"]["word_stress_pcc"]
            values[SIGMAS.index(row["sigma"]), WINDOWS.index(row["window_size"])] = value
        shown = axis.imshow(values, cmap="viridis", aspect="auto")
        midpoint = (values.min() + values.max()) / 2
        for y in range(len(SIGMAS)):
            for x in range(len(WINDOWS)):
                value = values[y, x]
                axis.text(x, y, f"{value:.5f}", ha="center", va="center", fontsize=10,
                          color="black" if value > midpoint else "white")
        axis.set_xticks(range(len(WINDOWS)), WINDOWS)
        axis.set_yticks(range(len(SIGMAS)), [f"{sigma:g}" for sigma in SIGMAS])
        axis.set_xlabel("Window size (bins)")
        axis.set_ylabel("Gaussian sigma (bins)")
        axis.set_title(f"{title}\nUnsmoothed control: {control:.5f}", fontsize=11)
        fig.colorbar(shown, ax=axis, shrink=0.8)
    fig.suptitle("Gaussian smoothing grid: 100 epochs, seed 0, held-out speakers", fontsize=13)
    folder = PROJECT / "Extension/reports/figures"
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / "gaussian-grid.png", dpi=180)
    fig.savefig(folder / "gaussian-grid.svg")
    plt.close(fig)


def ranking_score(summary):
    """Read the descriptive nine-aspect mean for ordering the presentation table."""
    return mean_pcc(summary)


def stress_score(summary):
    """Read the original validation selection metric without using the test split."""
    return summary["final_validation_metrics"]["word_stress_pcc"]


def write_grid_report(settings, validation, validation_ids, status):
    """Recalculate all grid metrics and save a single presentation-facing comparison."""
    rows = []
    for item in status["plan"]:
        row = verified_summary(PROJECT / item["path"], validation, validation_ids)
        row["reused"] = item["reused"]
        rows.append(row)
    baseline = verified_summary(PROJECT / "Extension/runs/gaussian-validation/unsmoothed/seed-0", validation, validation_ids)
    ranked = sorted(rows, key=ranking_score, reverse=True)
    stress_best = max(rows, key=stress_score)
    reused_count = sum(item["reused"] for item in status["plan"])
    new_count = len(rows)-reused_count
    data = {"sigmas": SIGMAS, "windows": WINDOWS, "runs": rows, "control": baseline,
            "ranked_by_descriptive_mean_nine_pcc": ranked,
            "original_selection_metric": "word_stress_pcc",
            "stress_selected": {"sigma": stress_best["sigma"], "window_size": stress_best["window_size"]},
            "new_runs": new_count, "reused_runs": reused_count, "evaluation_split": "validation"}
    write_json(ROOT / "comparison.json", data)
    names = list(METRIC_LABELS)
    with (ROOT / "comparison.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["sigma", "window_size", "reused", "mean_nine_pcc"] + names)
        writer.writeheader()
        for row in [baseline] + rows:
            writer.writerow(dict(sigma=row["sigma"], window_size=row["window_size"],
                                 reused=row.get("reused", True), mean_nine_pcc=mean_pcc(row),
                                 **row["final_validation_metrics"]))
    draw_grid(rows, baseline)
    lines = ["# Gaussian smoothing: consolidated 20-combination grid", "",
             "This is the main extension comparison for the presentation. Gaussian sigma takes values "
             "0.5, 0.75, 1, 1.25 and 1.5 bins; total window sizes are 3, 5, 7 and 11 bins. "
             "Every setting uses 100 epochs, seed 0, and the same speaker-disjoint 2,000/500 development "
             "training/validation split. The unsmoothed SB_num control is shown separately.", "",
             "![Gaussian grid](figures/gaussian-grid.png)", "",
             "## Grid: mean of nine PCCs", "",
             "This is an equal-weight descriptive summary across aspects, introduced during exploration. "
             "It is not the original prespecified selection metric; that metric is word-stress PCC.", "",
             "| Sigma | Window 3 | Window 5 | Window 7 | Window 11 |", "| --- | ---: | ---: | ---: | ---: |"]
    for sigma in SIGMAS:
        values = [mean_pcc(row) for row in rows if row["sigma"] == sigma]
        lines.append(f"| {sigma:g} | " + " | ".join(f"{value:.6f}" for value in values) + " |")
    lines += ["", f"Unsmoothed control mean: **{mean_pcc(baseline):.6f}**.", "",
              "## Ranked configurations", "", "| Rank | Sigma | Window | Mean nine PCCs | Stress PCC |",
              "| ---: | ---: | ---: | ---: | ---: |"]
    for index, row in enumerate(ranked, 1):
        lines.append(f"| {index} | {row['sigma']:g} | {row['window_size']} | {mean_pcc(row):.6f} | {stress_score(row):.6f} |")
    lines += ["", "## All ten metrics", "",
              "PCC is higher-is-better; phone MSE is lower-is-better. Published paper scores are not inserted "
              "into this table because these are held-out development speakers, not official-test results.", "",
              "| Sigma | Window | " + " | ".join(METRIC_LABELS.values()) + " |",
              "| ---: | ---: | " + " | ".join(["---:"] * len(names)) + " |"]
    for row in [baseline] + rows:
        label = "Control" if row["sigma"] == 0 else f"{row['sigma']:g}"
        lines.append(f"| {label} | {row['window_size'] or '-'} | " +
                     " | ".join(f"{row['final_validation_metrics'][name]:.5f}" for name in names) + " |")
    best_mean = ranked[0]
    lines += ["", "## Presentation takeaway", "",
              f"Among the grid settings, sigma **{best_mean['sigma']:g}**, window **{best_mean['window_size']}** "
              f"has the highest descriptive mean PCC ({mean_pcc(best_mean):.6f}). "
              f"The original stress-based rule selects sigma **{stress_best['sigma']:g}**, window "
              f"**{stress_best['window_size']}**, with stress PCC {stress_score(stress_best):.6f}. "
              "These criteria can favour different configurations; retain gains and losses for every aspect.", "",
              "The presentation can describe this as a 5-by-4 validation grid on Gaussian count smoothing, "
              "followed by its measured aspect-wise results. These measurements alone do not establish "
              "a reliable improvement across random seeds or performance on the official test set.", "",
              "## Method and provenance", "",
              f"The grid was consolidated after exploratory validation experiments. {reused_count} exactly matching "
              f"completed runs were reused and {new_count} missing combinations were trained. The grid includes "
              "all twenty combinations, irrespective of outcome. Earlier settings outside this grid remain "
              "in the experiment record and are excluded from this presentation table. The grid was not "
              "prespecified before exploration, and no official-test scores informed these choices.", "",
              "Gaussian kernels are truncated to the specified odd window width and renormalized to sum "
              "to one. Half-sample reflection handles boundaries. Effective counts are floored at 1, "
              "beta is fixed at 0.9, and the existing per-aspect count construction and prediction-bin lookup "
              "are preserved. Architecture, features, scaling, padding, optimizer, learning-rate schedule "
              "and evaluation calculations are fixed. Saved settings record actual kernels, source hashes "
              "and recording-linked predictions for each condition.", "",
              "There are 49 non-perfect stress words and only two non-perfect completeness recordings "
              "in validation. Completeness comparisons are particularly fragile. One seed is used for "
              "the search; final full-training, multi-seed official-test confirmation remains pending.", "",
              f"Additional training/evaluation time for the {new_count} new runs: "
              f"**{sum(row['total_epoch_seconds'] for row in status['new_runs']) / 60:.2f} minutes**.", ""]
    REPORT.write_text("\n".join(lines), encoding="utf-8")


def main(report_only=False):
    """Reuse matching runs, check new kernels and train only the missing grid cells."""
    old_root = PROJECT / "Extension/runs/gaussian-validation"
    settings = read_json(old_root / "settings.json")
    for relative_path, expected in settings["source_sha256"].items():
        assert hashlib.sha256((PROJECT / relative_path).read_bytes()).hexdigest() == expected
    settings.update(sigmas=SIGMAS, windows=WINDOWS, output_root=str(ROOT))
    for relative_path in ("Extension/code/grid_search.py", "Extension/code/window_ablation.py"):
        settings["source_sha256"][relative_path] = hashlib.sha256((PROJECT / relative_path).read_bytes()).hexdigest()
    if not torch.cuda.is_available():
        raise RuntimeError("The Gaussian grid requires CUDA")
    torch.set_num_threads(settings["cpu_threads"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dataset, ids = load_split(settings["feature_root"], "train")
    training, validation, validation_ids, manifest = make_development_split(dataset, ids, settings)
    assert manifest == read_json(old_root / "split.json")
    if report_only:
        status = read_json(ROOT / "status.json")
        assert status["state"] == "complete"
        write_grid_report(settings, validation, validation_ids, status)
        return
    ROOT.mkdir(parents=True, exist_ok=False)
    plan = plan_grid(settings, training, validation, validation_ids)
    write_json(ROOT / "settings.json", settings)
    write_json(ROOT / "split.json", manifest)
    write_json(ROOT / "plan.json", plan)
    checks = check_new_kernels(training, plan)
    write_json(ROOT / "numerical-checks.json", {"passed": True, "checks": checks})
    reused_runs = sum(item["reused"] for item in plan)
    print(f"Grid checks passed: {reused_runs} compatible runs reused, {20-reused_runs} new runs", flush=True)
    print(json.dumps(settings, indent=2), flush=True)
    status = {"state": "running", "plan": plan, "reused_runs": reused_runs, "new_runs": []}
    try:
        for item in plan:
            if item["reused"]:
                continue
            status["current"] = item
            write_json(ROOT / "status.json", status)
            print(f"GRID sigma {item['sigma']:g}, window {item['window_size']}", flush=True)
            run_settings = dict(settings, window_size=item["window_size"],
                                kernel_radius=(item["window_size"] - 1) // 2,
                                output_root=str(ROOT / f"window-{item['window_size']}"))
            summary = run_condition(training, validation, validation_ids, run_settings,
                                    item["sigma"], torch.device("cuda:0"))
            summary["window_size"] = item["window_size"]
            status["new_runs"].append(summary)
            write_json(ROOT / "status.json", status)
        write_grid_report(settings, validation, validation_ids, status)
        status["state"] = "complete"
    except Exception as error:
        status.update(state="failed", error=str(error))
        raise
    finally:
        write_json(ROOT / "status.json", status)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-only", action="store_true", help="Rebuild completed grid tables and figures without training")
    main(parser.parse_args().report_only)
