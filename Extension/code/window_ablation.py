"""Compare 3-, 5- and existing 11-bin Gaussian windows at two fixed bandwidths."""

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import convolve1d

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "Replication/code"))

from data import count_scores, load_split
from evaluate import score_arrays
from smoothing import gaussian_kernel, smooth_counts
from train_smoothing import make_development_split, run_condition, write_json


CONDITIONS = [{"sigma": 1.0, "window_size": 3}, {"sigma": 1.5, "window_size": 3},
              {"sigma": 1.0, "window_size": 5}, {"sigma": 1.5, "window_size": 5}]


def check_window_calculations(training):
    """Check each new kernel against reflection convolution on CPU and GPU."""
    checks = []
    for device in ("cpu", "cuda:0"):
        original = count_scores(training, device)
        for condition in CONDITIONS:
            radius = (condition["window_size"] - 1) // 2
            kernel = gaussian_kernel(condition["sigma"], radius)
            assert len(kernel) == condition["window_size"]
            np.testing.assert_allclose(kernel.sum(), 1.0, atol=1e-14)
            np.testing.assert_array_equal(kernel, kernel[::-1])
            smoothed, effective = smooth_counts(original, condition["sigma"], radius)
            for level, values in original.items():
                reference = convolve1d(values.cpu().numpy().astype(np.float64), kernel, axis=0, mode="reflect")
                np.testing.assert_allclose(smoothed[level].cpu().numpy(), reference, rtol=2e-7, atol=1e-5)
                torch.testing.assert_close(smoothed[level].sum(dim=0), values.sum(dim=0))
                assert effective[level].shape == values.shape
                assert effective[level].min() >= 1 and torch.isfinite(effective[level]).all()
            checks.append(dict(condition, device=device, kernel=kernel.tolist()))
    return checks


def mean_pcc(summary):
    """Return the descriptive equal-weight mean of the nine aspect correlations."""
    values = [value for name, value in summary["final_validation_metrics"].items() if name.endswith("_pcc")]
    return sum(values) / len(values)


def verified_summary(folder, validation, validation_ids):
    """Check final prediction IDs, targets and metrics before including a run."""
    summary = json.loads((folder / "summary.json").read_text())
    settings = json.loads((folder / "settings.json").read_text())
    targets_expected = {"phone": validation.tensors[1].numpy(),
                        "utterance": validation.tensors[3].numpy(), "word": validation.tensors[4].numpy()}
    with np.load(folder / "final_predictions.npz") as saved:
        assert saved["recording_ids"].tolist() == validation_ids
        predictions, targets = {}, {}
        for level in targets_expected:
            predictions[level] = saved[f"predicted_{level}"]
            targets[level] = saved[f"target_{level}"]
            assert np.isfinite(predictions[level]).all()
            np.testing.assert_array_equal(targets[level], targets_expected[level])
    assert score_arrays(predictions, targets) == summary["final_validation_metrics"]
    summary["window_size"] = 0 if summary["sigma"] == 0 else settings["kernel_radius"] * 2 + 1
    summary["path"] = str(folder.relative_to(PROJECT)).replace("\\", "/")
    return summary


def write_window_report(root, validation, validation_ids, status):
    """Save all ten metrics for four new runs alongside the existing references."""
    old_root = PROJECT / "Extension/runs/gaussian-validation"
    references = [old_root / "unsmoothed/seed-0", old_root / "sigma-1/seed-0", old_root / "sigma-1.5/seed-0"]
    rows = [verified_summary(folder, validation, validation_ids) for folder in references]
    for summary in status["completed"]:
        folder = root / f"window-{summary['window_size']}" / summary["condition"] / "seed-0"
        rows.append(verified_summary(folder, validation, validation_ids))
    rows.sort(key=condition_order)
    write_json(root / "comparison.json", {"runs": rows, "new_training_runs": 4,
               "primary_metric_unchanged": "word_stress_pcc", "mean_nine_pcc_is_descriptive": True})
    names = list(rows[0]["final_validation_metrics"])
    with (root / "comparison.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["sigma", "window_size", "mean_nine_pcc"] + names)
        writer.writeheader()
        for row in rows:
            writer.writerow(dict(sigma=row["sigma"], window_size=row["window_size"],
                                 mean_nine_pcc=mean_pcc(row), **row["final_validation_metrics"]))
    lines = ["# Gaussian window-size comparison", "",
             "Four new runs: sigma 1 and 1.5, each with 3-bin and 5-bin windows. All runs use 100 epochs, "
             "seed 0, the exact existing 2,000/500 speaker-disjoint development split, and beta 0.9. "
             "The existing unsmoothed control and corresponding 11-bin runs are reused as references.", "",
             "| Sigma | Window | Phone PCC | Stress PCC | Completeness PCC | Utterance-total PCC | Mean nine PCCs |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    labels = []
    for row in rows:
        metrics = row["final_validation_metrics"]
        label = "Control" if row["sigma"] == 0 else f"sigma {row['sigma']:g}, window {row['window_size']}"
        labels.append(label)
        lines.append(f"| {row['sigma']:g} | {row['window_size'] or '-'} | {metrics['phone_pcc']:.4f} | "
                     f"{metrics['word_stress_pcc']:.4f} | {metrics['utterance_completeness_pcc']:.4f} | "
                     f"{metrics['utterance_total_pcc']:.4f} | {mean_pcc(row):.4f} |")
    lines += ["", "## Every metric", "", "| Metric | " + " | ".join(labels) + " |",
              "| --- | " + " | ".join(["---:"] * len(rows)) + " |"]
    for name in names:
        values = [row["final_validation_metrics"][name] for row in rows]
        best = min(values) if name == "phone_mse" else max(values)
        cells = []
        for value in values:
            cells.append(f"**{value:.4f}**" if value == best else f"{value:.4f}")
        lines.append("| " + name + " | " + " | ".join(cells) + " |")
    minutes = sum(row["total_epoch_seconds"] for row in status["completed"]) / 60
    lines += ["", f"Measured time for the four additional training/evaluation runs: **{minutes:.2f} minutes**.", "",
              "## Interpretation and settings", "",
              "Window size is the total number of kernel entries: 3 means offsets -1, 0, 1; 5 means offsets "
              "-2 through 2. Each truncated Gaussian is normalized again to sum to one. Sigma remains measured "
              "in score bins. A smaller window removes Gaussian tails and therefore changes the effective "
              "smoothing even when sigma is fixed. Half-sample reflection, effective-count floor 1, "
              "prediction-based bin lookup, count construction, model, optimizer, schedule and metric calculations "
              "are unchanged. Raw/smoothed/effective counts and actual kernel coefficients are saved for every run.", "",
              "This is a requested follow-up to the validation bandwidth search. Word stress remains the original "
              "selection metric. The equal-weight mean of nine PCCs is descriptive and was introduced after the "
              "initial search; it is not a new prespecified selection criterion. All metrics are reported so gains "
              "and losses remain visible. Different per-metric peaks are not one jointly achievable model.", "",
              "These are single-seed validation results. Completeness has only two non-perfect validation recordings. "
              "No official test data were loaded; no model was refitted on the full official training set in this stage.", ""]
    report_path = PROJECT / "Extension/reports/gaussian-window-results.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")


def condition_order(summary):
    """Group rows by bandwidth and then increasing window size."""
    return summary["sigma"], summary["window_size"]


def main():
    """Check small-window numerics, train exactly four conditions, and compare results."""
    previous_root = PROJECT / "Extension/runs/gaussian-validation"
    settings = json.loads((previous_root / "settings.json").read_text())
    for relative_path, expected_hash in settings["source_sha256"].items():
        assert hashlib.sha256((PROJECT / relative_path).read_bytes()).hexdigest() == expected_hash
    settings.update(output_root=str(PROJECT / "Extension/runs/gaussian-windows"),
                    sigmas=[1.0, 1.5], windows=[3, 5], conditions=CONDITIONS)
    own_path = "Extension/code/window_ablation.py"
    settings["source_sha256"][own_path] = hashlib.sha256((PROJECT / own_path).read_bytes()).hexdigest()
    if not torch.cuda.is_available():
        raise RuntimeError("This experiment requires CUDA")
    torch.set_num_threads(settings["cpu_threads"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dataset, recording_ids = load_split(settings["feature_root"], "train")
    training, validation, validation_ids, manifest = make_development_split(dataset, recording_ids, settings)
    assert manifest == json.loads((previous_root / "split.json").read_text())
    root = Path(settings["output_root"])
    root.mkdir(parents=True, exist_ok=False)
    write_json(root / "settings.json", settings)
    write_json(root / "split.json", manifest)
    checks = check_window_calculations(training)
    write_json(root / "numerical-checks.json", {"passed": True, "checks": checks})
    print("Small-window numerical checks passed on CPU and GPU", flush=True)
    print(json.dumps(settings, indent=2), flush=True)
    status = {"state": "running", "conditions": CONDITIONS, "completed": []}
    try:
        for condition in CONDITIONS:
            status["current"] = condition
            write_json(root / "status.json", status)
            run_settings = dict(settings, window_size=condition["window_size"],
                                kernel_radius=(condition["window_size"] - 1) // 2,
                                output_root=str(root / f"window-{condition['window_size']}"))
            summary = run_condition(training, validation, validation_ids, run_settings,
                                    condition["sigma"], torch.device("cuda:0"))
            summary["window_size"] = condition["window_size"]
            status["completed"].append(summary)
            write_json(root / "status.json", status)
        write_window_report(root, validation, validation_ids, status)
        status["state"] = "complete"
    except Exception as error:
        status.update(state="failed", error=str(error))
        raise
    finally:
        write_json(root / "status.json", status)


if __name__ == "__main__":
    main()
