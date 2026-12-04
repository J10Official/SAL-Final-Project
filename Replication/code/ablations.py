"""Run the fixed loss ablations and summarize their final-epoch predictions."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from data import load_split
from evaluate import calculate_saved_metrics
from train import PROJECT, SETTINGS, run_variant


ABLATIONS = [
    {"name": "ground_truth_beta_0.9", "variant": "sb_num_no_pred", "beta": 0.9},
    {"name": "predicted_beta_0.5", "variant": "sb_num", "beta": 0.5},
    {"name": "predicted_beta_0.8", "variant": "sb_num", "beta": 0.8},
    {"name": "predicted_beta_0.99", "variant": "sb_num", "beta": 0.99},
    {"name": "predicted_beta_0.999", "variant": "sb_num", "beta": 0.999},
]


def summarize_condition(name, variant, folder, seeds, epochs):
    """Re-score saved predictions and return all seeds plus mean/std metrics."""
    runs = []
    for seed in seeds:
        run_folder = folder / variant / f"seed-{seed}"
        summary = json.loads((run_folder / "summary.json").read_text())
        if summary["epochs"] != epochs or summary["seed"] != seed:
            raise ValueError(f"Unexpected completed run in {run_folder}")
        metrics = calculate_saved_metrics(run_folder / "final_predictions.npz")
        for metric, value in metrics.items():
            np.testing.assert_allclose(value, summary["final_test_metrics"][metric], rtol=1e-7, atol=1e-8)
        (run_folder / "recalculated_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
        runs.append({"seed": seed, "metrics": metrics})
    aggregates = {}
    for metric in runs[0]["metrics"]:
        values = np.array([run["metrics"][metric] for run in runs])
        if not np.isfinite(values).all():
            raise ValueError(f"Nonfinite final metric: {name}, {metric}")
        aggregates[metric] = {"mean": float(values.mean()), "std": float(values.std(ddof=0))}
    return {"condition": name, "epochs": epochs, "runs": runs, "metrics": aggregates}


def write_comparison(root, seeds, epochs, conditions):
    """Save ablation metrics, reusing completed beta-0.9 and GOPT runs for context."""
    comparisons = []
    for condition in conditions:
        comparisons.append(summarize_condition(condition["name"], condition["variant"], root / condition["name"], seeds, epochs))
    if epochs == 100:
        for name, variant in (("gopt", "gopt"), ("predicted_beta_0.9", "sb_num")):
            comparisons.append(summarize_condition(name, variant, PROJECT / "Replication/runs/full", seeds, epochs))
    report = {"selection": f"final_epoch_{epochs}", "standard_deviation_ddof": 0, "conditions": comparisons}
    (root / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    rows = []
    for condition in comparisons:
        for run in condition["runs"]:
            rows.append({"condition": condition["condition"], "seed": run["seed"], **run["metrics"]})
    with (root / "final_metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_ablations(pilot, ground_truth_only=False):
    """Load the fixed splits once, run each condition, and record queue status."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA-enabled PyTorch is required")
    settings = dict(SETTINGS)
    settings["epochs"] = 3 if pilot else 100
    settings["seeds"] = [0] if pilot else [0, 1, 2, 3, 4]
    conditions = ABLATIONS[:1] if ground_truth_only else ABLATIONS
    if ground_truth_only:
        name = "ground-truth-corrected-pilot" if pilot else "ground-truth-corrected"
    else:
        name = "ablation-pilot" if pilot else "ablations"
    root = PROJECT / "Replication/runs" / name
    settings["output_root"] = str(root)
    settings.pop("variants")
    root.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(settings["cpu_threads"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda:0")
    status = {"state": "running", "epochs": settings["epochs"], "seeds": settings["seeds"], "completed": []}
    (root / "plan.json").write_text(json.dumps({"settings": settings, "conditions": conditions}, indent=2) + "\n")
    print(json.dumps({"settings": settings, "conditions": conditions}, indent=2), flush=True)
    try:
        training_data, training_ids = load_split(settings["feature_root"], "train")
        test_data, test_ids = load_split(settings["feature_root"], "test")
        if len(training_ids) != 2500 or len(test_ids) != 2500 or set(training_ids) & set(test_ids):
            raise ValueError("Expected disjoint 2,500-recording splits")
        for condition in conditions:
            for seed in settings["seeds"]:
                status["current"] = {"condition": condition["name"], "seed": seed}
                (root / "status.json").write_text(json.dumps(status, indent=2) + "\n")
                run_settings = dict(settings, beta=condition["beta"], seed=seed,
                                    output_root=str(root / condition["name"]), condition=condition["name"])
                run_settings["lookup_rule"] = "count_table_division_integer" if condition["variant"] == "sb_num_no_pred" else "prediction_floor_division"
                run_variant(condition["variant"], training_data, test_data, test_ids, run_settings, device)
                status["completed"].append(dict(status["current"]))
                (root / "status.json").write_text(json.dumps(status, indent=2) + "\n")
        write_comparison(root, settings["seeds"], settings["epochs"], conditions)
        status["state"] = "complete"
        status.pop("current", None)
    except Exception as error:
        status["state"] = "failed"
        status["error"] = str(error)
        raise
    finally:
        (root / "status.json").write_text(json.dumps(status, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true", help="Three epochs and seed 0 for each condition")
    parser.add_argument("--ground-truth-only", action="store_true", help="Run the corrected human-score lookup condition in a new output root")
    arguments = parser.parse_args()
    run_ablations(arguments.pilot, arguments.ground_truth_only)
