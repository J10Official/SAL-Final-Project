"""Train the two frozen Gaussian settings and compare official-test results over five seeds."""

import argparse
import csv
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "Replication/code"))

from data import count_scores, load_split
from evaluate import calculate_saved_metrics, evaluate
from model import build_model
from train import SETTINGS as BASE_SETTINGS, train_epoch
from smoothing import count_diagnostics, gaussian_kernel, smooth_counts
from train_smoothing import save_predictions, write_json


CONDITIONS = [{"name": "sigma-1.5-window-11", "sigma": 1.5, "window_size": 11,
               "selection": "highest descriptive validation mean of nine PCCs"},
              {"name": "sigma-1-window-5", "sigma": 1.0, "window_size": 5,
               "selection": "highest validation word-stress PCC"}]
ROOT = PROJECT / "Extension/runs/gaussian-full"
BASELINE = PROJECT / "Replication/runs/full/sb_num"
METRICS = {"phone_mse": "Phone MSE (lower is better)", "phone_pcc": "Phone PCC",
           "word_accuracy_pcc": "Word accuracy PCC", "word_stress_pcc": "Word stress PCC",
           "word_total_pcc": "Word total PCC", "utterance_accuracy_pcc": "Utterance accuracy PCC",
           "utterance_completeness_pcc": "Completeness PCC", "utterance_fluency_pcc": "Fluency PCC",
           "utterance_prosody_pcc": "Prosody PCC", "utterance_total_pcc": "Utterance total PCC"}


def read_json(path):
    """Read saved settings or results without changing them."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def run_final(training, test, test_ids, settings, condition, device):
    """Train one seed from scratch and save final-epoch official-test outputs."""
    output = Path(settings["output_root"]) / condition["name"] / f"seed-{settings['seed']}"
    output.mkdir(parents=True, exist_ok=False)
    random.seed(settings["seed"])
    np.random.seed(settings["seed"])
    torch.manual_seed(settings["seed"])
    torch.cuda.manual_seed_all(settings["seed"])
    model = build_model(settings).to(device)
    training_loader = DataLoader(training, batch_size=settings["batch_size"], shuffle=True)
    test_loader = DataLoader(test, batch_size=settings["evaluation_batch_size"], shuffle=False)
    original = count_scores(training, device)
    radius = (condition["window_size"] - 1) // 2
    smoothed, effective = smooth_counts(original, condition["sigma"], radius)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"],
                                 weight_decay=settings["weight_decay"], betas=tuple(settings["adam_betas"]))
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=settings["decay_epochs"],
                                                    gamma=settings["decay_factor"])
    metadata = dict(settings, **condition, kernel_radius=radius, evaluation_split="official_test",
                    parameters=sum(value.numel() for value in model.parameters()),
                    kernel=[1.0] if condition["sigma"] == 0 else gaussian_kernel(condition["sigma"], radius).tolist(),
                    training_recordings=len(training), test_recordings=len(test),
                    torch=torch.__version__, numpy=np.__version__, cuda=torch.version.cuda,
                    gpu=torch.cuda.get_device_name(0))
    write_json(output / "settings.json", metadata)
    tables = {}
    for group, values in (("original", original), ("smoothed", smoothed), ("effective", effective)):
        tables[group] = {level: counts.cpu().tolist() for level, counts in values.items()}
    write_json(output / "count_tables.json", tables)
    write_json(output / "weight_diagnostics.json", count_diagnostics(original, smoothed, effective, settings["beta"]))
    print(f"Starting {condition['name']}, seed {settings['seed']}: "
          f"{settings['epochs']} epochs, {len(training)} train / {len(test)} official test", flush=True)
    global_step, rows = 0, []
    for epoch in range(settings["epochs"]):
        torch.cuda.synchronize()
        start = time.perf_counter()
        loss, global_step = train_epoch(model, training_loader, optimizer, "sb_num", effective,
                                        None, settings, global_step, device)
        torch.cuda.synchronize()
        training_seconds = time.perf_counter() - start
        # Evaluating the shuffled training loader also advances its RNG stream.
        # Retain this call so seed pairing uses the same batch-order sequence.
        training_metrics, _, _ = evaluate(model, training_loader, device, settings["heads"])
        metrics, predictions, targets = evaluate(model, test_loader, device, settings["heads"])
        torch.cuda.synchronize()
        row = {"epoch": epoch + 1, "updates": global_step, "loss": loss,
               "learning_rate": optimizer.param_groups[0]["lr"], "training_seconds": training_seconds,
               "epoch_seconds": time.perf_counter() - start}
        row.update({f"train_{name}": value for name, value in training_metrics.items()})
        row.update({f"test_{name}": value for name, value in metrics.items()})
        rows.append(row)
        with (output / "epochs.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(rows)
        if global_step > settings["warmup_steps"]:
            scheduler.step()
        print(f"{condition['name']} seed {settings['seed']} epoch {epoch + 1}/{settings['epochs']}: "
              f"{row['epoch_seconds']:.2f}s, phone={metrics['phone_pcc']:.4f}, "
              f"stress={metrics['word_stress_pcc']:.4f}, completeness={metrics['utterance_completeness_pcc']:.4f}, "
              f"total={metrics['utterance_total_pcc']:.4f}", flush=True)
    torch.save(model.state_dict(), output / "final.pt")
    save_predictions(output / "final_predictions.npz", test_ids, predictions, targets)
    summary = {"condition": condition["name"], "sigma": condition["sigma"], "window_size": condition["window_size"],
               "seed": settings["seed"], "epochs": settings["epochs"], "parameters": metadata["parameters"],
               "updates": global_step, "total_epoch_seconds": sum(row["epoch_seconds"] for row in rows),
               "final_test_metrics": metrics}
    write_json(output / "summary.json", summary)
    del model, optimizer, scheduler
    torch.cuda.empty_cache()
    return summary


def check_baselines(training, test, training_ids, test_ids, settings):
    """Validate the five existing baselines and freeze their prediction hashes."""
    train_map = dict(line.split() for line in (PROJECT / "Original/datasets/speechocean762/raw/train/utt2spk").read_text().splitlines())
    test_map = dict(line.split() for line in (PROJECT / "Original/datasets/speechocean762/raw/test/utt2spk").read_text().splitlines())
    assert len(training) == len(test) == 2500 and not set(training_ids) & set(test_ids)
    assert not {train_map[item] for item in training_ids} & {test_map[item] for item in test_ids}
    original = count_scores(training, "cpu")
    expected_targets = {"phone": test.tensors[1].numpy(), "word": test.tensors[4].numpy(),
                        "utterance": test.tensors[3].numpy()}
    names = ("epochs", "batch_size", "evaluation_batch_size", "embedding_size", "depth", "heads",
             "learning_rate", "weight_decay", "adam_betas", "beta", "warmup_steps", "decay_epochs",
             "decay_factor", "cpu_threads", "feature_root")
    snapshots = []
    for seed in range(5):
        folder = BASELINE / f"seed-{seed}"
        stored = read_json(folder / "settings.json")
        assert stored["seed"] == seed and stored["variant"] == "sb_num"
        for name in names:
            assert stored[name] == settings[name], f"Baseline setting differs: {name}"
        counts = read_json(folder / "score_counts.json")
        for level, values in original.items():
            np.testing.assert_array_equal(counts[level], values.numpy())
        archive = folder / "final_predictions.npz"
        with np.load(archive) as saved:
            assert saved["recording_ids"].tolist() == test_ids
            for level, targets in expected_targets.items():
                np.testing.assert_array_equal(saved[f"target_{level}"], targets)
        metrics = calculate_saved_metrics(archive)
        assert metrics == read_json(folder / "summary.json")["final_test_metrics"]
        snapshots.append({"seed": seed, "prediction_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
                          "settings_sha256": hashlib.sha256((folder / "settings.json").read_bytes()).hexdigest()})
    return snapshots


def collect_results(root, test, test_ids):
    """Re-score final prediction files for both extensions and the five baselines."""
    runs = []
    expected_targets = {"phone": test.tensors[1].numpy(), "word": test.tensors[4].numpy(),
                        "utterance": test.tensors[3].numpy()}
    folders = [("sb_num", BASELINE)]
    folders += [(condition["name"], root / condition["name"]) for condition in CONDITIONS]
    for condition, parent in folders:
        for seed in range(5):
            folder = parent / f"seed-{seed}"
            summary = read_json(folder / "summary.json")
            assert summary["epochs"] == 100 and summary["updates"] == 10000
            archive = folder / "final_predictions.npz"
            metrics = calculate_saved_metrics(archive)
            assert metrics == summary["final_test_metrics"]
            with np.load(archive) as saved:
                assert saved["recording_ids"].tolist() == test_ids
                for level, targets in expected_targets.items():
                    np.testing.assert_array_equal(saved[f"target_{level}"], targets)
            correlations = [value for name, value in metrics.items() if name.endswith("_pcc")]
            runs.append({"condition": condition, "seed": seed, "metrics": metrics,
                         "mean_nine_pcc": sum(correlations) / 9,
                         "minutes": summary["total_epoch_seconds"] / 60,
                         "path": str(folder.relative_to(PROJECT)).replace("\\", "/")})
    return runs


def aggregate_results(runs):
    """Calculate five-seed means, population SDs and paired changes for every metric."""
    aggregates = {}
    baseline = [run for run in runs if run["condition"] == "sb_num"]
    assert [run["seed"] for run in baseline] == list(range(5))
    conditions = ["sb_num"] + [condition["name"] for condition in CONDITIONS]
    for condition in conditions:
        selected = [run for run in runs if run["condition"] == condition]
        assert [run["seed"] for run in selected] == list(range(5))
        metrics = {}
        for name in list(METRICS) + ["mean_nine_pcc"]:
            values, original = [], []
            for run, reference in zip(selected, baseline):
                values.append(run["mean_nine_pcc"] if name == "mean_nine_pcc" else run["metrics"][name])
                original.append(reference["mean_nine_pcc"] if name == "mean_nine_pcc" else reference["metrics"][name])
            values = np.array(values, dtype=np.float64)
            changes = values - np.array(original, dtype=np.float64)
            assert np.isfinite(values).all()
            improvements = changes < 0 if name == "phone_mse" else changes > 0
            metrics[name] = {"mean": float(values.mean()), "std": float(values.std(ddof=0)),
                             "paired_change_mean": float(changes.mean()),
                             "paired_change_std": float(changes.std(ddof=0)),
                             "improved_seeds": int(improvements.sum()),
                             "per_seed_values": values.tolist(), "per_seed_changes": changes.tolist()}
        aggregates[condition] = metrics
    return aggregates


def draw_comparison(aggregates):
    """Export aspect-wise paired PCC changes and phone MSE for the presentation."""
    correlations = [name for name in METRICS if name.endswith("_pcc")]
    positions = np.arange(len(correlations))
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.5), layout="constrained", width_ratios=[2, 1])
    colors = ["#2478a8", "#d9862b"]
    labels = ["sigma 1.5 / window 11", "sigma 1 / window 5"]
    for index, condition in enumerate(CONDITIONS):
        metrics = aggregates[condition["name"]]
        changes = [metrics[name]["paired_change_mean"] for name in correlations]
        spreads = [metrics[name]["paired_change_std"] for name in correlations]
        axes[0].barh(positions + (index - 0.5) * .35, changes, height=.33, xerr=spreads,
                     color=colors[index], capsize=2, label=labels[index])
    axes[0].set_yticks(positions, [METRICS[name].replace(" PCC", "") for name in correlations])
    axes[0].invert_yaxis()
    axes[0].axvline(0, color="black", linewidth=.8)
    axes[0].set_xlabel("Change from SB_num (positive is better)")
    axes[0].set_title("Mean paired PCC changes; error bars = paired SD")
    axes[0].legend(loc="best", fontsize=9)
    groups = ["sb_num"] + [condition["name"] for condition in CONDITIONS]
    mse = [aggregates[group]["phone_mse"]["mean"] for group in groups]
    spread = [aggregates[group]["phone_mse"]["std"] for group in groups]
    axes[1].bar(range(3), mse, yerr=spread, capsize=4, color=["#777777"] + colors)
    axes[1].set_xticks(range(3), ["SB_num", "1.5 / 11", "1 / 5"])
    axes[1].set_ylabel("Phone MSE (lower is better)")
    axes[1].set_title("Five-seed mean and SD")
    fig.suptitle("Official-test confirmation: 100 epochs, seeds 0-4", fontsize=13)
    folder = PROJECT / "Extension/reports/figures"
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / "gaussian-official-test.png", dpi=180)
    fig.savefig(folder / "gaussian-official-test.svg")
    plt.close(fig)


def write_final_report(root, test, test_ids):
    """Write complete five-seed official-test comparisons without choosing test winners."""
    runs = collect_results(root, test, test_ids)
    aggregates = aggregate_results(runs)
    output = PROJECT / "Extension/reports/gaussian-official-test-results.md"
    write_json(root / "comparison.json", {"runs": runs, "aggregates": aggregates,
               "selection": "final_epoch_100", "standard_deviation_ddof": 0,
               "frozen_conditions": CONDITIONS, "evaluation_split": "official_test"})
    with (root / "per-seed-metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["condition", "seed", "mean_nine_pcc"] + list(METRICS))
        writer.writeheader()
        for run in runs:
            writer.writerow(dict(condition=run["condition"], seed=run["seed"],
                                 mean_nine_pcc=run["mean_nine_pcc"], **run["metrics"]))
    with (root / "aggregate-metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["condition", "metric", "mean", "std", "paired_change_mean",
                                                   "paired_change_std", "improved_seeds"])
        writer.writeheader()
        for condition, metrics in aggregates.items():
            for name, values in metrics.items():
                writer.writerow(dict(condition=condition, metric=name,
                                     **{key: values[key] for key in writer.fieldnames[2:]}))
    draw_comparison(aggregates)
    lines = ["# Gaussian smoothing: five-seed official-test confirmation", "",
             "Two configurations were fixed using development validation results: sigma 1.5/window 11 "
             "for the highest descriptive mean of nine PCCs, and sigma 1/window 5 for the highest word-stress PCC. "
             "Both are now trained from scratch on all 2,500 official training recordings for 100 epochs, "
             "with seeds 0-4, and evaluated on the 2,500 official test recordings. "
             "The existing five matching SB_num baseline runs are reused.", "",
             "![Official-test comparison](figures/gaussian-official-test.png)", "",
             "## All ten metrics", "",
             "Values are mean +/- population standard deviation over five seeds (ddof=0). "
             "Changes are extension minus SB_num; negative is better for MSE and positive is better for PCC.", "",
             "| Metric | SB_num | Sigma 1.5 / window 11 | Change | Sigma 1 / window 5 | Change |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for name, label in list(METRICS.items()) + [("mean_nine_pcc", "Mean nine PCCs (descriptive)")]:
        baseline = aggregates["sb_num"][name]
        first = aggregates[CONDITIONS[0]["name"]][name]
        second = aggregates[CONDITIONS[1]["name"]][name]
        lines.append(f"| {label} | {baseline['mean']:.5f} +/- {baseline['std']:.5f} | "
                     f"{first['mean']:.5f} +/- {first['std']:.5f} | {first['paired_change_mean']:+.5f} | "
                     f"{second['mean']:.5f} +/- {second['std']:.5f} | {second['paired_change_mean']:+.5f} |")
    lines += ["", "## Paired seed changes", "",
              "Each extension seed is paired with the baseline using the same seed. "
              "Improved seeds counts the directionally better results out of five. "
              "These SDs describe variation; they are not confidence intervals or significance tests.", "",
              "| Metric | 1.5 / 11 change +/- SD | Improved seeds | 1 / 5 change +/- SD | Improved seeds |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for name, label in METRICS.items():
        first = aggregates[CONDITIONS[0]["name"]][name]
        second = aggregates[CONDITIONS[1]["name"]][name]
        lines.append(f"| {label} | {first['paired_change_mean']:+.5f} +/- {first['paired_change_std']:.5f} | "
                     f"{first['improved_seeds']}/5 | {second['paired_change_mean']:+.5f} +/- "
                     f"{second['paired_change_std']:.5f} | {second['improved_seeds']}/5 |")
    lines += ["", "## Individual runs", "",
              "| System | Seed | Phone PCC | Stress PCC | Completeness PCC | Utterance total PCC | Mean nine PCCs |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for run in runs:
        values = run["metrics"]
        lines.append(f"| {run['condition']} | {run['seed']} | {values['phone_pcc']:.5f} | "
                     f"{values['word_stress_pcc']:.5f} | {values['utterance_completeness_pcc']:.5f} | "
                     f"{values['utterance_total_pcc']:.5f} | {run['mean_nine_pcc']:.5f} |")
    minutes = sum(run["minutes"] for run in runs if run["condition"] != "sb_num")
    lines += ["", "## Protocol, deviations and limits", "",
              "These are final-epoch official-test results, distinct from the seed-0 validation grid. "
              "The two candidates and all loss/training settings were frozen before these new test evaluations. "
              "Test metrics are logged every epoch to preserve the existing evaluation/RNG sequence; "
              "they do not select epochs, hyperparameters or the reported models. Both candidates are reported.", "",
              "Counts are rebuilt from the full official training set, independently for each aspect. "
              "The Gaussian is sum-normalized and truncated to the chosen odd window, with half-sample "
              "reflection. Effective counts are floored at 1 and beta remains 0.9. No weight normalization "
              "is added. Count overwrite behavior, repeated word targets, prediction-bin lookup, GoP feature "
              "normalization, label scaling, padding, word pooling, architecture and optimizer schedule are unchanged. "
              "The extension alone modifies the effective counts. Raw training counts match the existing baseline.", "",
              "All systems use the same IDs, targets and scoring functions. Five-seed means/stds are descriptive. "
              "Completeness has only 15 non-perfect official-test recordings, so its correlation remains sensitive "
              "to a small minority of examples. The mean of nine PCCs is a descriptive equal-aspect aggregate "
              "introduced during exploration, not a published paper metric or a prespecified selection rule. "
              "Historical runtime/environment differences and SB_num release quirks remain documented in the replication report.", "",
              f"Measured training/evaluation time for the ten new full runs: **{minutes:.2f} minutes**. "
              "Setup, numerical checks, pilots, plotting and audits are excluded.", "",
              "All individual predictions, human targets, settings and count tables are retained under "
              "`Extension/runs/gaussian-full`. CSVs contain every seed/metric and the aggregated paired comparisons.", ""]
    output.write_text("\n".join(lines), encoding="utf-8")


def main(pilot=False, report_only=False):
    """Validate the baseline, freeze settings, and run the two candidates over five seeds."""
    settings = dict(BASE_SETTINGS, variants=["sb_num"], seeds=[0, 1, 2, 3, 4], epochs=100,
                    output_root=str(ROOT), boundary="half_sample_reflection", minimum_effective_count=1.0)
    if not torch.cuda.is_available():
        raise RuntimeError("Official-test confirmation requires CUDA")
    torch.set_num_threads(settings["cpu_threads"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    training, training_ids = load_split(settings["feature_root"], "train")
    test, test_ids = load_split(settings["feature_root"], "test")
    snapshots = check_baselines(training, test, training_ids, test_ids, settings)
    if pilot:
        settings.update(epochs=3, seeds=[0], output_root=str(PROJECT / "Extension/runs/gaussian-full-pilot"))
    source_hashes = {}
    for relative_path in ("Extension/code/final_evaluation.py", "Extension/code/smoothing.py",
                          "Extension/code/train_smoothing.py", "Replication/code/data.py", "Replication/code/model.py",
                          "Replication/code/train.py", "Replication/code/evaluate.py"):
        source_hashes[relative_path] = hashlib.sha256((PROJECT / relative_path).read_bytes()).hexdigest()
    settings["source_sha256"] = source_hashes
    root = Path(settings["output_root"])
    if report_only:
        assert read_json(root / "status.json")["state"] == "complete"
        write_final_report(root, test, test_ids)
        return
    root.mkdir(parents=True, exist_ok=False)
    write_json(root / "settings.json", settings)
    write_json(root / "frozen-conditions.json", {"conditions": CONDITIONS,
               "selection_grid_sha256": hashlib.sha256((PROJECT / "Extension/runs/gaussian-grid/comparison.json").read_bytes()).hexdigest(),
               "baseline_snapshots": snapshots, "final_epoch": 100})
    write_json(root / "split.json", {"training_ids": training_ids, "test_ids": test_ids,
               "training_recordings": 2500, "test_recordings": 2500, "speaker_disjoint": True})
    print(json.dumps(settings, indent=2), flush=True)
    print("Five baseline settings, full training counts, test IDs and targets verified", flush=True)
    status = {"state": "running", "epochs": settings["epochs"], "seeds": settings["seeds"],
              "conditions": CONDITIONS, "completed": []}
    try:
        for seed in settings["seeds"]:
            for condition in CONDITIONS:
                status["current"] = {"condition": condition["name"], "seed": seed}
                write_json(root / "status.json", status)
                summary = run_final(training, test, test_ids, dict(settings, seed=seed), condition, torch.device("cuda:0"))
                status["completed"].append(summary)
                write_json(root / "status.json", status)
        if not pilot:
            write_final_report(root, test, test_ids)
        status["state"] = "complete"
    except Exception as error:
        status.update(state="failed", error=str(error))
        raise
    finally:
        write_json(root / "status.json", status)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--pilot", action="store_true", help="Three-epoch full-data check for both candidates, seed 0")
    options.add_argument("--report-only", action="store_true", help="Recalculate completed official-test results without training")
    arguments = parser.parse_args()
    main(arguments.pilot, arguments.report_only)
