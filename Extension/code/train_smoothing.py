"""Compare fixed Gaussian bandwidths on a speaker-disjoint validation split."""

import argparse
import csv
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "Replication/code"))

from data import count_scores, load_split
from evaluate import evaluate, pool_words, score_arrays
from model import build_model
from train import SETTINGS as BASE_SETTINGS, train_epoch
from smoothing import count_diagnostics, gaussian_kernel, smooth_counts


SETTINGS = dict(BASE_SETTINGS, seed=0, seeds=[0], variants=["sb_num"], split_seed=20261204, epochs=100,
                sigmas=[0.0, 0.25, 0.5, 0.75, 1.0, 2.0], kernel_radius=5,
                validation_speakers=25, minimum_effective_count=1.0,
                primary_metric="word_stress_pcc", boundary="half_sample_reflection",
                output_root=str(PROJECT / "Extension/runs/gaussian-validation"))


def write_json(path, value):
    """Save readable JSON; paths are supplied explicitly by the caller."""
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def make_development_split(dataset, recording_ids, settings):
    """Return materialized train/validation tensors and a reproducible speaker manifest."""
    mapping_path = PROJECT / "Original/datasets/speechocean762/raw/train/utt2spk"
    speaker_map = dict(line.split() for line in mapping_path.read_text().splitlines())
    speakers = sorted(set(speaker_map[recording_id] for recording_id in recording_ids))
    generator = np.random.default_rng(settings["split_seed"])
    selected = generator.choice(speakers, settings["validation_speakers"], replace=False)
    validation_speakers = set(selected.tolist())
    training_indices, validation_indices = [], []
    for index, recording_id in enumerate(recording_ids):
        if speaker_map[recording_id] in validation_speakers:
            validation_indices.append(index)
        else:
            training_indices.append(index)
    training = TensorDataset(*(values[training_indices] for values in dataset.tensors))
    validation = TensorDataset(*(values[validation_indices] for values in dataset.tensors))
    train_ids = [recording_ids[index] for index in training_indices]
    validation_ids = [recording_ids[index] for index in validation_indices]
    if len(training) != 2000 or len(validation) != 500 or set(train_ids) & set(validation_ids):
        raise ValueError("Expected 2,000/500 disjoint development recordings")
    manifest = {"split_seed": settings["split_seed"],
                "training_speakers": sorted(set(speakers) - validation_speakers),
                "validation_speakers": sorted(validation_speakers),
                "training_ids": train_ids, "validation_ids": validation_ids,
                "source_utt2spk_sha256": hashlib.sha256(mapping_path.read_bytes()).hexdigest()}
    for name, partition in (("training", training), ("validation", validation)):
        word_targets = partition.tensors[4].numpy()
        _, pooled_targets = pool_words(np.zeros((*word_targets.shape[:2], 3)), word_targets)
        manifest[f"{name}_label_summary"] = {
            "words": len(pooled_targets),
            "nonperfect_stress_words": int((pooled_targets[:, 1] < 2).sum()),
            "nonperfect_completeness_recordings": int((partition.tensors[3][:, 1] < 2).sum()),
        }
    return training, validation, validation_ids, manifest


def save_predictions(path, ids, predictions, targets):
    """Save aligned recording IDs, all score predictions, and human targets."""
    arrays = {"recording_ids": np.array(ids)}
    for level in predictions:
        arrays[f"predicted_{level}"] = predictions[level]
        arrays[f"target_{level}"] = targets[level]
    np.savez_compressed(path, **arrays)


def run_condition(training, validation, validation_ids, settings, sigma, device):
    """Train one bandwidth from scratch and save epoch-100 validation predictions."""
    condition = "unsmoothed" if sigma == 0 else f"sigma-{sigma:g}"
    output = Path(settings["output_root"]) / condition / f"seed-{settings['seed']}"
    output.mkdir(parents=True, exist_ok=False)
    random.seed(settings["seed"])
    np.random.seed(settings["seed"])
    torch.manual_seed(settings["seed"])
    torch.cuda.manual_seed_all(settings["seed"])
    model = build_model(settings).to(device)
    train_loader = DataLoader(training, batch_size=settings["batch_size"], shuffle=True)
    validation_loader = DataLoader(validation, batch_size=settings["evaluation_batch_size"], shuffle=False)
    original = count_scores(training, device)
    smoothed, effective = smooth_counts(original, sigma, settings["kernel_radius"])
    tables = {}
    for name, values in (("original", original), ("smoothed", smoothed), ("effective", effective)):
        tables[name] = {level: counts.cpu().tolist() for level, counts in values.items()}
    write_json(output / "count_tables.json", tables)
    write_json(output / "weight_diagnostics.json", count_diagnostics(original, smoothed, effective, settings["beta"]))
    metadata = dict(settings, sigma=sigma, condition=condition, evaluation_split="validation",
                    parameters=sum(value.numel() for value in model.parameters()),
                    kernel=[1.0] if sigma == 0 else gaussian_kernel(sigma, settings["kernel_radius"]).tolist(),
                    torch=torch.__version__, numpy=np.__version__, gpu=torch.cuda.get_device_name(0))
    write_json(output / "settings.json", metadata)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"],
                                 weight_decay=settings["weight_decay"], betas=tuple(settings["adam_betas"]))
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=settings["decay_epochs"],
                                                    gamma=settings["decay_factor"])
    print(f"Starting {condition}: {settings['epochs']} epochs, {len(training)} train / {len(validation)} validation", flush=True)
    rows, global_step = [], 0
    for epoch in range(settings["epochs"]):
        torch.cuda.synchronize()
        start = time.perf_counter()
        loss, global_step = train_epoch(model, train_loader, optimizer, "sb_num", effective,
                                        None, settings, global_step, device)
        # Keep the training-loader evaluation, including its RNG consumption,
        # identical across conditions; all selection uses validation predictions.
        training_metrics, _, _ = evaluate(model, train_loader, device, settings["heads"])
        metrics, predictions, targets = evaluate(model, validation_loader, device, settings["heads"])
        torch.cuda.synchronize()
        row = {"epoch": epoch + 1, "updates": global_step, "loss": loss,
               "learning_rate": optimizer.param_groups[0]["lr"],
               "epoch_seconds": time.perf_counter() - start}
        row.update({f"train_{name}": value for name, value in training_metrics.items()})
        row.update({f"validation_{name}": value for name, value in metrics.items()})
        rows.append(row)
        with (output / "epochs.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(rows)
        if global_step > settings["warmup_steps"]:
            scheduler.step()
        print(f"{condition} epoch {epoch + 1}/{settings['epochs']}: {row['epoch_seconds']:.2f}s, "
              f"stress PCC={metrics['word_stress_pcc']:.4f}, completeness PCC={metrics['utterance_completeness_pcc']:.4f}", flush=True)
    torch.save(model.state_dict(), output / "final.pt")
    save_predictions(output / "final_predictions.npz", validation_ids, predictions, targets)
    summary = {"condition": condition, "sigma": sigma, "seed": settings["seed"],
               "epochs": settings["epochs"], "updates": global_step,
               "total_epoch_seconds": sum(row["epoch_seconds"] for row in rows),
               "final_validation_metrics": metrics}
    write_json(output / "summary.json", summary)
    del model, optimizer, scheduler
    torch.cuda.empty_cache()
    return summary


def write_report(root, summaries, manifest, settings):
    """Re-score final archives, select only on validation, and write a Markdown table."""
    for summary in summaries:
        folder = root / summary["condition"] / f"seed-{settings['seed']}"
        with np.load(folder / "final_predictions.npz") as saved:
            if saved["recording_ids"].tolist() != manifest["validation_ids"]:
                raise ValueError("Validation prediction order differs from the split manifest")
            predictions, targets = {}, {}
            for level in ("phone", "word", "utterance"):
                predictions[level] = saved[f"predicted_{level}"]
                targets[level] = saved[f"target_{level}"]
                if not np.isfinite(predictions[level]).all():
                    raise ValueError("Saved predictions contain nonfinite values")
        recalculated = score_arrays(predictions, targets)
        if recalculated != summary["final_validation_metrics"]:
            raise ValueError("Saved predictions do not reproduce final metrics")
    selected = max(summaries, key=selection_score)
    write_json(root / "comparison.json", {"selection_metric": settings["primary_metric"],
               "selection_epoch": settings["epochs"], "selected_condition": selected["condition"],
               "selected_sigma": selected["sigma"], "runs": summaries})
    metric_names = list(summaries[0]["final_validation_metrics"])
    with (root / "comparison.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["condition", "sigma", "minutes"] + metric_names)
        writer.writeheader()
        for summary in summaries:
            writer.writerow(dict(condition=summary["condition"], sigma=summary["sigma"],
                                 minutes=summary["total_epoch_seconds"] / 60,
                                 **summary["final_validation_metrics"]))
    lines = ["# Gaussian count-smoothing development experiment", "",
             f"All {len(summaries)} conditions: {settings['epochs']} epochs, seed {settings['seed']}; "
             "2,000 training / 500 speaker-disjoint validation recordings. No official test data were loaded.", "",
             "| Sigma | Stress PCC | Completeness PCC | Phone PCC | Utterance-total PCC | Minutes |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for summary in summaries:
        values = summary["final_validation_metrics"]
        label = "0 (unsmoothed)" if summary["sigma"] == 0 else str(summary["sigma"])
        lines.append(f"| {label} | {values['word_stress_pcc']:.4f} | "
                     f"{values['utterance_completeness_pcc']:.4f} | {values['phone_pcc']:.4f} | "
                     f"{values['utterance_total_pcc']:.4f} | {summary['total_epoch_seconds'] / 60:.2f} |")
    lines += ["", f"Selected by final-epoch validation word-stress PCC: **{selected['condition']}**. "
              "Ties favour the smaller bandwidth. The control is eligible to win.", "",
              f"Measured training/evaluation time: {sum(s['total_epoch_seconds'] for s in summaries) / 60:.2f} minutes.", "",
              "## Interpretation and deviations", "",
              "These are validation results, not comparable to the published official-test numbers. "
              "The existing full-data baseline cannot replace the reduced-data validation control. "
              "One seed provides a bandwidth sensitivity experiment, not evidence of improvement across random seeds.", "",
              "The extension smooths the existing count tables independently per aspect with an 11-position, "
              "sum-normalized Gaussian and half-sample reflection. Effective counts are floored at one. "
              "The unsmoothed control preserves the original empty-bin fallback. Beta remains 0.9. "
              "Prediction-bin lookup, count construction (including repeated word targets and overwrite behavior), "
              "architecture, optimizer, padding and metrics are unchanged. No weight normalization is introduced.", "",
              "The speaker-held-out development split, count smoothing and count floor are extension choices. "
              "A selected model has not yet been retrained on all official training examples or evaluated on the official test split.", "",
              "Validation label summary: `" + json.dumps(manifest["validation_label_summary"]) + "`.", ""]
    report = PROJECT / "Extension/reports" / ("gaussian-pilot.md" if settings["epochs"] != 100 else "gaussian-validation-results.md")
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join(lines), encoding="utf-8")


def selection_score(summary):
    """Rank by the prespecified stress metric; exact ties favour less smoothing."""
    return summary["final_validation_metrics"]["word_stress_pcc"], -summary["sigma"]


def main(pilot=False):
    """Load official training features only, prepare a fixed split, and run the grid."""
    settings = dict(SETTINGS)
    if pilot:
        settings.update(epochs=3, output_root=str(PROJECT / "Extension/runs/gaussian-pilot"))
    source_hashes = {}
    for relative_path in ("Extension/code/smoothing.py", "Extension/code/train_smoothing.py",
                          "Replication/code/data.py", "Replication/code/model.py",
                          "Replication/code/train.py", "Replication/code/evaluate.py"):
        source_hashes[relative_path] = hashlib.sha256((PROJECT / relative_path).read_bytes()).hexdigest()
    settings["source_sha256"] = source_hashes
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this experiment")
    torch.set_num_threads(settings["cpu_threads"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    root = Path(settings["output_root"])
    root.mkdir(parents=True, exist_ok=False)
    dataset, recording_ids = load_split(settings["feature_root"], "train")
    training, validation, validation_ids, manifest = make_development_split(dataset, recording_ids, settings)
    write_json(root / "split.json", manifest)
    write_json(root / "settings.json", settings)
    status = {"state": "running", "completed": [], "epochs": settings["epochs"], "sigmas": settings["sigmas"]}
    print(json.dumps(settings, indent=2), flush=True)
    print(json.dumps(manifest["validation_label_summary"]), flush=True)
    summaries = []
    try:
        for sigma in settings["sigmas"]:
            status["current_sigma"] = sigma
            write_json(root / "status.json", status)
            summary = run_condition(training, validation, validation_ids, settings, sigma, torch.device("cuda:0"))
            summaries.append(summary)
            status["completed"].append(summary)
            write_json(root / "status.json", status)
        write_report(root, summaries, manifest, settings)
        status["state"] = "complete"
    except Exception as error:
        status.update(state="failed", error=str(error))
        raise
    finally:
        write_json(root / "status.json", status)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true", help="Three-epoch correctness check for every condition")
    main(parser.parse_args().pilot)
