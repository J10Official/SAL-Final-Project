"""Run the full GPU experiment; settings are collected below for inspection."""

import csv
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from data import count_scores, load_split
from evaluate import evaluate, UTTERANCE_ASPECTS
from model import build_model, make_rank_weights, mse_loss, predict_scores, sb_num_loss, sb_num_target_loss, sb_rank_loss

PROJECT = Path(__file__).resolve().parents[2]
SETTINGS = {
    "feature_root": str(PROJECT / "Original/datasets/gopt-features"),
    "output_root": str(PROJECT / "Replication/runs/full"),
    "variants": ["gopt", "sb_num", "sb_rank"],
    "seeds": [0, 1, 2, 3, 4], "epochs": 100, "batch_size": 25, "evaluation_batch_size": 2500,
    "embedding_size": 24, "depth": 3, "heads": 1,
    "learning_rate": 0.001, "weight_decay": 0.0000005,
    "adam_betas": [0.95, 0.999], "beta": 0.9,
    "warmup_steps": 100, "decay_epochs": list(range(20, 100, 5)), "decay_factor": 0.5,
    "rank_order": "ascending_count", "rank_ties": "average", "rank_normalization": "maximum_rank",
    "cpu_threads": 4,
}


def train_epoch(model, loader, optimizer, variant, counts, rank_weights, settings, global_step, device):
    """Update the model over one pass through the training recordings."""
    model.train()
    losses = []
    for cpu_batch in loader:
        batch = tuple(value.to(device) for value in cpu_batch)
        if global_step <= settings["warmup_steps"] and global_step % 5 == 0:
            learning_rate = settings["learning_rate"] * global_step / settings["warmup_steps"]
            for group in optimizer.param_groups:
                group["lr"] = learning_rate

        # Drawing zero-scaled noise retains the training random-number sequence.
        noise = (torch.rand(batch[0].shape) - 1).to(device) * 0.0
        predictions = predict_scores(model, batch[0] + noise, batch[2], settings["heads"])
        if variant == "gopt":
            loss = mse_loss(predictions, batch)
        elif variant == "sb_num":
            loss = sb_num_loss(predictions, batch, counts, settings["beta"])
        elif variant == "sb_num_no_pred":
            loss = sb_num_target_loss(predictions, batch, counts, settings["beta"])
        elif variant == "sb_rank":
            loss = sb_rank_loss(predictions, batch, rank_weights)
        else:
            raise ValueError(f"Unknown loss variant: {variant}")
        if not torch.isfinite(loss):
            raise ValueError(f"Nonfinite loss at step {global_step}")
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.detach().item())
        global_step += 1
    return float(np.mean(losses)), global_step


def run_variant(variant, training_data, test_data, test_ids, settings, device):
    """Train and evaluate one variant, saving every epoch and the final predictions."""
    output = Path(settings["output_root"]) / variant / f"seed-{settings['seed']}"
    output.mkdir(parents=True, exist_ok=False)
    random.seed(settings["seed"])
    np.random.seed(settings["seed"])
    torch.manual_seed(settings["seed"])
    torch.cuda.manual_seed_all(settings["seed"])
    model = build_model(settings).to(device)
    parameter_count = sum(value.numel() for value in model.parameters())
    training_loader = DataLoader(training_data, batch_size=settings["batch_size"], shuffle=True)
    test_loader = DataLoader(test_data, batch_size=settings["evaluation_batch_size"], shuffle=False)
    counts = count_scores(training_data, device)
    rank_weights = make_rank_weights(counts)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"], betas=tuple(settings["adam_betas"]))
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=settings["decay_epochs"], gamma=settings["decay_factor"])
    metadata = dict(settings, variant=variant, parameters=parameter_count, torch=torch.__version__, numpy=np.__version__, gpu=torch.cuda.get_device_name(0), cuda=torch.version.cuda)
    (output / "settings.json").write_text(json.dumps(metadata, indent=2) + "\n")
    tables = {level: values.cpu().tolist() for level, values in counts.items()}
    (output / "score_counts.json").write_text(json.dumps(tables, indent=2) + "\n")
    if variant == "sb_rank":
        tables = {level: values.cpu().tolist() for level, values in rank_weights.items()}
        (output / "rank_weights.json").write_text(json.dumps(tables, indent=2) + "\n")
    print(json.dumps(metadata, indent=2), flush=True)
    print(f"Starting {variant}, seed {settings['seed']}: {parameter_count:,} parameters on {metadata['gpu']}", flush=True)

    global_step = 0
    best_mse = float("inf")
    rows = []
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(settings["epochs"]):
        torch.cuda.synchronize()
        start = time.perf_counter()
        loss, global_step = train_epoch(model, training_loader, optimizer, variant, counts, rank_weights, settings, global_step, device)
        torch.cuda.synchronize()
        training_seconds = time.perf_counter() - start
        training_metrics, _, _ = evaluate(model, training_loader, device, settings["heads"])
        test_metrics, predictions, targets = evaluate(model, test_loader, device, settings["heads"])
        torch.cuda.synchronize()
        epoch_seconds = time.perf_counter() - start
        row = {"epoch": epoch + 1, "updates": global_step, "loss": loss, "learning_rate": optimizer.param_groups[0]["lr"], "training_seconds": training_seconds, "epoch_seconds": epoch_seconds}
        row.update({f"train_{name}": value for name, value in training_metrics.items()})
        row.update({f"test_{name}": value for name, value in test_metrics.items()})
        if settings.get("log_utterance_mse", False):
            for index, aspect in enumerate(UTTERANCE_ASPECTS):
                error = predictions["utterance"][:, index] - targets["utterance"][:, index]
                row[f"test_utterance_{aspect}_mse"] = float(np.mean(error ** 2))
        rows.append(row)
        with (output / "epochs.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(rows)
        if test_metrics["phone_mse"] < best_mse:
            best_mse = test_metrics["phone_mse"]
            torch.save(model.state_dict(), output / "best_phone_mse.pt")
        if global_step > settings["warmup_steps"]:
            scheduler.step()
        print(f"{variant} seed {settings['seed']} epoch {epoch + 1}/{settings['epochs']}: {epoch_seconds:.2f}s, loss={loss:.5f}, phone PCC={test_metrics['phone_pcc']:.4f}, completeness PCC={test_metrics['utterance_completeness_pcc']:.4f}", flush=True)

    torch.save(model.state_dict(), output / "final.pt")
    arrays = {"recording_ids": np.array(test_ids)}
    for level in predictions:
        arrays[f"predicted_{level}"] = predictions[level]
        arrays[f"target_{level}"] = targets[level]
    np.savez_compressed(output / "final_predictions.npz", **arrays)
    summary = {"variant": variant, "seed": settings["seed"], "epochs": settings["epochs"], "parameters": parameter_count, "updates": global_step, "total_epoch_seconds": sum(row["epoch_seconds"] for row in rows), "mean_epoch_seconds": float(np.mean([row["epoch_seconds"] for row in rows])), "steady_epoch_seconds": float(np.mean([row["epoch_seconds"] for row in rows[1:]])), "peak_cuda_allocated_mib": torch.cuda.max_memory_allocated() / 2**20, "peak_cuda_reserved_mib": torch.cuda.max_memory_reserved() / 2**20, "final_test_metrics": test_metrics}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    del model, optimizer, scheduler
    torch.cuda.empty_cache()
    return summary


def main(settings):
    """Load the fixed data once and run each condition with five explicit seeds."""
    if not torch.cuda.is_available():
        raise RuntimeError("This experiment requires CUDA-enabled PyTorch and the RTX GPU")
    torch.set_num_threads(settings["cpu_threads"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda:0")
    training_data, training_ids = load_split(settings["feature_root"], "train")
    test_data, test_ids = load_split(settings["feature_root"], "test")
    if len(training_ids) != 2500 or len(test_ids) != 2500 or set(training_ids) & set(test_ids):
        raise ValueError("Expected disjoint original splits of 2,500 examples")
    print(json.dumps(settings, indent=2), flush=True)
    summaries = []
    for variant in settings["variants"]:
        for seed in settings["seeds"]:
            run_settings = dict(settings, seed=seed)
            summaries.append(run_variant(variant, training_data, test_data, test_ids, run_settings, device))
            Path(settings["output_root"], "summary.json").write_text(json.dumps(summaries, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure2", action="store_true", help="Replay GOPT seed 0 with per-epoch utterance MSE diagnostics")
    arguments = parser.parse_args()
    settings = dict(SETTINGS)
    if arguments.figure2:
        settings.update(output_root=str(PROJECT / "Replication/runs/figure2-replay"),
                        variants=["gopt"], seeds=[0], log_utterance_mse=True)
    main(settings)
