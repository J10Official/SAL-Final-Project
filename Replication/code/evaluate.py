"""Calculate phone, word, and utterance assessment metrics."""

import json
from pathlib import Path

import numpy as np
import torch

from model import predict_scores

UTTERANCE_ASPECTS = ("accuracy", "completeness", "fluency", "prosody", "total")
WORD_ASPECTS = ("accuracy", "stress", "total")


def correlation(predicted, target):
    """Return Pearson correlation; constant predictions have undefined correlation."""
    if np.std(predicted) == 0 or np.std(target) == 0:
        return float("nan")
    return float(np.corrcoef(predicted, target)[0, 1])


def score_arrays(predictions, targets):
    """Exclude padded phones and average word-head outputs inside each word."""
    metrics = {}
    mask = targets["phone"] >= 0
    phone_predicted = predictions["phone"][mask]
    phone_target = targets["phone"][mask]
    metrics["phone_mse"] = float(np.mean((phone_predicted - phone_target) ** 2))
    metrics["phone_pcc"] = correlation(phone_predicted, phone_target)
    for index, aspect in enumerate(UTTERANCE_ASPECTS):
        metrics[f"utterance_{aspect}_pcc"] = correlation(predictions["utterance"][:, index], targets["utterance"][:, index])

    word_predictions, word_targets = pool_words(predictions["word"], targets["word"])
    for index, aspect in enumerate(WORD_ASPECTS):
        metrics[f"word_{aspect}_pcc"] = correlation(word_predictions[:, index], word_targets[:, index])
    return metrics


def pool_words(predicted_word, target_word):
    """Average phoneme-position outputs within each word and round its targets."""
    word_predictions, word_targets = [], []
    word_ids = target_word[..., 3].astype(np.int64)
    for utterance in range(len(word_ids)):
        start = 0
        previous = 0
        for position in range(word_ids.shape[1]):
            current = word_ids[utterance, position]
            if current != previous:
                word_predictions.append(predicted_word[utterance, start:position].mean(axis=0))
                word_targets.append(target_word[utterance, start:position, :3].mean(axis=0))
                if current == -1:
                    break
                previous = current
                start = position
    word_predictions = np.array(word_predictions)
    word_targets = np.array(word_targets).round(2)
    return word_predictions, word_targets


def evaluate(model, loader, device, heads):
    """Run inference and return metrics plus ordered prediction and target arrays."""
    model.eval()
    predictions = {"phone": [], "word": [], "utterance": []}
    targets = {"phone": [], "word": [], "utterance": []}
    with torch.no_grad():
        for batch in loader:
            features = batch[0].to(device)
            phone_ids = batch[2].to(device)
            outputs = predict_scores(model, features, phone_ids, heads)
            for level in predictions:
                predictions[level].append(outputs[level].cpu().numpy())
            targets["phone"].append(batch[1].numpy())
            targets["utterance"].append(batch[3].numpy())
            targets["word"].append(batch[4].numpy())
    predictions = {level: np.concatenate(values) for level, values in predictions.items()}
    targets = {level: np.concatenate(values) for level, values in targets.items()}
    return score_arrays(predictions, targets), predictions, targets


def calculate_saved_metrics(prediction_file):
    """Recalculate the ten metrics from an ID-linked final prediction archive."""
    with np.load(prediction_file) as saved:
        ids = saved["recording_ids"]
        if len(ids) != 2500 or len(set(ids.tolist())) != 2500:
            raise ValueError("Expected 2,500 unique recording IDs")
        predictions = {}
        targets = {}
        for level in ("phone", "word", "utterance"):
            predictions[level] = saved[f"predicted_{level}"]
            targets[level] = saved[f"target_{level}"]
            if not np.isfinite(predictions[level]).all():
                raise ValueError(f"Nonfinite predictions in {prediction_file}")
        return score_arrays(predictions, targets)


def aggregate_seed_metrics(results):
    """Summarize each variant with means and population standard deviations."""
    aggregates = {}
    for variant in ("gopt", "sb_num", "sb_rank"):
        runs = [result for result in results if result["variant"] == variant]
        if sorted(run["seed"] for run in runs) != [0, 1, 2, 3, 4]:
            raise ValueError(f"Expected five distinct seeds for {variant}")
        metrics = {}
        for name in runs[0]["metrics"]:
            values = np.array([run["metrics"][name] for run in runs], dtype=np.float64)
            if not np.isfinite(values).all():
                raise ValueError(f"Nonfinite metric {name} for {variant}")
            metrics[name] = {"mean": float(values.mean()), "std": float(values.std(ddof=0))}
        aggregates[variant] = metrics
    return aggregates


def recalculate_experiment(run_root):
    """Recompute all fifteen final results and save an independent seed summary."""
    root = Path(run_root)
    results = []
    for variant in ("gopt", "sb_num", "sb_rank"):
        for seed in range(5):
            folder = root / variant / f"seed-{seed}"
            settings = json.loads((folder / "settings.json").read_text())
            if settings["epochs"] != 100 or settings["seed"] != seed:
                raise ValueError(f"Unexpected settings in {folder}")
            metrics = calculate_saved_metrics(folder / "final_predictions.npz")
            recorded = json.loads((folder / "summary.json").read_text())["final_test_metrics"]
            for name, value in metrics.items():
                np.testing.assert_allclose(value, recorded[name], rtol=1e-7, atol=1e-8)
            (folder / "recalculated_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
            results.append({"variant": variant, "seed": seed, "metrics": metrics})
    report = {"runs": results, "aggregates": aggregate_seed_metrics(results), "standard_deviation_ddof": 0, "selection": "final_epoch_100"}
    (root / "recalculated_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    run_root = Path(__file__).resolve().parents[1] / "runs/full"
    print(json.dumps(recalculate_experiment(run_root)["aggregates"], indent=2))
