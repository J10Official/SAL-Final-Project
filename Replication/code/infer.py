"""Load a saved scoring model and evaluate one released feature split."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from data import load_split
from evaluate import evaluate
from model import build_model


def run_inference(checkpoint, settings_file, feature_root, split, output, device, batch_size):
    """Save ordered predictions, targets and ten metrics for a checkpoint.

    Inputs are released 50-by-84 feature sequences and expected phone IDs.
    Labels accompany these benchmark features so metrics can be calculated.
    Outputs retain the normalized 0-2 training scale, with padded entries kept
    in the archive and excluded by the shared evaluation calculation.
    """
    settings = json.loads(Path(settings_file).read_text(encoding="utf-8"))
    torch.set_num_threads(settings.get("cpu_threads", 4))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dataset, recording_ids = load_split(feature_root, split)
    model = build_model(settings).to(device)
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state, strict=True)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    metrics, predictions, targets = evaluate(model, loader, device, settings["heads"])
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    arrays = {"recording_ids": np.array(recording_ids)}
    for level in predictions:
        arrays[f"predicted_{level}"] = predictions[level]
        arrays[f"target_{level}"] = targets[level]
    np.savez_compressed(output / "predictions.npz", **arrays)
    metadata = {"checkpoint": str(checkpoint), "settings": str(settings_file),
                "feature_root": str(feature_root), "split": split, "device": str(device),
                "batch_size": batch_size, "recordings": len(recording_ids), "metrics": metrics}
    (output / "metrics.json").write_text(json.dumps(metadata, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2))
    return metrics


def main():
    """Read explicit paths and inference settings from the command line."""
    project = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--settings", required=True, type=Path)
    parser.add_argument("--feature-root", type=Path, default=project / "Original/datasets/gopt-features")
    parser.add_argument("--split", choices=["train", "test"], default="test")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu", help="cpu or cuda:0")
    parser.add_argument("--batch-size", type=int, default=2500)
    arguments = parser.parse_args()
    if arguments.batch_size < 1:
        parser.error("batch size must be positive")
    run_inference(arguments.checkpoint, arguments.settings, arguments.feature_root, arguments.split,
                  arguments.output, torch.device(arguments.device), arguments.batch_size)


if __name__ == "__main__":
    main()
