"""Load the selected acoustic features, labels, and recording identities."""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import TensorDataset


def recording_ids(keys_path):
    """Recover utterance order from consecutive phone keys, preserving leading zeros."""
    ids = []
    for line in Path(keys_path).read_text().splitlines():
        current = line.strip().split(".")[0]
        if not ids or current != ids[-1]:
            ids.append(current)
    if len(ids) != len(set(ids)):
        raise ValueError("Recording keys are not grouped into unique consecutive utterances")
    return ids


def load_split(feature_root, split):
    """Return CPU tensors and IDs in the same order as the stored feature rows."""
    root = Path(feature_root)
    prefix = {"train": "tr", "test": "te"}[split]
    folder = root / "seq_data_librispeech"
    features = torch.tensor(np.load(folder / f"{prefix}_feat.npy"), dtype=torch.float32)
    phone_labels = torch.tensor(np.load(folder / f"{prefix}_label_phn.npy"), dtype=torch.float32)
    utterance_labels = torch.tensor(np.load(folder / f"{prefix}_label_utt.npy"), dtype=torch.float32) / 5
    word_labels = torch.tensor(np.load(folder / f"{prefix}_label_word.npy"), dtype=torch.float32)
    word_labels[..., :3] /= 5

    # Stop normalization at the first empty feature position in each utterance.
    normalized = torch.zeros_like(features)
    for utterance in range(len(features)):
        for phone in range(features.shape[1]):
            if features[utterance, phone, 0] == 0:
                break
            normalized[utterance, phone] = (features[utterance, phone] - 3.203) / 4.045

    ids = recording_ids(root / "raw_kaldi_gop/librispeech" / f"{prefix}_keys_phn.csv")
    if len(ids) != len(features) or features.shape[1:] != (50, 84):
        raise ValueError("Recording IDs and feature dimensions do not agree")
    tensors = (normalized, phone_labels[..., 1], phone_labels[..., 0], utterance_labels, word_labels)
    return TensorDataset(*tensors), ids


def count_scores(dataset, device):
    """Count distinct valid labels, then assign their frequencies to score positions."""
    labels = {"phone": dataset.tensors[1], "utterance": dataset.tensors[3], "word": dataset.tensors[4][..., :3]}
    tables = {}
    for level, values in labels.items():
        aspects = 1 if level == "phone" else values.shape[-1]
        table = torch.zeros(11, aspects)
        for aspect in range(aspects):
            column = values if level == "phone" else values[..., aspect]
            unique, frequencies = torch.unique(column, return_counts=True)
            valid = unique >= 0
            indices = (unique[valid] / 0.2).long()
            valid_frequencies = frequencies[valid].float()
            # Explicit assignment order makes duplicate-bin overwrites deterministic.
            for index, frequency in zip(indices, valid_frequencies):
                table[index, aspect] = frequency
        tables[level] = (table[:, 0] if level == "phone" else table).to(device)
    return tables
