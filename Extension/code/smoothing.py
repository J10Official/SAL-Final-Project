"""Smooth each aspect's training frequencies before calculating SB_num weights."""

import numpy as np
import torch


def gaussian_kernel(sigma, radius=5):
    """Return a sum-normalized Gaussian over integer bin offsets -radius..radius."""
    if sigma <= 0 or radius < 1:
        raise ValueError("Gaussian bandwidth and radius must be positive")
    offsets = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (offsets / sigma) ** 2)
    return kernel / kernel.sum()


def smooth_counts(score_counts, sigma, radius=5):
    """Return smoothed counts and effective counts, preserving tensor shapes/devices.

    Sigma zero selects the unchanged control. Otherwise reflection is half-sample
    symmetric: the immediate neighbour outside the left edge repeats bin zero.
    Counts below one are raised to one so fractional tails cannot give weights
    above one. Each aspect column is processed independently along the bin axis.
    """
    smoothed, effective = {}, {}
    kernel = None if sigma == 0 else gaussian_kernel(sigma, radius)
    for level, counts in score_counts.items():
        values = counts.detach().cpu().numpy().astype(np.float64)
        if kernel is None:
            result = values.copy()
        else:
            padding = [(radius, radius)] + [(0, 0)] * (values.ndim - 1)
            padded = np.pad(values, padding, mode="symmetric")
            result = np.zeros_like(values)
            for offset, weight in enumerate(kernel):
                result += weight * padded[offset:offset + len(values)]
        smoothed[level] = torch.tensor(result, dtype=counts.dtype, device=counts.device)
        effective[level] = smoothed[level].clone()
        if sigma > 0:
            effective[level] = effective[level].clamp_min(1.0)
    return smoothed, effective


def count_diagnostics(original, smoothed, effective, beta):
    """Summarize count mass and resulting per-aspect weight ranges for a run."""
    diagnostics = {}
    for level, counts in original.items():
        adjusted = effective[level]
        weights = torch.where(adjusted != 0, (1 - beta) / (1 - beta ** adjusted), 1.0)
        diagnostics[level] = {
            "original_sum_per_aspect": counts.sum(dim=0).tolist(),
            "smoothed_sum_per_aspect": smoothed[level].sum(dim=0).tolist(),
            "effective_sum_per_aspect": adjusted.sum(dim=0).tolist(),
            "entries_raised_to_one": int((adjusted > smoothed[level]).sum().item()),
            "minimum_weight": float(weights.min().item()),
            "maximum_weight": float(weights.max().item()),
            "mean_weight_per_aspect": weights.mean(dim=0).tolist(),
        }
    return diagnostics
