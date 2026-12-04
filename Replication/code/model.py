"""Build the scoring network and calculate its three training objectives."""

import torch
from torch import nn
from torch.nn import functional as functional
from scipy.stats import rankdata


def make_head(width):
    """Make a normalized linear output for one score type."""
    return nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 1))


def build_model(settings):
    """Return ordinary PyTorch containers; all computation lives in functions."""
    width = settings["embedding_size"]
    blocks = nn.ModuleList()
    for _ in range(settings["depth"]):
        blocks.append(nn.ModuleDict({
            "norm1": nn.LayerNorm(width),
            "attention": nn.ModuleDict({
                "qkv": nn.Linear(width, width * 3, bias=False),
                "projection": nn.Linear(width, width),
            }),
            "norm2": nn.LayerNorm(width),
            "feedforward": nn.ModuleDict({
                "expand": nn.Linear(width, width * 4),
                "contract": nn.Linear(width * 4, width),
            }),
        }))

    position = nn.Parameter(torch.zeros(1, 55, width))
    nn.init.trunc_normal_(position, std=0.02)
    input_projection = nn.Linear(84, width)
    phone_head = make_head(width)
    word_heads = nn.ModuleList([make_head(width) for _ in range(3)])
    phone_projection = nn.Linear(40, width)
    tokens = nn.ParameterDict({"position": position})
    utterance_heads = nn.ModuleList()
    for index in range(5):
        tokens[str(index)] = nn.Parameter(torch.zeros(1, 1, width))
        utterance_heads.append(make_head(width))
    for index in range(5):
        nn.init.trunc_normal_(tokens[str(index)], std=0.02)

    return nn.ModuleDict({
        "blocks": blocks, "tokens": tokens,
        "input_projection": input_projection, "phone_projection": phone_projection,
        "phone_head": phone_head, "word_heads": word_heads,
        "utterance_heads": utterance_heads,
    })


def predict_scores(model, features, phone_ids, heads=1):
    """Predict five utterance, one phone, and three word score types."""
    phone_one_hot = functional.one_hot(phone_ids.long() + 1, num_classes=40).float()
    embedded = model["input_projection"](features) + model["phone_projection"](phone_one_hot)
    summaries = [model["tokens"][str(i)].expand(features.shape[0], -1, -1) for i in range(5)]
    hidden = torch.cat(summaries + [embedded], dim=1) + model["tokens"]["position"]

    for block in model["blocks"]:
        normalized = block["norm1"](hidden)
        batch, length, width = normalized.shape
        head_width = width // heads
        qkv = block["attention"]["qkv"](normalized)
        qkv = qkv.reshape(batch, length, 3, heads, head_width).permute(2, 0, 3, 1, 4)
        query, key, value = qkv[0], qkv[1], qkv[2]
        attention = ((query @ key.transpose(-2, -1)) * head_width ** -0.5).softmax(dim=-1)
        context = (attention @ value).transpose(1, 2).reshape(batch, length, width)
        hidden = hidden + block["attention"]["projection"](context)
        expanded = block["feedforward"]["expand"](block["norm2"](hidden))
        hidden = hidden + block["feedforward"]["contract"](functional.gelu(expanded))

    utterance = torch.cat([head(hidden[:, i]) for i, head in enumerate(model["utterance_heads"])], dim=1)
    phone = model["phone_head"](hidden[:, 5:]).squeeze(-1)
    word = torch.cat([head(hidden[:, 5:]) for head in model["word_heads"]], dim=-1)
    return {"utterance": utterance, "phone": phone, "word": word}


def select_weights(predicted_scores, weight_table, target_lookup=False):
    """Look up prediction bins, or label bins consistent with count construction."""
    bounded = ((predicted_scores > 0) & (predicted_scores <= 2.0)) * predicted_scores
    if target_lookup:
        # Use the same division and conversion that placed labels in the count table.
        bins = (bounded / 0.2).long()
    else:
        bins = torch.div(torch.abs(bounded), 0.2, rounding_mode="floor").long()
    if weight_table.ndim == 1:
        return weight_table[bins]
    selected = torch.empty_like(predicted_scores)
    for aspect in range(predicted_scores.shape[-1]):
        selected[..., aspect] = weight_table[:, aspect][bins[..., aspect]]
    return selected


def aggregate_loss(predictions, batch, weight_tables=None, lookup_targets=False):
    """Average valid errors within each level, then add the three level losses."""
    targets = {"phone": batch[1], "utterance": batch[3], "word": batch[4][..., :3]}
    level_losses = []
    for level in ("phone", "utterance", "word"):
        target = targets[level]
        predicted = predictions[level]
        if level == "utterance":
            mask = torch.ones_like(target, dtype=torch.bool)
        else:
            mask = target >= 0
            predicted = predicted * mask
            target = target * mask
        squared_error = (target - predicted).square()
        if weight_tables is not None:
            lookup_scores = target if lookup_targets else predicted
            squared_error = squared_error * select_weights(lookup_scores, weight_tables[level], lookup_targets)
        level_losses.append((squared_error * mask).sum() / mask.sum())
    return sum(level_losses)


def mse_loss(predictions, batch):
    """Calculate ordinary mean squared error across the three speech levels."""
    return aggregate_loss(predictions, batch)


def sb_num_loss(predictions, batch, score_counts, beta):
    """Weight each error using the training count of its predicted score bin."""
    weights = {}
    for level, counts in score_counts.items():
        weights[level] = torch.where(counts != 0, (1 - beta) / (1 - beta ** counts), 1.0)
    return aggregate_loss(predictions, batch, weights)


def sb_num_target_loss(predictions, batch, score_counts, beta):
    """Choose frequency weights from human scores instead of model predictions."""
    weights = {}
    for level, counts in score_counts.items():
        weights[level] = torch.where(counts != 0, (1 - beta) / (1 - beta ** counts), 1.0)
    return aggregate_loss(predictions, batch, weights, lookup_targets=True)


def make_rank_weights(score_counts):
    """Use average ties, smallest counts first, and divide ranks by their maximum."""
    weights = {}
    for level, counts in score_counts.items():
        ranks = rankdata(counts.detach().cpu().numpy(), method="average", axis=0)
        ranks = torch.tensor(ranks, dtype=torch.float32, device=counts.device)
        normalized_ranks = ranks / ranks.amax(dim=0)
        weights[level] = 1.0 / normalized_ranks
    return weights


def sb_rank_loss(predictions, batch, rank_weights):
    """Apply inverse normalized frequency ranks to the squared errors."""
    return aggregate_loss(predictions, batch, rank_weights)
