"""Create comparison tables, diagnostic figures, and the consolidated study report."""

import csv
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import gaussian_kde

from evaluate import UTTERANCE_ASPECTS, WORD_ASPECTS, calculate_saved_metrics, pool_words

PROJECT = Path(__file__).resolve().parents[2]
REPORTS = PROJECT / "Replication/reports"
FIGURES = REPORTS / "figures"
BETAS = [0.5, 0.8, 0.9, 0.99, 0.999]
METRICS = {
    "phone_mse": "Phone accuracy MSE", "phone_pcc": "Phone accuracy PCC",
    "word_accuracy_pcc": "Word accuracy PCC", "word_stress_pcc": "Word stress PCC",
    "word_total_pcc": "Word total PCC", "utterance_accuracy_pcc": "Utterance accuracy PCC",
    "utterance_completeness_pcc": "Utterance completeness PCC", "utterance_fluency_pcc": "Utterance fluency PCC",
    "utterance_prosody_pcc": "Utterance prosody PCC", "utterance_total_pcc": "Utterance total PCC",
}


def read_json(path):
    """Load a saved configuration or numerical result."""
    return json.loads(Path(path).read_text())


def condition_folders():
    """Return the eight fixed conditions without adding new experiments."""
    runs = PROJECT / "Replication/runs"
    folders = {name: runs / "full" / name for name in ("gopt", "sb_num", "sb_rank")}
    replacement = runs / "ground-truth-corrected/ground_truth_beta_0.9/sb_num_no_pred"
    original = runs / "ablations/ground_truth_beta_0.9/sb_num_no_pred"
    if replacement.exists():
        folders["ground_truth_beta_0.9"] = replacement
    elif (original.parent / "SUPERSEDED.md").exists():
        raise ValueError("Superseded target-lookup runs require their corrected replacement")
    else:
        folders["ground_truth_beta_0.9"] = original
    for beta in (0.5, 0.8, 0.99, 0.999):
        folders[f"predicted_beta_{beta}"] = runs / "ablations" / f"predicted_beta_{beta}" / "sb_num"
    return folders


def summarize_runs(folders):
    """Re-score all final predictions and aggregate exactly five seeds per condition."""
    results, all_runs = {}, []
    for condition, folder in folders.items():
        runs = []
        for seed in range(5):
            run_folder = folder / f"seed-{seed}"
            summary = read_json(run_folder / "summary.json")
            assert summary["epochs"] == 100 and summary["updates"] == 10000
            metrics = calculate_saved_metrics(run_folder / "final_predictions.npz")
            for metric, value in metrics.items():
                np.testing.assert_allclose(value, summary["final_test_metrics"][metric], rtol=1e-7, atol=1e-8)
            row = {"condition": condition, "seed": seed, **metrics}
            runs.append(row)
            all_runs.append(row)
        results[condition] = {}
        for metric in METRICS:
            values = np.array([run[metric] for run in runs])
            assert np.isfinite(values).all()
            results[condition][metric] = {"mean": float(values.mean()), "std": float(values.std(ddof=0))}
    with (REPORTS / "complete-results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(all_runs[0]))
        writer.writeheader()
        writer.writerows(all_runs)
    (REPORTS / "complete-results.json").write_text(json.dumps(results, indent=2) + "\n")
    return results


def read_epochs(folder, seed):
    """Read an epoch log and require a complete, ordered trajectory."""
    with (folder / f"seed-{seed}/epochs.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [int(row["epoch"]) for row in rows] == list(range(1, 101))
    return {name: np.array([float(row[name]) for row in rows]) for name in rows[0]}


def save_figure(figure, name):
    """Write a sharp preview and a vector export, then release plotting memory."""
    figure.savefig(FIGURES / f"{name}.png", dpi=180, bbox_inches="tight")
    figure.savefig(FIGURES / f"{name}.svg", bbox_inches="tight")
    plt.close(figure)


def plot_label_distribution():
    """Show training targets at their stored granularity on the common 0-2 scale."""
    folder = PROJECT / "Original/datasets/gopt-features/seq_data_librispeech"
    utterance = np.load(folder / "tr_label_utt.npy") / 5
    word = np.load(folder / "tr_label_word.npy")[..., :3] / 5
    figure, axes = plt.subplots(2, 5, figsize=(13, 5.2), layout="constrained")
    rows = [("Utterance", utterance, UTTERANCE_ASPECTS), ("Word", word, WORD_ASPECTS)]
    for row_index, (level, labels, aspects) in enumerate(rows):
        for index, aspect in enumerate(aspects):
            values = labels[..., index].ravel()
            values = values[values >= 0]
            axes[row_index, index].hist(values, bins=np.linspace(-0.1, 2.1, 12), color="#286a9c", rwidth=0.85)
            axes[row_index, index].set(title=f"{level} {aspect}", xlabel="Human score / 5", xlim=(-0.1, 2.1))
            if index == 0:
                axes[row_index, index].set_ylabel("Target entries")
        for index in range(len(aspects), 5):
            axes[row_index, index].axis("off")
    figure.suptitle("Figure 1: Training-label distributions (word targets repeated at phone positions)")
    save_figure(figure, "figure1-label-distributions")


def plot_baseline_learning_curve():
    """Plot per-aspect MSE/PCC from one prespecified diagnostic replay."""
    folder = PROJECT / "Replication/runs/figure2-replay/gopt"
    log = read_epochs(folder, 0)
    original = PROJECT / "Replication/runs/full/gopt/seed-0/final_predictions.npz"
    with np.load(original) as first, np.load(folder / "seed-0/final_predictions.npz") as second:
        differences = {level: float(np.max(np.abs(first[f"predicted_{level}"] - second[f"predicted_{level}"])))
                       for level in ("phone", "word", "utterance")}
    figure, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for metric, axis in zip(("mse", "pcc"), axes):
        for aspect in UTTERANCE_ASPECTS:
            axis.plot(log["epoch"], log[f"test_utterance_{aspect}_{metric}"], label=aspect)
        axis.set(xlabel="Epoch", ylabel=metric.upper(), title=f"Utterance test {metric.upper()}")
        axis.grid(alpha=0.2)
    axes[1].legend(fontsize=8)
    figure.suptitle("Figure 2: Ordinary GOPT, diagnostic replay of seed 0")
    save_figure(figure, "figure2-baseline-learning")
    return differences


def plot_method_learning_curves(folders):
    """Show fixed-seed means and across-seed standard deviations at every epoch."""
    figure, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for axis, metric in zip(axes, ("utterance_completeness_pcc", "word_stress_pcc")):
        for condition in ("gopt", "sb_num", "sb_rank"):
            values = np.array([read_epochs(folders[condition], seed)[f"test_{metric}"] for seed in range(5)])
            epochs = np.arange(1, 101)
            mean, std = values.mean(axis=0), values.std(axis=0, ddof=0)
            axis.plot(epochs, mean, label=condition)
            axis.fill_between(epochs, mean - std, mean + std, alpha=0.12)
        axis.set(xlabel="Epoch", ylabel="PCC", title=METRICS[metric])
        axis.grid(alpha=0.2)
        axis.legend(fontsize=8)
    figure.suptitle("Figure 3: Five-seed mean with +/- one run standard deviation")
    save_figure(figure, "figure3-method-learning")


def plot_beta_sweep(results):
    """Compare final-epoch mean PCC at the five predetermined beta settings."""
    figure, axis = plt.subplots(figsize=(10, 5), layout="constrained")
    for metric, label in METRICS.items():
        if metric == "phone_mse":
            continue
        values = []
        for beta in BETAS:
            condition = "sb_num" if beta == 0.9 else f"predicted_beta_{beta}"
            values.append(results[condition][metric]["mean"])
        axis.plot(range(5), values, marker="o", markersize=4, label=label.replace(" PCC", ""))
    axis.set(xticks=range(5), xticklabels=[str(beta) for beta in BETAS], xlabel="Beta (categorical spacing)", ylabel="Mean test PCC")
    axis.grid(alpha=0.2)
    axis.legend(loc="center left", bbox_to_anchor=(1, 0.5), fontsize=8)
    axis.set_title("Figure 4: SB_num beta sweep, five final-epoch runs per setting")
    save_figure(figure, "figure4-beta-sweep")


def prediction_distributions(folder, seed):
    """Get utterance completeness and word-pooled stress without mixing seeds."""
    with np.load(folder / f"seed-{seed}/final_predictions.npz") as saved:
        word_predictions, word_targets = pool_words(saved["predicted_word"], saved["target_word"])
        return {
            "stress": (word_predictions[:, 1], word_targets[:, 1]),
            "completeness": (saved["predicted_utterance"][:, 1], saved["target_utterance"][:, 1]),
            "ids": saved["recording_ids"].tolist(),
        }


def plot_distributions(folders):
    """Plot one fixed seed and save distribution summaries for every seed."""
    baseline = prediction_distributions(folders["gopt"], 0)
    weighted = prediction_distributions(folders["sb_num"], 0)
    figure, axes = plt.subplots(2, 3, figsize=(12, 6), layout="constrained")
    for row, aspect in enumerate(("stress", "completeness")):
        np.testing.assert_array_equal(baseline[aspect][1], weighted[aspect][1])
        arrays = [baseline[aspect][0], weighted[aspect][0], baseline[aspect][1]]
        lower = 0.9 if aspect == "stress" else -0.1
        grid = np.linspace(lower, 2.1, 1800)
        for column, (values, title) in enumerate(zip(arrays, ("GOPT predictions", "SB_num predictions", "Human targets"))):
            axis = axes[row, column]
            density = gaussian_kde(values)(grid)
            axis.plot(grid, density, color="#286a9c")
            axis.fill_between(grid, density, alpha=0.2, color="#286a9c")
            mean, std = float(np.mean(values)), float(np.std(values))
            axis.axvline(mean, color="#173d59", linewidth=1)
            axis.axvspan(mean - std, mean + std, alpha=0.15, color="#173d59")
            axis.set(title=f"{aspect.capitalize()}: {title}", xlabel="Score (0-2)", xlim=(lower, 2.1))
            if column == 0:
                axis.set_ylabel("KDE density")
    figure.suptitle("Figure 5: Seed 0; vertical line = mean, band = one score standard deviation")
    save_figure(figure, "figure5-score-distributions")
    summaries, zero_examples = [], []
    for condition in ("gopt", "sb_num"):
        for seed in range(5):
            distributions = prediction_distributions(folders[condition], seed)
            for aspect in ("stress", "completeness"):
                values, targets = distributions[aspect]
                summaries.append({"condition": condition, "seed": seed, "aspect": aspect,
                    "minimum": float(values.min()), "maximum": float(values.max()),
                    "mean": float(values.mean()), "std": float(values.std(ddof=0)),
                    "human_target_at_predicted_minimum": float(targets[np.argmin(values)]),
                    "target_minimum": float(targets.min()), "target_mean": float(targets.mean()),
                    "target_std": float(targets.std(ddof=0))})
                if aspect == "completeness":
                    for index in np.flatnonzero(targets == 0):
                        zero_examples.append({"condition": condition, "seed": seed,
                            "recording_id": distributions["ids"][index], "human_score": 0,
                            "prediction": float(values[index])})
    (REPORTS / "qualitative-results.json").write_text(json.dumps({"distributions": summaries, "zero_completeness_examples": zero_examples}, indent=2) + "\n")
    return summaries, zero_examples


def weight_scale_table(folders, published):
    """Average the eleven phone-bin weights without weighting by sample frequency."""
    counts = np.array(read_json(folders["gopt"] / "seed-0/score_counts.json")["phone"], dtype=np.float64)
    rows = []
    for beta, paper in zip(BETAS, published["table3"]["mean_phone_weight"]):
        weights = np.ones_like(counts)
        nonempty = counts != 0
        weights[nonempty] = (1 - beta) / (1 - beta ** counts[nonempty])
        rows.append({"beta": beta, "published": paper, "ours": float(weights.mean()), "weights": weights.tolist()})
    (REPORTS / "weight-scale-table.json").write_text(json.dumps({"phone_counts": counts.tolist(), "rows": rows}, indent=2) + "\n")
    return rows


def format_result(result, digits=4):
    """Display a five-seed mean and population standard deviation."""
    return f"{result['mean']:.{digits}f} +/- {result['std']:.{digits}f}"


def write_report(results, folders, published, weights, distributions, zero_examples, replay_difference):
    """Present full coverage, disagreements, and a short presentation path."""
    audit = read_json(REPORTS / "verification.json")
    assert audit["completed_runs"] == 40
    completed_date = datetime.now(timezone(timedelta(hours=5, minutes=30))).strftime("%d %B %Y")
    lines = ["# Complete replication record: Score-balanced Loss for Multi-aspect Pronunciation Assessment", "",
        f"Completed {completed_date}. This record covers the GOPT-based loss study: 8 conditions x 5 seeds x 100 epochs = 40 comparison runs, 4,000 epochs, and 400,000 optimizer steps. A separate seed-0 baseline replay supplies an unlogged diagnostic for Figure 2; it does not enter the comparison averages.", "",
        "## What the experiment establishes", "",
        f"Ordinary GOPT reaches phone PCC {results['gopt']['phone_pcc']['mean']:.4f} and utterance-total PCC {results['gopt']['utterance_total_pcc']['mean']:.4f}. SB_num improves our stress and completeness means. SB_rank improves completeness but does not improve stress under our fixed rank-normalization interpretation. The lookup ablation is reported separately below. Beta 0.9 gives the highest mean stress and completeness PCC among the five tested beta settings; this is a descriptive test-set comparison, not new hyperparameter tuning.", "",
        "## Coverage", "", "| Paper item | Replication artifact | Convention / limitation |", "| --- | --- | --- |",
        "| Table 1: GOPT, SB_num, SB_rank | Tables below; complete-results.csv | Five fixed seeds; epoch 100 |",
        "| Table 2: human-target versus predicted-score lookup | Full ten-metric comparison below | Same beta, counts, seeds, and model |",
        "| Figure 1: label distributions | Figure 1 below | Training data; word targets counted at phone positions |",
        "| Figure 2: baseline utterance MSE/PCC trajectories | Figure 2 below | Additional diagnostic replay of seed 0 |",
        "| Figure 3: stress/completeness trajectories | Figure 3 below | Mean +/- run standard deviation over all five seeds |",
        "| Figure 4: beta sweep | Figure 4 and beta table | All five beta settings, five seeds each |",
        "| Table 3: mean phone weighting factors | Weight table below | Recalculated, but published numerical values do not match |",
        "| Figure 5: score distributions | Figure 5; qualitative-results.json | Prespecified seed 0, all-seed statistics retained |", "",
        "The historical LSTM and original Gong et al. comparison rows quoted in Table 1 were not independently retrained. No upstream acoustic-model training, raw-audio feature regeneration, or Read2Hear extension is included. This is completion of the agreed GOPT loss experiments and corresponding analyses, not a claim that every historical comparison system was recreated.", "",
        "## Protocol and data", "",
        "Original SpeechOcean762 split: 2,500 training recordings from 125 speakers and 2,500 test recordings from 125 different speakers. Test targets contain 47,369 valid phones and 15,967 words. Training word targets are repeated at their phoneme positions, including during count construction. Word and utterance scores are divided by five; all heads use the 0-2 target scale. The released LibriSpeech GoP features and expected phoneme IDs are reused.", "",
        "Independent functional GOPT: 26,577 parameters, width 24, depth 3, one attention head. Adam: initial learning rate 0.001, betas (0.95, 0.999), weight decay 5e-7, batch 25, released warm-up/decay schedule. Seeds 0-4; 100 epochs; final-epoch reporting; population standard deviation (ddof=0). Test evaluation does not update weights. Best-MSE checkpoints are preserved separately and are not substituted for the final models.", "",
        "Environment: RTX 3050 Laptop GPU (4 GB), Python 3.13.1, PyTorch 2.6.0+cu126, NumPy 2.2.3, SciPy 1.17.1; float32, TF32 disabled. Figures use Matplotlib 3.10.0. Published results below come from [the original paper, Tables 1-3](https://www.isca-archive.org/interspeech_2023/do23b_interspeech.pdf). Published precision is three decimals; a reported standard deviation of 0.000 is rounded, not evidence of exactly zero variability. Dataset: [SpeechOcean762, CC BY 4.0](https://www.openslr.org/101).", ""]
    for condition, title in (("gopt", "GOPT"), ("sb_num", "GOPT + SB_num"), ("sb_rank", "GOPT + SB_rank"), ("ground_truth_beta_0.9", "Table 2: Ground-truth lookup")):
        lines += [f"## {title}", "", "| Metric | Published mean +/- std | Our mean +/- std | Mean difference |", "| --- | ---: | ---: | ---: |"]
        for metric, label in METRICS.items():
            ours, paper = results[condition][metric], published["conditions"][condition][metric]
            lines.append(f"| {label} | {format_result(paper, 3)} | {format_result(ours)} | {ours['mean'] - paper['mean']:+.4f} |")
        lines += [""]
    lines += ["## Main gains and lookup ablation", "", "PCC changes are absolute differences between five-seed means. Positive means an increase; these are not percentage relative improvements or significance tests.", "",
              "| Comparison | Metric | Published change | Our change |", "| --- | --- | ---: | ---: |"]
    for condition, baseline in (("sb_num", "gopt"), ("sb_rank", "gopt"), ("sb_num", "ground_truth_beta_0.9")):
        for metric in ("word_stress_pcc", "utterance_completeness_pcc"):
            paper = published["conditions"][condition][metric]["mean"] - published["conditions"][baseline][metric]["mean"]
            ours = results[condition][metric]["mean"] - results[baseline][metric]["mean"]
            lines.append(f"| {condition} minus {baseline} | {METRICS[metric]} | {paper:+.4f} | {ours:+.4f} |")
    lookup_changes = {metric: results["sb_num"][metric]["mean"] - results["ground_truth_beta_0.9"][metric]["mean"]
                      for metric in ("word_stress_pcc", "utterance_completeness_pcc")}
    lines += ["", f"Predicted minus human-target lookup: stress {lookup_changes['word_stress_pcc']:+.4f}, completeness {lookup_changes['utterance_completeness_pcc']:+.4f}. The published direction is {'reproduced for both aspects' if all(value > 0 for value in lookup_changes.values()) else 'not reproduced for both aspects'}. This is descriptive, not a significance test. Original random seeds are unknown, software/hardware differ, and completeness has only 15 non-perfect test recordings. A matching direction is weaker evidence than matching effect size.", "",
              "## Beta sweep", "", "| Beta | Phone PCC | Stress PCC | Completeness PCC | Utterance-total PCC |", "| --- | ---: | ---: | ---: | ---: |"]
    for beta in BETAS:
        condition = "sb_num" if beta == 0.9 else f"predicted_beta_{beta}"
        values = [format_result(results[condition][metric]) for metric in ("phone_pcc", "word_stress_pcc", "utterance_completeness_pcc", "utterance_total_pcc")]
        lines.append(f"| {beta} | " + " | ".join(values) + " |")
    lines += ["", "The two larger beta settings degrade the highlighted aspects and overall scoring, in line with the published qualitative trend. Beta 0.9 is not asserted to maximize every metric. The paper does not tabulate exact numerical Figure 4 coordinates, so we compare the trend and export our exact values rather than invent published points.", "",
              "## Table 3: mean weighting-factor calculation", "", "| Beta | Published average | Our average over 11 phone bins | Difference |", "| --- | ---: | ---: | ---: |"]
    for row in weights:
        lines.append(f"| {row['beta']} | {row['published']:.3f} | {row['ours']:.6f} | {row['ours'] - row['published']:+.6f} |")
    lines += ["", "**This numerical table is not reproduced.** We apply the released weighting formula to the saved phone count table and take an unweighted arithmetic mean over its 11 entries. All entries have nonzero counts. The frequency vector and every weight are exported in weight-scale-table.json. No alternative count definition or undocumented rescaling was selected to force agreement. The available paper/code does not resolve this discrepancy; it is separate from the SB_rank normalization ambiguity.", "",
              "## Figures", "",
              "These are new plots of our data/results, not copied paper images. PNG previews and vector SVGs are available in figures/. Plotting choices do not affect numerical evaluation.", "",
              "### Figure 1: training-label distribution", "", "![Training-label distributions](figures/figure1-label-distributions.png)", "",
              "Eight panels show the five utterance and three word aspects. Word labels are shown at stored phoneme positions, consistent with the large word-count scale in the paper. Plot histograms use centered width-0.2 display bins; this visual grouping is not the loss lookup operation. Training completeness is 10/10 for 2,490 of 2,500 recordings.", "",
              "### Figure 2: baseline MSE versus PCC", "", "![Baseline diagnostics](figures/figure2-baseline-learning.png)", "",
              "The original logs omitted per-epoch utterance MSE. We replayed GOPT seed 0 for 100 epochs with identical settings and added MSE logging using predictions already computed during evaluation. This auxiliary run is excluded from all five-seed means. No favorable seed or epoch was selected.", "",
              f"Maximum absolute final-prediction differences between the replay and original seed 0: `{json.dumps(replay_difference)}`. The new MSE columns are diagnostic only.", "",
              "### Figure 3: training trajectories", "", "![Method learning curves](figures/figure3-method-learning.png)", "",
              "Each line uses all five runs; shading is one across-run population standard deviation, not a confidence interval. Unlike an unspecified single curve, this convention exposes run variability.", "",
              "### Figure 4: beta sensitivity", "", "![Beta sweep](figures/figure4-beta-sweep.png)", "",
              "Lines show all nine final PCC means. Beta values are categorically spaced, matching the experimental settings rather than suggesting a continuous fitted function.", "",
              "### Figure 5: predicted versus human score distributions", "", "![Score distributions](figures/figure5-score-distributions.png)", "",
              "Seed 0 was fixed before plotting; it is not the best run. Word stress is pooled once per word using the same evaluation function as the metrics. Gaussian KDE, a mean line, and a one-standard-deviation band are used. Common x-ranges within each row retain the low-score tail; KDE can extend beyond valid target support and is visualization only. Human labels are plotted once, rather than duplicated across seeds.", "",
              "| Aspect | Condition | Seed-0 minimum | Human target at that minimum | Seed-0 maximum | Standard deviation |", "| --- | --- | ---: | ---: | ---: | ---: |"]
    for row in distributions:
        if row["seed"] == 0:
            lines.append(f"| {row['aspect']} | {row['condition']} | {row['minimum']:.4f} | {row['human_target_at_predicted_minimum']:.2f} | {row['maximum']:.4f} | {row['std']:.4f} |")
    lines += ["", "Full ranges/means/stds for all five seeds and both methods are in qualitative-results.json. Minimum values are measured here, not expected to reproduce the paper's particular examples. The following table includes every human-zero completeness test recording for the fixed displayed seed:", "",
              "| Recording ID | Human completeness | GOPT prediction | SB_num prediction |", "| --- | ---: | ---: | ---: |"]
    example_ids = sorted({row["recording_id"] for row in zero_examples})
    for uid in example_ids:
        values = {}
        for row in zero_examples:
            if row["recording_id"] == uid and row["seed"] == 0:
                values[row["condition"]] = row["prediction"]
        lines.append(f"| {uid} | 0 | {values['gopt']:.4f} | {values['sb_num']:.4f} |")
    broadening = {}
    for aspect in ("stress", "completeness"):
        changes = []
        for seed in range(5):
            standard = next(r for r in distributions if r["condition"] == "gopt" and r["seed"] == seed and r["aspect"] == aspect)
            balanced = next(r for r in distributions if r["condition"] == "sb_num" and r["seed"] == seed and r["aspect"] == aspect)
            changes.append(balanced["std"] - standard["std"])
        broadening[aspect] = sum(change > 0 for change in changes)
        lines += ["", f"For {aspect}, SB_num has a wider score standard deviation in {broadening[aspect]}/5 paired seeds. A wider distribution alone does not establish more accurate predictions."]
    lines += ["", f"The distribution-broadening interpretation is not consistent across our seeds: stress broadens in {broadening['stress']}/5 seeds and completeness in {broadening['completeness']}/5 under the standard-deviation measure. Consult the minima and their aligned human targets above as well. These observations can coexist with improved PCC because PCC does not directly measure the prediction range or absolute calibration."]
    lines += ["", "## Verification", "",
              f"All {audit['completed_runs']} comparison runs passed: 100 consecutive epochs, 10,000 optimizer steps, 2,500 ordered official test IDs, exact saved target matches, finite predictions/checkpoints, and identical count tables. Every checkpoint has 26,577 parameters.", "",
              f"All {audit['metric_count']} final metrics were recalculated from saved predictions and compared with unchanged copies of the downloaded metric functions. Maximum absolute difference: **{audit['metric_max_difference']:.12g}**. Reference functions were checked against the original source definitions. All eight conditions contain exactly seeds 0-4. Original source repositories have no tracked modifications. Details, code hashes, and prediction hashes: verification.json.", "",
              "The shared word-pooling loop was extracted into a named function for plotting; all re-scored metrics still match. Training math was unchanged for the replay, apart from adding a diagnostic calculated after the existing inference pass. These checks establish internal correspondence, not equality with unavailable historical runs.", "",
              "## Deviations and unresolved details", "",
              "1. **SB_rank:** no training implementation is released. We fixed ascending counts, average ties, all 11 bins, and division by maximum rank per aspect before the pilot. Exact author correspondence cannot be established; the failed stress-gain reproduction remains conditional on that interpretation.",
              "2. **Count-table overwrite:** the release counts distinct target values and writes frequencies into bins instead of summing collisions. Completeness targets 1.72 and 1.78 map to bin 8 with counts 4 and 2. Our sorted sequential writes deterministically keep 2. Every condition uses this same rule.",
              "3. **Ground-truth lookup correction:** the first five runs reused prediction-style floating floor division. Exact human boundary scores then selected adjacent bins (for example float32 floor-division of 2.0 by 0.2 gives 9), leaving 48,744 word-target entries pointing to empty bins. Those five runs are superseded and excluded. The final ablation uses division followed by integer conversion, matching the operation that inserted human labels into the count table. All valid human targets select occupied bins on CPU and CUDA. Loss/gradient checks and a new three-epoch pilot passed before five replacement runs. No weight normalization was introduced.",
              "4. **Historical environment and seeds:** authors used Python 3.8/PyTorch 1.13.1 and an RTX A5000; our versions/hardware differ. Their numerical seeds are not supplied. We use explicit seeds 0-4. Mean/std are descriptive, not a significance or equivalence test.",
              "5. **Plotting conventions:** Figure 1 split/counting unit, five-seed Figure 3 averages, fixed seed 0 for Figures 2/5, KDE bandwidth defaults, and full-range axes are stated above because exact plotting scripts and run choices are not released. Curves/densities are not expected to be pixel-identical.",
              "6. **Table 3 mismatch:** the published average weighting factors do not follow from our saved released-code phone count table under the stated 11-bin arithmetic mean. This remains unresolved and is reported without changing training.",
              "7. **Scope:** source-provided GoP features are reused; no upstream ASR retraining or raw-audio extraction. Quoted historical LSTM/Gong rows and Read2Hear fusion were not independently run.", "",
              "The original prediction-based SB_num arithmetic is unchanged, including floating-point boundary effects: nominal intervals in explanatory diagrams are mathematical ideals, while executable floor division at exact boundaries follows the released code. No learned weight parameters or gradients through bin selection were added.", "",
              "## Measured compute", "", "| Condition | Five-run training + evaluation minutes |", "| --- | ---: |"]
    total = 0
    for condition, folder in folders.items():
        seconds = sum(read_json(folder / f"seed-{seed}/summary.json")["total_epoch_seconds"] for seed in range(5))
        total += seconds
        lines.append(f"| {condition} | {seconds / 60:.2f} |")
    replay = read_json(PROJECT / "Replication/runs/figure2-replay/gopt/seed-0/summary.json")["total_epoch_seconds"]
    superseded_folder = PROJECT / "Replication/runs/ablations/ground_truth_beta_0.9"
    superseded = 0
    superseded_count = 0
    if (superseded_folder / "SUPERSEDED.md").exists():
        superseded_count = 5
        superseded = sum(read_json(superseded_folder / f"sb_num_no_pred/seed-{seed}/summary.json")["total_epoch_seconds"] for seed in range(5))
    lines += ["", f"Canonical comparison runs: **{total / 60:.2f} minutes**; diagnostic replay: **{replay / 60:.2f} minutes**; {superseded_count} superseded target-lookup runs: **{superseded / 60:.2f} minutes**. Forty canonical runs plus {superseded_count} retained superseded runs plus one replay were completed. These are sums of measured epoch training/evaluation times, excluding downloads, setup, final compression, audits, pilots, and plotting.", "",
              "## Seven-minute presentation path", "",
              "| Time | Explain / show |", "| --- | --- |", "| 0:00-1:00 | Task, dataset, and the extreme stress/completeness imbalance |",
              "| 1:00-2:00 | GoP features + expected phones -> shared GOPT -> nine score types |",
              "| 2:00-3:15 | One aspect-specific frequency lookup example; weighted squared error |",
              "| 3:15-5:15 | GOPT versus SB_num main results; SB_rank limitation stated briefly |",
              "| 5:15-6:15 | One ablation takeaway: beta 0.9; higher beta degrades results |",
              "| 6:15-7:00 | What reproduced, what did not, and replication boundaries |", "",
              "Keep full tables, lookup ablation, learning curves, distribution plots, and the Table 3 discrepancy as backup material. Do not claim exact replication of every published number.", "",
              "## Reproduce these artifacts", "", "From the project root in PowerShell:", "", "```powershell",
              "# Only needed if the separate diagnostic replay is absent; refuses overwriting.",
              "& './Internal/envs/gopt-pilot/Scripts/python.exe' -u './Replication/code/train.py' --figure2",
              "# Corrected human-target lookup; run only if its output root is absent.",
              "& './Internal/envs/gopt-pilot/Scripts/python.exe' -u './Replication/code/ablations.py' --ground-truth-only",
              "# Verify all original comparison runs with static reference calculations.",
              "& './Internal/envs/gopt-pilot/Scripts/python.exe' -u './Internal/reports/audit_complete_replication.py'",
              "# Recreate every table and plot from completed runs.",
              "& './Internal/envs/gopt-pilot/Scripts/python.exe' './Replication/code/report_results.py'", "```", "",
              "The reporting command reads settings, epoch CSVs, final ID-linked predictions, count tables, published-results.json, and verification.json. It recalculates final metrics, summarizes five seeds, pools word predictions, computes weight scales, and writes this report, figures, CSV/JSON tables, and qualitative statistics. It does not train or choose checkpoints. Internal verification scripts remain outside the commit scope; the public numerical verification record is preserved.", "",
              "Sources: [paper](https://www.isca-archive.org/interspeech_2023/do23b_interspeech.pdf), [SB_loss_PA](https://github.com/doheejin/SB_loss_PA), [GOPT](https://github.com/YuanGongND/gopt). Pinned revisions and independent source/prediction hashes are in verification.json. The earlier main-experiment report is retained as full-replication-results.md."]
    (REPORTS / "complete-replication-report.md").write_text("\n".join(lines) + "\n")


def main():
    """Rebuild the complete record from completed experiments and the audit."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    folders = condition_folders()
    published = read_json(REPORTS / "published-results.json")
    results = summarize_runs(folders)
    plot_label_distribution()
    replay_difference = plot_baseline_learning_curve()
    plot_method_learning_curves(folders)
    plot_beta_sweep(results)
    distributions, zero_examples = plot_distributions(folders)
    weights = weight_scale_table(folders, published)
    write_report(results, folders, published, weights, distributions, zero_examples, replay_difference)
    print(json.dumps({"report": str(REPORTS / "complete-replication-report.md"),
                      "conditions": len(results), "figures": 5, "replay_difference": replay_difference}, indent=2))


if __name__ == "__main__":
    main()
