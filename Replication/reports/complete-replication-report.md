# Complete replication record: Score-balanced Loss for Multi-aspect Pronunciation Assessment

Completed 04 December 2026. This record covers the GOPT-based loss study: 8 conditions x 5 seeds x 100 epochs = 40 comparison runs, 4,000 epochs, and 400,000 optimizer steps. A separate seed-0 baseline replay supplies an unlogged diagnostic for Figure 2; it does not enter the comparison averages.

## What the experiment establishes

Ordinary GOPT reaches phone PCC 0.6093 and utterance-total PCC 0.7390. SB_num improves our stress and completeness means. SB_rank improves completeness but does not improve stress under our fixed rank-normalization interpretation. The lookup ablation is reported separately below. Beta 0.9 gives the highest mean stress and completeness PCC among the five tested beta settings; this is a descriptive test-set comparison, not new hyperparameter tuning.

## Coverage

| Paper item | Replication artifact | Convention / limitation |
| --- | --- | --- |
| Table 1: GOPT, SB_num, SB_rank | Tables below; complete-results.csv | Five fixed seeds; epoch 100 |
| Table 2: human-target versus predicted-score lookup | Full ten-metric comparison below | Same beta, counts, seeds, and model |
| Figure 1: label distributions | Figure 1 below | Training data; word targets counted at phone positions |
| Figure 2: baseline utterance MSE/PCC trajectories | Figure 2 below | Additional diagnostic replay of seed 0 |
| Figure 3: stress/completeness trajectories | Figure 3 below | Mean +/- run standard deviation over all five seeds |
| Figure 4: beta sweep | Figure 4 and beta table | All five beta settings, five seeds each |
| Table 3: mean phone weighting factors | Weight table below | Recalculated, but published numerical values do not match |
| Figure 5: score distributions | Figure 5; qualitative-results.json | Prespecified seed 0, all-seed statistics retained |

The historical LSTM and original Gong et al. comparison rows quoted in Table 1 were not independently retrained. No upstream acoustic-model training, raw-audio feature regeneration, or Read2Hear extension is included. This is completion of the agreed GOPT loss experiments and corresponding analyses, not a claim that every historical comparison system was recreated.

## Protocol and data

Original SpeechOcean762 split: 2,500 training recordings from 125 speakers and 2,500 test recordings from 125 different speakers. Test targets contain 47,369 valid phones and 15,967 words. Training word targets are repeated at their phoneme positions, including during count construction. Word and utterance scores are divided by five; all heads use the 0-2 target scale. The released LibriSpeech GoP features and expected phoneme IDs are reused.

Independent functional GOPT: 26,577 parameters, width 24, depth 3, one attention head. Adam: initial learning rate 0.001, betas (0.95, 0.999), weight decay 5e-7, batch 25, released warm-up/decay schedule. Seeds 0-4; 100 epochs; final-epoch reporting; population standard deviation (ddof=0). Test evaluation does not update weights. Best-MSE checkpoints are preserved separately and are not substituted for the final models.

Environment: RTX 3050 Laptop GPU (4 GB), Python 3.13.1, PyTorch 2.6.0+cu126, NumPy 2.2.3, SciPy 1.17.1; float32, TF32 disabled. Figures use Matplotlib 3.10.0. Published results below come from [the original paper, Tables 1-3](https://www.isca-archive.org/interspeech_2023/do23b_interspeech.pdf). Published precision is three decimals; a reported standard deviation of 0.000 is rounded, not evidence of exactly zero variability. Dataset: [SpeechOcean762, CC BY 4.0](https://www.openslr.org/101).

## GOPT

| Metric | Published mean +/- std | Our mean +/- std | Mean difference |
| --- | ---: | ---: | ---: |
| Phone accuracy MSE | 0.086 +/- 0.001 | 0.0860 +/- 0.0016 | +0.0000 |
| Phone accuracy PCC | 0.609 +/- 0.003 | 0.6093 +/- 0.0072 | +0.0003 |
| Word accuracy PCC | 0.526 +/- 0.004 | 0.5275 +/- 0.0065 | +0.0015 |
| Word stress PCC | 0.272 +/- 0.048 | 0.3136 +/- 0.0287 | +0.0416 |
| Word total PCC | 0.543 +/- 0.005 | 0.5456 +/- 0.0077 | +0.0026 |
| Utterance accuracy PCC | 0.717 +/- 0.006 | 0.7124 +/- 0.0051 | -0.0046 |
| Utterance completeness PCC | 0.134 +/- 0.197 | 0.1507 +/- 0.1537 | +0.0167 |
| Utterance fluency PCC | 0.755 +/- 0.006 | 0.7598 +/- 0.0037 | +0.0048 |
| Utterance prosody PCC | 0.756 +/- 0.003 | 0.7563 +/- 0.0053 | +0.0003 |
| Utterance total PCC | 0.739 +/- 0.004 | 0.7390 +/- 0.0071 | -0.0000 |

## GOPT + SB_num

| Metric | Published mean +/- std | Our mean +/- std | Mean difference |
| --- | ---: | ---: | ---: |
| Phone accuracy MSE | 0.086 +/- 0.001 | 0.0857 +/- 0.0007 | -0.0003 |
| Phone accuracy PCC | 0.605 +/- 0.006 | 0.6087 +/- 0.0040 | +0.0037 |
| Word accuracy PCC | 0.531 +/- 0.005 | 0.5310 +/- 0.0091 | +0.0000 |
| Word stress PCC | 0.386 +/- 0.015 | 0.3825 +/- 0.0187 | -0.0035 |
| Word total PCC | 0.547 +/- 0.005 | 0.5441 +/- 0.0076 | -0.0029 |
| Utterance accuracy PCC | 0.722 +/- 0.004 | 0.7211 +/- 0.0044 | -0.0009 |
| Utterance completeness PCC | 0.427 +/- 0.101 | 0.3266 +/- 0.0562 | -0.1004 |
| Utterance fluency PCC | 0.750 +/- 0.013 | 0.7573 +/- 0.0041 | +0.0073 |
| Utterance prosody PCC | 0.752 +/- 0.007 | 0.7552 +/- 0.0029 | +0.0032 |
| Utterance total PCC | 0.747 +/- 0.002 | 0.7452 +/- 0.0030 | -0.0018 |

## GOPT + SB_rank

| Metric | Published mean +/- std | Our mean +/- std | Mean difference |
| --- | ---: | ---: | ---: |
| Phone accuracy MSE | 0.086 +/- 0.001 | 0.0862 +/- 0.0009 | +0.0002 |
| Phone accuracy PCC | 0.605 +/- 0.003 | 0.6064 +/- 0.0054 | +0.0014 |
| Word accuracy PCC | 0.529 +/- 0.004 | 0.5309 +/- 0.0063 | +0.0019 |
| Word stress PCC | 0.341 +/- 0.036 | 0.3017 +/- 0.0356 | -0.0393 |
| Word total PCC | 0.544 +/- 0.002 | 0.5464 +/- 0.0048 | +0.0024 |
| Utterance accuracy PCC | 0.717 +/- 0.007 | 0.7162 +/- 0.0039 | -0.0008 |
| Utterance completeness PCC | 0.335 +/- 0.235 | 0.2858 +/- 0.1019 | -0.0492 |
| Utterance fluency PCC | 0.750 +/- 0.005 | 0.7504 +/- 0.0050 | +0.0004 |
| Utterance prosody PCC | 0.745 +/- 0.015 | 0.7503 +/- 0.0040 | +0.0053 |
| Utterance total PCC | 0.743 +/- 0.007 | 0.7384 +/- 0.0057 | -0.0046 |

## Table 2: Ground-truth lookup

| Metric | Published mean +/- std | Our mean +/- std | Mean difference |
| --- | ---: | ---: | ---: |
| Phone accuracy MSE | 0.085 +/- 0.000 | 0.0859 +/- 0.0013 | +0.0009 |
| Phone accuracy PCC | 0.611 +/- 0.002 | 0.6097 +/- 0.0063 | -0.0013 |
| Word accuracy PCC | 0.534 +/- 0.006 | 0.5269 +/- 0.0055 | -0.0071 |
| Word stress PCC | 0.293 +/- 0.031 | 0.3171 +/- 0.0294 | +0.0241 |
| Word total PCC | 0.549 +/- 0.004 | 0.5449 +/- 0.0067 | -0.0041 |
| Utterance accuracy PCC | 0.717 +/- 0.006 | 0.7123 +/- 0.0047 | -0.0047 |
| Utterance completeness PCC | 0.218 +/- 0.097 | 0.2928 +/- 0.0702 | +0.0748 |
| Utterance fluency PCC | 0.760 +/- 0.007 | 0.7616 +/- 0.0026 | +0.0016 |
| Utterance prosody PCC | 0.758 +/- 0.011 | 0.7576 +/- 0.0048 | -0.0004 |
| Utterance total PCC | 0.745 +/- 0.006 | 0.7390 +/- 0.0063 | -0.0060 |

## Main gains and lookup ablation

PCC changes are absolute differences between five-seed means. Positive means an increase; these are not percentage relative improvements or significance tests.

| Comparison | Metric | Published change | Our change |
| --- | --- | ---: | ---: |
| sb_num minus gopt | Word stress PCC | +0.1140 | +0.0689 |
| sb_num minus gopt | Utterance completeness PCC | +0.2930 | +0.1758 |
| sb_rank minus gopt | Word stress PCC | +0.0690 | -0.0119 |
| sb_rank minus gopt | Utterance completeness PCC | +0.2010 | +0.1351 |
| sb_num minus ground_truth_beta_0.9 | Word stress PCC | +0.0930 | +0.0654 |
| sb_num minus ground_truth_beta_0.9 | Utterance completeness PCC | +0.2090 | +0.0337 |

Predicted minus human-target lookup: stress +0.0654, completeness +0.0337. The published direction is reproduced for both aspects. This is descriptive, not a significance test. Original random seeds are unknown, software/hardware differ, and completeness has only 15 non-perfect test recordings. A matching direction is weaker evidence than matching effect size.

## Beta sweep

| Beta | Phone PCC | Stress PCC | Completeness PCC | Utterance-total PCC |
| --- | ---: | ---: | ---: | ---: |
| 0.5 | 0.6104 +/- 0.0032 | 0.3097 +/- 0.0212 | 0.1912 +/- 0.1815 | 0.7400 +/- 0.0076 |
| 0.8 | 0.6115 +/- 0.0036 | 0.3517 +/- 0.0183 | 0.2806 +/- 0.1112 | 0.7425 +/- 0.0055 |
| 0.9 | 0.6087 +/- 0.0040 | 0.3825 +/- 0.0187 | 0.3266 +/- 0.0562 | 0.7452 +/- 0.0030 |
| 0.99 | 0.4996 +/- 0.0476 | 0.3109 +/- 0.0601 | 0.2339 +/- 0.0922 | 0.6731 +/- 0.0932 |
| 0.999 | 0.3451 +/- 0.0502 | 0.1909 +/- 0.0271 | 0.0588 +/- 0.0879 | 0.4629 +/- 0.1868 |

The two larger beta settings degrade the highlighted aspects and overall scoring, in line with the published qualitative trend. Beta 0.9 is not asserted to maximize every metric. The paper does not tabulate exact numerical Figure 4 coordinates, so we compare the trend and export our exact values rather than invent published points.

## Table 3: mean weighting-factor calculation

| Beta | Published average | Our average over 11 phone bins | Difference |
| --- | ---: | ---: | ---: |
| 0.5 | 0.542 | 0.500000 | -0.042000 |
| 0.8 | 0.267 | 0.200001 | -0.066999 |
| 0.9 | 0.175 | 0.100090 | -0.074910 |
| 0.99 | 0.095 | 0.012573 | -0.082427 |
| 0.999 | 0.088 | 0.005129 | -0.082871 |

**This numerical table is not reproduced.** We apply the released weighting formula to the saved phone count table and take an unweighted arithmetic mean over its 11 entries. All entries have nonzero counts. The frequency vector and every weight are exported in weight-scale-table.json. No alternative count definition or undocumented rescaling was selected to force agreement. The available paper/code does not resolve this discrepancy; it is separate from the SB_rank normalization ambiguity.

## Figures

These are new plots of our data/results, not copied paper images. PNG previews and vector SVGs are available in figures/. Plotting choices do not affect numerical evaluation.

### Figure 1: training-label distribution

![Training-label distributions](figures/figure1-label-distributions.png)

Eight panels show the five utterance and three word aspects. Word labels are shown at stored phoneme positions, consistent with the large word-count scale in the paper. Plot histograms use centered width-0.2 display bins; this visual grouping is not the loss lookup operation. Training completeness is 10/10 for 2,490 of 2,500 recordings.

### Figure 2: baseline MSE versus PCC

![Baseline diagnostics](figures/figure2-baseline-learning.png)

The original logs omitted per-epoch utterance MSE. We replayed GOPT seed 0 for 100 epochs with identical settings and added MSE logging using predictions already computed during evaluation. This auxiliary run is excluded from all five-seed means. No favorable seed or epoch was selected.

Maximum absolute final-prediction differences between the replay and original seed 0: `{"phone": 0.0, "word": 0.0, "utterance": 0.0}`. The new MSE columns are diagnostic only.

### Figure 3: training trajectories

![Method learning curves](figures/figure3-method-learning.png)

Each line uses all five runs; shading is one across-run population standard deviation, not a confidence interval. Unlike an unspecified single curve, this convention exposes run variability.

### Figure 4: beta sensitivity

![Beta sweep](figures/figure4-beta-sweep.png)

Lines show all nine final PCC means. Beta values are categorically spaced, matching the experimental settings rather than suggesting a continuous fitted function.

### Figure 5: predicted versus human score distributions

![Score distributions](figures/figure5-score-distributions.png)

Seed 0 was fixed before plotting; it is not the best run. Word stress is pooled once per word using the same evaluation function as the metrics. Gaussian KDE, a mean line, and a one-standard-deviation band are used. Common x-ranges within each row retain the low-score tail; KDE can extend beyond valid target support and is visualization only. Human labels are plotted once, rather than duplicated across seeds.

| Aspect | Condition | Seed-0 minimum | Human target at that minimum | Seed-0 maximum | Standard deviation |
| --- | --- | ---: | ---: | ---: | ---: |
| stress | gopt | 1.6806 | 1.00 | 2.0765 | 0.0301 |
| completeness | gopt | 1.8590 | 0.00 | 2.0742 | 0.0181 |
| stress | sb_num | 1.5427 | 1.00 | 2.0304 | 0.0308 |
| completeness | sb_num | 1.8811 | 0.00 | 2.0441 | 0.0129 |

Full ranges/means/stds for all five seeds and both methods are in qualitative-results.json. Minimum values are measured here, not expected to reproduce the paper's particular examples. The following table includes every human-zero completeness test recording for the fixed displayed seed:

| Recording ID | Human completeness | GOPT prediction | SB_num prediction |
| --- | ---: | ---: | ---: |
| 014040088 | 0 | 1.9234 | 1.9411 |
| 014040089 | 0 | 1.9278 | 1.9241 |
| 014040090 | 0 | 1.8988 | 1.9266 |
| 069020059 | 0 | 1.8590 | 1.8811 |
| 069020075 | 0 | 1.8744 | 1.8988 |

For stress, SB_num has a wider score standard deviation in 2/5 paired seeds. A wider distribution alone does not establish more accurate predictions.

For completeness, SB_num has a wider score standard deviation in 0/5 paired seeds. A wider distribution alone does not establish more accurate predictions.

The distribution-broadening interpretation is not consistent across our seeds: stress broadens in 2/5 seeds and completeness in 0/5 under the standard-deviation measure. Consult the minima and their aligned human targets above as well. These observations can coexist with improved PCC because PCC does not directly measure the prediction range or absolute calibration.

## Verification

All 40 comparison runs passed: 100 consecutive epochs, 10,000 optimizer steps, 2,500 ordered official test IDs, exact saved target matches, finite predictions/checkpoints, and identical count tables. Every checkpoint has 26,577 parameters.

All 400 final metrics were recalculated from saved predictions and compared with unchanged copies of the downloaded metric functions. Maximum absolute difference: **0**. Reference functions were checked against the original source definitions. All eight conditions contain exactly seeds 0-4. Original source repositories have no tracked modifications. Details, code hashes, and prediction hashes: verification.json.

The shared word-pooling loop was extracted into a named function for plotting; all re-scored metrics still match. Training math was unchanged for the replay, apart from adding a diagnostic calculated after the existing inference pass. These checks establish internal correspondence, not equality with unavailable historical runs.

## Deviations and unresolved details

1. **SB_rank:** no training implementation is released. We fixed ascending counts, average ties, all 11 bins, and division by maximum rank per aspect before the pilot. Exact author correspondence cannot be established; the failed stress-gain reproduction remains conditional on that interpretation.
2. **Count-table overwrite:** the release counts distinct target values and writes frequencies into bins instead of summing collisions. Completeness targets 1.72 and 1.78 map to bin 8 with counts 4 and 2. Our sorted sequential writes deterministically keep 2. Every condition uses this same rule.
3. **Ground-truth lookup correction:** the first five runs reused prediction-style floating floor division. Exact human boundary scores then selected adjacent bins (for example float32 floor-division of 2.0 by 0.2 gives 9), leaving 48,744 word-target entries pointing to empty bins. Those five runs are superseded and excluded. The final ablation uses division followed by integer conversion, matching the operation that inserted human labels into the count table. All valid human targets select occupied bins on CPU and CUDA. Loss/gradient checks and a new three-epoch pilot passed before five replacement runs. No weight normalization was introduced.
4. **Historical environment and seeds:** authors used Python 3.8/PyTorch 1.13.1 and an RTX A5000; our versions/hardware differ. Their numerical seeds are not supplied. We use explicit seeds 0-4. Mean/std are descriptive, not a significance or equivalence test.
5. **Plotting conventions:** Figure 1 split/counting unit, five-seed Figure 3 averages, fixed seed 0 for Figures 2/5, KDE bandwidth defaults, and full-range axes are stated above because exact plotting scripts and run choices are not released. Curves/densities are not expected to be pixel-identical.
6. **Table 3 mismatch:** the published average weighting factors do not follow from our saved released-code phone count table under the stated 11-bin arithmetic mean. This remains unresolved and is reported without changing training.
7. **Scope:** source-provided GoP features are reused; no upstream ASR retraining or raw-audio extraction. Quoted historical LSTM/Gong rows and Read2Hear fusion were not independently run.

The original prediction-based SB_num arithmetic is unchanged, including floating-point boundary effects: nominal intervals in explanatory diagrams are mathematical ideals, while executable floor division at exact boundaries follows the released code. No learned weight parameters or gradients through bin selection were added.

## Measured compute

| Condition | Five-run training + evaluation minutes |
| --- | ---: |
| gopt | 20.10 |
| sb_num | 30.81 |
| sb_rank | 36.74 |
| ground_truth_beta_0.9 | 18.11 |
| predicted_beta_0.5 | 17.06 |
| predicted_beta_0.8 | 16.68 |
| predicted_beta_0.99 | 16.78 |
| predicted_beta_0.999 | 16.79 |

Canonical comparison runs: **173.08 minutes**; diagnostic replay: **3.51 minutes**; 5 superseded target-lookup runs: **18.75 minutes**. Forty canonical runs plus 5 retained superseded runs plus one replay were completed. These are sums of measured epoch training/evaluation times, excluding downloads, setup, final compression, audits, pilots, and plotting.

## Seven-minute presentation path

| Time | Explain / show |
| --- | --- |
| 0:00-1:00 | Task, dataset, and the extreme stress/completeness imbalance |
| 1:00-2:00 | GoP features + expected phones -> shared GOPT -> nine score types |
| 2:00-3:15 | One aspect-specific frequency lookup example; weighted squared error |
| 3:15-5:15 | GOPT versus SB_num main results; SB_rank limitation stated briefly |
| 5:15-6:15 | One ablation takeaway: beta 0.9; higher beta degrades results |
| 6:15-7:00 | What reproduced, what did not, and replication boundaries |

Keep full tables, lookup ablation, learning curves, distribution plots, and the Table 3 discrepancy as backup material. Do not claim exact replication of every published number.

## Reproduce these artifacts

From the project root in PowerShell:

```powershell
# Only needed if the separate diagnostic replay is absent; refuses overwriting.
& './Internal/envs/gopt-pilot/Scripts/python.exe' -u './Replication/code/train.py' --figure2
# Corrected human-target lookup; run only if its output root is absent.
& './Internal/envs/gopt-pilot/Scripts/python.exe' -u './Replication/code/ablations.py' --ground-truth-only
# Verify all original comparison runs with static reference calculations.
& './Internal/envs/gopt-pilot/Scripts/python.exe' -u './Internal/reports/audit_complete_replication.py'
# Recreate every table and plot from completed runs.
& './Internal/envs/gopt-pilot/Scripts/python.exe' './Replication/code/report_results.py'
```

The reporting command reads settings, epoch CSVs, final ID-linked predictions, count tables, published-results.json, and verification.json. It recalculates final metrics, summarizes five seeds, pools word predictions, computes weight scales, and writes this report, figures, CSV/JSON tables, and qualitative statistics. It does not train or choose checkpoints. Internal verification scripts remain outside the commit scope; the public numerical verification record is preserved.

Sources: [paper](https://www.isca-archive.org/interspeech_2023/do23b_interspeech.pdf), [SB_loss_PA](https://github.com/doheejin/SB_loss_PA), [GOPT](https://github.com/YuanGongND/gopt). Pinned revisions and independent source/prediction hashes are in verification.json. The earlier main-experiment report is retained as full-replication-results.md.
