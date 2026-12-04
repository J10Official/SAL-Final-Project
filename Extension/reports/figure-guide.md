# Paper figures and Gaussian-extension figures

## Original paper: reproduction coverage

All five figures have been recreated using our dataset and measured runs. These are independent plots of our results, rather than copied paper images or a claim that every published curve matches. The full numerical/qualitative comparison is in the [replication report](../../Replication/reports/complete-replication-report.md).

| Paper figure | Our figure | What it shows and how it was produced |
| --- | --- | --- |
| 1 | [Training-label histograms](../../Replication/reports/figures/figure1-label-distributions.png) | Utterance and word score imbalance. Scores are shown on the normalized 0-2 scale; training word targets are counted at phoneme positions. |
| 2 | [GOPT MSE/PCC trajectories](../../Replication/reports/figures/figure2-baseline-learning.png) | Per-aspect utterance MSE and PCC. The dedicated seed-0 replay produced exactly the same final predictions as the original run. |
| 3 | [GOPT/SB_num/SB_rank learning curves](../../Replication/reports/figures/figure3-method-learning.png) | Stress and completeness PCC; five-seed means with population-SD bands. These are our measured trajectories, including differences from the published trends. |
| 4 | [Beta sweep](../../Replication/reports/figures/figure4-beta-sweep.png) | All nine PCC means across the five beta settings. Each setting has five full runs. |
| 5 | [Predicted and human score distributions](../../Replication/reports/figures/figure5-score-distributions.png) | Fixed seed 0, GOPT/SB_num/human targets, stress and completeness. Vertical lines show score means and shaded bands show score SDs. The published distribution-broadening claim was not consistently reproduced. |

The attached Table 3 is separate from the five figures. Its average weighting factors were recalculated, but the published numerical values did not match. See the replication report for that unresolved discrepancy. SVG copies exist alongside all five PNGs.

## Gaussian extension: hyperparameter figures

These plots use the complete 20-combination development grid: sigma 0.5, 0.75, 1, 1.25 and 1.5; windows 3, 5, 7 and 11. Every cell is epoch 100, seed 0, with the same 2,000/500 speaker-disjoint training/validation split. They are validation results, not official-test scores.

| Figure | Purpose |
| --- | --- |
| [Compact grid heatmap](figures/gaussian-grid.png) | The existing presentation overview: descriptive mean of nine PCCs and word-stress PCC. |
| [Sigma sensitivity curves](figures/gaussian-sigma-sweep.png) | The counterpart to the paper's beta plot: one panel per metric, sigma on the x-axis, one curve per fixed window. Dashed lines show the same-split unsmoothed control. All ten metrics are included. |
| [All-metric grid heatmaps](figures/gaussian-grid-all-metrics.png) | The full two-parameter surface for each of the ten metrics. Yellow means better; phone MSE reverses the color direction. Each panel has its own color scale. |

Connecting the measured sigma points is a visual aid, not an interpolated estimate or evidence of a monotonic response. The grid is a single-seed search; there are no invented uncertainty bands. Completeness has only two non-perfect validation recordings.

## Gaussian extension: final official-test figures

These plots use all 2,500 training recordings, the 2,500 official test recordings and seeds 0-4. Both selected configurations are compared with the existing SB_num baseline.

| Figure | Purpose |
| --- | --- |
| [Learning curves](figures/gaussian-learning-curves.png) | The counterpart to paper Figure 3, expanded to all ten logged metrics: phone MSE and nine PCCs. Lines are five-seed means; bands are population SDs across runs at each epoch, not confidence intervals. |
| [Score distributions](figures/gaussian-score-distributions.png) | The counterpart to paper Figure 5: SB_num, both Gaussian settings and human targets, for stress and completeness. Seed 0 is fixed for display; all-five-seed distribution summaries are saved separately. |
| [Final metric changes](figures/gaussian-official-test.png) | Mean paired PCC changes relative to SB_num, with paired-seed SDs, plus phone MSE means/SDs. |

The extension epoch logs contain phone MSE and nine PCCs, not the five utterance-aspect MSE histories. Those additional MSE trajectories cannot be reconstructed from final-only predictions/checkpoints; no training was repeated to produce them. The original GOPT Figure 2 reproduction already contains those utterance MSE trajectories through its separately logged replay.

For the score-distribution plot, word predictions are pooled once per word. Targets/IDs are aligned across systems; human labels are shown once. The score band describes variation among predicted scores within seed 0, unlike the across-seed bands in the learning curves. KDE is a density visualization, not new data, and can extend beyond valid score support. Common full x-ranges within each row retain the rare low-score targets. Numerical summaries for all seeds are in [gaussian-distribution-statistics.json](gaussian-distribution-statistics.json).

## Presentation use and regeneration

For a seven-minute presentation, the compact grid heatmap and final official-test metric-change chart give the main extension story. The per-metric sensitivity plots, learning curves and distributions are useful backup figures. They show the measured mixed outcome: phone scores improve, while word-stress PCC decreases in every official-test seed. The [official-test report](gaussian-official-test-results.md) contains all metrics and their variation.

Every extension figure has PNG and SVG copies under `figures/`. The four additional diagnostic figure pairs are generated by `Extension/code/plot_results.py` from saved grid metrics, epoch CSVs and final prediction archives. It rechecks grid metrics against saved predictions, verifies final log values against summaries, and checks target/recording alignment for displayed distributions. It does not train models or change saved experiments.

```powershell
& './Internal/envs/gopt-pilot/Scripts/python.exe' './Extension/code/plot_results.py'
```
