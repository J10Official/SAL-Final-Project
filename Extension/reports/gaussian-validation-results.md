# Gaussian count-smoothing development experiment

All 9 conditions: 100 epochs, seed 0; 2,000 training / 500 speaker-disjoint validation recordings. No official test data were loaded.

| Sigma | Stress PCC | Completeness PCC | Phone PCC | Utterance-total PCC | Minutes |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 (unsmoothed) | 0.2619 | 0.1460 | 0.5896 | 0.8074 | 2.62 |
| 0.25 | 0.2513 | 0.1448 | 0.5902 | 0.8075 | 2.86 |
| 0.5 | 0.2603 | 0.1483 | 0.5971 | 0.8114 | 5.64 |
| 0.75 | 0.2645 | 0.1555 | 0.6001 | 0.8126 | 4.66 |
| 1.0 | 0.2649 | 0.1499 | 0.6008 | 0.8128 | 5.08 |
| 1.25 | 0.2596 | 0.1239 | 0.6010 | 0.8172 | 3.85 |
| 1.5 | 0.2525 | 0.1738 | 0.6047 | 0.8175 | 2.64 |
| 1.75 | 0.2435 | 0.1593 | 0.6030 | 0.8156 | 2.65 |
| 2.0 | 0.2374 | 0.1636 | 0.6024 | 0.8152 | 3.50 |

Selected by final-epoch validation word-stress PCC: **sigma-1**. Ties favour the smaller bandwidth. The control is eligible to win.

Measured training/evaluation time: 33.49 minutes.

## Interpretation and deviations

These are validation results, not comparable to the published official-test numbers. The existing full-data baseline cannot replace the reduced-data validation control. One seed provides a bandwidth sensitivity experiment, not evidence of improvement across random seeds.

The extension smooths the existing count tables independently per aspect with an 11-position, sum-normalized Gaussian and half-sample reflection. Effective counts are floored at one. The unsmoothed control preserves the original empty-bin fallback. Beta remains 0.9. Prediction-bin lookup, count construction (including repeated word targets and overwrite behavior), architecture, optimizer, padding and metrics are unchanged. No weight normalization is introduced.

The speaker-held-out development split, count smoothing and count floor are extension choices. A selected model has not yet been retrained on all official training examples or evaluated on the official test split.

Validation label summary: `{"words": 3263, "nonperfect_stress_words": 49, "nonperfect_completeness_recordings": 2}`.

## Sequential refinement

The initial grid contained sigma 0 (control), 0.25, 0.5, 0.75, 1 and 2. After reviewing those validation results, the requested intermediate values 1.25, 1.5 and 1.75 were added. All three use the identical split, seed, kernel width, count floor and 100-epoch schedule. The selection metric remains validation word-stress PCC. This is an adaptive validation search; no official-test results informed it. The initial and refinement status files retain their separate records.

## All ten metrics across every bandwidth


The selection metric remains word-stress PCC. The following tables report all aspects; different per-metric peaks do not constitute one jointly achievable model.

| Metric | 0.0 | 0.25 | 0.5 | 0.75 | 1.0 | 1.25 | 1.5 | 1.75 | 2.0 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Phone MSE (lower is better) | 0.1454 | 0.1453 | 0.1434 | 0.1428 | 0.1428 | 0.1428 | **0.1422** | 0.1428 | 0.1433 |
| Phone accuracy PCC | 0.5896 | 0.5902 | 0.5971 | 0.6001 | 0.6008 | 0.6010 | **0.6047** | 0.6030 | 0.6024 |
| Word accuracy PCC | 0.5484 | 0.5465 | 0.5410 | 0.5430 | 0.5440 | 0.5394 | 0.5452 | 0.5480 | **0.5504** |
| Word stress PCC | 0.2619 | 0.2513 | 0.2603 | 0.2645 | **0.2649** | 0.2596 | 0.2525 | 0.2435 | 0.2374 |
| Word total PCC | 0.5488 | 0.5476 | 0.5483 | 0.5503 | 0.5519 | 0.5506 | 0.5527 | 0.5554 | **0.5574** |
| Utterance accuracy PCC | 0.7931 | 0.7963 | 0.8037 | **0.8051** | 0.8050 | 0.7976 | 0.8003 | 0.7952 | 0.7953 |
| Utterance completeness PCC | 0.1460 | 0.1448 | 0.1483 | 0.1555 | 0.1499 | 0.1239 | **0.1738** | 0.1593 | 0.1636 |
| Utterance fluency PCC | 0.8246 | 0.8257 | 0.8286 | **0.8286** | 0.8285 | 0.8258 | 0.8277 | 0.8236 | 0.8229 |
| Utterance prosody PCC | 0.8048 | 0.8046 | **0.8092** | 0.8076 | 0.8066 | 0.8084 | 0.8034 | 0.8009 | 0.8010 |
| Utterance total PCC | 0.8074 | 0.8075 | 0.8114 | 0.8126 | 0.8128 | 0.8172 | **0.8175** | 0.8156 | 0.8152 |

## Best tested bandwidth for each metric

| Metric | Best sigma | Control | Best value | Change from control |
| --- | ---: | ---: | ---: | ---: |
| Phone MSE (lower is better) | 1.5 | 0.1454 | 0.1422 | -0.0033 |
| Phone accuracy PCC | 1.5 | 0.5896 | 0.6047 | +0.0151 |
| Word accuracy PCC | 2 | 0.5484 | 0.5504 | +0.0019 |
| Word stress PCC | 1 | 0.2619 | 0.2649 | +0.0031 |
| Word total PCC | 2 | 0.5488 | 0.5574 | +0.0086 |
| Utterance accuracy PCC | 0.75 | 0.7931 | 0.8051 | +0.0119 |
| Utterance completeness PCC | 1.5 | 0.1460 | 0.1738 | +0.0278 |
| Utterance fluency PCC | 0.75 | 0.8246 | 0.8286 | +0.0040 |
| Utterance prosody PCC | 0.5 | 0.8048 | 0.8092 | +0.0044 |
| Utterance total PCC | 1.5 | 0.8074 | 0.8175 | +0.0101 |

The unweighted mean of all nine PCC values is highest at sigma 1.5: 0.5975, versus 0.5916 for the control. This is a post-hoc descriptive summary, not the prespecified selection rule. Equal aspect weighting is a choice, and the completeness term depends on only two non-perfect validation recordings.

All nine conditions completed 100 epochs and 8,000 updates. All 90 metrics matched the unchanged reference calculations exactly. Checkpoints, targets, IDs, count tables and recorded source hashes passed verification.

## Subsequent window-size comparison

Four additional requested runs compare sigma 1 and 1.5 at total window sizes 3 and 5. See [the window-size report](gaussian-window-results.md) for all ten metrics against the existing control and 11-bin references. Those additional runs completed 100 epochs in 10.36 minutes, with all 40 metrics matching the reference calculations exactly. Their highest stress PCC is 0.2663 at sigma 1/window 5; the existing sigma 1.5/window 11 retains the highest descriptive average of the nine PCCs in this comparison. The tables above remain the original fixed-11-bin bandwidth search.
