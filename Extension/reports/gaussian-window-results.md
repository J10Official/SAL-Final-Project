# Gaussian window-size comparison

Four new runs: sigma 1 and 1.5, each with 3-bin and 5-bin windows. All runs use 100 epochs, seed 0, the exact existing 2,000/500 speaker-disjoint development split, and beta 0.9. The existing unsmoothed control and corresponding 11-bin runs are reused as references.

| Sigma | Window | Phone PCC | Stress PCC | Completeness PCC | Utterance-total PCC | Mean nine PCCs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | - | 0.5896 | 0.2619 | 0.1460 | 0.8074 | 0.5916 |
| 1 | 3 | 0.5960 | 0.2591 | 0.1463 | 0.8097 | 0.5928 |
| 1 | 5 | 0.6001 | 0.2663 | 0.1546 | 0.8121 | 0.5964 |
| 1 | 11 | 0.6008 | 0.2649 | 0.1499 | 0.8128 | 0.5961 |
| 1.5 | 3 | 0.5957 | 0.2595 | 0.1457 | 0.8097 | 0.5926 |
| 1.5 | 5 | 0.6002 | 0.2615 | 0.1578 | 0.8121 | 0.5962 |
| 1.5 | 11 | 0.6047 | 0.2525 | 0.1738 | 0.8175 | 0.5975 |

## Every metric

| Metric | Control | sigma 1, window 3 | sigma 1, window 5 | sigma 1, window 11 | sigma 1.5, window 3 | sigma 1.5, window 5 | sigma 1.5, window 11 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| phone_mse | 0.1454 | 0.1437 | 0.1429 | 0.1428 | 0.1438 | 0.1430 | **0.1422** |
| phone_pcc | 0.5896 | 0.5960 | 0.6001 | 0.6008 | 0.5957 | 0.6002 | **0.6047** |
| utterance_accuracy_pcc | 0.7931 | 0.8020 | **0.8056** | 0.8050 | 0.8007 | 0.8051 | 0.8003 |
| utterance_completeness_pcc | 0.1460 | 0.1463 | 0.1546 | 0.1499 | 0.1457 | 0.1578 | **0.1738** |
| utterance_fluency_pcc | 0.8246 | 0.8285 | 0.8284 | 0.8285 | 0.8285 | **0.8285** | 0.8277 |
| utterance_prosody_pcc | 0.8048 | 0.8079 | 0.8070 | 0.8066 | **0.8079** | 0.8066 | 0.8034 |
| utterance_total_pcc | 0.8074 | 0.8097 | 0.8121 | 0.8128 | 0.8097 | 0.8121 | **0.8175** |
| word_accuracy_pcc | **0.5484** | 0.5386 | 0.5426 | 0.5440 | 0.5380 | 0.5425 | 0.5452 |
| word_stress_pcc | 0.2619 | 0.2591 | **0.2663** | 0.2649 | 0.2595 | 0.2615 | 0.2525 |
| word_total_pcc | 0.5488 | 0.5476 | 0.5507 | 0.5519 | 0.5475 | 0.5516 | **0.5527** |

Measured time for the four additional training/evaluation runs: **10.36 minutes**.

## Interpretation and settings

Window size is the total number of kernel entries: 3 means offsets -1, 0, 1; 5 means offsets -2 through 2. Each truncated Gaussian is normalized again to sum to one. Sigma remains measured in score bins. A smaller window removes Gaussian tails and therefore changes the effective smoothing even when sigma is fixed. Half-sample reflection, effective-count floor 1, prediction-based bin lookup, count construction, model, optimizer, schedule and metric calculations are unchanged. Raw/smoothed/effective counts and actual kernel coefficients are saved for every run.

This is a requested follow-up to the validation bandwidth search. Word stress remains the original selection metric. The equal-weight mean of nine PCCs is descriptive and was introduced after the initial search; it is not a new prespecified selection criterion. All metrics are reported so gains and losses remain visible. Different per-metric peaks are not one jointly achievable model.

These are single-seed validation results. Completeness has only two non-perfect validation recordings. No official test data were loaded; no model was refitted on the full official training set in this stage.

## Verification

All four runs completed 100 epochs and 8,000 updates. IDs, targets, count tables, kernel coefficients, source hashes and finite 26,577-parameter checkpoints passed. All 40 final metrics matched the unchanged reference calculations exactly (maximum difference 0). See `gaussian-window-verification.json`.
