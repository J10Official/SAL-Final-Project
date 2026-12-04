# Gaussian count-smoothing development experiment

All 6 conditions: 3 epochs, seed 0; 2,000 training / 500 speaker-disjoint validation recordings. No official test data were loaded.

| Sigma | Stress PCC | Completeness PCC | Phone PCC | Utterance-total PCC | Minutes |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 (unsmoothed) | 0.0450 | -0.0025 | 0.3060 | -0.1637 | 0.11 |
| 0.25 | 0.0469 | -0.0011 | 0.3074 | -0.1638 | 0.08 |
| 0.5 | 0.0201 | 0.0041 | 0.2237 | -0.1564 | 0.08 |
| 0.75 | 0.0254 | 0.0020 | 0.2585 | -0.1346 | 0.09 |
| 1.0 | 0.0216 | 0.0006 | 0.2681 | -0.1160 | 0.08 |
| 2.0 | -0.0194 | 0.0064 | 0.3704 | 0.2136 | 0.08 |

Selected by final-epoch validation word-stress PCC: **sigma-0.25**. Ties favour the smaller bandwidth. The control is eligible to win.

Measured training/evaluation time: 0.51 minutes.

## Interpretation and deviations

These are validation results, not comparable to the published official-test numbers. The existing full-data baseline cannot replace the reduced-data validation control. One seed provides a bandwidth sensitivity experiment, not evidence of improvement across random seeds.

The extension smooths the existing count tables independently per aspect with an 11-position, sum-normalized Gaussian and half-sample reflection. Effective counts are floored at one. The unsmoothed control preserves the original empty-bin fallback. Beta remains 0.9. Prediction-bin lookup, count construction (including repeated word targets and overwrite behavior), architecture, optimizer, padding and metrics are unchanged. No weight normalization is introduced.

The speaker-held-out development split, count smoothing and count floor are extension choices. A selected model has not yet been retrained on all official training examples or evaluated on the official test split.

Validation label summary: `{"words": 3263, "nonperfect_stress_words": 49, "nonperfect_completeness_recordings": 2}`.
