# Gaussian smoothing: consolidated 20-combination grid

**Subsequent confirmation:** the two selected configurations have now completed five-seed, full-training evaluation on the official test split. See [the official-test report](gaussian-official-test-results.md) for all gains and losses. The tables below remain the development validation search and must not be presented as official-test results.

This is the main extension comparison for the presentation. Gaussian sigma takes values 0.5, 0.75, 1, 1.25 and 1.5 bins; total window sizes are 3, 5, 7 and 11 bins. Every setting uses 100 epochs, seed 0, and the same speaker-disjoint 2,000/500 development training/validation split. The unsmoothed SB_num control is shown separately.

![Gaussian grid](figures/gaussian-grid.png)

## Grid: mean of nine PCCs

This is an equal-weight descriptive summary across aspects, introduced during exploration. It is not the original prespecified selection metric; that metric is word-stress PCC.

| Sigma | Window 3 | Window 5 | Window 7 | Window 11 |
| --- | ---: | ---: | ---: | ---: |
| 0.5 | 0.592858 | 0.594218 | 0.594218 | 0.594218 |
| 0.75 | 0.592995 | 0.596228 | 0.596354 | 0.596354 |
| 1 | 0.592846 | 0.596378 | 0.596086 | 0.596069 |
| 1.25 | 0.592721 | 0.596266 | 0.592472 | 0.591486 |
| 1.5 | 0.592596 | 0.596211 | 0.594296 | 0.597532 |

Unsmoothed control mean: **0.591619**.

## Ranked configurations

| Rank | Sigma | Window | Mean nine PCCs | Stress PCC |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1.5 | 11 | 0.597532 | 0.252494 |
| 2 | 1 | 5 | 0.596378 | 0.266345 |
| 3 | 0.75 | 7 | 0.596354 | 0.264462 |
| 4 | 0.75 | 11 | 0.596354 | 0.264466 |
| 5 | 1.25 | 5 | 0.596266 | 0.263905 |
| 6 | 0.75 | 5 | 0.596228 | 0.263966 |
| 7 | 1.5 | 5 | 0.596211 | 0.261493 |
| 8 | 1 | 7 | 0.596086 | 0.265122 |
| 9 | 1 | 11 | 0.596069 | 0.264941 |
| 10 | 1.5 | 7 | 0.594296 | 0.256056 |
| 11 | 0.5 | 7 | 0.594218 | 0.260319 |
| 12 | 0.5 | 11 | 0.594218 | 0.260319 |
| 13 | 0.5 | 5 | 0.594218 | 0.260319 |
| 14 | 0.75 | 3 | 0.592995 | 0.258913 |
| 15 | 0.5 | 3 | 0.592858 | 0.257869 |
| 16 | 1 | 3 | 0.592846 | 0.259052 |
| 17 | 1.25 | 3 | 0.592721 | 0.259432 |
| 18 | 1.5 | 3 | 0.592596 | 0.259511 |
| 19 | 1.25 | 7 | 0.592472 | 0.261488 |
| 20 | 1.25 | 11 | 0.591486 | 0.259622 |

## All ten metrics

PCC is higher-is-better; phone MSE is lower-is-better. Published paper scores are not inserted into this table because these are held-out development speakers, not official-test results.

| Sigma | Window | Phone MSE (lower is better) | Phone PCC | Word accuracy | Word stress | Word total | Utterance accuracy | Completeness | Fluency | Prosody | Utterance total |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Control | - | 0.14544 | 0.58960 | 0.54844 | 0.26188 | 0.54876 | 0.79312 | 0.14597 | 0.82464 | 0.80478 | 0.80738 |
| 0.5 | 3 | 0.14370 | 0.59581 | 0.53988 | 0.25787 | 0.54720 | 0.80278 | 0.14469 | 0.82822 | 0.80860 | 0.81066 |
| 0.5 | 5 | 0.14337 | 0.59708 | 0.54104 | 0.26032 | 0.54834 | 0.80366 | 0.14830 | 0.82862 | 0.80921 | 0.81140 |
| 0.5 | 7 | 0.14337 | 0.59708 | 0.54104 | 0.26032 | 0.54834 | 0.80366 | 0.14830 | 0.82862 | 0.80921 | 0.81140 |
| 0.5 | 11 | 0.14337 | 0.59708 | 0.54104 | 0.26032 | 0.54834 | 0.80366 | 0.14830 | 0.82862 | 0.80921 | 0.81140 |
| 0.75 | 3 | 0.14367 | 0.59606 | 0.53922 | 0.25891 | 0.54760 | 0.80225 | 0.14630 | 0.82860 | 0.80810 | 0.80991 |
| 0.75 | 5 | 0.14288 | 0.59987 | 0.54257 | 0.26397 | 0.55004 | 0.80468 | 0.15643 | 0.82859 | 0.80763 | 0.81229 |
| 0.75 | 7 | 0.14284 | 0.60006 | 0.54299 | 0.26446 | 0.55027 | 0.80505 | 0.15550 | 0.82863 | 0.80764 | 0.81258 |
| 0.75 | 11 | 0.14284 | 0.60006 | 0.54299 | 0.26447 | 0.55027 | 0.80506 | 0.15550 | 0.82863 | 0.80764 | 0.81258 |
| 1 | 3 | 0.14372 | 0.59601 | 0.53861 | 0.25905 | 0.54764 | 0.80195 | 0.14625 | 0.82847 | 0.80788 | 0.80973 |
| 1 | 5 | 0.14292 | 0.60009 | 0.54261 | 0.26635 | 0.55070 | 0.80559 | 0.15458 | 0.82835 | 0.80700 | 0.81213 |
| 1 | 7 | 0.14282 | 0.60084 | 0.54402 | 0.26512 | 0.55191 | 0.80502 | 0.14988 | 0.82851 | 0.80664 | 0.81284 |
| 1 | 11 | 0.14282 | 0.60084 | 0.54402 | 0.26494 | 0.55194 | 0.80501 | 0.14988 | 0.82852 | 0.80663 | 0.81283 |
| 1.25 | 3 | 0.14378 | 0.59585 | 0.53825 | 0.25943 | 0.54759 | 0.80118 | 0.14605 | 0.82847 | 0.80792 | 0.80973 |
| 1.25 | 5 | 0.14300 | 0.60003 | 0.54247 | 0.26391 | 0.55122 | 0.80527 | 0.15621 | 0.82848 | 0.80678 | 0.81203 |
| 1.25 | 7 | 0.14289 | 0.60050 | 0.53967 | 0.26149 | 0.55000 | 0.79801 | 0.13020 | 0.82773 | 0.80838 | 0.81626 |
| 1.25 | 11 | 0.14278 | 0.60097 | 0.53935 | 0.25962 | 0.55059 | 0.79756 | 0.12394 | 0.82577 | 0.80836 | 0.81720 |
| 1.5 | 3 | 0.14381 | 0.59574 | 0.53804 | 0.25951 | 0.54751 | 0.80069 | 0.14572 | 0.82848 | 0.80794 | 0.80973 |
| 1.5 | 5 | 0.14299 | 0.60016 | 0.54247 | 0.26149 | 0.55157 | 0.80511 | 0.15778 | 0.82854 | 0.80664 | 0.81213 |
| 1.5 | 7 | 0.14274 | 0.60196 | 0.53900 | 0.25606 | 0.55043 | 0.79903 | 0.14762 | 0.82834 | 0.80723 | 0.81899 |
| 1.5 | 11 | 0.14217 | 0.60467 | 0.54524 | 0.25249 | 0.55268 | 0.80031 | 0.17378 | 0.82766 | 0.80344 | 0.81751 |

## Presentation takeaway

Among the grid settings, sigma **1.5**, window **11** has the highest descriptive mean PCC (0.597532). The original stress-based rule selects sigma **1**, window **5**, with stress PCC 0.266345. These criteria can favour different configurations; retain gains and losses for every aspect.

The presentation can describe this as a 5-by-4 validation grid on Gaussian count smoothing, followed by its measured aspect-wise results. These measurements alone do not establish a reliable improvement across random seeds or performance on the official test set.

## Method and provenance

The grid was consolidated after exploratory validation experiments. Nine exactly matching completed runs were reused and eleven missing combinations were trained. The grid includes all twenty combinations, irrespective of outcome. Earlier settings outside this grid remain in the experiment record and are excluded from this presentation table. The grid was not prespecified before exploration, and no official-test scores informed these choices.

Gaussian kernels are truncated to the specified odd window width and renormalized to sum to one. Half-sample reflection handles boundaries. Effective counts are floored at 1, beta is fixed at 0.9, and the existing per-aspect count construction and prediction-bin lookup are preserved. Architecture, features, scaling, padding, optimizer, learning-rate schedule and evaluation calculations are fixed. Saved settings record actual kernels, source hashes and recording-linked predictions for each condition.

There are 49 non-perfect stress words and only two non-perfect completeness recordings in validation. Completeness comparisons are particularly fragile. One seed is used for the search; final full-training, multi-seed official-test confirmation remains pending.

Additional training/evaluation time for the eleven new runs: **27.02 minutes**.

## Verification

All twenty grid conditions plus the control passed: 100 epochs, 8,000 updates, 500 matching validation IDs/targets, exact count/kernel reconstruction, recorded source hashes and finite 26,577-parameter checkpoints. All 210 final metrics agree with the unchanged reference calculations (maximum difference 0). Prior reference checks were reused only for identical prediction-archive hashes; all eleven new prediction archives received new reference comparisons. Details: `gaussian-grid-verification.json`.
