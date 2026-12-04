# Gaussian smoothing: five-seed official-test confirmation

**Outcome:** both Gaussian settings improve phone MSE/PCC and several other aspect means, while reducing word-stress PCC in every seed. Neither improves the descriptive mean of nine official-test PCCs: SB_num reaches 0.59686, sigma 1/window 5 reaches 0.59381, and sigma 1.5/window 11 reaches 0.59025. The validation-grid improvements therefore did not carry over to this aggregate test measure.

Sigma 1.5/window 11 improves phone PCC by 0.00439, with stress and completeness changes of -0.02902 and -0.04526. Sigma 1/window 5 improves phone PCC by 0.00252, with stress and completeness changes of -0.03248 and -0.00600. These are descriptive mean differences across five seeds; completeness varies substantially between seeds. The presentation should report these aspect-wise gains and losses alongside the grid.

Two configurations were fixed using development validation results: sigma 1.5/window 11 for the highest descriptive mean of nine PCCs, and sigma 1/window 5 for the highest word-stress PCC. Both are now trained from scratch on all 2,500 official training recordings for 100 epochs, with seeds 0-4, and evaluated on the 2,500 official test recordings. The existing five matching SB_num baseline runs are reused.

![Official-test comparison](figures/gaussian-official-test.png)

## All ten metrics

Values are mean +/- population standard deviation over five seeds (ddof=0). Changes are extension minus SB_num; negative is better for MSE and positive is better for PCC.

| Metric | SB_num | Sigma 1.5 / window 11 | Change | Sigma 1 / window 5 | Change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Phone MSE (lower is better) | 0.08566 +/- 0.00072 | 0.08498 +/- 0.00082 | -0.00067 | 0.08527 +/- 0.00073 | -0.00038 |
| Phone PCC | 0.60874 +/- 0.00399 | 0.61313 +/- 0.00450 | +0.00439 | 0.61126 +/- 0.00387 | +0.00252 |
| Word accuracy PCC | 0.53102 +/- 0.00908 | 0.53281 +/- 0.00430 | +0.00179 | 0.53110 +/- 0.00752 | +0.00008 |
| Word stress PCC | 0.38253 +/- 0.01869 | 0.35351 +/- 0.00902 | -0.02902 | 0.35005 +/- 0.01935 | -0.03248 |
| Word total PCC | 0.54411 +/- 0.00763 | 0.54932 +/- 0.00475 | +0.00521 | 0.54767 +/- 0.00711 | +0.00356 |
| Utterance accuracy PCC | 0.72111 +/- 0.00439 | 0.71865 +/- 0.00364 | -0.00246 | 0.72074 +/- 0.00261 | -0.00036 |
| Completeness PCC | 0.32655 +/- 0.05616 | 0.28130 +/- 0.06802 | -0.04526 | 0.32056 +/- 0.06614 | -0.00600 |
| Fluency PCC | 0.75729 +/- 0.00414 | 0.75904 +/- 0.00568 | +0.00174 | 0.75885 +/- 0.00647 | +0.00156 |
| Prosody PCC | 0.75522 +/- 0.00294 | 0.75966 +/- 0.00479 | +0.00444 | 0.75796 +/- 0.00437 | +0.00274 |
| Utterance total PCC | 0.74519 +/- 0.00300 | 0.74481 +/- 0.00539 | -0.00038 | 0.74610 +/- 0.00461 | +0.00091 |
| Mean nine PCCs (descriptive) | 0.59686 +/- 0.00935 | 0.59025 +/- 0.00488 | -0.00662 | 0.59381 +/- 0.00423 | -0.00305 |

## Paired seed changes

Each extension seed is paired with the baseline using the same seed. Improved seeds counts the directionally better results out of five. These SDs describe variation; they are not confidence intervals or significance tests.

| Metric | 1.5 / 11 change +/- SD | Improved seeds | 1 / 5 change +/- SD | Improved seeds |
| --- | ---: | ---: | ---: | ---: |
| Phone MSE (lower is better) | -0.00067 +/- 0.00035 | 5/5 | -0.00038 +/- 0.00053 | 4/5 |
| Phone PCC | +0.00439 +/- 0.00192 | 5/5 | +0.00252 +/- 0.00305 | 4/5 |
| Word accuracy PCC | +0.00179 +/- 0.00867 | 3/5 | +0.00008 +/- 0.00739 | 2/5 |
| Word stress PCC | -0.02902 +/- 0.01460 | 0/5 | -0.03248 +/- 0.01493 | 0/5 |
| Word total PCC | +0.00521 +/- 0.00730 | 4/5 | +0.00356 +/- 0.00490 | 3/5 |
| Utterance accuracy PCC | -0.00246 +/- 0.00662 | 1/5 | -0.00036 +/- 0.00571 | 2/5 |
| Completeness PCC | -0.04526 +/- 0.09134 | 1/5 | -0.00600 +/- 0.10189 | 2/5 |
| Fluency PCC | +0.00174 +/- 0.00385 | 3/5 | +0.00156 +/- 0.00361 | 4/5 |
| Prosody PCC | +0.00444 +/- 0.00559 | 3/5 | +0.00274 +/- 0.00284 | 4/5 |
| Utterance total PCC | -0.00038 +/- 0.00396 | 3/5 | +0.00091 +/- 0.00286 | 4/5 |

## Individual runs

| System | Seed | Phone PCC | Stress PCC | Completeness PCC | Utterance total PCC | Mean nine PCCs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| sb_num | 0 | 0.61497 | 0.40229 | 0.38452 | 0.75012 | 0.60788 |
| sb_num | 1 | 0.61040 | 0.38928 | 0.28558 | 0.74205 | 0.58992 |
| sb_num | 2 | 0.60641 | 0.37098 | 0.25189 | 0.74619 | 0.58875 |
| sb_num | 3 | 0.60303 | 0.35198 | 0.31360 | 0.74205 | 0.58904 |
| sb_num | 4 | 0.60889 | 0.39813 | 0.39717 | 0.74554 | 0.60872 |
| sigma-1.5-window-11 | 0 | 0.61831 | 0.35901 | 0.28901 | 0.74990 | 0.59357 |
| sigma-1.5-window-11 | 1 | 0.61783 | 0.34368 | 0.27680 | 0.74638 | 0.59143 |
| sigma-1.5-window-11 | 2 | 0.61219 | 0.35222 | 0.22312 | 0.74724 | 0.58485 |
| sigma-1.5-window-11 | 3 | 0.60625 | 0.34488 | 0.40407 | 0.73437 | 0.59689 |
| sigma-1.5-window-11 | 4 | 0.61109 | 0.36777 | 0.21348 | 0.74616 | 0.58450 |
| sigma-1-window-5 | 0 | 0.61347 | 0.35897 | 0.29502 | 0.75139 | 0.59320 |
| sigma-1-window-5 | 1 | 0.61519 | 0.37762 | 0.27654 | 0.74606 | 0.59240 |
| sigma-1-window-5 | 2 | 0.61352 | 0.35027 | 0.33625 | 0.74925 | 0.59937 |
| sigma-1-window-5 | 3 | 0.60439 | 0.31830 | 0.44126 | 0.73783 | 0.59703 |
| sigma-1-window-5 | 4 | 0.60973 | 0.34508 | 0.25372 | 0.74598 | 0.58704 |

## Protocol, deviations and limits

These are final-epoch official-test results, distinct from the seed-0 validation grid. The two candidates and all loss/training settings were frozen before these new test evaluations. Test metrics are logged every epoch to preserve the existing evaluation/RNG sequence; they do not select epochs, hyperparameters or the reported models. Both candidates are reported.

Counts are rebuilt from the full official training set, independently for each aspect. The Gaussian is sum-normalized and truncated to the chosen odd window, with half-sample reflection. Effective counts are floored at 1 and beta remains 0.9. No weight normalization is added. Count overwrite behavior, repeated word targets, prediction-bin lookup, GoP feature normalization, label scaling, padding, word pooling, architecture and optimizer schedule are unchanged. The extension alone modifies the effective counts. Raw training counts match the existing baseline.

All systems use the same IDs, targets and scoring functions. Five-seed means/stds are descriptive. Completeness has only 15 non-perfect official-test recordings, so its correlation remains sensitive to a small minority of examples. The mean of nine PCCs is a descriptive equal-aspect aggregate introduced during exploration, not a published paper metric or a prespecified selection rule. Historical runtime/environment differences and SB_num release quirks remain documented in the replication report.

Measured training/evaluation time for the ten new full runs: **33.54 minutes**. Setup, numerical checks, pilots, plotting and audits are excluded.

All individual predictions, human targets, settings and count tables are retained under `Extension/runs/gaussian-full`. CSVs contain every seed/metric and the aggregated paired comparisons.

## Verification

All ten new runs and five existing baselines passed: 100 epochs, 10,000 optimizer updates, identical official-test ID/target order, exact training-count reconstruction, kernel/settings/source checks and finite 26,577-parameter checkpoints. All 150 final metrics agree with unchanged reference calculations (maximum difference 0). The ten new archives received fresh reference calculations. Five baseline reference checks were reused for identical prediction hashes and unchanged scoring code. All aggregates and paired differences were independently checked. Frozen candidate selection and baseline prediction/settings hashes were unchanged. See `gaussian-official-test-verification.json`.
