# Evidence grounded feedback for L2 learners

**Jatin Agrawal** · Speech and Audio Language Processing project

**Public repository:** https://github.com/J10Official/SAL-Final-Project

Independent replication of **[Score-balanced Loss for Multi-aspect Pronunciation Assessment](https://www.isca-archive.org/interspeech_2023/do23b_interspeech.pdf)** (Do, Kim and Lee, Interspeech 2023), using **[GOPT](https://arxiv.org/abs/2205.03432)** (Gong et al., ICASSP 2022). Our extension smooths SB_num's training-frequency tables with a Gaussian kernel.

**Evaluation shortcuts:** [slide-to-code table](#slide-to-code-quick-reference) · [detailed code lookup](CODE_MAP.md) · [project report](PROJECT_REPORT.md) / [final presentation (PDF)](PROJECT_PRESENTATION.pdf) · [replication results](Replication/reports/complete-replication-report.md) · [extension results](Extension/reports/gaussian-official-test-results.md).

## Scope and organization

- **Replication:** GOPT/MSE, SB_num and paper-derived SB_rank; beta/lookup ablations and Figures 1–5. Forty canonical runs cover eight conditions, five seeds and 100 epochs.
- **Extension:** a 20-setting Gaussian validation grid, followed by two full-training, five-seed official-test comparisons.
- **Boundary:** released 84-dimensional GoP features and expected phone IDs are inputs. Raw audio processing, upstream ASR training and Read2Hear fusion are outside the completed experiment.

```text
Original/       Source index and dataset provenance; original downloads stay local
Replication/    Independent source code, reports and public checkpoints
Extension/      Gaussian smoothing, search, final evaluation and checkpoints
Internal/       Private plans, slides, course material, environments and exploratory scripts
CODE_MAP.md     Function-level evaluation lookup
PROJECT_REPORT.md
requirements.txt
```

`Internal/`, planning copies, working slide exports, original downloads and large run folders are ignored by Git. Public `checkpoints/` folders are included. Author code stays unchanged locally and is not imported by our implementation. [Original/README.md](Original/README.md) records upstream sources and revisions.

## Environment setup

Measured environment: Python **3.13.1**, PyTorch **2.6.0+cu126**, NumPy **2.2.3**, SciPy **1.17.1**, Matplotlib **3.10.0**, RTX 3050 Laptop GPU (4 GB). Run commands from the repository root.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

On Linux, use `python3.13 -m venv .venv` and `source .venv/bin/activate`. Training requires CUDA; inference also supports CPU. For a CPU-only environment, install `torch==2.6.0 numpy==2.2.3 scipy==1.17.1 matplotlib==3.10.0` instead of the CUDA requirements.

## Dataset and downloads

**SpeechOcean762:** 5,000 English recordings by 250 Mandarin-speaking learners, five expert raters, and a 2,500/2,500 official split with 125 different speakers per side. Nine aspects comprise phone accuracy; word accuracy/stress/total; utterance accuracy/completeness/fluency/prosody/total.

1. Download released GoP intermediate files using the [authors' instructions](https://github.com/YuanGongND/gopt/blob/bed909daf8eca035095871e51642525acc5b9b55/data/README.md) or [feature ZIP](https://www.dropbox.com/s/zc6o1d8rqq28vci/data.zip?dl=1). SHA-256: `67afce3591f00db674de28e9ad149dd9cd2b89efa7832da8762b02aed33d7146`.
2. Extract the two feature folders directly under `Original/datasets/gopt-features/`, removing an extra wrapping `data/` folder if necessary.
3. For extension speaker splits and dataset figures, download [SpeechOcean762 from OpenSLR](https://www.openslr.org/101/) (CC BY 4.0), placing its metadata at the paths below.

```text
Original/datasets/gopt-features/
  seq_data_librispeech/{tr,te}_feat.npy
  seq_data_librispeech/{tr,te}_label_phn.npy
  seq_data_librispeech/{tr,te}_label_word.npy
  seq_data_librispeech/{tr,te}_label_utt.npy
  raw_kaldi_gop/librispeech/{tr,te}_keys_phn.csv
Original/datasets/speechocean762/raw/
  train/utt2spk
  test/utt2spk
  resource/scores.json
```

`{tr,te}` means separate train/test files. Valid features are normalized using `(x - 3.203) / 4.045`. Word/utterance targets are divided by five to the 0–2 scale. Word targets repeat at phone positions during training; evaluation averages each word's predictions over its phones. Padding is excluded from loss/metrics.

**Test-set hosting:** The test set is uploaded directly to this repository instead of Google Drive. [Download the official model-ready test set](https://github.com/J10Official/SAL-Final-Project/raw/refs/heads/main/Original/datasets/speechocean762/model-ready-official-test.zip) (2,500 recordings; 15.3 MiB). It contains the four `te_*.npy` files, `te_keys_phn.csv`, a checksum manifest and source attribution. These are the released GoP features and human labels used by our models; raw audio is available from SpeechOcean762 above. Training data are needed only for training.

Extract the included archive from the repository root before running the inference command below:

```powershell
Expand-Archive -LiteralPath Original/datasets/speechocean762/model-ready-official-test.zip -DestinationPath Original/datasets/gopt-features -Force
```

On Linux: `unzip -o Original/datasets/speechocean762/model-ready-official-test.zip -d Original/datasets/gopt-features`.

Test ZIP SHA-256: `697cf3418c17c9c817bdf7c5ec227e47d2410f28bb2e96c1f5c12e7edefe6729`.

## Checkpoints and inference

[Replication/checkpoints](Replication/checkpoints) includes all five seeds for GOPT, SB_num and SB_rank, with `final.pt`, `best_phone_mse.pt`, settings, summaries and logs. [Extension/checkpoints](Extension/checkpoints) includes both selected Gaussian models across five seeds, with final weights, settings, summaries, logs and count tables. Both folders contain SHA-256 manifests. Public settings retain the numerical experiment configuration but use relative paths and omit machine-specific metadata; original run records remain local.

**Reported results use epoch-100 `final.pt`.** Baseline best checkpoints were selected by minimum phone MSE during per-epoch test evaluation and are distinct from the reported final models. Extension training saved final checkpoints only.

```powershell
python Replication/code/infer.py --checkpoint Replication/checkpoints/sb_num/seed-0/final.pt --settings Replication/checkpoints/sb_num/seed-0/settings.json --device cpu --output Replication/inference-output/sb_num-seed-0
```

Use `--device cuda:0` for GPU inference. Substitute another system/seed's checkpoint and settings to compare it. Optional arguments are `--feature-root`, `--split` and `--batch-size`. The feature path defaults to the current checkout, not the historical absolute path recorded in settings. Each output folder must be new.

Inference loads weights without training and saves `predictions.npz` and `metrics.json`. Predictions retain recording IDs, human targets and all three scoring levels on the 0–2 scale. The benchmark feature files include labels, allowing the shared metric functions to evaluate the predictions immediately.

## Training and evaluation

All runners save explicit settings, epoch logs, predictions and metrics; they refuse to overwrite existing runs.

```powershell
# Main baselines: three systems, five seeds, 100 epochs.
python Replication/code/train.py
# Independently recompute the ten final metrics from saved predictions.
python Replication/code/evaluate.py
# Five loss-ablation conditions, five seeds each.
python Replication/code/ablations.py
# Diagnostic replay for the utterance-MSE figure.
python Replication/code/train.py --figure2
# Regenerate replication tables, reports and Figures 1–5.
python Replication/code/report_results.py
```

For one saved official-test prediction archive, use `calculate_saved_metrics` in `Replication/code/evaluate.py`; it applies the same masks, word pooling and Pearson correlation as training-time evaluation. `Replication/reports/verification.json` documents the completed reference audit. Report generation reads that record; new runs do not automatically repeat the private audit.

Run the extension after the baselines and speaker metadata are available:

```powershell
# Establish the development split, unsmoothed control and initial bandwidth runs.
python Extension/code/train_smoothing.py
# Complete all 20 grid settings, reusing available matching runs.
python Extension/code/grid_search.py
# Two frozen candidates, full training data, five seeds, official test set.
python Extension/code/final_evaluation.py
# Recalculate the final comparison without training.
python Extension/code/final_evaluation.py --report-only
# Optional additional plots from saved outputs.
python Extension/code/plot_results.py
```

The grid is σ ∈ {0.5, 0.75, 1, 1.25, 1.5}, window ∈ {3, 5, 7, 11}, 100 epochs, seed 0. Development data are 2,000 train / 500 held-out recordings, speaker-disjoint, with split seed `20261204`. Both validation winners—σ=1.5/window 11 for mean nine PCCs and σ=1/window 5 for stress—are reported in subsequent official-test confirmation. The grid was consolidated after exploration; test scores did not select its candidates.

Architecture and optimization settings are visible in `Replication/code/train.py`: 26,577 parameters, representation width 24, three blocks, one attention head, Adam learning rate 0.001, batch 25, beta 0.9, released warm-up/decay schedule, seeds 0–4. Raw run archives are generated in ignored `runs/` folders. Compact checkpoints, logs and reports are included in Git.

## Results and limits

Five-seed official-test means; higher PCC is better. Complete metrics and standard deviations appear in the linked reports.

| System | Phone PCC | Stress PCC | Completeness PCC | Utterance-total PCC |
| --- | ---: | ---: | ---: | ---: |
| GOPT | 0.6093 | 0.3136 | 0.1507 | 0.7390 |
| SB_num | 0.6087 | 0.3825 | 0.3266 | 0.7452 |
| SB_rank | 0.6064 | 0.3017 | 0.2858 | 0.7384 |
| Gaussian σ=1.5 / window 11 | 0.6131 | 0.3535 | 0.2813 | 0.7448 |
| Gaussian σ=1 / window 5 | 0.6113 | 0.3500 | 0.3206 | 0.7461 |

SB_num improves our stress/completeness PCC over GOPT. Both Gaussian candidates improve phone scores and reduce stress PCC in all five paired seeds. Mean nine PCCs is 0.59686 for SB_num, 0.59025 for σ=1.5/window 11 and 0.59381 for σ=1/window 5.

- SB_rank's training code is unreleased. Our interpretation uses ascending frequency ranks, average ties, all 11 bins and maximum-rank normalization. Its published stress gain was not reproduced.
- Published Table 3 weighting averages remain unmatched. Released count overwrite and prediction-bin boundary behavior are preserved and documented.
- Historical seeds/environment differ. Five-seed means describe measured variability and are not significance tests.
- Gaussian normalization, reflection boundaries and the effective-count floor of one are explicit extension choices. Architecture and metric calculations stay fixed.
- Packaging adds an inference entry point and removes the grid runner's assumption that exactly nine earlier local runs exist. Existing measurements and training calculations are unchanged.

## Slide-to-code quick reference

The links open the actual calculation, not presentation-generation code. [CODE_MAP.md](CODE_MAP.md) also explains the path followed by one batch. Slides/plans stay in ignored `Internal/`.

| Slide | Topic | Direct implementation links |
| ---: | --- | --- |
| 1 | Project and papers | [Source index](Original/README.md); [Project report](PROJECT_REPORT.md) |
| 2 | Task, targets and imbalance | [Feature loading / scaling](Replication/code/data.py#L22); [Training frequencies](Replication/code/data.py#L48) |
| 3 | GOPT and four training routes | [Build GOPT](Replication/code/model.py#L14); [Forward pass](Replication/code/model.py#L54); [Loss dispatch](Replication/code/train.py#L33) |
| 4 | Dataset and loss equations | [MSE](Replication/code/model.py#L117); [SB_num](Replication/code/model.py#L122); [SB_rank ranks](Replication/code/model.py#L138); [Gaussian kernel](Extension/code/smoothing.py#L7) |
| 5 | Completed work and numerical SB_num example | [Prediction-bin lookup](Replication/code/model.py#L80); [Weight calculation](Replication/code/model.py#L122); [Loss aggregation](Replication/code/model.py#L96) |
| 6 | Paper versus measured official-test results | [Ten metrics](Replication/code/evaluate.py#L22); [Word pooling](Replication/code/evaluate.py#L39); [Five-seed aggregation](Replication/code/evaluate.py#L96); [Extension comparison](Extension/code/final_evaluation.py#L182) |
| 7 | Beta ablation and Gaussian validation grid | [Beta settings / runner](Replication/code/ablations.py#L67); [Speaker split](Extension/code/train_smoothing.py#L38); [Grid planning](Extension/code/grid_search.py#L57); [Smoothing](Extension/code/smoothing.py#L16) |
| 8 | Positive / negative outcomes | [Replication report](Replication/reports/complete-replication-report.md); [Official-test extension report](Extension/reports/gaussian-official-test-results.md); [Paired seed comparison](Extension/code/final_evaluation.py#L182) |
| 9 | Future scope | [Current per-aspect smoothing](Extension/code/smoothing.py#L16); [Current data split](Extension/code/train_smoothing.py#L38); [Current phone/word predictions](Replication/code/model.py#L54) |

## References

- Do, Kim and Lee. **Score-balanced Loss for Multi-aspect Pronunciation Assessment.** Interspeech 2023. [Paper](https://www.isca-archive.org/interspeech_2023/do23b_interspeech.pdf), [author code](https://github.com/doheejin/SB_loss_PA).
- Gong et al. **Transformer-Based Multi-Aspect Multi-Granularity Non-Native English Speaker Pronunciation Assessment.** ICASSP 2022. [Paper](https://arxiv.org/abs/2205.03432), [author code](https://github.com/YuanGongND/gopt).
- Zhang et al. **SpeechOcean762.** [Dataset, license and citation](https://www.openslr.org/101/).
- Yang et al. **Delving into Deep Imbalanced Regression.** ICML 2021. [Paper](https://proceedings.mlr.press/v139/yang21m.html). Label-distribution smoothing motivates our adaptation to SB_num counts.
