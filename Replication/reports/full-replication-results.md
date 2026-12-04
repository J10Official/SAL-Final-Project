# Full replication results: GOPT, SB_num, and SB_rank

**Completed:** 3 December 2026. **Main experiment:** three variants, five seeds each, 100 epochs per seed. Every run completed 10,000 optimizer steps. Reported scores are from epoch 100, not the best test epoch. No Read2Hear fusion or new architecture was included in this experiment.

## Main findings

The ordinary GOPT baseline reaches mean phone PCC **0.6093** (published 0.609) and mean utterance-total PCC **0.7390** (published 0.739).

**sb_num:** word-stress PCC changes by **+0.0689** and utterance-completeness PCC by **+0.1758** relative to our baseline. Both highlighted improvements have the same direction as the paper.

**sb_rank:** word-stress PCC changes by **-0.0119** and utterance-completeness PCC by **+0.1351** relative to our baseline. The paper's two highlighted improvements are not both reproduced in direction.

SB_rank conclusions remain conditional on the explicitly documented rank-normalization interpretation. The tables below retain all metrics, including declines and differences from the published numbers.

## Experimental protocol

- Dataset: original SpeechOcean762 split, 2,500 training and 2,500 test recordings; no new split or examples selected for the main experiment.
- Inputs: author-released LibriSpeech GoP features, original labels and recording keys; 84 input dimensions, 50 padded phone positions, canonical phone identities.
- Network: 26,577 parameters, embedding width 24, three Transformer blocks, one attention head, separate phone/word/utterance heads.
- Training: batch size 25, Adam learning rate 0.001, betas `(0.95, 0.999)`, weight decay `5e-7`, 100-step warm-up, and the released learning-rate decay schedule. SB_num beta is 0.9.
- Seeds: 0, 1, 2, 3, 4 for every variant. Initialization and minibatch/random draws are reset per seed. Published numerical seed values are unavailable; loop indices in the author shell script do not explicitly set RNG seeds.
- Metrics: phone accuracy MSE and PCC, three word PCCs, five utterance PCCs. Padded phones are excluded; word outputs are averaged within the original word boundaries; word targets retain the released two-decimal rounding.
- Aggregation: arithmetic mean and population standard deviation (`ddof=0`) over the five final-epoch seed results, matching the released summary calculation. These standard deviations are not confidence intervals.
- Hardware/environment: NVIDIA RTX 3050 Laptop GPU, 4 GB; Python 3.13.1; PyTorch 2.6.0+cu126; CUDA 12.6; NumPy 2.2.3; SciPy 1.17.1; driver 610.47. Float32 computation; TF32 disabled; four CPU threads.

## Comparison with the published main results

Source: [Do, Kim, and Lee, Interspeech 2023, Table 1](https://www.isca-archive.org/interspeech_2023/do23b_interspeech.pdf). The baseline comparison uses the paper's own reproduced GOPT row, labelled Gong et al.-baseline, rather than its quoted original GOPT row or released best checkpoint. Every PCC is better when larger; phone MSE is better when smaller. Delta is our mean minus the published mean. Neither small deltas nor overlapping run standard deviations constitute a formal significance test.

### Ordinary GOPT

| Metric | Published mean +/- std | Our mean +/- std | Delta |
| --- | ---: | ---: | ---: |
| Phoneme accuracy MSE (lower is better) | 0.086 +/- 0.001 | 0.0860 +/- 0.0016 | +0.0000 |
| Phoneme accuracy PCC | 0.609 +/- 0.003 | 0.6093 +/- 0.0072 | +0.0003 |
| Word accuracy PCC | 0.526 +/- 0.004 | 0.5275 +/- 0.0065 | +0.0015 |
| Word stress PCC | 0.272 +/- 0.048 | 0.3136 +/- 0.0287 | +0.0416 |
| Word total PCC | 0.543 +/- 0.005 | 0.5456 +/- 0.0077 | +0.0026 |
| Utterance accuracy PCC | 0.717 +/- 0.006 | 0.7124 +/- 0.0051 | -0.0046 |
| Utterance completeness PCC | 0.134 +/- 0.197 | 0.1507 +/- 0.1537 | +0.0167 |
| Utterance fluency PCC | 0.755 +/- 0.006 | 0.7598 +/- 0.0037 | +0.0048 |
| Utterance prosody PCC | 0.756 +/- 0.003 | 0.7563 +/- 0.0053 | +0.0003 |
| Utterance total PCC | 0.739 +/- 0.004 | 0.7390 +/- 0.0071 | -0.0000 |

### GOPT + SB_num

| Metric | Published mean +/- std | Our mean +/- std | Delta |
| --- | ---: | ---: | ---: |
| Phoneme accuracy MSE (lower is better) | 0.086 +/- 0.001 | 0.0857 +/- 0.0007 | -0.0003 |
| Phoneme accuracy PCC | 0.605 +/- 0.006 | 0.6087 +/- 0.0040 | +0.0037 |
| Word accuracy PCC | 0.531 +/- 0.005 | 0.5310 +/- 0.0091 | +0.0000 |
| Word stress PCC | 0.386 +/- 0.015 | 0.3825 +/- 0.0187 | -0.0035 |
| Word total PCC | 0.547 +/- 0.005 | 0.5441 +/- 0.0076 | -0.0029 |
| Utterance accuracy PCC | 0.722 +/- 0.004 | 0.7211 +/- 0.0044 | -0.0009 |
| Utterance completeness PCC | 0.427 +/- 0.101 | 0.3266 +/- 0.0562 | -0.1004 |
| Utterance fluency PCC | 0.750 +/- 0.013 | 0.7573 +/- 0.0041 | +0.0073 |
| Utterance prosody PCC | 0.752 +/- 0.007 | 0.7552 +/- 0.0029 | +0.0032 |
| Utterance total PCC | 0.747 +/- 0.002 | 0.7452 +/- 0.0030 | -0.0018 |

### GOPT + SB_rank: documented paper-based interpretation

| Metric | Published mean +/- std | Our mean +/- std | Delta |
| --- | ---: | ---: | ---: |
| Phoneme accuracy MSE (lower is better) | 0.086 +/- 0.001 | 0.0862 +/- 0.0009 | +0.0002 |
| Phoneme accuracy PCC | 0.605 +/- 0.003 | 0.6064 +/- 0.0054 | +0.0014 |
| Word accuracy PCC | 0.529 +/- 0.004 | 0.5309 +/- 0.0063 | +0.0019 |
| Word stress PCC | 0.341 +/- 0.036 | 0.3017 +/- 0.0356 | -0.0393 |
| Word total PCC | 0.544 +/- 0.002 | 0.5464 +/- 0.0048 | +0.0024 |
| Utterance accuracy PCC | 0.717 +/- 0.007 | 0.7162 +/- 0.0039 | -0.0008 |
| Utterance completeness PCC | 0.335 +/- 0.235 | 0.2858 +/- 0.1019 | -0.0492 |
| Utterance fluency PCC | 0.750 +/- 0.005 | 0.7504 +/- 0.0050 | +0.0004 |
| Utterance prosody PCC | 0.745 +/- 0.015 | 0.7503 +/- 0.0040 | +0.0053 |
| Utterance total PCC | 0.743 +/- 0.007 | 0.7384 +/- 0.0057 | -0.0046 |

## Did the score-balanced methods reproduce the main gain pattern?

The most emphasized published improvements concern word stress and utterance completeness. The following differences compare each weighted method with the ordinary GOPT baseline within the same study. Positive PCC changes mean improvement.

| Method | Metric | Published change from GOPT | Our change from GOPT | Same direction? |
| --- | --- | ---: | ---: | --- |
| sb_num | Word stress PCC | +0.1140 | +0.0689 | Yes |
| sb_num | Utterance completeness PCC | +0.2930 | +0.1758 | Yes |
| sb_num | Utterance accuracy PCC | +0.0050 | +0.0088 | Yes |
| sb_num | Utterance fluency PCC | -0.0050 | -0.0025 | Yes |
| sb_rank | Word stress PCC | +0.0690 | -0.0119 | No |
| sb_rank | Utterance completeness PCC | +0.2010 | +0.1351 | Yes |
| sb_rank | Utterance accuracy PCC | +0.0000 | +0.0039 | Published means equal after rounding |
| sb_rank | Utterance fluency PCC | -0.0050 | -0.0094 | Yes |

The values above are the outcome of the fixed experiment, including declines. No seed, checkpoint, rank normalization, or hyperparameter was changed after seeing the test results. Numerical disagreement is reported directly. The SB_rank result is conditional on the interpretation described below, so it cannot establish an exact reproduction of the authors' unreleased implementation.

## Per-seed final results

| Variant | Seed | Phone MSE | Phone PCC | Word stress PCC | Completeness PCC | Accuracy PCC | Fluency PCC | Total PCC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| gopt | 0 | 0.0852 | 0.6144 | 0.3056 | 0.3472 | 0.7101 | 0.7587 | 0.7403 |
| gopt | 1 | 0.0846 | 0.6163 | 0.2779 | 0.0301 | 0.7122 | 0.7624 | 0.7381 |
| gopt | 2 | 0.0867 | 0.6050 | 0.2932 | -0.0754 | 0.7107 | 0.7622 | 0.7439 |
| gopt | 3 | 0.0888 | 0.5972 | 0.3577 | 0.2612 | 0.7069 | 0.7531 | 0.7259 |
| gopt | 4 | 0.0848 | 0.6137 | 0.3339 | 0.1904 | 0.7219 | 0.7627 | 0.7466 |
| sb_num | 0 | 0.0845 | 0.6150 | 0.4023 | 0.3845 | 0.7206 | 0.7508 | 0.7501 |
| sb_num | 1 | 0.0854 | 0.6104 | 0.3893 | 0.2856 | 0.7128 | 0.7607 | 0.7420 |
| sb_num | 2 | 0.0860 | 0.6064 | 0.3710 | 0.2519 | 0.7246 | 0.7601 | 0.7462 |
| sb_num | 3 | 0.0867 | 0.6030 | 0.3520 | 0.3136 | 0.7230 | 0.7540 | 0.7420 |
| sb_num | 4 | 0.0856 | 0.6089 | 0.3981 | 0.3972 | 0.7245 | 0.7609 | 0.7455 |
| sb_rank | 0 | 0.0849 | 0.6141 | 0.3470 | 0.3855 | 0.7110 | 0.7504 | 0.7461 |
| sb_rank | 1 | 0.0858 | 0.6095 | 0.3082 | 0.2952 | 0.7147 | 0.7504 | 0.7419 |
| sb_rank | 2 | 0.0865 | 0.6041 | 0.2628 | 0.2710 | 0.7229 | 0.7519 | 0.7334 |
| sb_rank | 3 | 0.0876 | 0.5979 | 0.2591 | 0.1022 | 0.7156 | 0.7419 | 0.7305 |
| sb_rank | 4 | 0.0860 | 0.6063 | 0.3316 | 0.3750 | 0.7169 | 0.7575 | 0.7400 |

## Measured runtime

| Variant | Five 100-epoch runs | Mean epoch time | Peak allocated tensor memory | Peak reserved CUDA memory |
| --- | ---: | ---: | ---: | ---: |
| gopt | 20.10 min | 2.412 s | 307.7 MiB | 498.0 MiB |
| sb_num | 30.81 min | 3.697 s | 307.7 MiB | 498.0 MiB |
| sb_rank | 36.74 min | 4.409 s | 307.7 MiB | 498.0 MiB |

Total measured training and per-epoch evaluation time: **87.65 minutes** across 1,500 epochs and 150,000 optimizer steps. This excludes initial loading, final prediction compression, environment setup, downloads, and this audit/report generation. Per-epoch times and learning rates are preserved in each run's CSV. OS scheduling, display use, and thermal conditions can affect timing.

## Deviations and implementation decisions

### 1. SB_rank normalization is unspecified

The public repository and its available commit history contain no SB_rank training implementation. The paper gives inverse normalized frequency ranks and average ties, but leaves the normalization operation unspecified. Its smallest-frequency tie example supports rarest-first ranking, whereas the prose uses the word descending.

Our fixed interpretation uses ascending counts, average ranks for ties, all eleven score positions including empty bins, ranks divided by their maximum within each aspect, and inverse normalized ranks as weights. Actual tables are saved in every SB_rank run. This assumption was fixed before the pilot and was retained for the full study. Author clarification would be needed to claim a definitive match to their SB_rank condition; no post-hoc alternatives were selected.

### 2. Deterministic resolution of a count-table overwrite

The released count construction places each distinct label's frequency into its score bin, rather than summing all frequencies within a bin. Training completeness labels 1.72 and 1.78 both map to bin 8, with counts 4 and 2. Parallel CUDA assignment to that duplicate destination can retain either value. Our explicit sorted-label assignments retain the last count, 2, before moving the table to CUDA. We preserve the overwrite convention instead of replacing it with a summed histogram. All fifteen runs use identical count tables. This small reproducibility adjustment can affect weighted losses and is not hidden.

### 3. Newer software and different hardware

The author README specifies Python 3.8.10, PyTorch 1.13.1+cu117, and older NumPy/Pandas versions; the paper used an RTX A5000. Our available interpreter, isolated CUDA environment, and RTX 3050 differ. The system CPU-only PyTorch installation was left unchanged. The independent network's initial parameters, outputs, and CPU gradients were checked numerically against the downloaded architecture under our environment, with zero maximum difference in those checks; CUDA forward checks also matched. These checks do not prove identical behavior to the historical environment.

### 4. Independent functional implementation

The student-facing code has four logical modules, named functions, and no custom classes or decorators. Existing PyTorch layers/containers hold parameters. There are no imports from the downloaded author implementation in the replication program. Evaluation uses equivalent array operations rather than the slow scalar phone loops. GOPT and SB_num loss calculations were checked against executable calculation blocks from the release, including boundary cases. Saved full-run predictions were independently scored with the downloaded metric functions.

### 5. Explicit seeds and final-epoch reporting

Our seeds are recorded as 0-4; the original numerical RNG seeds are not provided. The paper reports five-run mean/std, and the released summary selects the final completed epoch. We therefore use epoch 100 for every metric and variant. Best-phone-MSE checkpoints are saved separately and were not substituted into the comparison. Recording seeds is a reproducibility improvement, not evidence that our runs match the authors' exact initializations.

### 6. Reused upstream features and bounded scope

Both the GOPT release and the score-balanced data instructions support using the published intermediate GoP features. We used that route, retaining the original labels and IDs. We did not retrain the upstream acoustic model or regenerate features from raw audio. The feature archive SHA-256 is `67afce3591f00db674de28e9ad149dd9cd2b89efa7832da8762b02aed33d7146`.

This completes the agreed three-condition main comparison. The paper's additional beta sweep, ground-truth-based weighting ablation, and every qualitative figure were not rerun. Read2Hear fusion is a separate extension and was not trained here. All final predictions remain compatible with the 2,500 cached test IDs from each Read2Hear backend.

## Metric and artifact verification

- All 15 runs contain exactly 100 consecutive epochs and 10,000 updates.
- All 150 recalculated final metric values are finite and agree with their recorded summaries.
- Maximum absolute difference from the downloaded metric functions across all fifteen saved test predictions: 0.
- Each run includes 2,500 unique official test IDs and the correct ID-aligned utterance targets. All saved predictions and checkpoint tensors are finite; every final checkpoint has 26,577 parameters.
- All count tables are identical across conditions and seeds. Code hashes, environment versions, source revisions, and archive hashes are recorded.

## Re-running metric calculation

From the project root in PowerShell:

```powershell
& './Internal/envs/gopt-pilot/Scripts/python.exe' './Replication/code/evaluate.py'
```

This independently reloads all fifteen `final_predictions.npz` archives, recalculates the ten metrics, checks them against the run summaries, and writes per-run `recalculated_metrics.json` plus `Replication/runs/full/recalculated_summary.json`. It does not retrain the models or pick checkpoints.

## Artifacts and sources

- Main implementation: `Replication/code/{data,model,train,evaluate}.py`.
- Full run outputs: `Replication/runs/full/{gopt,sb_num,sb_rank}/seed-{0,1,2,3,4}`.
- Each run: settings, epoch CSV, counts, final and best-phone-MSE checkpoints, final ID-linked predictions, final summary, and independently recalculated metrics. SB_rank includes its weight table.
- Combined numerical results: `Replication/runs/full/recalculated_summary.json` and `Replication/reports/full-results.csv`.
- Full console output: `Internal/reports/gopt-full-console.log`.
- Audit: `Internal/reports/gopt-full-audit.json`; audit/report script: `Internal/reports/report_gopt_full.py`.
- Source snapshots: GOPT `bed909daf8eca035095871e51642525acc5b9b55`; SB_loss_PA `f038a489e932faea825018e935b859fd48b5845d`.
- [Score-balanced paper](https://www.isca-archive.org/interspeech_2023/do23b_interspeech.pdf), [score-balanced repository](https://github.com/doheejin/SB_loss_PA), [GOPT repository](https://github.com/YuanGongND/gopt).
