# Replication of Score-Balanced Pronunciation Assessment

## Objective

This project replicates the GOPT-based experiments in **Score-balanced Loss for Multi-aspect Pronunciation Assessment** (Do, Kim and Lee, Interspeech 2023), then evaluates Gaussian smoothing of the frequency tables used by SB_num. The main objective is faithful reproduction and explanation of the released method. The extension tests a limited change to loss weighting while retaining the scoring network and data processing.

## Dataset and prediction task

SpeechOcean762 contains 5,000 English read-speech recordings from 250 Mandarin-speaking learners, assessed by five expert raters. The official training and test sets each contain 2,500 recordings from 125 speakers, with no shared speakers. The nine scoring aspects are phone accuracy; word accuracy, stress and total; and utterance accuracy, completeness, fluency, prosody and total. We use the dataset's processed human targets. Word and utterance ratings are divided by five to reach the 0-2 training scale; phone ratings already use 0-2.

The score distribution is highly uneven: 2,490 of 2,500 training utterances have perfect completeness, while 15,689 of 15,849 training words have stress 10/10. Imbalance means that some rating values are much more common, not that examples lack annotations. The test set contains only 15 non-perfect completeness recordings, including five completeness-zero recordings; training has no completeness-zero examples.

One actual example is `000010011`, with transcript **WE CALL IT BEAR**. BEAR has word accuracy 6/10, stress 10/10 and total 6/10, with phone accuracy targets `[2, 1, 1]`. Correct word stress can therefore coexist with individual pronunciation errors.

## Method and replication boundary

We start from the released 84-dimensional GoP feature vector at each phoneme position and the expected phone IDs. Upstream acoustic-model processing and alignment have already produced these features. Our GOPT Transformer receives no raw audio, and we do not regenerate GoP features or retrain the acoustic model.

The independent GOPT implementation has 26,577 parameters: 24-dimensional representations, three Transformer blocks and separate scoring heads. Five learned summary tokens support the utterance predictions. Word targets are repeated at phoneme positions during training; evaluation averages each word's predictions over its phonemes and compares one prediction per word with its human target. Padding is excluded from loss and scoring.

Ordinary GOPT uses MSE. SB_num multiplies each squared error by a frequency-derived weight:

\[
w(\hat y)=\frac{1-\beta}{1-\beta^{n_{b(\hat y)}}}.
\]

Here, \(b(\hat y)\) is the current prediction's score bin, and \(n\) is the fixed human-label frequency in that bin for the corresponding aspect. Counts come from training data and are not learned or updated from a prediction histogram. The empty-bin fallback is 1. The three level-wise mean losses—phone, word and utterance—are added to form the scalar objective.

SB_rank uses inverse normalized frequency ranks. Its training code is not released; our documented interpretation ranks rare counts first, averages ties and divides ranks by their maximum within each aspect. Downloaded author code remains unchanged in `Original`; our implementation uses named functions and ordinary library objects.

## Experimental protocol

Main comparisons use 100 epochs and seeds 0-4, with Adam, initial learning rate 0.001, batch size 25 and the released warm-up/decay schedule. We preserve feature normalization, label scaling, count construction, prediction-bin lookup, loss aggregation and evaluation conventions. Reported models are from epoch 100. PCC is evaluated for all nine aspects, with MSE additionally reported for phone accuracy. Five-seed standard deviations use the population convention, ddof=0.

The completed replication comprises 40 comparison runs across the three main systems, beta settings and human-target lookup ablation, plus corresponding analyses and Figures 1-5. Historical LSTM comparison systems were not independently retrained. All 400 final replication metrics were checked against unchanged reference metric calculations, with maximum difference zero.

## Replication results

The main highlighted PCC results are:

| System | Published stress | Our stress | Published completeness | Our completeness |
| --- | ---: | ---: | ---: | ---: |
| GOPT | 0.272 | 0.3136 | 0.134 | 0.1507 |
| GOPT + SB_num | 0.386 | 0.3825 | 0.427 | 0.3266 |
| GOPT + SB_rank | 0.341 | 0.3017 | 0.335 | 0.2858 |

The base model is close on phone PCC, 0.6093 versus the published 0.609, and utterance-total PCC, 0.7390 versus 0.739. SB_num improves stress and completeness over our GOPT baseline, matching the published direction. Its completeness gain is smaller: +0.1758 versus the published +0.2930. SB_rank improves completeness but fails to reproduce the stress gain under our fixed normalization interpretation.

The beta sweep favours 0.9 for stress, completeness and utterance-total PCC among the tested settings; larger beta values degrade performance. Prediction-based lookup exceeds human-target lookup on stress and completeness, although the effect sizes differ from the paper. The paper's Table 3 mean weighting factors remain unmatched, and the score-distribution broadening claim is not consistent across our seeds. These are recorded limitations rather than exact-reproduction claims.

## Gaussian extension

The extension smooths each aspect's training-frequency table using a sum-normalized Gaussian, then applies SB_num with beta 0.9. Boundary handling uses half-sample reflection. Effective counts are floored at 1 so fractional tails cannot produce weights above the original range. There are no new trainable network parameters.

The consolidated validation grid tests sigma **0.5, 0.75, 1, 1.25, 1.5** and total window sizes **3, 5, 7, 11**: 20 combinations. Each uses 100 epochs and seed 0 on a fixed speaker-disjoint 2,000/500 split within official training. Nine matching earlier runs were reused and eleven missing cells were trained. The grid was consolidated after exploration; it was not preregistered.

Sigma 1/window 5 maximized validation stress PCC. Sigma 1.5/window 11 maximized the descriptive, equal-weight mean of nine PCCs, an aggregate introduced during exploration. Both configurations were frozen and retrained on all 2,500 training recordings with five seeds, then compared with the existing five-seed SB_num baseline on the official test set. Both candidates are reported without selecting a favourable test epoch or seed.

## Official-test extension results

The following are five-seed means; all entries except phone MSE are PCCs. Full standard deviations and paired seed changes are linked below.

| Metric | SB_num | Sigma 1.5 / window 11 | Sigma 1 / window 5 |
| --- | ---: | ---: | ---: |
| Phone MSE, lower is better | 0.08566 | 0.08498 | 0.08527 |
| Phone accuracy | 0.60874 | 0.61313 | 0.61126 |
| Word accuracy | 0.53102 | 0.53281 | 0.53110 |
| Word stress | 0.38253 | 0.35351 | 0.35005 |
| Word total | 0.54411 | 0.54932 | 0.54767 |
| Utterance accuracy | 0.72111 | 0.71865 | 0.72074 |
| Completeness | 0.32655 | 0.28130 | 0.32056 |
| Fluency | 0.75729 | 0.75904 | 0.75885 |
| Prosody | 0.75522 | 0.75966 | 0.75796 |
| Utterance total | 0.74519 | 0.74481 | 0.74610 |
| Mean nine PCCs, descriptive | 0.59686 | 0.59025 | 0.59381 |

Sigma 1.5/window 11 improves phone MSE and PCC in all five paired seeds; sigma 1/window 5 does so in four. Both reduce stress PCC in every seed, and neither improves the descriptive mean of nine official-test PCCs. Completeness changes vary substantially across seeds. Thus, the validation gains do not establish a general test improvement: smoothing produces aspect-dependent gains and losses.

The ten new runs took 33.54 minutes on the RTX 3050 Laptop GPU. All 150 final metrics across the ten models and five baselines matched the reference calculations exactly. Counts, test IDs/targets, checkpoints, settings, source hashes and paired statistics were also verified. These are descriptive repeated-run results, not significance tests.

## Completion and further scope

The agreed replication, grid and five-seed confirmation are complete. The presentation should emphasize dataset understanding, the controlled loss comparison, the replicated SB_num gains and the extension's measured limitations. A restrained next investigation is aspect-specific smoothing with a stronger training-based validation protocol for rare scores. It has not been tested here. No Read2Hear combination is included in this project result.

Public-release packaging is separate from experiment completion. The final submission still needs verified public repository/test-set links, explicitly distributed checkpoints and convenient fresh-clone training, inference and evaluation commands. Their status is tracked in the private submission plan; this report does not claim those links are already public.

## Evidence and references

- [Complete replication results, deviations and figures](Replication/reports/complete-replication-report.md).
- [Twenty-combination validation grid](Extension/reports/gaussian-grid-results.md).
- [Official-test means, SDs, paired comparisons and verification](Extension/reports/gaussian-official-test-results.md).
- [Figure guide](Extension/reports/figure-guide.md); implementation and execution details in [Replication](Replication/README.md) and [Extension](Extension/README.md).
- Do, Kim and Lee, [Score-balanced Loss for Multi-aspect Pronunciation Assessment](https://www.isca-archive.org/interspeech_2023/do23b_interspeech.pdf), Interspeech 2023.
- Gong et al., [GOPT: A Transformer-Based Automatic Pronunciation Assessment Model](https://sls.csail.mit.edu/publications/2022/YGong2_ICASSP-2022.pdf), ICASSP 2022; [released implementation](https://github.com/YuanGongND/gopt).
- Zhang et al., [SpeechOcean762 dataset paper](https://arxiv.org/abs/2104.01378); [dataset and annotation documentation](https://github.com/jimbozhang/speechocean762).
- Yang et al., [Delving into Deep Imbalanced Regression](https://proceedings.mlr.press/v139/yang21m.html), ICML 2021, provides the label-distribution-smoothing precedent for our adaptation.
