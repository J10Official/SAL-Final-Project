# Independent baseline replication

See the [root README](../README.md) for environment setup, data downloads, training, inference and evaluation. The [evaluation code lookup](../CODE_MAP.md) links directly to the relevant function for each slide.

| Module | Purpose |
| --- | --- |
| [data.py](code/data.py) | Feature normalization, label scaling, recording IDs and per-aspect training counts |
| [model.py](code/model.py) | GOPT forward pass, padding masks, MSE, SB_num and SB_rank |
| [train.py](code/train.py) | Visible settings and training for three systems over five seeds |
| [evaluate.py](code/evaluate.py) | Word pooling, phone MSE, nine PCCs and saved-prediction evaluation |
| [infer.py](code/infer.py) | Standalone checkpoint inference on released benchmark features |
| [ablations.py](code/ablations.py) | Beta sweep and human-target lookup ablation |
| [report_results.py](code/report_results.py) | Consolidated numerical comparisons and Figures 1–5 |

The implementation starts from released LibriSpeech GoP features, uses 26,577 parameters and reports epoch 100 with seeds 0–4. SB_rank uses ascending frequency ranks, average ties and maximum-rank normalization; author training code for that loss is unreleased.

[Complete results and deviations](reports/complete-replication-report.md) distinguish published scores from measured results. [Published ablation estimates](reports/published-beta-ablation.json) are approximate readings of Figure 4, not exact released numbers; its beta-0.9 points differ from Tables 1/2. The presentation marks these curves with an approximation symbol.

[Public checkpoints](checkpoints) include final and best-phone-MSE baseline weights, recorded settings, summaries and logs. The [manifest](checkpoints/manifest.json) records checksums. Final-epoch weights reproduce the reported comparison; best checkpoints are a separate selection.
