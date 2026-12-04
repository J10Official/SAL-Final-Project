# Gaussian smoothing extension

See the [root README](../README.md) for setup and execution order. This extension changes the frequency tables used by SB_num while retaining the independent GOPT architecture, features, optimizer, masks and metric definitions.

| Module | Purpose |
| --- | --- |
| [smoothing.py](code/smoothing.py) | Normalized Gaussian kernels, reflection boundaries and effective-count floor of one |
| [train_smoothing.py](code/train_smoothing.py) | Speaker-disjoint development split, control and initial bandwidth experiments |
| [grid_search.py](code/grid_search.py) | Complete all 20 sigma/window combinations; reuse only verified compatible runs |
| [window_ablation.py](code/window_ablation.py) | Earlier four-setting window experiment, retained for reproducibility |
| [final_evaluation.py](code/final_evaluation.py) | Full-training, five-seed official-test confirmation of both selected candidates |
| [plot_results.py](code/plot_results.py) | Saved-run sensitivity, learning and distribution figures |

The validation grid uses 100 epochs and seed 0, with 2,000 training and 500 held-out recordings from different speakers. Sigma values are 0.5, 0.75, 1, 1.25 and 1.5; total window sizes are 3, 5, 7 and 11 bins. Both selected candidates are refit on the full official training split and evaluated over seeds 0–4.

- [Grid results](reports/gaussian-grid-results.md)
- [Official-test results](reports/gaussian-official-test-results.md)
- [Figure guide](reports/figure-guide.md)
- [Public final checkpoints and metadata](checkpoints), with [checksum manifest](checkpoints/manifest.json)

Phone scores improve but stress PCC decreases in all five paired seeds. Neither candidate improves mean nine PCCs over SB_num. Earlier validation/window reports remain historical records; the official-test report is the final outcome. No separate best checkpoint was saved by the extension runner; packaged weights are the reported epoch-100 models.
