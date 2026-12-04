# Evaluation code lookup

Use this table to jump from a slide to the calculation. The links target function definitions. Slide 9 describes future work; its links point to the existing components that could be extended. The SB_num numbers on slide 5 are illustrative, rather than measured dataset counts.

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

## Follow one batch

[1. Load and normalize features/targets](Replication/code/data.py#L22) → [2. Project features and phone IDs; run GOPT](Replication/code/model.py#L54) → [3. Calculate weights](Replication/code/model.py#L122) → [4. Mask padding and add level losses](Replication/code/model.py#L96) → [5. Backpropagate the scalar loss](Replication/code/train.py#L33) → [6. Pool words and calculate metrics](Replication/code/evaluate.py#L22).

## Inference

[Load checkpoint, infer and save predictions](Replication/code/infer.py#L16). All scoring methods have the same forward architecture; the loss changes training.
