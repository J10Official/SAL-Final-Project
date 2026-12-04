# Original sources

Downloaded author repositories, papers, model references and data remain here locally, unchanged. Git includes this index rather than embedded repositories or large downloads. Independent source code is in `Replication/code` and `Extension/code`.

| Source | Role | Pinned revision |
| --- | --- | --- |
| [Score-balanced Loss](https://www.isca-archive.org/interspeech_2023/do23b_interspeech.pdf) | Main replication paper, Interspeech 2023 | Do, Kim and Lee |
| [SB_loss_PA](https://github.com/doheejin/SB_loss_PA/tree/f038a489e932faea825018e935b859fd48b5845d) | Released loss/training reference | `f038a489e932faea825018e935b859fd48b5845d` |
| [GOPT](https://github.com/YuanGongND/gopt/tree/bed909daf8eca035095871e51642525acc5b9b55) | Architecture, features and evaluation | `bed909daf8eca035095871e51642525acc5b9b55` |
| [Feature instructions](https://github.com/YuanGongND/gopt/blob/bed909daf8eca035095871e51642525acc5b9b55/data/README.md) | Released LibriSpeech GoP intermediate files | ZIP SHA-256 below |
| [SpeechOcean762](https://www.openslr.org/101/) | Labels, audio and official speaker splits | CC BY 4.0 |

Feature ZIP SHA-256: `67afce3591f00db674de28e9ad149dd9cd2b89efa7832da8762b02aed33d7146`.

To restore reference code from the project root:

```text
git clone https://github.com/YuanGongND/gopt Original/code/GOPT
git -C Original/code/GOPT checkout bed909daf8eca035095871e51642525acc5b9b55
git clone https://github.com/doheejin/SB_loss_PA Original/code/SB_loss_PA
git -C Original/code/SB_loss_PA checkout f038a489e932faea825018e935b859fd48b5845d
```

Follow the root README for data paths and setup. Raw-audio GoP extraction is upstream of our replication boundary. Earlier Read2Hear-related downloads remain local for provenance.
