# M³TL: Multi-Modal Multi-Task Learning for Surgical Recovery

[![Paper](https://img.shields.io/badge/IMWUT-2024-blue)](https://doi.org/10.1145/3659628)
[![Tests](https://github.com/ziqixu-research/m3tl-spine-surgery/actions/workflows/tests.yml/badge.svg)](https://github.com/ziqixu-research/m3tl-spine-surgery/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Data: 100% synthetic](https://img.shields.io/badge/data-100%25%20synthetic-orange)](#synthetic-data-only)

<a id="synthetic-data-only"></a>

> [!IMPORTANT]
> **All data in this repository are synthetic. No patient data are included.**
> Every data set used by the code, tests and notebooks is generated at run time by `make_synthetic_cohort()` in
> [`m3tl.synthetic`](src/m3tl/synthetic.py); synthetic patient IDs start with `SYN`.
> The generator's settings come from aggregate statistics reported in the published paper (e.g. cohort size,
> outcome prevalence) or were chosen for illustration; no patient-level records from the study cohort were used.
> Results computed on these data illustrate the method and **do not reproduce the paper's findings**.

Reference implementation of

> **Predicting Multi-dimensional Surgical Outcomes with Multi-modal Mobile Sensing: A Case Study with Patients Undergoing Lumbar Spine Surgery**
> Ziqi Xu, Jingwen Zhang, Jacob K. Greenberg, Madelyn Frumkin, Saad Javeed, Justin K. Zhang, Braeden Benedict, Kathleen Botterbush, Thomas L. Rodebaugh, Wilson Z. Ray, Chenyang Lu
> *Proc. ACM on Interactive, Mobile, Wearable and Ubiquitous Technologies (IMWUT / UbiComp 2024)*, 8(2), Article 81.
> [doi:10.1145/3659628](https://doi.org/10.1145/3659628)

Recovery from spine surgery has several dimensions: pain, physical function and overall quality of recovery. They are related, but they differ from patient to patient. Pre-operative questionnaires capture a single snapshot. Smartphones and wristbands capture how patients actually feel and move over the weeks before surgery. **M³TL** combines both and predicts all three outcomes at once:

1. **Four data modalities**: static clinical data (PROMs, EHR, surgical details); smartphone **EMA** (statistical and temporal features); **wearable** activity, heart rate and sleep (two-level daily → SSA pipeline); and new **EMA × wearable coupling** features measuring how each patient's self-reports relate to their activity in the 30 minutes around every survey (e.g. movement-evoked pain).
2. **Multi-modal, multi-task feature selection** with a sparse group lasso whose groups are the modalities.
3. **A multi-task network**: a shared layer with one head per outcome, trained with **learnable task weights** (uncertainty weighting with a positive regulariser) to avoid negative transfer without hand-tuning.

```mermaid
flowchart LR
    C[Clinical PROMs / EHR] --> S
    E[Smartphone EMA] --> S
    W[Wristband: steps, HR, sleep] --> S
    E & W --> X[EMA × wearable coupling] --> S
    S{{Multi-task sparse group lasso}} --> H[Shared layer + BatchNorm]
    H --> T1[Δ pain interference]
    H --> T2[Δ physical function]
    H --> T3[Quality of recovery]
    T1 & T2 & T3 -.-> L[["Σ MSEₜ/2σₜ² + ln(1+σₜ²)"]]
```

In a clinical study of 122 patients undergoing lumbar spine surgery, M³TL reached adjusted R² of **0.23** (Δ pain interference), **0.12** (Δ physical function) and **0.37** (quality of recovery) under leave-one-out cross-validation. Every modality, including the new EMA × wearable features, improved prediction.

## Installation

```bash
git clone https://github.com/ziqixu-research/m3tl-spine-surgery.git
cd m3tl-spine-surgery
pip install -e ".[examples]"
```

Requires Python ≥ 3.9, PyTorch and [`group-lasso`](https://group-lasso.readthedocs.io). Runs on CPU; a full leave-one-out evaluation of 122 patients takes under a minute.

## Quick start

```python
from m3tl import M3TLPipeline, build_features, make_synthetic_cohort

cohort = make_synthetic_cohort()        # raw EMA prompts + minute-level wearable data + clinical
F = build_features(cohort)              # {"clinical", "ema", "wearable", "ema_x_wearable"}
Y = cohort.outcomes                     # delta_pinter, delta_physfun, qor

pipe = M3TLPipeline(group_reg=0.1, l1_reg=0.05).fit(F, Y)
pipe.predict(F)                         # all three outcomes
pipe.selected_features_                 # features kept by the sparse group lasso, with modality
pipe.task_weights_                      # learned weights 0.5 / sigma_t^2
pipe.attributions(F)["qor"]             # per-patient, per-feature contributions
```

Leave-one-out evaluation (all preprocessing and feature selection are refit inside each fold):

```python
from m3tl import loocv_predict
res = loocv_predict(F, Y)
res.metrics                             # MAE, RMSE, R2, adjusted R2 per outcome
```

## Examples

| Notebook | What it shows |
|---|---|
| [`01_quickstart.ipynb`](examples/01_quickstart.ipynb) | Raw data → EMA / wearable / coupling features step by step → fitting M³TL → learned task weights → individualised decision analysis |
| [`02_paper_analyses.ipynb`](examples/02_paper_analyses.ipynb) | Leave-one-out evaluation, adding modalities one at a time, contribution of each modality to each outcome, feature selection stability |

<p align="center"><img src="docs/incremental_modalities.png" width="480" alt="LOOCV R² increases as clinical, EMA, wearable and EMA × wearable modalities are added"></p>
<p align="center"><sub>Adding modalities on the synthetic cohort, cf. Table 9 of the paper.</sub></p>

## Implementation notes

* **Feature selection** uses `GroupLasso` from the [`group-lasso`](https://group-lasso.readthedocs.io) library (Y. M. Moe), as in the original study, on standardised features and outcomes.
* **Task weighting** implements Eq. 8 of the paper: `Σₜ MSEₜ / (2σₜ²) + ln(1 + σₜ²)`. It matches [`AutomaticWeightedLoss`](https://github.com/Mikoto10032/AutomaticWeightedLoss) (Liebel & Körner, 2018), and the multi-task set-up follows Yarin Gal's [multi-task-learning-example](https://github.com/yaringal/multi-task-learning-example) for Kendall et al. (2018).
* **EMA temporal features.** The paper estimated person-specific dynamics with multilevel Dynamic Structural Equation Modeling (DSEM, fit in Mplus). This package uses a lightweight per-patient lag-1 approximation (`m3tl.features.ema`). If you have DSEM estimates, add them as columns of the `ema` modality.
* **Hyperparameters.** Architecture and optimiser follow the paper (30 hidden units, Adam lr 1e-3, full batch, 450 epochs). Weight decay and head L2 defaults were chosen by CV on the synthetic cohort, so tune them for your data.
* **Adjusted R²** uses one predictor (the model's prediction) by default, matching the original evaluation code; `regression_metrics(..., n_predictors=k)` gives the classical definition.

## Data availability

The study data contain protected health information and **cannot be shared**. All examples use a synthetic cohort (`m3tl.synthetic`) with the same data sources, sampling schedule (up to 5 EMA prompts/day, minute-level wearables), outcome scales and cohort size. Results on synthetic data illustrate the pipeline and **do not reproduce the numbers in the paper**.

## Repository layout

```
src/m3tl/
  features/ema.py        EMA domain composites, statistical and temporal features
  features/wearable.py   daily wearable features (>= 8 h wear), SSA trend features
  features/coupling.py   EMA x wearable coupling in 30-min windows around each prompt
  selection.py           multi-task sparse group lasso (group-lasso library)
  model.py               M3TL network and AutomaticWeightedLoss
  pipeline.py            impute -> scale -> select -> M3TL, LOOCV, attributions
  synthetic.py           synthetic raw-data cohort
examples/                Jupyter notebooks
tests/                   unit tests (pytest)
```

## Citation

```bibtex
@article{xu2024predicting,
  title     = {Predicting Multi-dimensional Surgical Outcomes with Multi-modal Mobile Sensing:
               A Case Study with Patients Undergoing Lumbar Spine Surgery},
  author    = {Xu, Ziqi and Zhang, Jingwen and Greenberg, Jacob K. and Frumkin, Madelyn and
               Javeed, Saad and Zhang, Justin K. and Benedict, Braeden and Botterbush, Kathleen and
               Rodebaugh, Thomas L. and Ray, Wilson Z. and Lu, Chenyang},
  journal   = {Proceedings of the ACM on Interactive, Mobile, Wearable and Ubiquitous Technologies},
  volume    = {8},
  number    = {2},
  articleno = {81},
  year      = {2024},
  doi       = {10.1145/3659628}
}
```

This work builds on the following methods and software; please cite them as well:

```bibtex
@inproceedings{kendall2018multi,
  title     = {Multi-Task Learning Using Uncertainty to Weigh Losses for Scene Geometry and Semantics},
  author    = {Kendall, Alex and Gal, Yarin and Cipolla, Roberto},
  booktitle = {IEEE Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages     = {7482--7491},
  year      = {2018}
}

@article{liebel2018auxiliary,
  title   = {Auxiliary Tasks in Multi-Task Learning},
  author  = {Liebel, Lukas and K{\"o}rner, Marco},
  journal = {arXiv preprint arXiv:1805.06334},
  year    = {2018}
}

@article{yuan2006model,
  title   = {Model Selection and Estimation in Regression with Grouped Variables},
  author  = {Yuan, Ming and Lin, Yi},
  journal = {Journal of the Royal Statistical Society: Series B},
  volume  = {68},
  number  = {1},
  pages   = {49--67},
  year    = {2006}
}

@misc{moe_grouplasso,
  title        = {group-lasso: Group Lasso Regularised Linear Models in Python},
  author       = {Moe, Yngve Mardal},
  howpublished = {\url{https://github.com/yngvem/group-lasso}},
  note         = {Documentation: \url{https://group-lasso.readthedocs.io}}
}

@article{zhang2022predicting,
  title   = {Predicting Post-Operative Complications with Wearables: A Case Study with Patients Undergoing Pancreatic Surgery},
  author  = {Zhang, Jingwen and Li, Dingwen and Dai, Ruixuan and Cos, Heidy and Williams, Gregory A. and
             Raper, Lacey and Hammill, Chet W. and Lu, Chenyang},
  journal = {Proceedings of the ACM on Interactive, Mobile, Wearable and Ubiquitous Technologies},
  volume  = {6},
  number  = {2},
  year    = {2022}
}
```

## Acknowledgements

* [`group-lasso`](https://group-lasso.readthedocs.io) by Yngve Mardal Moe ([GitHub](https://github.com/yngvem/group-lasso), MIT): sparse group lasso solver used for feature selection.
* [`yaringal/multi-task-learning-example`](https://github.com/yaringal/multi-task-learning-example) (MIT): reference example for uncertainty-weighted multi-task regression (Kendall, Gal & Cipolla, 2018).
* [`Mikoto10032/AutomaticWeightedLoss`](https://github.com/Mikoto10032/AutomaticWeightedLoss) (Apache-2.0): PyTorch implementation of the ln(1 + σ²) regularised weighting (Liebel & Körner, 2018); `m3tl.model.AutomaticWeightedLoss` re-implements the same loss.

This repository is an independent re-implementation for tabular clinical and mobile-sensing data and is not affiliated with or endorsed by the authors of these projects.

Developed at the [AI for Health Institute](https://aihealth.wustl.edu/), Washington University in St. Louis.
