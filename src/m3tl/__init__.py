"""M3TL: Multi-Modal Multi-Task Learning for multi-dimensional surgical outcomes.

Reference implementation for:
    Xu et al. "Predicting Multi-dimensional Surgical Outcomes with Multi-modal Mobile
    Sensing: A Case Study with Patients Undergoing Lumbar Spine Surgery."
    Proc. ACM IMWUT 8(2), Article 81, 2024. https://doi.org/10.1145/3659628
"""

from . import features
from .model import M3TLNet, M3TLRegressor
from .pipeline import LOOCVResult, M3TLPipeline, loocv_predict, regression_metrics
from .selection import MultiTaskSparseGroupLasso
from .synthetic import EMA_DOMAINS, OUTCOMES, SyntheticSpineCohort, make_synthetic_cohort

__version__ = "0.1.0"


def build_features(cohort: SyntheticSpineCohort, domains=EMA_DOMAINS) -> dict:
    """Run the full feature pipeline on raw data; returns ``{modality: DataFrame}``.

    Works for any object with ``clinical``, ``ema`` and ``minutes`` attributes laid out
    like :class:`SyntheticSpineCohort`.
    """
    comp = features.domain_composites(cohort.ema, domains)
    names = list(domains)
    ema = features.ema_statistical_features(comp, names).join(features.ema_temporal_features(comp, names))
    daily = features.daily_wearable_features(cohort.minutes)
    wear = features.ssa_trend_features(daily)
    coupling = features.ema_wearable_coupling(comp, cohort.minutes, names)
    idx = cohort.clinical.index
    return {
        "clinical": cohort.clinical,
        "ema": ema.reindex(idx),
        "wearable": wear.reindex(idx),
        "ema_x_wearable": coupling.reindex(idx),
    }


__all__ = [
    "features",
    "M3TLNet",
    "M3TLRegressor",
    "M3TLPipeline",
    "MultiTaskSparseGroupLasso",
    "loocv_predict",
    "regression_metrics",
    "LOOCVResult",
    "make_synthetic_cohort",
    "SyntheticSpineCohort",
    "build_features",
    "EMA_DOMAINS",
    "OUTCOMES",
]
