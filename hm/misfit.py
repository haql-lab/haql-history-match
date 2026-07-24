"""Misfit calculation for history matching."""
from dataclasses import dataclass
from typing import Dict, List, Optional


@dataclass
class MisfitResult:
    total: float
    p_inj_misfit: float
    p_prod_misfit: float
    sg_misfit: float
    components: Dict[str, float]


def compute_misfit(
    predicted: dict,
    target: dict,
    weights: Optional[Dict[str, float]] = None,
) -> MisfitResult:
    """Compute weighted misfit between predicted and target well results."""
    if weights is None:
        weights = {"p_inj": 1.0, "p_prod": 1.0, "sg": 0.5}

    p_inj_misfit = 0.0
    p_prod_misfit = 0.0
    sg_misfit = 0.0

    if "p_inj_psi" in predicted and "p_inj_psi" in target:
        p_inj_misfit = abs(predicted["p_inj_psi"] - target["p_inj_psi"])

    if "p_prod_psi" in predicted and "p_prod_psi" in target:
        p_prod_misfit = abs(predicted["p_prod_psi"] - target["p_prod_psi"])

    if "sg_prod" in predicted and "sg_prod" in target:
        sg_misfit = abs(predicted["sg_prod"] - target["sg_prod"])

    total = (
        weights.get("p_inj", 1.0) * p_inj_misfit +
        weights.get("p_prod", 1.0) * p_prod_misfit +
        weights.get("sg", 0.5) * sg_misfit
    )

    return MisfitResult(
        total=total,
        p_inj_misfit=p_inj_misfit,
        p_prod_misfit=p_prod_misfit,
        sg_misfit=sg_misfit,
        components={
            "p_inj_misfit_psi": p_inj_misfit,
            "p_prod_misfit_psi": p_prod_misfit,
            "sg_misfit_pct": sg_misfit,
        },
    )