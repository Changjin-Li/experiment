import numpy as np

from dcrm.rfwm.decision.hazard_prior import HazardEvent, HazardPrior
from dcrm.rfwm.decision.risk_ranking import cvar, rank_candidates, risk_adjusted_scores


def test_cvar_worst_tail():
    scores = [0.1, 0.2, 0.9]
    assert np.isclose(cvar(scores, alpha=1.0 / 3.0), 0.1)
    assert np.isclose(cvar(scores, alpha=0.5), 0.15)


def test_risk_adjusted_ranking_penalizes_variance_and_hazard():
    mean = np.array([0.9, 0.85])
    var = np.array([0.0, 0.25])
    hazard = np.array([0.9, 0.0])
    adjusted = risk_adjusted_scores(mean, var, hazard, w_var=1.0, w_hazard=1.0)
    assert adjusted[1] > adjusted[0]
    assert rank_candidates(adjusted)[0] == 1


def test_hazard_prior_peaks_near_event():
    prior = HazardPrior(bandwidth=0.5)
    prior.add(HazardEvent("cut_in", time_offset=1.0, severity=1.0))
    assert prior.risk_at(1.0) > prior.risk_at(3.0)
