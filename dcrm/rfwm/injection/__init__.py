"""Schema-conditioned memory initialisation for the video rollout.

Only the numpy descriptor is re-exported here so the package stays importable
without torch; the gate lives in :mod:`dcrm.rfwm.injection.gate`.
"""

from dcrm.rfwm.injection.features import FEATURE_NAMES, feature_vector, normalize_features

__all__ = ["FEATURE_NAMES", "feature_vector", "normalize_features"]
