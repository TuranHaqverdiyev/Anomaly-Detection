from typing import Dict, Optional, Sequence, Tuple
from collections import deque
import numpy as np

class RollingZScoreDetector:
    def __init__(self, window: int = 200, thresh: float = 3.0):
        self.window = window
        self.thresh = thresh
        self.buffers: Dict[str, deque] = {}

    def score(self, features: Dict[str, float]) -> Tuple[float, bool]:
        # Compute per-feature z, take max abs
        scores = []
        for k, v in features.items():
            buf = self.buffers.setdefault(k, deque(maxlen=self.window))
            if len(buf) >= 10:
                mu = np.mean(buf)
                sigma = np.std(buf) + 1e-8
                z = abs((v - mu) / sigma)
                scores.append(z)
            buf.append(v)
        s = float(max(scores)) if scores else 0.0
        return s, (s >= self.thresh)

class CustomModelDetector:
    """Wrap a user-provided model loaded from .joblib for scoring.

    Supported model interfaces (checked in order):
      - score_one(dict[str,float]) -> float
      - predict_proba([[features...]]) -> [p0, p1] or scalar
      - decision_function([[features...]]) -> score
      - predict([[features...]]) -> label (1 means anomaly)

    If vectorized APIs are used, feature_order determines input order.
    threshold decides anomaly classification from score (default 0.5).
    """

    def __init__(
        self,
        model: object,
        feature_order: Optional[Sequence[str]] = None,
        threshold: Optional[float] = None,
    ) -> None:
        self.model = model
        self.feature_order = list(feature_order) if feature_order else None
        self.threshold = 0.5 if threshold is None else float(threshold)

    def _vector(self, x: Dict[str, float]):
        order = self.feature_order or sorted(x.keys())
        return [float(x.get(k, 0.0)) for k in order]

    def score(self, x: Dict[str, float]) -> Tuple[float, bool]:
        m = self.model
        # dict-based scoring
        if hasattr(m, "score_one"):
            s = float(m.score_one(x))  # type: ignore[attr-defined]
            return s, s >= self.threshold
        vec = [self._vector(x)]
        # proba
        if hasattr(m, "predict_proba"):
            proba = m.predict_proba(vec)  # type: ignore[attr-defined]
            try:
                proba1 = float(proba[0][1])
            except Exception:
                proba1 = float(proba[0])
            return proba1, proba1 >= self.threshold
        # decision function
        if hasattr(m, "decision_function"):
            s = float(m.decision_function(vec)[0])  # type: ignore[attr-defined]
            return s, s >= self.threshold
        # label
        if hasattr(m, "predict"):
            y = m.predict(vec)[0]  # type: ignore[attr-defined]
            try:
                s = float(y)
            except Exception:
                s = 1.0 if int(y) == 1 else 0.0
            return s, s >= self.threshold
        raise RuntimeError("Uploaded model doesn't expose a supported interface")

class RiverHalfSpaceTreesDetector:
    def __init__(self):
        try:
            from importlib import import_module
            river = import_module("river")
            preprocessing = getattr(river, "preprocessing")
            anomaly = getattr(river, "anomaly")
        except Exception as e:  # pragma: no cover
            raise RuntimeError("river not available") from e
        self.model = preprocessing.StandardScaler() | anomaly.HalfSpaceTrees()

    def score(self, features: Dict[str, float]):
        x = features
        s = float(self.model.score_one(x))
        self.model = self.model.learn_one(x)
        return s, False  # thresholding handled externally


class EMADetector:
    """Simple exponential moving average deviation detector.

    Maintains per-feature EMA and EMA(abs(residual)). Score is max z-like ratio.
    """
    def __init__(self, alpha: float = 0.1, thresh: float = 3.0):
        self.alpha = alpha
        self.thresh = thresh
        self.state: Dict[str, Dict[str, float]] = {}

    def score(self, features: Dict[str, float]):
        scores = []
        for k, v in features.items():
            st = self.state.setdefault(k, {"ema": float(v), "ema_res": 0.0})
            ema = st["ema"]
            resid = abs(v - ema)
            ema_res = st["ema_res"]
            # update
            st["ema"] = (1 - self.alpha) * ema + self.alpha * v
            st["ema_res"] = (1 - self.alpha) * ema_res + self.alpha * resid
            denom = st["ema_res"] + 1e-8
            scores.append(abs(v - st["ema"]) / denom)
        s = float(max(scores)) if scores else 0.0
        return s, s >= self.thresh


class SKLearnIsolationForestDetector:
    def __init__(self, threshold: float = 0.0):
        from sklearn.ensemble import IsolationForest  # type: ignore
        self.model = IsolationForest(n_estimators=100, contamination="auto", random_state=42)
        self.threshold = threshold
        self.fitted = False

    def score(self, features: Dict[str, float]):
        import numpy as np
        x = np.array([[float(v) for v in sorted(features.values())]])
        if not self.fitted:
            # partial fit via refit first time
            self.model.fit(x)
            self.fitted = True
        score = -float(self.model.score_samples(x)[0])  # higher = more anomalous
        return score, score >= self.threshold


class SKLearnOneClassSVMDetector:
    def __init__(self, threshold: float = 0.0):
        from sklearn.svm import OneClassSVM  # type: ignore
        self.model = OneClassSVM(gamma="auto", kernel="rbf", nu=0.1)
        self.threshold = threshold
        self.fitted = False

    def score(self, features: Dict[str, float]):
        import numpy as np
        x = np.array([[float(v) for v in sorted(features.values())]])
        if not self.fitted:
            try:
                self.model.fit(x)
                self.fitted = True
            except Exception:
                pass
        # decision_function: positive for inliers, negative for outliers
        try:
            decision = float(self.model.decision_function(x)[0])
        except Exception:
            decision = 0.0
        score = -decision  # invert so higher=more anomalous
        return score, score >= self.threshold
