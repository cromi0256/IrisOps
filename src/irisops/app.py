import base64
from contextlib import asynccontextmanager
import io
from pathlib import Path
import threading
from typing import Any

from fastapi import FastAPI, HTTPException
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pydantic import BaseModel, Field
import shap

MODELS_DIR = Path(__file__).resolve().parent / "models"
IRIS_TARGET_NAMES = ["setosa", "versicolor", "virginica"]

_plot_lock = threading.Lock()
_models: dict[str, Any] = {}


def load_models(models_dir: Path = MODELS_DIR) -> dict[str, Any]:
    """Load serialized EBM, anomaly detection, and SHAP explainer models."""
    loaded: dict[str, Any] = {}
    for name in ("ebm", "anomaly", "shap"):
        path = models_dir / f"{name}.joblib"
        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {path}")
        loaded[name] = joblib.load(path)
    return loaded


@asynccontextmanager
async def lifespan(_app: FastAPI):
    _models.clear()
    _models.update(load_models())
    yield
    _models.clear()


app = FastAPI(
    title="IrisOps API",
    description="Iris classification (EBM), anomaly detection (IsolationForest), and SHAP waterfall explanation API.",
    version="0.1.0",
    lifespan=lifespan,
)


class IrisFeatures(BaseModel):
    sepal_length: float = Field(..., gt=0, le=20, description="sepal length (cm)")
    sepal_width: float = Field(..., gt=0, le=20, description="sepal width (cm)")
    petal_length: float = Field(..., gt=0, le=20, description="petal length (cm)")
    petal_width: float = Field(..., gt=0, le=20, description="petal width (cm)")


class EbmPrediction(BaseModel):
    target: int
    target_name: str
    local_explain_plotly_json: str


class AnomalyPrediction(BaseModel):
    score: float
    is_anomaly: bool


class ShapPrediction(BaseModel):
    waterfall_plot_base64: str


class PredictResponse(BaseModel):
    ebm: EbmPrediction
    anomaly: AnomalyPrediction
    shap: ShapPrediction


def _render_waterfall_base64(explanation: shap.Explanation) -> str:
    """Render a SHAP waterfall plot to a base64-encoded PNG string."""
    buf = io.BytesIO()
    with _plot_lock:
        plt.close("all")
        shap.plots.waterfall(explanation, show=False)
        fig = plt.gcf()
        fig.savefig(buf, format="png", bbox_inches="tight", dpi=150)
        plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


@app.get("/")
def root() -> dict[str, Any]:
    return {
        "service": "IrisOps API",
        "docs": "/docs",
        "health": "/health",
        "predict": "/predict",
    }


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "models_loaded": sorted(_models.keys()),
    }


@app.post("/predict", response_model=PredictResponse)
def predict(features: IrisFeatures) -> PredictResponse:
    if not all(k in _models for k in ("ebm", "anomaly", "shap")):
        raise HTTPException(status_code=503, detail="Models are not loaded.")

    x = np.array(
        [
            [
                features.sepal_length,
                features.sepal_width,
                features.petal_length,
                features.petal_width,
            ]
        ],
        dtype=float,
    )

    ebm = _models["ebm"]
    anomaly = _models["anomaly"]
    explainer = _models["shap"]

    target = int(ebm.predict(x)[0])
    local_explain_fig = ebm.explain_local(x).visualize(0)
    local_explain_plotly_json = local_explain_fig.to_json()

    score = float(anomaly.score_samples(x)[0])
    is_anomaly = bool(anomaly.predict(x)[0] == -1)

    shap_values = explainer(x)
    waterfall_b64 = _render_waterfall_base64(shap_values[0])

    return PredictResponse(
        ebm=EbmPrediction(
            target=target,
            target_name=IRIS_TARGET_NAMES[target],
            local_explain_plotly_json=local_explain_plotly_json,
        ),
        anomaly=AnomalyPrediction(
            score=score,
            is_anomaly=is_anomaly,
        ),
        shap=ShapPrediction(
            waterfall_plot_base64=waterfall_b64,
        ),
    )
