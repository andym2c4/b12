from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.modelos.model_xgboost import cargar_artefactos, predecir

MODEL_NAME = "XGBoost_P5_Platt"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DASHBOARD_DIR = PROJECT_ROOT / "dashboard"

EstadoSolicitud = Literal["aprobado", "desaprobado", "revision_manual"]

ESTADO_POR_BANDA: dict[str, EstadoSolicitud] = {
    "1_MUY_BAJO": "aprobado",
    "2_BAJO": "aprobado",
    "3_MEDIO": "revision_manual",
    "4_ALTO": "revision_manual",
    "5_MUY_ALTO": "desaprobado",
}


class EvaluarFraudeRequest(BaseModel):
    solicitud_id: str | None = Field(default=None, examples=["SOL-000123"])
    solicitud: dict[str, Any]


class EvaluarFraudeResponse(BaseModel):
    solicitud_id: str | None
    modelo: str
    probabilidad_fraude: float = Field(
        description="Probabilidad original de fraude emitida por el modelo, sin calibracion Platt."
    )
    probabilidad_fraude_calibrada: float = Field(
        description="Probabilidad calibrada usada para bandas, estado operativo y calculos economicos."
    )
    estado_solicitud: EstadoSolicitud
    banda_riesgo: str
    accion_modelo: str


class HealthResponse(BaseModel):
    status: Literal["ok"]
    modelo: str


@lru_cache(maxsize=1)
def get_artefactos() -> dict[str, Any]:
    return cargar_artefactos()


def estado_desde_banda(banda: str) -> EstadoSolicitud:
    try:
        return ESTADO_POR_BANDA[banda]
    except KeyError as exc:
        raise ValueError(f"Banda de riesgo no reconocida: {banda}") from exc


app = FastAPI(title="GlobalBank Fraud API", version="1.0.0")

if DASHBOARD_DIR.exists():
    app.mount("/dashboard", StaticFiles(directory=str(DASHBOARD_DIR), html=True), name="dashboard")


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    get_artefactos()
    return HealthResponse(status="ok", modelo=MODEL_NAME)


@app.get("/v1/modelos/xgboost/politica")
def obtener_politica_xgboost() -> dict[str, Any]:
    artefactos = get_artefactos()
    return {
        "modelo": MODEL_NAME,
        "politica": "policy_c_5_bandas",
        "cutoffs": artefactos["politica"],
        "estado_por_banda": ESTADO_POR_BANDA,
    }


@app.post("/v1/solicitudes/evaluar-fraude", response_model=EvaluarFraudeResponse)
def evaluar_fraude(body: EvaluarFraudeRequest) -> EvaluarFraudeResponse:
    try:
        pred = predecir(body.solicitud, get_artefactos())
        estado = estado_desde_banda(pred["banda"])
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=422, detail=f"Campo faltante o invalido: {exc}") from exc

    return EvaluarFraudeResponse(
        solicitud_id=body.solicitud_id,
        modelo=MODEL_NAME,
        probabilidad_fraude=pred["pd_orig"],
        probabilidad_fraude_calibrada=pred["pd_cal"],
        estado_solicitud=estado,
        banda_riesgo=pred["banda"],
        accion_modelo=pred["accion"],
    )
