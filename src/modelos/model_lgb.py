from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    from .model_xgboost import (
        INTERVENTION_BANDS,
        POLICY_ACTIONS,
        TARGET,
        crear_features,
    )
except ImportError:
    from model_xgboost import (
        INTERVENTION_BANDS,
        POLICY_ACTIONS,
        TARGET,
        crear_features,
    )


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARTIFACT_DIR = PROJECT_ROOT / "models" / "lightgbm"

MODEL_PATH = ARTIFACT_DIR / "lgb_fraude_p5_v1.pkl"
CALIBRATOR_PATH = ARTIFACT_DIR / "platt_calibrator_v1.pkl"
FEATURES_PATH = ARTIFACT_DIR / "features_p5_v1.json"
POLICY_PATH = ARTIFACT_DIR / "policy_c_cutoffs_v1.json"


def _read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def _to_dataframe(solicitudes: dict[str, Any] | pd.DataFrame) -> pd.DataFrame:
    if isinstance(solicitudes, pd.DataFrame):
        return solicitudes.copy()
    return pd.DataFrame([solicitudes])


def cargar_modelo(path: str | Path = MODEL_PATH):
    with Path(path).open("rb") as file:
        return pickle.load(file)


def cargar_calibrador(path: str | Path = CALIBRATOR_PATH):
    with Path(path).open("rb") as file:
        return pickle.load(file)


def cargar_features(path: str | Path = FEATURES_PATH) -> list[str]:
    features = _read_json(Path(path))
    if not isinstance(features, list):
        raise ValueError(f"El archivo de features no contiene una lista: {path}")
    return features


def cargar_politica(path: str | Path = POLICY_PATH) -> dict[str, float]:
    policy = _read_json(Path(path))
    required = {"P_BAJO", "P_MEDIO", "P_ALTO", "P_MUY_ALTO"}
    missing = required - set(policy)
    if missing:
        raise ValueError(f"Faltan cortes en politica de bandas: {sorted(missing)}")
    return {key: float(policy[key]) for key in required}


def cargar_artefactos(base_dir: str | Path = ARTIFACT_DIR) -> dict[str, Any]:
    base = Path(base_dir)
    return {
        "modelo": cargar_modelo(base / MODEL_PATH.name),
        "calibrador": cargar_calibrador(base / CALIBRATOR_PATH.name),
        "features": cargar_features(base / FEATURES_PATH.name),
        "politica": cargar_politica(base / POLICY_PATH.name),
    }


def preprocesar(
    solicitudes: dict[str, Any] | pd.DataFrame,
    features: list[str] | None = None,
) -> pd.DataFrame:
    features = features or cargar_features()
    df = crear_features(_to_dataframe(solicitudes))

    missing = [col for col in features if col not in df.columns]
    if missing:
        raise ValueError(f"Faltan features requeridas por el modelo: {missing}")

    return df[features].apply(pd.to_numeric, errors="raise")


def obtener_raw_score(modelo, X: pd.DataFrame) -> np.ndarray:
    try:
        raw_score = modelo.predict(X, raw_score=True)
    except TypeError:
        raw_score = None

    if raw_score is not None:
        return np.asarray(raw_score, dtype=float)

    pd_orig = np.clip(modelo.predict_proba(X)[:, 1], 1e-6, 1 - 1e-6)
    return np.log(pd_orig / (1 - pd_orig))


def asignar_banda(pd_cal: float, politica: dict[str, float] | None = None) -> str:
    politica = politica or cargar_politica()
    if pd.isna(pd_cal):
        return "1_MUY_BAJO"
    if pd_cal > politica["P_MUY_ALTO"]:
        return "5_MUY_ALTO"
    if pd_cal > politica["P_ALTO"]:
        return "4_ALTO"
    if pd_cal > politica["P_MEDIO"]:
        return "3_MEDIO"
    if pd_cal > politica["P_BAJO"]:
        return "2_BAJO"
    return "1_MUY_BAJO"


def predecir_lote(
    solicitudes: dict[str, Any] | pd.DataFrame,
    artefactos: dict[str, Any] | None = None,
) -> pd.DataFrame:
    artefactos = artefactos or cargar_artefactos()
    features = artefactos["features"]
    modelo = artefactos["modelo"]
    calibrador = artefactos["calibrador"]
    politica = artefactos["politica"]

    X = preprocesar(solicitudes, features)
    pd_orig = modelo.predict_proba(X)[:, 1]
    raw_score = obtener_raw_score(modelo, X)
    pd_cal = calibrador.predict_proba(raw_score.reshape(-1, 1))[:, 1]

    result = pd.DataFrame({"PD_ORIG": pd_orig, "PD_CAL": pd_cal})
    result["BANDA"] = result["PD_CAL"].apply(lambda value: asignar_banda(value, politica))
    result["ACCION"] = result["BANDA"].map(POLICY_ACTIONS)
    result["INTERVENIDO"] = result["BANDA"].isin(INTERVENTION_BANDS)
    return result


def predecir(
    solicitud: dict[str, Any],
    artefactos: dict[str, Any] | None = None,
) -> dict[str, Any]:
    row = predecir_lote(solicitud, artefactos).iloc[0]
    return {
        "pd_orig": round(float(row["PD_ORIG"]), 6),
        "pd_cal": round(float(row["PD_CAL"]), 6),
        "banda": row["BANDA"],
        "accion": row["ACCION"],
        "intervenido": bool(row["INTERVENIDO"]),
    }
