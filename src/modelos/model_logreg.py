from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARTIFACT_DIR = PROJECT_ROOT / "models" / "logreg"
ARTIFACT_PATH = ARTIFACT_DIR / "logreg_fraude_v1.joblib"


def cargar_artefactos(path: str | Path = ARTIFACT_PATH) -> dict[str, Any]:
    artefacto = joblib.load(path)
    if not isinstance(artefacto, dict):
        raise TypeError(f"El artefacto LogReg debe ser un dict, recibido: {type(artefacto)!r}")

    required = {
        "modelo",
        "scaler",
        "features",
        "threshold",
        "sentinels",
        "estrategias_missing",
        "medianas",
    }
    missing = required - set(artefacto)
    if missing:
        raise ValueError(f"Faltan llaves requeridas en artefacto LogReg: {sorted(missing)}")

    return artefacto


def cargar_modelo(path: str | Path = ARTIFACT_PATH) -> dict[str, Any]:
    return cargar_artefactos(path)


def _to_dataframe(solicitudes: dict[str, Any] | pd.DataFrame) -> pd.DataFrame:
    if isinstance(solicitudes, pd.DataFrame):
        return solicitudes.copy()
    return pd.DataFrame([solicitudes])


def _features_base(features: list[str]) -> list[str]:
    return [feature for feature in features if not feature.endswith("_was_missing")]


def _crear_indicadores_missing(df: pd.DataFrame, artefacto: dict[str, Any]) -> None:
    sentinels = artefacto["sentinels"]
    estrategias = artefacto["estrategias_missing"]

    for col, info in estrategias.items():
        if info.get("estrategia") != "indicator_plus_impute" or col not in df.columns:
            continue

        sentinel = sentinels.get(col)
        if sentinel is None:
            df[f"{col}_was_missing"] = df[col].isna().astype(int)
        else:
            df[f"{col}_was_missing"] = ((df[col] == sentinel) | df[col].isna()).astype(int)


def _aplicar_sentinels(df: pd.DataFrame, artefacto: dict[str, Any]) -> None:
    for col, sentinel in artefacto["sentinels"].items():
        if col in df.columns:
            df[col] = df[col].replace(sentinel, np.nan)


def _imputar_medianas(df: pd.DataFrame, artefacto: dict[str, Any]) -> None:
    for col, mediana in artefacto["medianas"].items():
        if col in df.columns:
            df[col] = df[col].fillna(float(mediana))


def preprocesar(
    solicitudes: dict[str, Any] | pd.DataFrame,
    artefacto: dict[str, Any] | None = None,
) -> pd.DataFrame:
    artefacto = artefacto or cargar_artefactos()
    features = list(artefacto["features"])
    df = _to_dataframe(solicitudes)

    _crear_indicadores_missing(df, artefacto)
    _aplicar_sentinels(df, artefacto)
    _imputar_medianas(df, artefacto)

    missing = [col for col in features if col not in df.columns]
    if missing:
        missing_base = [col for col in _features_base(features) if col not in df.columns]
        if missing_base:
            raise ValueError(f"Faltan features base requeridas por LogReg: {missing_base}")
        raise ValueError(f"Faltan features requeridas por LogReg: {missing}")

    X = df[features].apply(pd.to_numeric, errors="raise")
    null_cols = X.columns[X.isna().any()].tolist()
    if null_cols:
        raise ValueError(f"Quedaron nulos sin imputar en features LogReg: {null_cols}")

    X_scaled = artefacto["scaler"].transform(X)
    return pd.DataFrame(X_scaled, columns=features, index=X.index)


def predecir_lote(
    solicitudes: dict[str, Any] | pd.DataFrame,
    artefacto: dict[str, Any] | None = None,
) -> pd.DataFrame:
    artefacto = artefacto or cargar_artefactos()
    X = preprocesar(solicitudes, artefacto)

    score = artefacto["modelo"].predict_proba(X)[:, 1]
    threshold = float(artefacto["threshold"])

    return pd.DataFrame(
        {
            "SCORE_FRAUDE": score,
            "ES_FRAUDE": score >= threshold,
            "THRESHOLD_USADO": threshold,
        },
        index=X.index,
    )


def predecir(
    solicitud: dict[str, Any],
    artefacto: dict[str, Any] | None = None,
) -> dict[str, Any]:
    row = predecir_lote(solicitud, artefacto).iloc[0]
    return {
        "score_fraude": round(float(row["SCORE_FRAUDE"]), 6),
        "es_fraude": bool(row["ES_FRAUDE"]),
        "threshold_usado": round(float(row["THRESHOLD_USADO"]), 6),
    }
