from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARTIFACT_DIR = PROJECT_ROOT / "models" / "xgboost"

MODEL_PATH = ARTIFACT_DIR / "xgb_fraude_p5_v2.json"
CALIBRATOR_PATH = ARTIFACT_DIR / "platt_calibrator_v2.pkl"
FEATURES_PATH = ARTIFACT_DIR / "features_p5_v2.json"
POLICY_PATH = ARTIFACT_DIR / "policy_c_cutoffs_v2.json"

TARGET = "fraud_bool"
SENTINEL_VARS = (
    "prev_address_months_count",
    "current_address_months_count",
    "bank_months_count",
    "device_distinct_emails_8w",
)

DEVICE_OS_MAPPING = {
    "linux": 0,
    "macintosh": 1,
    "other": 2,
    "windows": 3,
    "x11": 4,
}

POLICY_ACTIONS = {
    "5_MUY_ALTO": "Bloqueo automatico",
    "4_ALTO": "Revision manual",
    "3_MEDIO": "Step-up auth (OTP)",
    "2_BAJO": "Monitoreo pasivo",
    "1_MUY_BAJO": "Pasa sin friccion",
}

INTERVENTION_BANDS = frozenset({"5_MUY_ALTO", "4_ALTO", "3_MEDIO"})


def _read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def cargar_modelo(path: str | Path = MODEL_PATH):
    try:
        import xgboost as xgb
    except ImportError as exc:
        raise ImportError(
            "Falta instalar xgboost. Ejecuta `uv sync` despues de actualizar dependencias."
        ) from exc

    model = xgb.XGBClassifier()
    model.load_model(str(path))
    return model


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


def _to_dataframe(solicitudes: dict[str, Any] | pd.DataFrame) -> pd.DataFrame:
    if isinstance(solicitudes, pd.DataFrame):
        return solicitudes.copy()
    return pd.DataFrame([solicitudes])


def _normalizar_device_os(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return series

    normalized = series.astype(str).str.strip().str.lower()
    encoded = normalized.map(DEVICE_OS_MAPPING)
    unknown = sorted(normalized[encoded.isna()].dropna().unique().tolist())
    if unknown:
        raise ValueError(f"device_os contiene categorias no vistas en entrenamiento: {unknown}")
    return encoded


def _crear_ratio(df: pd.DataFrame, col: str, numerador: str, denominador: str) -> None:
    if col in df.columns:
        return
    if {numerador, denominador}.issubset(df.columns):
        den = pd.to_numeric(df[denominador], errors="coerce")
        num = pd.to_numeric(df[numerador], errors="coerce")
        df[col] = np.where(den == 0, np.nan, num / den)


def crear_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    for col in SENTINEL_VARS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col].replace(-1, np.nan), errors="coerce")

    _crear_ratio(df, "velocity_ratio_24h_4w", "velocity_24h", "velocity_4w")
    _crear_ratio(df, "velocity_ratio_6h_24h", "velocity_6h", "velocity_24h")

    if "velocity_diff_24h_4w" not in df.columns and {"velocity_24h", "velocity_4w"}.issubset(df.columns):
        df["velocity_diff_24h_4w"] = df["velocity_24h"] - df["velocity_4w"]

    if "velocity_diff_6h_24h" not in df.columns and {"velocity_6h", "velocity_24h"}.issubset(df.columns):
        df["velocity_diff_6h_24h"] = df["velocity_6h"] - df["velocity_24h"]

    _crear_ratio(df, "credit_to_income_ratio", "proposed_credit_limit", "income")

    if "flag_multi_email_device" not in df.columns and "device_distinct_emails_8w" in df.columns:
        df["flag_multi_email_device"] = (df["device_distinct_emails_8w"] >= 2).astype(int)

    if "flag_os_not_windows" not in df.columns and "device_os" in df.columns:
        normalized_os = df["device_os"].astype(str).str.strip().str.lower()
        df["flag_os_not_windows"] = normalized_os.isin(["linux", "x11"]).astype(int)

    if "phone_validity" not in df.columns:
        if {"phone_home_valid", "phone_mobile_valid"}.issubset(df.columns):
            df["phone_validity"] = df["phone_home_valid"] + df["phone_mobile_valid"]

    if "flag_low_match_free_email" not in df.columns:
        if {"name_email_similarity", "email_is_free"}.issubset(df.columns):
            df["flag_low_match_free_email"] = (
                (df["name_email_similarity"] < 0.3) & (df["email_is_free"] == 1)
            ).astype(int)

    if "flag_prev_address_missing" not in df.columns and "prev_address_months_count" in df.columns:
        df["flag_prev_address_missing"] = df["prev_address_months_count"].isna().astype(int)

    if "flag_bank_months_missing" not in df.columns and "bank_months_count" in df.columns:
        df["flag_bank_months_missing"] = df["bank_months_count"].isna().astype(int)

    if "device_os" in df.columns:
        df["device_os"] = _normalizar_device_os(df["device_os"])

    return df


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
    logodds = modelo.predict(X, output_margin=True)
    pd_cal = calibrador.predict_proba(logodds.reshape(-1, 1))[:, 1]

    result = pd.DataFrame(
        {
            "PD_ORIG": pd_orig,
            "PD_CAL": pd_cal,
        }
    )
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
