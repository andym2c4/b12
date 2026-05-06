from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

try:
    from ..datos.preparar_split import crear_split_xgboost
except ImportError:
    from src.datos.preparar_split import crear_split_xgboost

try:
    from .model_lgb import (
        ARTIFACT_DIR,
        CALIBRATOR_PATH,
        FEATURES_PATH,
        MODEL_PATH,
        POLICY_PATH,
        TARGET,
        obtener_raw_score,
    )
    from .model_xgboost import crear_features
except ImportError:
    from model_lgb import (
        ARTIFACT_DIR,
        CALIBRATOR_PATH,
        FEATURES_PATH,
        MODEL_PATH,
        POLICY_PATH,
        TARGET,
        obtener_raw_score,
    )
    from model_xgboost import crear_features


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "Base.csv"
DEFAULT_REPORT_DIR = PROJECT_ROOT / "reports" / "lightgbm"
MANIFEST_PATH = ARTIFACT_DIR / "manifest_v1.json"

DEFAULT_LGB_PARAMS = {
    "objective": "binary",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "max_depth": -1,
    "subsample": 0.8,
    "colsample_bytree": 0.7,
    "min_child_samples": 30,
    "reg_lambda": 10.0,
    "reg_alpha": 5.0,
    "n_estimators": 300,
    "random_state": 123,
    "verbosity": -1,
}

POLICY_PERCENTILES = {
    "P_BAJO": 0.50,
    "P_MEDIO": 0.75,
    "P_ALTO": 0.90,
    "P_MUY_ALTO": 0.97,
}


def leer_json(path: Path):
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def preparar_dataset(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    df = crear_features(df)
    missing = [col for col in features + ["month", TARGET] if col not in df.columns]
    if missing:
        raise ValueError(f"Faltan columnas para entrenar LightGBM: {missing}")
    return df[features + ["month", TARGET]].copy()


def calcular_metricas(modelo, X: pd.DataFrame, y: pd.Series, particion: str) -> dict:
    p = modelo.predict_proba(X)[:, 1]
    auc = roc_auc_score(y, p)
    pr_auc = average_precision_score(y, p)
    prev = y.mean()
    return {
        "particion": particion,
        "n": len(y),
        "prevalencia": prev,
        "auc": auc,
        "gini": 2 * auc - 1,
        "pr_auc": pr_auc,
        "pr_auc_vs_prev": pr_auc / prev if prev > 0 else None,
    }


def guardar_importancia(modelo, features: list[str], output_path: Path) -> None:
    booster = modelo.booster_
    df_imp = pd.DataFrame(
        {
            "feature": features,
            "gain": booster.feature_importance(importance_type="gain"),
            "split": booster.feature_importance(importance_type="split"),
        }
    ).sort_values("gain", ascending=False)

    for col in ("gain", "split"):
        total = df_imp[col].sum()
        df_imp[f"{col}_pct"] = (df_imp[col] / total * 100) if total else 0

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_imp.to_csv(output_path, index=False)


def construir_manifest(
    *,
    features: list[str],
    params: dict,
    politica: dict[str, float],
    oot_month: int,
    metricas_oot: dict,
) -> dict:
    return {
        "model_name": MODEL_PATH.stem,
        "source_module": "src.modelos.entrenar_lgb",
        "model_artifact": str(MODEL_PATH.relative_to(PROJECT_ROOT)),
        "calibrator_artifact": str(CALIBRATOR_PATH.relative_to(PROJECT_ROOT)),
        "features_artifact": str(FEATURES_PATH.relative_to(PROJECT_ROOT)),
        "policy_artifact": str(POLICY_PATH.relative_to(PROJECT_ROOT)),
        "policy_name": "policy_c_5_bandas",
        "policy_cutoffs": politica,
        "policy_percentiles": POLICY_PERCENTILES,
        "target": TARGET,
        "oot_month": oot_month,
        "features": features,
        "final_model_params": params,
        "oot_metrics": {
            "gini": round(float(metricas_oot["gini"]), 6),
            "pr_auc": round(float(metricas_oot["pr_auc"]), 6),
        },
    }


def entrenar(args: argparse.Namespace) -> None:
    try:
        import lightgbm as lgb
    except ImportError as exc:
        raise ImportError("Falta instalar lightgbm. Ejecuta `uv sync`.") from exc

    artifact_dir = Path(args.artifact_dir)
    report_dir = Path(args.report_dir)
    features = leer_json(artifact_dir / FEATURES_PATH.name)

    df = pd.read_csv(args.data)
    df_model = preparar_dataset(df, features)
    split = crear_split_xgboost(df_model, oot_month=args.oot_month)
    train, test, oot = split.train, split.test, split.oot

    X_tr, y_tr = train[features], train[TARGET]
    X_te, y_te = test[features], test[TARGET]
    X_oo, y_oo = oot[features], oot[TARGET]

    n_neg = (y_tr == 0).sum()
    n_pos = (y_tr == 1).sum()
    scale_pos_weight = n_neg / n_pos

    params = {**DEFAULT_LGB_PARAMS, "scale_pos_weight": scale_pos_weight}
    modelo = lgb.LGBMClassifier(**params)
    modelo.fit(
        X_tr,
        y_tr,
        eval_set=[(X_te, y_te)],
        eval_metric=["auc", "average_precision"],
    )

    artifact_dir.mkdir(parents=True, exist_ok=True)
    with (artifact_dir / MODEL_PATH.name).open("wb") as file:
        pickle.dump(modelo, file)

    raw_score_test = obtener_raw_score(modelo, X_te)
    calibrador = LogisticRegression()
    calibrador.fit(raw_score_test.reshape(-1, 1), y_te)
    with (artifact_dir / CALIBRATOR_PATH.name).open("wb") as file:
        pickle.dump(calibrador, file)

    pd_cal_test = calibrador.predict_proba(raw_score_test.reshape(-1, 1))[:, 1]
    cortes = {
        key: float(pd.Series(pd_cal_test).quantile(percentile))
        for key, percentile in POLICY_PERCENTILES.items()
    }
    with (artifact_dir / POLICY_PATH.name).open("w", encoding="utf-8") as file:
        json.dump(cortes, file, indent=4)

    metricas = pd.DataFrame(
        [
            calcular_metricas(modelo, X_tr, y_tr, "TRAIN"),
            calcular_metricas(modelo, X_te, y_te, "TEST"),
            calcular_metricas(modelo, X_oo, y_oo, "OOT"),
        ]
    )
    metrics_path = report_dir / "metrics" / "metricas_modelo_final_v1.csv"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metricas.to_csv(metrics_path, index=False)

    guardar_importancia(
        modelo,
        features,
        report_dir / "importances" / "01_modelo_final_importance.csv",
    )

    manifest = construir_manifest(
        features=features,
        params=params,
        politica=cortes,
        oot_month=args.oot_month,
        metricas_oot=metricas.loc[metricas["particion"] == "OOT"].iloc[0].to_dict(),
    )
    with (artifact_dir / MANIFEST_PATH.name).open("w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=4)

    print(f"Modelo guardado en: {artifact_dir / MODEL_PATH.name}")
    print(f"Calibrador guardado en: {artifact_dir / CALIBRATOR_PATH.name}")
    print(f"Cortes politica C guardados en: {artifact_dir / POLICY_PATH.name}")
    print(f"Metricas guardadas en: {metrics_path}")
    print(f"Manifest guardado en: {artifact_dir / MANIFEST_PATH.name}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Entrena el modelo LightGBM final P5 v1.")
    parser.add_argument("--data", default=DEFAULT_DATA_PATH, type=Path)
    parser.add_argument("--artifact-dir", default=ARTIFACT_DIR, type=Path)
    parser.add_argument("--report-dir", default=DEFAULT_REPORT_DIR, type=Path)
    parser.add_argument("--oot-month", default=7, type=int)
    return parser.parse_args()


if __name__ == "__main__":
    entrenar(parse_args())
