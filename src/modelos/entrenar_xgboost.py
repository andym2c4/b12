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
    from .model_xgboost import (
        ARTIFACT_DIR,
        CALIBRATOR_PATH,
        DEVICE_OS_MAPPING,
        FEATURES_PATH,
        MODEL_PATH,
        POLICY_PATH,
        TARGET,
        crear_features,
    )
except ImportError:
    from model_xgboost import (
        ARTIFACT_DIR,
        CALIBRATOR_PATH,
        DEVICE_OS_MAPPING,
        FEATURES_PATH,
        MODEL_PATH,
        POLICY_PATH,
        TARGET,
        crear_features,
    )


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "Base.csv"
DEFAULT_REPORT_DIR = PROJECT_ROOT / "reports" / "xgboost"

DEFAULT_XGB_PARAMS = {
    "objective": "binary:logistic",
    "eval_metric": ["auc", "aucpr"],
    "eta": 0.05,
    "max_depth": 3,
    "subsample": 0.8,
    "colsample_bytree": 0.7,
    "min_child_weight": 30,
    "reg_lambda": 10,
    "reg_alpha": 5,
    "random_state": 123,
    "verbosity": 0,
    "n_estimators": 300,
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
        raise ValueError(f"Faltan columnas para entrenar XGBoost: {missing}")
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
    booster = modelo.get_booster()
    imp_gain = booster.get_score(importance_type="gain")
    imp_weight = booster.get_score(importance_type="weight")
    imp_cover = booster.get_score(importance_type="cover")

    df_imp = pd.DataFrame(
        {
            "feature": features,
            "gain": [imp_gain.get(f, 0) for f in features],
            "weight": [imp_weight.get(f, 0) for f in features],
            "cover": [imp_cover.get(f, 0) for f in features],
        }
    ).sort_values("gain", ascending=False)

    for col in ("gain", "weight", "cover"):
        total = df_imp[col].sum()
        df_imp[f"{col}_pct"] = (df_imp[col] / total * 100) if total else 0

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_imp.to_csv(output_path, index=False)


def entrenar(args: argparse.Namespace) -> None:
    try:
        import xgboost as xgb
    except ImportError as exc:
        raise ImportError("Falta instalar xgboost. Ejecuta `uv sync`.") from exc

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

    params = {**DEFAULT_XGB_PARAMS, "scale_pos_weight": scale_pos_weight}
    modelo = xgb.XGBClassifier(**params)
    modelo.fit(X_tr, y_tr, eval_set=[(X_tr, y_tr), (X_te, y_te)], verbose=False)

    artifact_dir.mkdir(parents=True, exist_ok=True)
    modelo.save_model(artifact_dir / MODEL_PATH.name)

    logodds_test = modelo.predict(X_te, output_margin=True)
    calibrador = LogisticRegression()
    calibrador.fit(logodds_test.reshape(-1, 1), y_te)
    with (artifact_dir / CALIBRATOR_PATH.name).open("wb") as file:
        pickle.dump(calibrador, file)

    pd_cal_test = calibrador.predict_proba(logodds_test.reshape(-1, 1))[:, 1]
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
    metrics_path = report_dir / "metrics" / "metricas_modelo_final_v2.csv"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metricas.to_csv(metrics_path, index=False)

    guardar_importancia(
        modelo,
        features,
        report_dir / "importances" / "04_modelo_final_importance.csv",
    )

    print(f"Modelo guardado en: {artifact_dir / MODEL_PATH.name}")
    print(f"Calibrador guardado en: {artifact_dir / CALIBRATOR_PATH.name}")
    print(f"Cortes politica C guardados en: {artifact_dir / POLICY_PATH.name}")
    print(f"Metricas guardadas en: {metrics_path}")
    print(f"device_os mapping usado: {DEVICE_OS_MAPPING}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Entrena el modelo XGBoost final P5 v2.")
    parser.add_argument("--data", default=DEFAULT_DATA_PATH, type=Path)
    parser.add_argument("--artifact-dir", default=ARTIFACT_DIR, type=Path)
    parser.add_argument("--report-dir", default=DEFAULT_REPORT_DIR, type=Path)
    parser.add_argument("--oot-month", default=7, type=int)
    return parser.parse_args()


if __name__ == "__main__":
    entrenar(parse_args())
