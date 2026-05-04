from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

try:
    from ..datos.preparar_split import crear_split_xgboost
except ImportError:
    from src.datos.preparar_split import crear_split_xgboost

try:
    from .model_xgboost import (
        ARTIFACT_DIR,
        INTERVENTION_BANDS,
        POLICY_ACTIONS,
        TARGET,
        cargar_artefactos,
        crear_features,
        predecir_lote,
    )
except ImportError:
    from model_xgboost import (
        ARTIFACT_DIR,
        INTERVENTION_BANDS,
        POLICY_ACTIONS,
        TARGET,
        cargar_artefactos,
        crear_features,
        predecir_lote,
    )


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "Base.csv"
DEFAULT_REPORT_DIR = PROJECT_ROOT / "reports" / "xgboost"


def metricas_score(y: pd.Series, p: pd.Series, particion: str) -> dict:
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


def tabla_bandas_oot(df_oot: pd.DataFrame) -> pd.DataFrame:
    total_fraudes = df_oot[TARGET].sum()
    total_legitimos = (df_oot[TARGET] == 0).sum()
    total_obs = len(df_oot)

    resumen = (
        df_oot.groupby("BANDA")
        .agg(N_obs=(TARGET, "size"), N_fraudes=(TARGET, "sum"))
        .reset_index()
        .sort_values("BANDA", ascending=False)
    )
    resumen["N_legitimos"] = resumen["N_obs"] - resumen["N_fraudes"]
    resumen["Pct_poblacion"] = resumen["N_obs"] / total_obs * 100
    resumen["Tasa_fraude"] = resumen["N_fraudes"] / resumen["N_obs"] * 100
    resumen["TPR_marginal"] = resumen["N_fraudes"] / total_fraudes * 100
    resumen["TPR_acumulado"] = resumen["TPR_marginal"].cumsum()
    resumen["FPR_marginal"] = resumen["N_legitimos"] / total_legitimos * 100
    resumen["Lift"] = resumen["Tasa_fraude"] / (total_fraudes / total_obs * 100)
    resumen["Accion"] = resumen["BANDA"].map(POLICY_ACTIONS)
    resumen["Materialidad_pob"] = resumen["Pct_poblacion"].cumsum()
    resumen["Materialidad_fraude"] = resumen["TPR_acumulado"]
    return resumen[
        [
            "BANDA",
            "Accion",
            "N_obs",
            "Pct_poblacion",
            "N_fraudes",
            "Tasa_fraude",
            "Lift",
            "TPR_marginal",
            "TPR_acumulado",
            "FPR_marginal",
            "Materialidad_pob",
            "Materialidad_fraude",
        ]
    ]


def evaluar(args: argparse.Namespace) -> None:
    artefactos = cargar_artefactos(args.artifact_dir)
    features = artefactos["features"]

    df = pd.read_csv(args.data)
    df = crear_features(df)
    df_model = df[features + ["month", TARGET]].copy()
    split = crear_split_xgboost(df_model, oot_month=args.oot_month)
    train, test, oot = split.train, split.test, split.oot

    resultados = []
    for nombre, particion in (("TRAIN", train), ("TEST", test), ("OOT", oot)):
        scores = predecir_lote(particion[features], artefactos)
        particion_scores = pd.concat([particion.reset_index(drop=True), scores], axis=1)
        resultados.append(metricas_score(particion_scores[TARGET], particion_scores["PD_CAL"], nombre))
        if nombre == "OOT":
            oot_scores = particion_scores

    report_dir = Path(args.report_dir)
    metrics_path = report_dir / "metrics" / "metricas_modelo_final_calibrado_v2.csv"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metricas_df = pd.DataFrame(resultados)
    metricas_df.to_csv(metrics_path, index=False)
    metricas_df.to_csv(report_dir / "metrics" / "metricas_modelo_final_calibrado.csv", index=False)

    policy_path = report_dir / "policies" / "policy_c_oot.csv"
    policy_path.parent.mkdir(parents=True, exist_ok=True)
    tabla_bandas_oot(oot_scores).to_csv(policy_path, index=False)

    print(f"Metricas guardadas en: {metrics_path}")
    print(f"Tabla de bandas OOT guardada en: {policy_path}")
    print(f"Bandas con intervencion: {sorted(INTERVENTION_BANDS, reverse=True)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evalua el modelo XGBoost final P5 v2.")
    parser.add_argument("--data", default=DEFAULT_DATA_PATH, type=Path)
    parser.add_argument("--artifact-dir", default=ARTIFACT_DIR, type=Path)
    parser.add_argument("--report-dir", default=DEFAULT_REPORT_DIR, type=Path)
    parser.add_argument("--oot-month", default=7, type=int)
    return parser.parse_args()


if __name__ == "__main__":
    evaluar(parse_args())
