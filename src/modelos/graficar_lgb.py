from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_METRICS_PATH = (
    PROJECT_ROOT / "reports" / "lightgbm" / "metrics" / "metricas_modelo_final_calibrado_v1.csv"
)
DEFAULT_POLICY_PATH = PROJECT_ROOT / "reports" / "lightgbm" / "policies" / "policy_c_oot.csv"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "reports" / "figures" / "lightgbm_resultados.png"


def _fmt_pct(value: float) -> str:
    return f"{value:.1f}%"


def _fmt_score(value: float) -> str:
    return f"{value:.3f}"


def graficar(metrics_path: Path, policy_path: Path, output_path: Path) -> Path:
    metrics = pd.read_csv(metrics_path)
    policy = pd.read_csv(policy_path)

    metrics["particion"] = pd.Categorical(
        metrics["particion"], categories=["TRAIN", "TEST", "OOT"], ordered=True
    )
    metrics = metrics.sort_values("particion")

    policy["BANDA"] = pd.Categorical(
        policy["BANDA"],
        categories=["5_MUY_ALTO", "4_ALTO", "3_MEDIO", "2_BAJO", "1_MUY_BAJO"],
        ordered=True,
    )
    policy = policy.sort_values("BANDA")

    plt.style.use("seaborn-v0_8-whitegrid")
    fig = plt.figure(figsize=(15, 8), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.05])

    ax_auc = fig.add_subplot(gs[0, 0])
    ax_pr = fig.add_subplot(gs[0, 1])
    ax_policy = fig.add_subplot(gs[1, :])

    colors = ["#1434A4", "#2E8B57", "#D95F02"]

    ax_auc.bar(metrics["particion"], metrics["auc"], color=colors, width=0.6)
    ax_auc.set_title("LightGBM: AUC y Gini por particion", fontsize=14, weight="bold")
    ax_auc.set_ylim(0.65, 0.95)
    ax_auc.set_ylabel("AUC")
    for idx, row in metrics.iterrows():
        ax_auc.text(
            idx,
            row["auc"] + 0.006,
            f"AUC {_fmt_score(row['auc'])}\nGini {_fmt_score(row['gini'])}",
            ha="center",
            va="bottom",
            fontsize=10,
        )

    ax_pr.bar(metrics["particion"], metrics["pr_auc"], color=colors, width=0.6)
    ax_pr.set_title("LightGBM: PR-AUC vs prevalencia", fontsize=14, weight="bold")
    ax_pr.set_ylim(0.0, max(metrics["pr_auc"].max() * 1.35, 0.18))
    ax_pr.set_ylabel("PR-AUC")
    for idx, row in metrics.iterrows():
        ax_pr.text(
            idx,
            row["pr_auc"] + 0.004,
            (
                f"PR-AUC {_fmt_score(row['pr_auc'])}\n"
                f"Prev {_fmt_pct(row['prevalencia'] * 100)}"
            ),
            ha="center",
            va="bottom",
            fontsize=10,
        )

    x = range(len(policy))
    ax_policy.bar(
        x,
        policy["Materialidad_fraude"],
        color="#D95F02",
        alpha=0.9,
        width=0.72,
        label="Fraude acumulado capturado",
    )
    ax_policy.plot(
        x,
        policy["Materialidad_pob"],
        color="#1434A4",
        marker="o",
        linewidth=2.2,
        label="Poblacion acumulada intervenida",
    )
    ax_policy.set_xticks(list(x), policy["BANDA"])
    ax_policy.set_ylim(0, 105)
    ax_policy.set_ylabel("% acumulado")
    ax_policy.set_title("Politica OOT: captura de fraude vs poblacion", fontsize=14, weight="bold")
    ax_policy.legend(frameon=False, ncols=2, loc="upper left")

    for idx, row in enumerate(policy.itertuples(index=False)):
        ax_policy.text(
            idx,
            row.Materialidad_fraude + 2.0,
            f"{_fmt_pct(row.Materialidad_fraude)}",
            ha="center",
            va="bottom",
            fontsize=9,
            color="#7A3300",
        )
        ax_policy.text(
            idx,
            max(row.Materialidad_pob - 8.0, 3.0),
            f"{_fmt_pct(row.Materialidad_pob)}",
            ha="center",
            va="bottom",
            fontsize=9,
            color="#1434A4",
        )

    oot = metrics.loc[metrics["particion"] == "OOT"].iloc[0]
    fig.suptitle(
        (
            "Resumen de resultados LightGBM\n"
            f"OOT AUC={oot['auc']:.3f} | OOT PR-AUC={oot['pr_auc']:.3f} | "
            f"Recall operativo (bandas 5-3)={policy.loc[policy['BANDA'] == '3_MEDIO', 'Materialidad_fraude'].iloc[0]:.1f}%"
        ),
        fontsize=17,
        weight="bold",
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Genera una figura resumen del modelo LightGBM.")
    parser.add_argument("--metrics", default=DEFAULT_METRICS_PATH, type=Path)
    parser.add_argument("--policy", default=DEFAULT_POLICY_PATH, type=Path)
    parser.add_argument("--output", default=DEFAULT_OUTPUT_PATH, type=Path)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    output = graficar(args.metrics, args.policy, args.output)
    print(f"Figura guardada en: {output}")
