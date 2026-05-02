#!/usr/bin/env python3
"""
generar_metricas.py
===================
Genera df_stats.csv con métricas exhaustivas de calidad, distribución,
poder predictivo y diagnóstico para cada variable de un dataset.

Pensado para el caso GlobalBank (detección de fraude) pero genérico.

Uso
----
    python generar_metricas.py \
        --base /ruta/Base.csv \
        --dic  /ruta/Diccionario.csv \
        --target fraud_bool \
        --output df_stats.csv

El Diccionario puede opcionalmente incluir columnas:
    Columna, Descripción, Sentinel, Mínimo_esperado,
    Máximo_esperado, Valores únicos_esperado
para externalizar los rangos esperados. Si no las trae,
se usa el fallback hardcodeado de GlobalBank.
===============================================================================================
# generar_metricas.py

Genera un `df_stats.csv` con métricas exhaustivas de calidad, distribución, poder predictivo y diagnóstico para cada variable de un dataset de detección de fraude (o cualquier dataset con target binario).

Pensado para el caso **GlobalBank** del programa BREIT, pero genérico: si tu `Diccionario.csv` trae las columnas adecuadas, funciona con cualquier dataset.

---

## Requisitos

```bash
pip install pandas numpy scipy scikit-learn
```

Probado con Python 3.10+.

---

## Uso

```bash
python generar_metricas.py \
    --base   ruta/Base.csv \
    --dic    ruta/Diccionario.csv \
    --target fraud_bool \
    --output df_stats.csv
```

### Argumentos

| Argumento | Requerido | Default | Descripción |
|---|---|---|---|
| `--base` | sí | — | Ruta al CSV con los datos transaccionales. |
| `--dic` | sí | — | Ruta al CSV con el diccionario de variables. |
| `--target` | no | `fraud_bool` | Nombre de la columna target (debe ser binaria 0/1). |
| `--output` | no | `df_stats.csv` | Ruta del CSV de salida. |

### Ejemplo mínimo

```bash
python generar_metricas.py --base Base.csv --dic Diccionario.csv
```

Esto genera `df_stats.csv` en el directorio actual usando `fraud_bool` como target.

---

## Formato del Diccionario

El `Diccionario.csv` **debe** tener al menos:

- `Columna` — nombre de la variable (debe coincidir con las columnas de `Base.csv`)
- `Descripción` — texto descriptivo (opcional pero recomendado)

Opcionalmente puede traer columnas para externalizar la configuración hardcodeada:

- `Sentinel` — valor numérico que representa "missing" (ej. `-1`)
- `Mínimo_esperado` — límite inferior esperado del rango
- `Máximo_esperado` — límite superior esperado del rango
- `Valores únicos_esperado` — número esperado de categorías

Si estas columnas no existen, el script usa los defaults de GlobalBank definidos en `DEFAULT_SENTINELS` y `DEFAULT_EXPECTED`.

---

## Qué genera el script

`df_stats.csv` con una fila por variable y ~60 columnas agrupadas en 9 bloques:

### 1. Identificación y nulos
`Tipo de variable`, `Valor sentinel`, `Nulos`, `% Nulos`, `Detalle nulos`, `Mínimo_observado`, `Máximo_observado`, `Valores únicos_observado`, `Mínimo_esperado`, `Máximo_esperado`, `Valores únicos_esperado`, `Cardinalidad_rel_%`

### 2. Validación y varianza
`Validacion_rango_categorias`, `Varianza`, `Varianza_cero`

### 3. Distribucionales y normalidad
`Media`, `Mediana`, `Std`, `Coef_Variacion_%`, `Skewness`, `Kurtosis_excess`, `P1_valor`, `P99_valor`, `Masa_P1_%`, `Masa_P99_%`, tests de **D'Agostino**, **Kolmogorov-Smirnov**, **Shapiro-Wilk** y **Jarque-Bera** (cada uno con `_stat`, `_p` y `_normal`)

### 4. Outliers IQR
`Q1`, `Q3`, `IQR`, límites y conteo de outliers a **1.5×** y **3.0×** IQR

### 5. Forma y transformaciones
`Ratio_Media_Mediana`, `IQR_relativo_%`, `Sugerencia_transformacion` (regla heurística según skewness y signo del mínimo)

### 6. Poder predictivo
`Top1_frec_%`, `IV` (Information Value vía WoE), `IV_nivel`, `AUC_individual`, `Gini`, `Cramers_V`

### 7. Correlaciones con target
`Pearson_target`, `Spearman_target`, `MI_target` (Mutual Information), `MAR_Spearman` (correlación del indicador de nulo con el target — detección de MAR), `Pct_ceros_%`, `Moda`

### 8. Concentración
`Entropia_Shannon`, `Entropia_norm_%`, `HHI`

### 9. Multicolinealidad y drift
`VIF` (Variance Inflation Factor), `PSI_first_vs_last_month` (Population Stability Index entre primer y último mes, si existe la columna `month`)

---

## Interpretación rápida de las métricas clave

| Métrica | Umbral / Regla |
|---|---|
| `IV` | <0.02 inútil · 0.02–0.1 débil · 0.1–0.3 moderado · 0.3–0.5 fuerte · >0.5 sospechoso de leakage |
| `VIF` | <5 OK · 5–10 revisar · >10 multicolinealidad seria, considerar quitar |
| `PSI` | <0.1 estable · 0.1–0.25 drift moderado · >0.25 drift importante |
| `Cardinalidad_rel_%` | ~100% sugiere ID disfrazado de feature |
| `Skewness` | \|skew\| <1 simétrica · 1–2 moderada · >2 fuerte (sugiere transformación) |
| `Cramers_V` | 0 sin asociación · ~0.1 débil · ~0.3 moderada · >0.5 fuerte |
| `*_normal` (booleans) | `True` = no se rechaza normalidad al 5% |

---

## Notas operativas

- Sobre ~1M de filas el script tarda **2–5 minutos** en una laptop típica. El bloque más lento es Mutual Information.
- El cálculo de **VIF** se hace vía inversa de la matriz de correlación estandarizada (matemáticamente equivalente a la regresión auxiliar pero mucho más rápido). Usa `pinv` como fallback si la matriz es singular.
- Si tu dataset es muy grande y MI tarda demasiado, se puede modificar el script para muestrear — avisa.
- El script imprime logging por etapa con timestamps para que sepas en qué bloque va.

---

## Salida esperada en consola

```
[14:32:01] INFO | Cargando base: Base.csv
[14:32:08] INFO |   → 1,000,000 filas × 32 columnas
[14:32:08] INFO | Cargando diccionario: Diccionario.csv
[14:32:08] INFO | [1/9] Tipo, nulos, rangos…
[14:32:09] INFO | [2/9] Validación de rango y varianza…
[14:32:09] INFO | [3/9] Estadísticas distribucionales y tests de normalidad…
[14:32:18] INFO | [4/9] IQR y outliers (1.5x / 3.0x)…
[14:32:20] INFO | [5/9] Ratio media/mediana, IQR relativo, sugerencia de transformación…
[14:32:20] INFO | [6/9] Poder predictivo (IV, AUC, Gini, Cramér's V)…
[14:32:35] INFO | [7/9] Pearson, Spearman, MI, MAR, % ceros, moda…
[14:34:10] INFO | [8/9] Entropía de Shannon y HHI…
[14:34:12] INFO | [9/9] VIF y PSI por mes (si aplica)…
[14:34:14] INFO | ✔ Generado: /ruta/df_stats.csv
[14:34:14] INFO |   32 variables × 62 métricas
```

---

## Troubleshooting

**`Target 'fraud_bool' no está en el dataset`**
Verifica con `--target` el nombre exacto de la columna target en tu `Base.csv`.

**`Diccionario debe tener al menos la columna 'Columna'`**
Tu `Diccionario.csv` no tiene el header esperado. Renombra la columna que lista los nombres de variables a `Columna`.

**MI o VIF fallan con warning**
El script continúa: esas columnas quedan en `NaN`. Suele pasar si hay columnas con varianza cero o con todos los valores nulos tras filtrar sentinels.

**Quiero usar un target distinto a binario 0/1**
Algunas métricas (IV, AUC, Gini, MI clasificación) asumen target binario. Para target multiclase o continuo, hay que adaptar las funciones — avisa.
"""

from __future__ import annotations

import argparse
import logging
import sys
import warnings
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import roc_auc_score

# ────────────────────────────────────────────────────────────
# CONFIG
# ────────────────────────────────────────────────────────────
ALPHA = 0.05
SHAPIRO_N = 5_000
ENTROPY_BINS = 10
IV_BINS = 10
PSI_BINS = 10

# Fallback de sentinels para GlobalBank (si Diccionario no los trae)
DEFAULT_SENTINELS = {
    "prev_address_months_count": -1,
    "current_address_months_count": -1,
    "bank_months_count": -1,
}

# Fallback de rangos esperados (si Diccionario no los trae)
DEFAULT_EXPECTED = {
    "fraud_bool":                       (0,    1,    2),
    "income":                           (0,    1,    10),
    "name_email_similarity":            (0,    1,    np.nan),
    "prev_address_months_count":        (-1,   380,  381),
    "current_address_months_count":     (-1,   406,  407),
    "customer_age":                     (10,   90,   10),
    "days_since_request":               (0,    78,   np.nan),
    "intended_balcon_amount":           (-1,   108,  np.nan),
    "payment_type":                     (np.nan, np.nan, 5),
    "zip_count_4w":                     (1,    5767, 5767),
    "velocity_6h":                      (-175, 16818, np.nan),
    "velocity_24h":                     (1297, 9586, np.nan),
    "velocity_4w":                      (2825, 7020, np.nan),
    "bank_branch_count_8w":             (0,    2521, 2522),
    "date_of_birth_distinct_emails_4w": (0,    42,   43),
    "employment_status":                (np.nan, np.nan, 7),
    "credit_risk_score":                (-176, 387,  np.nan),
    "email_is_free":                    (0,    1,    2),
    "housing_status":                   (np.nan, np.nan, 7),
    "phone_home_valid":                 (0,    1,    2),
    "phone_mobile_valid":               (0,    1,    2),
    "bank_months_count":                (-1,   31,   32),
    "has_other_cards":                  (0,    1,    2),
    "proposed_credit_limit":            (200,  2000, np.nan),
    "foreign_request":                  (0,    1,    2),
    "source":                           (np.nan, np.nan, 2),
    "session_length_in_minutes":        (-1,   107,  np.nan),
    "device_os":                        (np.nan, np.nan, 5),
    "keep_alive_session":               (0,    1,    2),
    "device_distinct_emails_8w":        (0,    3,    4),
    "device_fraud_count":               (0,    1,    2),
    "month":                            (0,    7,    8),
}

# ────────────────────────────────────────────────────────────
# LOGGING
# ────────────────────────────────────────────────────────────
logging.basicConfig(
    format="[%(asctime)s] %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
    level=logging.INFO,
    stream=sys.stdout,
)
log = logging.getLogger("metricas")


# ────────────────────────────────────────────────────────────
# HELPERS
# ────────────────────────────────────────────────────────────
def serie_limpia(df: pd.DataFrame, col: str, sentinels: dict) -> pd.Series:
    """Devuelve la columna sin NaN ni sentinel."""
    s = df[col]
    mask = s.notna()
    sent = sentinels.get(col)
    if sent is not None:
        mask &= s != sent
    return df.loc[mask, col]


def mask_valida(df: pd.DataFrame, col: str, sentinels: dict) -> pd.Series:
    s = df[col]
    mask = s.notna()
    sent = sentinels.get(col)
    if sent is not None:
        mask &= s != sent
    return mask


def clasificar_tipo(serie: pd.Series, target_var: str, col: str) -> str:
    dtype = serie.dtype
    n_unique = serie.nunique(dropna=True)
    is_num = dtype.kind in ("i", "f")

    if col == target_var:
        return "Target"
    if is_num and n_unique == 2:
        return "Binaria"
    if is_num:
        return "Numérica-Discreta" if dtype.kind == "i" else "Numérica-Continua"
    return "Binaria" if n_unique == 2 else "Categórica"


# ────────────────────────────────────────────────────────────
# BLOQUES DE MÉTRICAS
# ────────────────────────────────────────────────────────────
def bloque_basico(
    df: pd.DataFrame,
    target_var: str,
    sentinels: dict,
    expected: dict,
) -> pd.DataFrame:
    """Tipo, nulos, rangos observados/esperados."""
    log.info("[1/9] Tipo, nulos, rangos…")
    rows = []
    n_total = len(df)

    for col in df.columns:
        s = df[col]
        nulos_reales = int(s.isnull().sum())
        sent = sentinels.get(col)

        if sent is not None:
            nulos_sent = int((s == sent).sum())
            nulos_total = nulos_reales + nulos_sent
            nota = f"NaN={nulos_reales} | sentinel({sent})={nulos_sent}"
        else:
            nulos_total = nulos_reales
            nota = f"{nulos_reales}"

        s_lim = serie_limpia(df, col, sentinels)
        tipo = clasificar_tipo(s, target_var, col)
        is_num = s.dtype.kind in ("i", "f")

        if is_num and not s_lim.empty:
            v_min = s_lim.min()
            v_max = s_lim.max()
        else:
            v_min = np.nan
            v_max = np.nan

        v_min_e, v_max_e, v_uni_e = expected.get(col, (np.nan, np.nan, np.nan))

        rows.append({
            "Columna": col,
            "Tipo de variable": tipo,
            "Valor sentinel": str(sent) if sent is not None else "",
            "Nulos": nulos_total,
            "% Nulos": round(nulos_total / n_total * 100, 2),
            "Detalle nulos": nota,
            "Mínimo_observado": v_min,
            "Máximo_observado": v_max,
            "Valores únicos_observado": int(s_lim.nunique()),
            "Mínimo_esperado": v_min_e,
            "Máximo_esperado": v_max_e,
            "Valores únicos_esperado": v_uni_e,
            "Cardinalidad_rel_%": round(s_lim.nunique() / n_total * 100, 4),
        })
    return pd.DataFrame(rows)


def validar_rango(row) -> str:
    min_e, max_e = row["Mínimo_esperado"], row["Máximo_esperado"]
    uni_e = row["Valores únicos_esperado"]
    min_o, max_o = row["Mínimo_observado"], row["Máximo_observado"]
    uni_o = row["Valores únicos_observado"]

    if pd.isna(min_e):  # categórica
        if pd.isna(uni_e):
            return "Sin validación definida"
        diff = uni_o - uni_e
        if diff == 0:
            return f"OK - Completo ({uni_o}/{int(uni_e)})"
        if diff < 0:
            return f"OK pero faltan {abs(diff)} valor(es) ({uni_o}/{int(uni_e)})"
        return f"⚠ Valores extra: {diff} de más ({uni_o}/{int(uni_e)})"

    try:
        problemas = []
        if float(min_o) < float(min_e):
            problemas.append(f"min={min_o} < esp({min_e})")
        if float(max_o) > float(max_e):
            problemas.append(f"max={max_o} > esp({max_e})")
    except (TypeError, ValueError):
        return "No comparable"
    if problemas:
        return "⚠ Fuera de rango: " + " | ".join(problemas)
    return f"OK - En rango [{min_e}, {max_e}]"


def bloque_varianza(df: pd.DataFrame, df_stats: pd.DataFrame) -> pd.DataFrame:
    log.info("[2/9] Validación de rango y varianza…")
    df_stats["Validacion_rango_categorias"] = df_stats.apply(validar_rango, axis=1)
    var_map = {
        col: round(df[col].var(), 6) if df[col].dtype.kind in ("i", "f") else np.nan
        for col in df.columns
    }
    df_stats["Varianza"] = df_stats["Columna"].map(var_map)
    df_stats["Varianza_cero"] = df_stats["Varianza"].apply(
        lambda v: "⚠ VARIANZA CERO" if v == 0 else ""
    )
    return df_stats


def bloque_distribucional(df: pd.DataFrame, sentinels: dict) -> pd.DataFrame:
    """Media, mediana, std, skew, kurtosis, normalidad (D'Agostino, KS, Shapiro, Jarque-Bera)."""
    log.info("[3/9] Estadísticas distribucionales y tests de normalidad…")

    nan_cols = [
        "Media", "Mediana", "Std", "Coef_Variacion_%",
        "Skewness", "Kurtosis_excess",
        "P1_valor", "P99_valor", "Masa_P1_%", "Masa_P99_%",
        "DAgostino_stat", "DAgostino_p", "DAgostino_normal",
        "KS_stat", "KS_p", "KS_normal",
        "Shapiro_stat", "Shapiro_p", "Shapiro_normal",
        "JB_stat", "JB_p", "JB_normal",
    ]
    nan_row = {k: np.nan for k in nan_cols}

    rows = []
    for col in df.columns:
        if df[col].dtype.kind not in ("i", "f"):
            rows.append({"Columna": col, **nan_row})
            continue

        s = serie_limpia(df, col, sentinels)
        if s.empty or s.nunique() < 3:
            rows.append({"Columna": col, **nan_row})
            continue

        media, mediana, std = s.mean(), s.median(), s.std()
        cv = (std / media * 100) if media != 0 else np.nan
        p1, p99 = np.percentile(s, 1), np.percentile(s, 99)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            dag_stat, dag_p = stats.normaltest(s)
            ks_stat, ks_p = stats.kstest(s, "norm", args=(media, std))
            sw_sample = s.sample(min(SHAPIRO_N, len(s)), random_state=42)
            sw_stat, sw_p = stats.shapiro(sw_sample)
            jb_stat, jb_p = stats.jarque_bera(s)

        rows.append({
            "Columna": col,
            "Media": round(media, 4),
            "Mediana": round(mediana, 4),
            "Std": round(std, 4),
            "Coef_Variacion_%": round(cv, 2),
            "Skewness": round(s.skew(), 4),
            "Kurtosis_excess": round(s.kurt(), 4),
            "P1_valor": round(p1, 4),
            "P99_valor": round(p99, 4),
            "Masa_P1_%": round((s <= p1).mean() * 100, 2),
            "Masa_P99_%": round((s >= p99).mean() * 100, 2),
            "DAgostino_stat": round(dag_stat, 4),
            "DAgostino_p": round(dag_p, 6),
            "DAgostino_normal": bool(dag_p > ALPHA),
            "KS_stat": round(ks_stat, 4),
            "KS_p": round(ks_p, 6),
            "KS_normal": bool(ks_p > ALPHA),
            "Shapiro_stat": round(sw_stat, 4),
            "Shapiro_p": round(sw_p, 6),
            "Shapiro_normal": bool(sw_p > ALPHA),
            "JB_stat": round(jb_stat, 4),
            "JB_p": round(jb_p, 6),
            "JB_normal": bool(jb_p > ALPHA),
        })
    return pd.DataFrame(rows)


def bloque_iqr(df: pd.DataFrame, sentinels: dict) -> pd.DataFrame:
    log.info("[4/9] IQR y outliers (1.5x / 3.0x)…")
    cols_na = [
        "Q1", "Q3", "IQR",
        "Lim_inf_1.5", "Lim_sup_1.5", "N_outliers_1.5", "Pct_outliers_1.5_%",
        "Lim_inf_3.0", "Lim_sup_3.0", "N_outliers_3.0", "Pct_outliers_3.0_%",
    ]
    rows = []
    for col in df.columns:
        if df[col].dtype.kind not in ("i", "f"):
            rows.append({"Columna": col, **{k: "N/A" for k in cols_na}})
            continue
        s = serie_limpia(df, col, sentinels)
        if s.empty or s.nunique() < 3:
            rows.append({"Columna": col, **{k: "N/A" for k in cols_na}})
            continue

        q1, q3 = np.percentile(s, 25), np.percentile(s, 75)
        iqr = q3 - q1

        def out(k):
            lo = q1 - k * iqr
            hi = q3 + k * iqr
            n = int(((s < lo) | (s > hi)).sum())
            return round(lo, 4), round(hi, 4), n, round(n / len(s) * 100, 3)

        lo15, hi15, n15, p15 = out(1.5)
        lo30, hi30, n30, p30 = out(3.0)
        rows.append({
            "Columna": col,
            "Q1": round(q1, 4), "Q3": round(q3, 4), "IQR": round(iqr, 4),
            "Lim_inf_1.5": lo15, "Lim_sup_1.5": hi15,
            "N_outliers_1.5": n15, "Pct_outliers_1.5_%": p15,
            "Lim_inf_3.0": lo30, "Lim_sup_3.0": hi30,
            "N_outliers_3.0": n30, "Pct_outliers_3.0_%": p30,
        })
    return pd.DataFrame(rows)


def bloque_forma(df_stats: pd.DataFrame) -> pd.DataFrame:
    log.info("[5/9] Ratio media/mediana, IQR relativo, sugerencia de transformación…")

    def ratio_mm(row):
        try:
            m, md = float(row["Media"]), float(row["Mediana"])
            if pd.isna(m) or pd.isna(md) or md == 0:
                return np.nan
            return round(m / md, 4)
        except (ValueError, TypeError):
            return np.nan

    def iqr_rel(row):
        try:
            iqr, md = float(row["IQR"]), float(row["Mediana"])
            if pd.isna(iqr) or pd.isna(md) or md == 0:
                return np.nan
            return round(iqr / abs(md) * 100, 2)
        except (ValueError, TypeError):
            return np.nan

    def sugerencia(row):
        try:
            sk = float(row["Skewness"])
        except (ValueError, TypeError):
            return np.nan
        if pd.isna(sk):
            return np.nan
        vmin = row["Mínimo_observado"]
        neg = isinstance(vmin, (int, float)) and not pd.isna(vmin) and vmin < 0
        a = abs(sk)
        if a < 1:
            return "Sin transformación necesaria"
        if a < 2:
            return "√(x - min)  o  Winsorización P1/P99" if neg else "√x  o  log(x + 1)"
        return ("Winsorización P1/P99  (log no aplica: hay negativos)"
                if neg else "log(x + 1)  o  Winsorización P1/P99")

    df_stats["Ratio_Media_Mediana"] = df_stats.apply(ratio_mm, axis=1)
    df_stats["IQR_relativo_%"] = df_stats.apply(iqr_rel, axis=1)
    df_stats["Sugerencia_transformacion"] = df_stats.apply(sugerencia, axis=1)
    return df_stats


def calc_iv(s: pd.Series, target: pd.Series, n_bins: int = IV_BINS) -> float:
    total_ev = target.sum()
    total_nev = len(target) - total_ev
    if total_ev == 0 or total_nev == 0:
        return np.nan

    is_num = s.dtype.kind in ("i", "f")
    if is_num and s.nunique() > 20:
        try:
            bins = pd.qcut(s, q=n_bins, duplicates="drop")
        except Exception:
            bins = pd.cut(s, bins=n_bins)
    else:
        bins = s.astype(str)

    tmp = pd.DataFrame({"bin": bins, "target": target.values})
    grp = tmp.groupby("bin", observed=True)["target"].agg(["sum", "count"])
    grp.columns = ["ev", "total"]
    grp["nev"] = grp["total"] - grp["ev"]
    eps = 1e-10
    grp["pct_ev"] = (grp["ev"] / total_ev).clip(lower=eps)
    grp["pct_nev"] = (grp["nev"] / total_nev).clip(lower=eps)
    grp["woe"] = np.log(grp["pct_ev"] / grp["pct_nev"])
    grp["iv"] = (grp["pct_ev"] - grp["pct_nev"]) * grp["woe"]
    return round(float(grp["iv"].sum()), 4)


def iv_label(iv: float) -> str:
    if not isinstance(iv, float) or np.isnan(iv):
        return np.nan
    if iv < 0.02:
        return "Sin poder"
    if iv < 0.10:
        return "Débil"
    if iv < 0.30:
        return "Moderado"
    if iv < 0.50:
        return "Fuerte"
    return "⚠ Muy alto (revisar leakage)"


def cramers_v(s: pd.Series, target: pd.Series) -> float:
    """Cramér's V para variable categórica vs target binario."""
    try:
        ct = pd.crosstab(s, target)
        chi2 = stats.chi2_contingency(ct, correction=False)[0]
        n = ct.values.sum()
        r, k = ct.shape
        denom = n * (min(r, k) - 1)
        if denom <= 0:
            return np.nan
        return round(float(np.sqrt(chi2 / denom)), 4)
    except Exception:
        return np.nan


def bloque_poder_predictivo(
    df: pd.DataFrame, target_var: str, sentinels: dict
) -> pd.DataFrame:
    """IV, AUC, Gini, Top1, Cramér's V."""
    log.info("[6/9] Poder predictivo (IV, AUC, Gini, Cramér's V)…")
    rows = []
    for col in df.columns:
        s_full = df[col]
        mask = mask_valida(df, col, sentinels)
        s = df.loc[mask, col]
        tgt = df.loc[mask, target_var]
        is_num = s_full.dtype.kind in ("i", "f")

        top1 = round(s.value_counts(normalize=True).iloc[0] * 100, 2) if len(s) else np.nan

        iv_val = np.nan
        iv_txt = np.nan
        auc_val = np.nan
        cv_val = np.nan

        if col != target_var:
            iv_val = calc_iv(s, tgt)
            iv_txt = iv_label(iv_val)

            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    if is_num and s.nunique() >= 2:
                        raw = roc_auc_score(tgt, s)
                        auc_val = round(max(raw, 1 - raw), 4)
                    elif not is_num:
                        order = tgt.groupby(s).mean().rank().to_dict()
                        s_enc = s.map(order)
                        raw = roc_auc_score(tgt, s_enc)
                        auc_val = round(max(raw, 1 - raw), 4)
            except Exception:
                pass

            if not is_num:
                cv_val = cramers_v(s, tgt)

        gini = round(2 * auc_val - 1, 4) if not (isinstance(auc_val, float) and np.isnan(auc_val)) else np.nan

        rows.append({
            "Columna": col,
            "Top1_frec_%": top1,
            "IV": iv_val,
            "IV_nivel": iv_txt,
            "AUC_individual": auc_val,
            "Gini": gini,
            "Cramers_V": cv_val,
        })
    return pd.DataFrame(rows)


def bloque_correlaciones(
    df: pd.DataFrame,
    df_stats: pd.DataFrame,
    target_var: str,
    sentinels: dict,
) -> pd.DataFrame:
    log.info("[7/9] Pearson, Spearman, MI, MAR, % ceros, moda…")
    target = df[target_var]
    rows = []

    # Mutual Information masivo (solo numéricas con datos completos)
    num_cols = [
        c for c in df.columns
        if df[c].dtype.kind in ("i", "f") and c != target_var
    ]
    mi_map = {}
    if num_cols:
        try:
            X_mi = df[num_cols].copy()
            for c in num_cols:
                sent = sentinels.get(c)
                if sent is not None:
                    X_mi[c] = X_mi[c].replace(sent, np.nan)
            X_mi = X_mi.fillna(X_mi.median(numeric_only=True))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                mi_vals = mutual_info_classif(
                    X_mi.values, target.values, random_state=42, n_neighbors=3
                )
            mi_map = {c: round(float(v), 4) for c, v in zip(num_cols, mi_vals)}
        except Exception as e:
            log.warning(f"  MI falló: {e}")

    for col in df.columns:
        tipo = df_stats.loc[df_stats["Columna"] == col, "Tipo de variable"].values[0]
        es_num = tipo in ("Numérica-Continua", "Numérica-Discreta")
        mask = mask_valida(df, col, sentinels)
        s_lim = df.loc[mask, col]
        tgt_lim = target[mask]

        pearson_r = np.nan
        spearman_r = np.nan
        if es_num and len(s_lim) > 2 and s_lim.nunique() >= 3:
            pearson_r = round(s_lim.corr(tgt_lim, method="pearson"), 4)
            spearman_r = round(s_lim.corr(tgt_lim, method="spearman"), 4)

        # MAR: indicador de nulo vs target
        mar = np.nan
        nulos = df_stats.loc[df_stats["Columna"] == col, "Nulos"].values[0]
        if col != target_var and nulos > 0:
            ind = df[col].isna()
            sent = sentinels.get(col)
            if sent is not None:
                ind = ind | (df[col] == sent)
            ind = ind.astype(int)
            if ind.nunique() >= 2:
                mar = round(ind.corr(target, method="spearman"), 4)

        pct_ceros = np.nan
        if es_num and not s_lim.empty:
            pct_ceros = round((s_lim == 0).sum() / len(s_lim) * 100, 2)

        moda = np.nan
        if not s_lim.empty:
            mser = s_lim.mode()
            moda = mser.iloc[0] if not mser.empty else np.nan

        rows.append({
            "Columna": col,
            "Pearson_target": pearson_r,
            "Spearman_target": spearman_r,
            "MI_target": mi_map.get(col, np.nan),
            "MAR_Spearman": mar,
            "Pct_ceros_%": pct_ceros,
            "Moda": moda,
        })

    return pd.DataFrame(rows)


def bloque_entropia(
    df: pd.DataFrame, df_stats: pd.DataFrame, target_var: str, sentinels: dict
) -> pd.DataFrame:
    log.info("[8/9] Entropía de Shannon y HHI…")
    rows = []
    for col in df.columns:
        tipo = df_stats.loc[df_stats["Columna"] == col, "Tipo de variable"].values[0]
        es_cat = tipo == "Categórica"
        es_num = tipo in ("Numérica-Continua", "Numérica-Discreta")
        es_bin = tipo == "Binaria"
        s = serie_limpia(df, col, sentinels)

        if col == target_var or s.empty:
            rows.append({
                "Columna": col, "Entropia_Shannon": np.nan,
                "Entropia_norm_%": np.nan, "HHI": np.nan,
            })
            continue

        probs = None
        if es_cat or es_bin:
            probs = s.value_counts(normalize=True).values
        elif es_num:
            try:
                bins = pd.qcut(s, q=ENTROPY_BINS, duplicates="drop")
            except Exception:
                bins = pd.cut(s, bins=ENTROPY_BINS)
            probs = bins.value_counts(normalize=True).values

        ent, ent_n, hhi = np.nan, np.nan, np.nan
        if probs is not None and len(probs):
            probs = probs[probs > 0]
            ent = round(-np.sum(probs * np.log2(probs)), 4)
            k = len(probs)
            ent_n = round(ent / np.log2(k) * 100, 2) if k > 1 else 0.0

        if es_cat:
            cp = s.value_counts(normalize=True).values
            hhi = round(float(np.sum(cp ** 2)), 4)

        rows.append({
            "Columna": col,
            "Entropia_Shannon": ent,
            "Entropia_norm_%": ent_n,
            "HHI": hhi,
        })
    return pd.DataFrame(rows)


def bloque_extra(
    df: pd.DataFrame, df_stats: pd.DataFrame, sentinels: dict
) -> pd.DataFrame:
    """VIF (multicolinealidad) y PSI por month si existe."""
    log.info("[9/9] VIF y PSI por mes (si aplica)…")

    # ── VIF ────────────────────────────────────────────
    num_cols = [
        c for c in df.columns
        if df[c].dtype.kind in ("i", "f")
        and df_stats.loc[df_stats["Columna"] == c, "Tipo de variable"].values[0]
        in ("Numérica-Continua", "Numérica-Discreta")
    ]
    vif_map = {c: np.nan for c in df.columns}
    if len(num_cols) >= 2:
        try:
            X = df[num_cols].copy()
            for c in num_cols:
                sent = sentinels.get(c)
                if sent is not None:
                    X[c] = X[c].replace(sent, np.nan)
            X = X.fillna(X.median(numeric_only=True))
            # Estandarizar para evitar escalas dispares
            X = (X - X.mean()) / X.std(ddof=0).replace(0, 1)
            corr = X.corr().values
            try:
                inv = np.linalg.inv(corr)
                for i, c in enumerate(num_cols):
                    vif_map[c] = round(float(inv[i, i]), 3)
            except np.linalg.LinAlgError:
                # corr singular → usamos pseudo-inversa
                inv = np.linalg.pinv(corr)
                for i, c in enumerate(num_cols):
                    vif_map[c] = round(float(inv[i, i]), 3)
        except Exception as e:
            log.warning(f"  VIF falló: {e}")

    df_stats["VIF"] = df_stats["Columna"].map(vif_map)

    # ── PSI por month ─────────────────────────────────
    psi_map = {c: np.nan for c in df.columns}
    if "month" in df.columns:
        meses = sorted(df["month"].dropna().unique())
        if len(meses) >= 2:
            ref_mes = meses[0]
            cmp_mes = meses[-1]
            for col in df.columns:
                if col == "month" or df[col].dtype.kind not in ("i", "f"):
                    continue
                try:
                    sent = sentinels.get(col)
                    s_ref = df.loc[df["month"] == ref_mes, col]
                    s_cmp = df.loc[df["month"] == cmp_mes, col]
                    if sent is not None:
                        s_ref = s_ref[s_ref != sent]
                        s_cmp = s_cmp[s_cmp != sent]
                    s_ref = s_ref.dropna()
                    s_cmp = s_cmp.dropna()
                    if len(s_ref) < 50 or len(s_cmp) < 50:
                        continue
                    edges = np.unique(
                        np.quantile(s_ref, np.linspace(0, 1, PSI_BINS + 1))
                    )
                    if len(edges) < 3:
                        continue
                    edges[0] = -np.inf
                    edges[-1] = np.inf
                    p_ref, _ = np.histogram(s_ref, bins=edges)
                    p_cmp, _ = np.histogram(s_cmp, bins=edges)
                    p_ref = p_ref / p_ref.sum()
                    p_cmp = p_cmp / p_cmp.sum()
                    eps = 1e-6
                    p_ref = np.clip(p_ref, eps, None)
                    p_cmp = np.clip(p_cmp, eps, None)
                    psi = float(np.sum((p_cmp - p_ref) * np.log(p_cmp / p_ref)))
                    psi_map[col] = round(psi, 4)
                except Exception:
                    pass
        df_stats["PSI_first_vs_last_month"] = df_stats["Columna"].map(psi_map)

    return df_stats


# ────────────────────────────────────────────────────────────
# DICCIONARIO LOADING
# ────────────────────────────────────────────────────────────
def cargar_diccionario(path: Path) -> tuple[pd.DataFrame, dict, dict]:
    """
    Devuelve (df_dic, sentinels_dict, expected_dict).
    Si el diccionario tiene columnas Sentinel/Mínimo_esperado/etc, las usa;
    si no, usa los defaults de GlobalBank.
    """
    df_dic = pd.read_csv(path)
    if "Columna" not in df_dic.columns:
        raise ValueError(
            "Diccionario debe tener al menos la columna 'Columna' (y 'Descripción')."
        )

    sentinels = dict(DEFAULT_SENTINELS)
    expected = dict(DEFAULT_EXPECTED)

    if "Sentinel" in df_dic.columns:
        log.info("  Diccionario incluye columna 'Sentinel' → la uso.")
        custom = (
            df_dic.dropna(subset=["Sentinel"])
            .set_index("Columna")["Sentinel"]
            .to_dict()
        )
        sentinels.update({k: float(v) for k, v in custom.items()})

    needed = {"Mínimo_esperado", "Máximo_esperado", "Valores únicos_esperado"}
    if needed.issubset(df_dic.columns):
        log.info("  Diccionario incluye rangos esperados → los uso.")
        for _, r in df_dic.iterrows():
            expected[r["Columna"]] = (
                r["Mínimo_esperado"],
                r["Máximo_esperado"],
                r["Valores únicos_esperado"],
            )

    return df_dic, sentinels, expected


# ────────────────────────────────────────────────────────────
# MAIN
# ────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Genera df_stats.csv con métricas exhaustivas por variable.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--base", required=True, type=Path, help="Ruta al CSV de datos.")
    parser.add_argument("--dic", required=True, type=Path, help="Ruta al CSV de diccionario.")
    parser.add_argument("--target", default="fraud_bool", help="Nombre de la variable target.")
    parser.add_argument("--output", default="df_stats.csv", type=Path, help="CSV de salida.")
    args = parser.parse_args()

    log.info(f"Cargando base: {args.base}")
    df_data = pd.read_csv(args.base)
    log.info(f"  → {df_data.shape[0]:,} filas × {df_data.shape[1]} columnas")

    log.info(f"Cargando diccionario: {args.dic}")
    df_dic, sentinels, expected = cargar_diccionario(args.dic)

    if args.target not in df_data.columns:
        log.error(f"Target '{args.target}' no está en el dataset. Abortando.")
        sys.exit(1)

    # Asegurar target binario 0/1
    if not set(df_data[args.target].dropna().unique()).issubset({0, 1}):
        log.warning(f"Target '{args.target}' no es binario 0/1. Algunas métricas pueden fallar.")

    df_stats = bloque_basico(df_data, args.target, sentinels, expected)
    df_stats = bloque_varianza(df_data, df_stats)

    df_adv = bloque_distribucional(df_data, sentinels)
    df_stats = df_stats.merge(df_adv, on="Columna", how="left")

    df_iqr = bloque_iqr(df_data, sentinels)
    df_stats = df_stats.merge(df_iqr, on="Columna", how="left")

    df_stats = bloque_forma(df_stats)

    df_pp = bloque_poder_predictivo(df_data, args.target, sentinels)
    df_stats = df_stats.merge(df_pp, on="Columna", how="left")

    df_corr = bloque_correlaciones(df_data, df_stats, args.target, sentinels)
    df_stats = df_stats.merge(df_corr, on="Columna", how="left")

    df_ent = bloque_entropia(df_data, df_stats, args.target, sentinels)
    df_stats = df_stats.merge(df_ent, on="Columna", how="left")

    df_stats = bloque_extra(df_data, df_stats, sentinels)

    # ── Descripción desde diccionario ──
    if "Descripción" in df_dic.columns:
        df_stats = df_stats.merge(
            df_dic[["Columna", "Descripción"]], on="Columna", how="left"
        )
        cols = df_stats.columns.tolist()
        cols.insert(1, cols.pop(cols.index("Descripción")))
        df_stats = df_stats[cols]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    df_stats.to_csv(args.output, index=False)
    log.info(f"✔ Generado: {args.output.resolve()}")
    log.info(f"  {df_stats.shape[0]} variables × {df_stats.shape[1]} métricas")


if __name__ == "__main__":
    main()