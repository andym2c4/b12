import joblib
import pandas as pd
import numpy as np

def cargar_modelo(path="../../models/lda/lda_fraude_v1.joblib"):
    return joblib.load(path)

def preprocesar(solicitud: dict, artefacto: dict) -> pd.DataFrame:
    """Aplica el mismo preprocesamiento que el notebook."""
    df = pd.DataFrame([solicitud])
    
    # Manejar sentinels → NaN → imputar
    for col, sentinel in artefacto["sentinels"].items():
        if col in df.columns:
            df[col] = df[col].replace(sentinel, np.nan)
    
    # Crear indicadores _was_missing donde corresponda
    for col, info in artefacto["estrategias_missing"].items():
        if info["estrategia"] == "indicator_plus_impute" and col in df.columns:
            df[f"{col}_was_missing"] = df[col].isna().astype(int)
    
    # Imputar (mediana u otro según estrategia)
    df = df.fillna(df.median())  # ajustar según tu lógica
    
    # Seleccionar features en orden correcto
    df = df[artefacto["features"]]
    
    # Escalar
    df_scaled = pd.DataFrame(
        artefacto["scaler"].transform(df),
        columns=artefacto["features"]
    )
    return df_scaled

def predecir(solicitud: dict, artefacto: dict) -> dict:
    """Retorna score y decisión para una solicitud."""
    X = preprocesar(solicitud, artefacto)
    proba = artefacto["modelo"].predict_proba(X)[0, 1]
    threshold = artefacto["threshold"]
    
    return {
        "score_fraude": round(proba, 4),
        "es_fraude": proba >= threshold,
        "threshold_usado": threshold,
    }