# 🏦 GlobalBank — Detección de Fraude en Onboarding

Sistema de Machine Learning para la detección de fraude en solicitudes de crédito y apertura de cuentas en GlobalBank, con énfasis en **identidades sintéticas** y **fraude coordinado de anillo**.

## 📋 Descripción del Problema

GlobalBank enfrenta pérdidas significativas por fraude en la apertura de cuentas y créditos, donde actores fraudulentos presentan solicitudes usando identidades sintéticas o múltiples identidades fabricadas desde el mismo dispositivo, código postal o fecha de nacimiento, con el objetivo de obtener crédito que nunca será pagado.

Este tipo de fraude es especialmente dañino porque:

- No genera señales transaccionales hasta que el crédito ya fue aprobado y desembolsado
- Es difícil de revertir una vez aprobado
- Opera en escala mediante anillos coordinados
- Está creciendo a +231% anual

## 🎯 Objetivo

Construir un modelo de clasificación binaria supervisada que, evaluando las características de una solicitud de crédito en el momento de presentación, determine si es fraudulenta **antes de aprobar el crédito**.

## 📊 Dataset

- **Fuente**: Dataset BAF (NeurIPS 2022) — generado con CTGAN sobre datos reales anonimizados
- **Registros**: ~1,000,000 solicitudes de crédito históricas
- **Features**: 30 variables + `fraud_bool` (variable objetivo)
- **Prevalencia de fraude**: ~0.85%–1.5% por mes

### Familias de Variables

| Familia | Variables | Descripción |
|---------|-----------|-------------|
| Perfil del solicitante | `customer_age`, `income`, `credit_risk_score`, etc. | Datos demográficos y financieros |
| Historial de estabilidad | `bank_months_count`, `current_address_months_count` | Señales de identidad sintética |
| Identidad digital | `name_email_similarity`, `email_is_free`, `phone_mobile_valid` | Validación de identidad |
| Velocity & Behavioral | `velocity_6h/24h/4w`, `zip_count_4w`, `device_fraud_count` | Mayor poder predictivo |
| Señales de sesión | `session_length_in_minutes`, `keep_alive_session` | Comportamiento en plataforma |

## 🏗️ Modelos

| Modelo | Rol | Descripción |
|--------|-----|-------------|
| **XGBoost P5 v2 + Platt** | Principal | Modelo de 15 variables, calibracion Platt y politica C de 5 bandas |
| **LightGBM P5 v1 + Platt** | Challenger | Modelo de 15 variables, split comun y politica C para comparacion directa |
| **LDA** | Baseline explicable | Modelo lineal discriminante serializado para comparación y QA |

## 📈 Métricas

- **PR-AUC** — más informativo que ROC-AUC bajo desbalance severo
- **TPR @ 5% FPR** — métrica primaria de selección
- **F2-Score** — prioriza recall sobre precision
- **Fairness DIR** — igualdad de FPR por grupo sensible (rango 0.8–1.25)

## 🗂️ Estructura del Proyecto

```
globalbank-fraud-detection/
├── README.md
├── pyproject.toml
├── uv.lock
├── .gitignore
│
├── data/
│   ├── raw/                    # Datos originales (NO versionados)
│   └── processed/              # Datos limpios y transformados
│
├── notebooks/
│   ├── lda.ipynb
│   ├── comparacion_modelos.ipynb
│   ├── xgboost_01_eda.ipynb
│   ├── xgboost_02_feature_selection.ipynb
│   ├── xgboost_03_experimentos_profilaxis.ipynb
│   └── xgboost_04_modelo_final.ipynb
│
├── src/
│   └── modelos/
│       ├── model_lda.py
│       ├── model_lgb.py
│       ├── model_xgboost.py
│       ├── entrenar_lgb.py
│       ├── entrenar_xgboost.py
│       └── evaluar_lgb.py
│       └── evaluar_xgboost.py
│
├── models/
│   ├── lda/
│   ├── lightgbm/
│   └── xgboost/
├── reports/
│   ├── figures/                # Gráficos y visualizaciones
│   └── xgboost/                # Reportes, importancias y políticas
└── config/
    └── params.yaml             # Hiperparámetros y configuración
```

## ⚙️ Instalación

```bash
# Clonar el repositorio
git clone https://github.com/tu-usuario/globalbank-fraud-detection.git
cd globalbank-fraud-detection

# Instalar dependencias con uv
uv sync
```

## 🚀 Uso

```bash
# Ejecutar EDA XGBoost
uv run jupyter lab notebooks/xgboost_01_eda.ipynb

# Generar split comun para LDA, XGBoost y nuevos modelos
uv run python -m src.datos.preparar_split

# Entrenar XGBoost final P5 v2
uv run python -m src.modelos.entrenar_xgboost

# Evaluar XGBoost final P5 v2
uv run python -m src.modelos.evaluar_xgboost

# Entrenar LightGBM final P5 v1
uv run python -m src.modelos.entrenar_lgb

# Evaluar LightGBM final P5 v1
uv run python -m src.modelos.evaluar_lgb
```

## 🔬 Decisiones Técnicas Clave

- **Split comun de modelamiento**: mes 7 como OOT; meses 0–6 se dividen 70/30 en Train/Test, estratificado por `month + fraud_bool`
- **Manejo de desbalance**: class weights, no SMOTE
- **Politica operativa XGBoost v2**: politica C de 5 bandas; intervencion real en `5_MUY_ALTO`, `4_ALTO` y `3_MEDIO`
- **Variables sensibles** (`customer_age`, `income`, `employment_status`, `housing_status`): solo para análisis de fairness, nunca como features de predicción

## ⚠️ Riesgos Documentados

- **Data Leakage**: `credit_risk_score` y `device_fraud_count` requieren validación temporal
- **Concept Drift**: patrones de fraude evolucionan activamente, acelerados por Gen AI
- **Feedback Loop lento**: etiquetas de fraude llegan 6–18 meses después de la apertura
- **Valores centinela**: -1 en variables numéricas codifica datos faltantes (no es un valor real)

## 📚 Referencias

- [Jesus et al. (2022) — Bank Account Fraud Dataset (NeurIPS)](https://arxiv.org/abs/2211.13358)
- [GitHub Feedzai — BAF Dataset](https://github.com/feedzai/bank-account-fraud)
- [Fed: Synthetic Identity Fraud White Paper (2019)](https://fedpaymentsimprovement.org/wp-content/uploads/frs-synthetic-identity-payments-fraud-white-paper-july-2019.pdf)
- [CFPB Circular 2022-03: Adverse Action + AI](https://www.consumerfinance.gov/compliance/circulars/circular-2022-03-adverse-action-notification-requirements-in-connection-with-credit-decisions-based-on-complex-algorithms/)

## 📄 Licencia

Este proyecto es parte del programa BREIT y es de uso académico/educativo.
