from __future__ import annotations

import argparse
import json
import pickle
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "Base.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "lab" / "split_xgboost_v1"

DEFAULT_TARGET = "fraud_bool"
DEFAULT_TIME_COL = "month"
DEFAULT_ID_COL = "_row_id"
DEFAULT_OOT_MONTH = 7
DEFAULT_TEST_SIZE = 0.30
DEFAULT_RANDOM_STATE = 42


@dataclass(frozen=True)
class DatasetSplit:
    train: pd.DataFrame
    test: pd.DataFrame
    oot: pd.DataFrame
    manifest: dict


def cargar_dataset(path: str | Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No existe el dataset original: {path}")
    return pd.read_csv(path)


def validar_columnas(df: pd.DataFrame, target: str, time_col: str) -> None:
    missing = [col for col in (target, time_col) if col not in df.columns]
    if missing:
        raise ValueError(f"Faltan columnas obligatorias para split: {missing}")
    if df[target].isna().any():
        raise ValueError(f"La columna target `{target}` contiene nulos.")
    if df[time_col].isna().any():
        raise ValueError(f"La columna temporal `{time_col}` contiene nulos.")


def agregar_row_id(df: pd.DataFrame, id_col: str = DEFAULT_ID_COL) -> pd.DataFrame:
    df = df.copy()
    if id_col in df.columns:
        raise ValueError(
            f"El dataset ya contiene `{id_col}`. Usa otro --id-col para no sobrescribirlo."
        )
    df.insert(0, id_col, range(len(df)))
    return df


def crear_split_xgboost(
    df: pd.DataFrame,
    *,
    target: str = DEFAULT_TARGET,
    time_col: str = DEFAULT_TIME_COL,
    id_col: str = DEFAULT_ID_COL,
    oot_month: int = DEFAULT_OOT_MONTH,
    test_size: float = DEFAULT_TEST_SIZE,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> DatasetSplit:
    """Crea el mismo split usado por el flujo XGBoost de Andres.

    Regla:
    - OOT: registros con `month == 7`.
    - Desarrollo: meses distintos de 7.
    - Train/Test: split 70/30 estratificado por `month + fraud_bool`.
    """
    validar_columnas(df, target=target, time_col=time_col)
    df = agregar_row_id(df, id_col=id_col)

    mask_oot = df[time_col].isin([oot_month])
    oot = df[mask_oot].copy().reset_index(drop=True)
    dev = df[~mask_oot].copy().reset_index(drop=True)
    if dev.empty:
        raise ValueError("No hay registros de desarrollo despues de separar OOT.")
    if oot.empty:
        raise ValueError(f"No hay registros OOT para {time_col} == {oot_month}.")

    strat_key = dev[time_col].astype(str) + "_" + dev[target].astype(str)
    train, test = train_test_split(
        dev,
        test_size=test_size,
        random_state=random_state,
        stratify=strat_key,
    )

    train = train.reset_index(drop=True)
    test = test.reset_index(drop=True)

    manifest = construir_manifest(
        train=train,
        test=test,
        oot=oot,
        target=target,
        time_col=time_col,
        id_col=id_col,
        oot_month=oot_month,
        test_size=test_size,
        random_state=random_state,
    )
    return DatasetSplit(train=train, test=test, oot=oot, manifest=manifest)


def resumen_particion(df: pd.DataFrame, name: str, target: str, time_col: str) -> dict:
    return {
        "particion": name,
        "n": int(len(df)),
        "fraudes": int(df[target].sum()),
        "prevalencia": float(df[target].mean()),
        "meses": sorted(df[time_col].dropna().unique().tolist()),
    }


def construir_manifest(
    *,
    train: pd.DataFrame,
    test: pd.DataFrame,
    oot: pd.DataFrame,
    target: str,
    time_col: str,
    id_col: str,
    oot_month: int,
    test_size: float,
    random_state: int,
) -> dict:
    return {
        "split_name": "xgboost_v1",
        "target": target,
        "time_col": time_col,
        "id_col": id_col,
        "oot_month": oot_month,
        "test_size": test_size,
        "random_state": random_state,
        "stratify": [time_col, target],
        "particiones": [
            resumen_particion(train, "train", target, time_col),
            resumen_particion(test, "test", target, time_col),
            resumen_particion(oot, "oot", target, time_col),
        ],
    }


def guardar_split(split: DatasetSplit, output_dir: str | Path) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    split.train.to_parquet(output_dir / "train.parquet", index=False)
    split.test.to_parquet(output_dir / "test.parquet", index=False)
    split.oot.to_parquet(output_dir / "oot.parquet", index=False)

    resumen = pd.DataFrame(split.manifest["particiones"])
    resumen.to_csv(output_dir / "resumen_split.csv", index=False)

    split_indices = {
        "train": split.train[split.manifest["id_col"]].astype(int).tolist(),
        "test": split.test[split.manifest["id_col"]].astype(int).tolist(),
        "oot": split.oot[split.manifest["id_col"]].astype(int).tolist(),
    }
    with (output_dir / "split_indices.json").open("w", encoding="utf-8") as file:
        json.dump(split_indices, file)

    with (output_dir / "manifest.json").open("w", encoding="utf-8") as file:
        json.dump(split.manifest, file, indent=4)

    with (output_dir / "split_data.pkl").open("wb") as file:
        pickle.dump(
            {
                "train": split.train,
                "test": split.test,
                "oot": split.oot,
                "manifest": split.manifest,
            },
            file,
        )


def preparar_split(args: argparse.Namespace) -> DatasetSplit:
    df = cargar_dataset(args.data)
    split = crear_split_xgboost(
        df,
        target=args.target,
        time_col=args.time_col,
        id_col=args.id_col,
        oot_month=args.oot_month,
        test_size=args.test_size,
        random_state=args.random_state,
    )
    guardar_split(split, args.output_dir)
    return split


def imprimir_resumen(split: DatasetSplit, output_dir: Path) -> None:
    print(f"Split guardado en: {output_dir}")
    for row in split.manifest["particiones"]:
        prev = row["prevalencia"] * 100
        print(
            f"{row['particion']:<5} n={row['n']:>9,} "
            f"fraudes={row['fraudes']:>5,} prev={prev:.3f}% "
            f"meses={row['meses']}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Genera el split comun usado por XGBoost para reentrenar LDA y otros modelos."
    )
    parser.add_argument("--data", default=DEFAULT_DATA_PATH, type=Path)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR, type=Path)
    parser.add_argument("--target", default=DEFAULT_TARGET)
    parser.add_argument("--time-col", default=DEFAULT_TIME_COL)
    parser.add_argument("--id-col", default=DEFAULT_ID_COL)
    parser.add_argument("--oot-month", default=DEFAULT_OOT_MONTH, type=int)
    parser.add_argument("--test-size", default=DEFAULT_TEST_SIZE, type=float)
    parser.add_argument("--random-state", default=DEFAULT_RANDOM_STATE, type=int)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    split = preparar_split(args)
    imprimir_resumen(split, Path(args.output_dir))
