"""
Module de pré-traitement — Bloc 1 (Youssef).

Contenu :
    1. Chargement du CSV (séparateur ';') et renommage des colonnes ;
    2. Vérifications (doublons, valeurs manquantes) ;
    3. Encodage de la cible (Dropout=0, Enrolled=1, Graduate=2) ;
    4. Ingénierie : Success_rate_1st_sem et Success_rate_2nd_sem ;
    5. Découpage stratifié 80/20 (random_state=42) ;
    6. Regroupement des modalités rares (< 1 %) via RareModalityGrouper ;
    7. ColumnTransformer : StandardScaler (numériques) + OneHotEncoder (catégorielles).

Anti-fuite :
    - RareModalityGrouper et ColumnTransformer ne sont JAMAIS ajustés avant le split.
    - Ils sont renvoyés non ajustés et doivent être placés dans un Pipeline avec un modèle.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config

logger = logging.getLogger(__name__)


# =============================================================================
# 1. CHARGEMENT & NETTOYAGE
# =============================================================================
def load_data(path: Path = config.DATA_PATH) -> pd.DataFrame:
    """
    Charge le fichier CSV UCI 697 avec le séparateur ';'.

    Paramètres
    ----------
    path : Path
        Chemin vers data.csv.

    Retour
    ------
    pd.DataFrame
        Données brutes avec les noms de colonnes originaux.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"Fichier introuvable : {path}. "
            "Télécharge le dataset UCI n° 697 et place-le dans data/data.csv."
        )
    df = pd.read_csv(path, sep=";")
    logger.info("Données chargées : %s lignes × %s colonnes", *df.shape)
    return df


def rename_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Nettoie les noms de colonnes (supprime espaces/tabulations en début et fin)
    puis applique le renommage défini dans config.COLUMN_RENAME_MAP.
    """
    df = df.copy()
    # 1. Nettoyage des noms bruts (le CSV UCI contient parfois des tabulations)
    df.columns = df.columns.str.strip()
    # 2. Renommage
    df = df.rename(columns=config.COLUMN_RENAME_MAP)
    # 3. Vérification
    expected = list(config.COLUMN_RENAME_MAP.values())
    missing = [c for c in expected if c not in df.columns]
    if missing:
        raise ValueError(f"Colonnes attendues absentes après renommage : {missing}")
    return df


def check_data_quality(df: pd.DataFrame) -> Dict[str, int]:
    """
    Retourne un résumé de la qualité des données :
    nombre de lignes, colonnes, valeurs manquantes et doublons.
    """
    stats = {
        "n_rows": int(df.shape[0]),
        "n_cols": int(df.shape[1]),
        "n_missing": int(df.isna().sum().sum()),
        "n_duplicates": int(df.duplicated().sum()),
    }
    logger.info("Qualité des données : %s", stats)
    return stats


def encode_target(df: pd.DataFrame) -> pd.DataFrame:
    """
    Encode la cible selon config.TARGET_MAPPING :
        Dropout -> 0, Enrolled -> 1, Graduate -> 2.

    Compatible avec les anciennes et nouvelles versions de pandas (dtype object ou str).
    """
    df = df.copy()
    target = df[config.TARGET_COL]

    # Si la cible n'est pas déjà numérique, on nettoie les espaces et on mappe
    if not pd.api.types.is_numeric_dtype(target):
        target = target.astype(str).str.strip()
        df[config.TARGET_COL] = target.map(config.TARGET_MAPPING)

    if df[config.TARGET_COL].isna().any():
        unknown = df.loc[df[config.TARGET_COL].isna(), config.TARGET_COL].unique()
        raise ValueError(
            f"Certaines valeurs de Target n'ont pas été mappées : {unknown}"
        )

    df[config.TARGET_COL] = df[config.TARGET_COL].astype(int)
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Crée les variables d'ingénierie :
        - Success_rate_1st_sem = Cu1_approved / Cu1_enrolled (0 si enrolled == 0)
        - Success_rate_2nd_sem = Cu2_approved / Cu2_enrolled (0 si enrolled == 0)
    """
    df = df.copy()
    for suffix, approved, enrolled in (
        ("1st", "Cu1_approved", "Cu1_enrolled"),
        ("2nd", "Cu2_approved", "Cu2_enrolled"),
    ):
        denom = df[enrolled].replace(0, np.nan)
        df[f"Success_rate_{suffix}_sem"] = (df[approved] / denom).fillna(0.0)
    return df


# =============================================================================
# 2. DÉCOUPAGE TRAIN / TEST
# =============================================================================
def split_data(
    df: pd.DataFrame,
    test_size: float = config.TEST_SIZE,
    random_state: int = config.RANDOM_STATE,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Découpage stratifié 80/20 sur la cible.

    La stratification garantit que les proportions des 3 classes sont
    conservées dans le train et le test.
    """
    X = df.drop(columns=[config.TARGET_COL])
    y = df[config.TARGET_COL]
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )
    logger.info("Split : train=%d, test=%d", len(X_train), len(X_test))
    return X_train, X_test, y_train, y_test


# =============================================================================
# 3. REGROUPEMENT DES MODALITÉS RARES
# =============================================================================
class RareModalityGrouper(BaseEstimator, TransformerMixin):
    """
    Transformeur scikit-learn qui regroupe les modalités rares (< threshold)
    en une valeur unique (par défaut -1).

    Placé dans un Pipeline, il est ajusté uniquement sur X_train (ou sur chaque
    fold de validation croisée), ce qui évite toute fuite d'information.
    """

    def __init__(
        self,
        columns: Optional[List[str]] = None,
        threshold: float = config.RARE_THRESHOLD,
        replacement: int = config.RARE_REPLACEMENT_VALUE,
    ) -> None:
        self.columns = columns
        self.threshold = threshold
        self.replacement = replacement

    def fit(self, X: pd.DataFrame, y=None) -> "RareModalityGrouper":
        """Apprend, pour chaque colonne, les modalités dont la fréquence < seuil."""
        cols = self.columns if self.columns is not None else config.RARE_GROUPING_COLS
        self.rare_map_: Dict[str, List] = {}
        for col in cols:
            if col in X.columns:
                freq = X[col].value_counts(normalize=True)
                self.rare_map_[col] = freq[freq < self.threshold].index.tolist()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Remplace les modalités rares apprises par la valeur de remplacement."""
        X = X.copy()
        for col, rare_values in self.rare_map_.items():
            if col in X.columns:
                X[col] = X[col].replace(rare_values, self.replacement)
        return X

    def get_feature_names_out(self, input_features=None):
        """Utile si l'on souhaite inspecter les noms de colonnes en sortie."""
        return np.array(
            input_features if input_features is not None else [],
            dtype=object,
        )


# =============================================================================
# 4. CONSTRUCTION DU COLUMN TRANSFORMER
# =============================================================================
def split_columns_by_type(cols: List[str]) -> Tuple[List[str], List[str]]:
    """Sépare une liste de colonnes en (numériques, catégorielles)."""
    cat_set = set(config.CATEGORICAL_COLS)
    numeric = [c for c in cols if c not in cat_set]
    categorical = [c for c in cols if c in cat_set]
    return numeric, categorical


def build_column_transformer(
    numeric_cols: List[str],
    categorical_cols: List[str],
) -> ColumnTransformer:
    """
    Construit le ColumnTransformer :
        - StandardScaler sur les colonnes numériques ;
        - OneHotEncoder(handle_unknown='ignore') sur les catégorielles.

    Le ColumnTransformer n'est PAS ajusté ici : il le sera à l'intérieur
    d'un Pipeline, via GridSearchCV, uniquement sur X_train.
    """
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_cols),
            ("cat", categorical_pipeline, categorical_cols),
        ],
        remainder="drop",
    )


# =============================================================================
# 5. API PUBLIQUE POUR LES AUTRES BLOCS
# =============================================================================
def prepare_project_data(path: Path = config.DATA_PATH) -> Dict:
    """
    Pipeline complet de préparation (à appeler une fois) :
        1. Chargement, renommage, vérifications ;
        2. Encodage de la cible ;
        3. Ingénierie des taux de réussite ;
        4. Découpage stratifié 80/20.

    Retourne un dictionnaire contenant :
        df, X_train, X_test, y_train, y_test, quality_stats.
    """
    df = load_data(path)
    df = rename_columns(df)
    stats = check_data_quality(df)
    df = encode_target(df)
    df = engineer_features(df)
    X_train, X_test, y_train, y_test = split_data(df)
    return {
        "df": df,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "quality_stats": stats,
    }


def get_scenario_data(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    scenario: str,
    include_rare_grouper: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, Pipeline]:
    """
    Prépare X_train et X_test pour un scénario donné ('T0', 'T1' ou 'T2').

    Retour
    ------
    (X_train_scenario, X_test_scenario, preprocessor)
        Le preprocessor est un Pipeline NON AJUSTÉ. Il doit être placé en tête
        d'un Pipeline avec un modèle pour être ajusté sur X_train uniquement.
    """
    if scenario not in config.SCENARIOS:
        raise ValueError(
            f"Scénario inconnu : {scenario}. Choisir parmi {list(config.SCENARIOS)}."
        )

    cols = config.SCENARIOS[scenario]
    X_tr = X_train[cols].copy()
    X_te = X_test[cols].copy()

    numeric_cols, categorical_cols = split_columns_by_type(cols)
    ct = build_column_transformer(numeric_cols, categorical_cols)

    steps = []
    if include_rare_grouper:
        steps.append(("rare_grouper", RareModalityGrouper()))
    steps.append(("column_transformer", ct))
    preprocessor = Pipeline(steps=steps)

    return X_tr, X_te, preprocessor


def build_full_pipeline(preprocessor: Pipeline, model) -> Pipeline:
    """
    Construit un Pipeline complet (pré-traitement + modèle) prêt pour
    GridSearchCV. Le pré-traitement est ajusté sur chaque fold d'entraînement.
    """
    return Pipeline(steps=[("prep", preprocessor), ("model", model)])


def save_processed_splits(data: Dict, out_dir: Path = config.DATA_DIR / "processed") -> Path:
    """
    Sauvegarde X_train, X_test, y_train, y_test en CSV pour que les autres
    membres du groupe travaillent exactement sur le même découpage.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    data["X_train"].to_csv(out_dir / "X_train.csv", index=False)
    data["X_test"].to_csv(out_dir / "X_test.csv", index=False)
    data["y_train"].to_csv(out_dir / "y_train.csv", index=False)
    data["y_test"].to_csv(out_dir / "y_test.csv", index=False)
    return out_dir