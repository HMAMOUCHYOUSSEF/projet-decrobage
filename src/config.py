"""
Configuration centrale du projet
« Système d'alerte précoce du décrochage universitaire ».

Centralise :
    - les chemins (data, figures, tables) en chemins relatifs ;
    - les constantes de reproductibilité ;
    - le mapping de la cible ;
    - le renommage des colonnes ;
    - la typologie des colonnes (numériques / catégorielles) ;
    - les scénarios temporels T0 / T1 / T2 ;
    - la liste des colonnes pour le clustering.

Auteur : Youssef (Bloc 1 — Données)
"""
from __future__ import annotations

from pathlib import Path

# =============================================================================
# 1. CHEMINS (relatifs à la racine du projet)
# =============================================================================
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
DATA_PATH: Path = DATA_DIR / "data.csv"
RESULTS_DIR: Path = PROJECT_ROOT / "results"
FIGURES_DIR: Path = RESULTS_DIR / "figures"
TABLES_DIR: Path = RESULTS_DIR / "tables"

# Création automatique des dossiers de sortie
for _d in (DATA_DIR, RESULTS_DIR, FIGURES_DIR, TABLES_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# =============================================================================
# 2. REPRODUCTIBILITÉ
# =============================================================================
RANDOM_STATE: int = 42
TEST_SIZE: float = 0.20
CV_FOLDS: int = 5

# =============================================================================
# 3. VARIABLE CIBLE
# =============================================================================
TARGET_COL: str = "Target"
TARGET_MAPPING: dict[str, int] = {
    "Dropout": 0,
    "Enrolled": 1,
    "Graduate": 2,
}
TARGET_NAMES: dict[int, str] = {v: k for k, v in TARGET_MAPPING.items()}
CLASS_LABELS: list[str] = ["Dropout", "Enrolled", "Graduate"]

# =============================================================================
# 4. RENOMMAGE DES COLONNES ORIGINALES
#    (suppression des espaces, apostrophes et parenthèses)
# =============================================================================
COLUMN_RENAME_MAP: dict[str, str] = {
    "Marital status": "Marital_status",
    "Application mode": "Application_mode",
    "Application order": "Application_order",
    "Course": "Course",
    "Daytime/evening attendance": "Daytime_evening_attendance",
    "Previous qualification": "Previous_qualification",
    "Previous qualification (grade)": "Previous_qualification_grade",
    "Nacionality": "Nacionality",  # coquille d'origine conservée
    "Mother's qualification": "Mothers_qualification",
    "Father's qualification": "Fathers_qualification",
    "Mother's occupation": "Mothers_occupation",
    "Father's occupation": "Fathers_occupation",
    "Admission grade": "Admission_grade",
    "Displaced": "Displaced",
    "Educational special needs": "Educational_special_needs",
    "Debtor": "Debtor",
    "Tuition fees up to date": "Tuition_fees_up_to_date",
    "Gender": "Gender",
    "Scholarship holder": "Scholarship_holder",
    "Age at enrollment": "Age_at_enrollment",
    "International": "International",
    "Curricular units 1st sem (credited)": "Cu1_credited",
    "Curricular units 1st sem (enrolled)": "Cu1_enrolled",
    "Curricular units 1st sem (evaluations)": "Cu1_evaluations",
    "Curricular units 1st sem (approved)": "Cu1_approved",
    "Curricular units 1st sem (grade)": "Cu1_grade",
    "Curricular units 1st sem (without evaluations)": "Cu1_without_evaluations",
    "Curricular units 2nd sem (credited)": "Cu2_credited",
    "Curricular units 2nd sem (enrolled)": "Cu2_enrolled",
    "Curricular units 2nd sem (evaluations)": "Cu2_evaluations",
    "Curricular units 2nd sem (approved)": "Cu2_approved",
    "Curricular units 2nd sem (grade)": "Cu2_grade",
    "Curricular units 2nd sem (without evaluations)": "Cu2_without_evaluations",
    "Unemployment rate": "Unemployment_rate",
    "Inflation rate": "Inflation_rate",
    "GDP": "GDP",
    "Target": "Target",
}

# =============================================================================
# 5. TYPOLOGIE DES COLONNES
# =============================================================================
# Colonnes catégorielles multi-modales → encodage one-hot
MULTI_MODAL_CATEGORICAL_COLS: list[str] = [
    "Marital_status",
    "Nacionality",
    "Application_mode",
    "Course",
    "Previous_qualification",
    "Mothers_qualification",
    "Fathers_qualification",
    "Mothers_occupation",
    "Fathers_occupation",
]

# Colonnes soumises au regroupement des modalités rares (< 1 %)
RARE_GROUPING_COLS: list[str] = [
    "Nacionality",
    "Application_mode",
    "Previous_qualification",
    "Mothers_qualification",
    "Fathers_qualification",
    "Mothers_occupation",
    "Fathers_occupation",
]
RARE_THRESHOLD: float = 0.01
RARE_REPLACEMENT_VALUE: int = -1

# Colonnes binaires (0/1)
BINARY_COLS: list[str] = [
    "Daytime_evening_attendance",
    "Displaced",
    "Educational_special_needs",
    "Debtor",
    "Tuition_fees_up_to_date",
    "Gender",
    "Scholarship_holder",
    "International",
]

# Colonnes ordinales
ORDINAL_COLS: list[str] = ["Application_order"]

# Colonnes numériques continues
CONTINUOUS_COLS: list[str] = [
    "Previous_qualification_grade",
    "Admission_grade",
    "Age_at_enrollment",
    "Cu1_credited",
    "Cu1_enrolled",
    "Cu1_evaluations",
    "Cu1_approved",
    "Cu1_grade",
    "Cu1_without_evaluations",
    "Cu2_credited",
    "Cu2_enrolled",
    "Cu2_evaluations",
    "Cu2_approved",
    "Cu2_grade",
    "Cu2_without_evaluations",
    "Unemployment_rate",
    "Inflation_rate",
    "GDP",
]

# Colonnes d'ingénierie (créées dans preprocessing.py)
ENGINEERED_COLS: list[str] = [
    "Success_rate_1st_sem",
    "Success_rate_2nd_sem",
]

# Toutes les colonnes numériques (à standardiser)
NUMERIC_COLS: list[str] = (
    CONTINUOUS_COLS + BINARY_COLS + ORDINAL_COLS + ENGINEERED_COLS
)

# Toutes les colonnes catégorielles (à one-hot-encoder)
CATEGORICAL_COLS: list[str] = MULTI_MODAL_CATEGORICAL_COLS

# =============================================================================
# 6. SCÉNARIOS TEMPORELS T0 / T1 / T2
# =============================================================================
# T0 — À l'inscription (~22 variables)
# On EXCLUT volontairement Debtor et Tuition_fees_up_to_date :
# ces informations ne sont pas connues au moment exact de l'inscription
# (précaution contre la fuite d'information).
T0_COLS: list[str] = [
    # Démographie (7)
    "Marital_status", "Nacionality", "Gender", "Age_at_enrollment",
    "International", "Displaced", "Educational_special_needs",
    # Parcours d'admission (7)
    "Application_mode", "Application_order", "Course",
    "Daytime_evening_attendance", "Previous_qualification",
    "Previous_qualification_grade", "Admission_grade",
    # Famille (4)
    "Mothers_qualification", "Fathers_qualification",
    "Mothers_occupation", "Fathers_occupation",
    # Bourse (1)
    "Scholarship_holder",
    # Macro-économie (3)
    "Unemployment_rate", "Inflation_rate", "GDP",
]

# T1 — Après le 1er semestre (~31 variables)
T1_COLS: list[str] = T0_COLS + [
    "Debtor",
    "Tuition_fees_up_to_date",
    "Cu1_credited", "Cu1_enrolled", "Cu1_evaluations",
    "Cu1_approved", "Cu1_grade", "Cu1_without_evaluations",
    "Success_rate_1st_sem",
]

# T2 — Après le 2e semestre (~38 variables)
T2_COLS: list[str] = T1_COLS + [
    "Cu2_credited", "Cu2_enrolled", "Cu2_evaluations",
    "Cu2_approved", "Cu2_grade", "Cu2_without_evaluations",
    "Success_rate_2nd_sem",
]

SCENARIOS: dict[str, list[str]] = {
    "T0": T0_COLS,
    "T1": T1_COLS,
    "T2": T2_COLS,
}

# =============================================================================
# 7. CLUSTERING NON SUPERVISÉ
#    Numériques + binaires interprétables, SANS les catégorielles multi-modales.
# =============================================================================
CLUSTERING_COLS: list[str] = (
    CONTINUOUS_COLS + BINARY_COLS + ORDINAL_COLS + ENGINEERED_COLS
)

# =============================================================================
# 8. NOMS DES FIGURES ET TABLES ATTENDUES
# =============================================================================
FIGURES: dict[str, str] = {
    "fig1": "fig1_distribution_cible.png",
    "fig2": "fig2_boxplots_cles.png",
    "fig3": "fig3_heatmap_correlations.png",
    "fig4": "fig4_acp_2d.png",
    "fig5": "fig5_validation_knn_dt.png",
    "fig6": "fig6_arbre_importance.png",
    "fig7": "fig7_validation_svm_mlp.png",
    "fig8": "fig8_matrices_confusion.png",
    "fig9": "fig9_courbe_T0_T1_T2.png",
    "fig10": "fig10_coude_silhouette.png",
    "fig11": "fig11_dendrogramme.png",
    "fig12": "fig12_acp_clusters_vs_classes.png",
}

TABLES: dict[str, str] = {
    "describe": "describe_stats.csv",
    "supervised": "supervised_results_T0_T1_T2.csv",
    "clustering": "clustering_results.csv",
    "profiles": "cluster_profiles.csv",
}