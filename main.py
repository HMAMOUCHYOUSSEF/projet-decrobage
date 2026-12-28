"""
Point d'entrée principal du projet
« Système d'alerte précoce du décrochage universitaire ».

Responsabilité : Youssef (Bloc 1 — Données / orchestration).

Ce script enchaîne :
    1. Le chargement et la préparation des données (Bloc 1) ;
    2. La vérification des scénarios T0 / T1 / T2 ;
    3. La sauvegarde du découpage stratifié dans data/processed/ ;
    4. L'appel optionnel des modules supervisé (Bloc 2/3) et clustering (Bloc 4)
       s'ils sont déjà présents dans src/. Sinon, il affiche un message clair
       sans interrompre l'exécution.

Usage :
    python main.py
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

# Forcer UTF-8 sur Windows pour éviter les erreurs d'encodage dans les logs
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

from src import config
from src.preprocessing import (
    prepare_project_data,
    get_scenario_data,
    save_processed_splits,
)

# =============================================================================
# CONFIGURATION DU LOGGER
# =============================================================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("main")


# =============================================================================
# 1. BLOC 1 — PRÉPARATION DES DONNÉES
# =============================================================================
def run_data_block() -> dict:
    """
    Exécute le Bloc 1 complet :
        - chargement, renommage, encodage cible, ingénierie ;
        - split stratifié 80/20 ;
        - vérification des scénarios T0/T1/T2 ;
        - sauvegarde dans data/processed/.

    Retour
    ------
    dict
        Dictionnaire issu de prepare_project_data(), enrichi des shapes.
    """
    logger.info("=" * 70)
    logger.info("BLOC 1 — PRÉPARATION DES DONNÉES")
    logger.info("=" * 70)

    data = prepare_project_data()

    # 1. Qualité
    stats = data["quality_stats"]
    logger.info(
        "Qualité : %d lignes, %d colonnes, %d NaN, %d doublons",
        stats["n_rows"], stats["n_cols"],
        stats["n_missing"], stats["n_duplicates"],
    )

    # 2. Répartition de la cible
    logger.info("Répartition cible (train) : %s",
                data["y_train"].value_counts(normalize=True).round(3).to_dict())
    logger.info("Répartition cible (test)  : %s",
                data["y_test"].value_counts(normalize=True).round(3).to_dict())

    # 3. Vérification des 3 scénarios (sans fit : juste shapes et colonnes)
    for scenario in ("T0", "T1", "T2"):
        X_tr, X_te, preproc = get_scenario_data(
            data["X_train"], data["X_test"], scenario
        )
        logger.info(
            "Scénario %s : %d variables (train=%s, test=%s)",
            scenario, X_tr.shape[1], X_tr.shape, X_te.shape,
        )
        assert config.TARGET_COL not in X_tr.columns
        assert config.TARGET_COL not in X_te.columns

    # 4. Sauvegarde du découpage pour l'équipe
    out_dir = save_processed_splits(data)
    logger.info("Découpage sauvegardé dans : %s", out_dir)

    return data


# =============================================================================
# 2. BLOCS OPTIONNELS (2, 3, 4) — appelés s'ils existent déjà
# =============================================================================
def run_supervised_block(data: dict) -> None:
    """
    Tente d'exécuter le bloc supervisé (KNN, NB, DT, SVM, MLP).
    Ne fait rien si src/supervised.py n'est pas encore présent.
    """
    try:
        from src import supervised  # type: ignore
    except ImportError:
        logger.warning(
            "Bloc supervisé non exécuté : src/supervised.py pas encore disponible."
        )
        return

    logger.info("=" * 70)
    logger.info("BLOC 2/3 — MODÉLISATION SUPERVISÉE")
    logger.info("=" * 70)

    if hasattr(supervised, "run_supervised_pipeline"):
        supervised.run_supervised_pipeline(data)
        logger.info("Bloc supervisé terminé.")
    else:
        logger.warning(
            "src/supervised.py trouvé, mais aucune fonction "
            "`run_supervised_pipeline(data)` à appeler."
        )


def run_clustering_block(data: dict) -> None:
    """
    Tente d'exécuter le bloc clustering (K-means, CAH).
    Ne fait rien si src/clustering.py n'est pas encore présent.
    """
    try:
        from src import clustering  # type: ignore
    except ImportError:
        logger.warning(
            "Bloc clustering non exécuté : src/clustering.py pas encore disponible."
        )
        return

    logger.info("=" * 70)
    logger.info("BLOC 4 — CLUSTERING NON SUPERVISÉ")
    logger.info("=" * 70)

    if hasattr(clustering, "run_clustering_pipeline"):
        clustering.run_clustering_pipeline(data)
        logger.info("Bloc clustering terminé.")
    else:
        logger.warning(
            "src/clustering.py trouvé, mais aucune fonction "
            "`run_clustering_pipeline(data)` à appeler."
        )


# =============================================================================
# 3. POINT D'ENTRÉE
# =============================================================================
def main() -> None:
    """Exécute l'ensemble de la chaîne de bout en bout."""
    logger.info("Démarrage du projet — racine : %s", config.PROJECT_ROOT)

    data = run_data_block()
    run_supervised_block(data)
    run_clustering_block(data)

    logger.info("=" * 70)
    logger.info("EXÉCUTION TERMINÉE")
    logger.info("Figures : %s", config.FIGURES_DIR)
    logger.info("Tables  : %s", config.TABLES_DIR)
    logger.info("=" * 70)


if __name__ == "__main__":
    main()