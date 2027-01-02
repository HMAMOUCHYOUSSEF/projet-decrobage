# 🎓 Système d'alerte précoce du décrochage universitaire
### *À quel moment peut-on détecter un étudiant à risque ?*

**Université Mohammed V — ENSIAS**  
**Filière :** BI&A (2ᵉ année) — **Année universitaire :** 2026-2027  
**Module :** Introduction au Machine Learning et Deep Learning  
**Professeure :** Houda Benbrahim  
**Date limite de remise :** Jeudi 31 décembre 2026 à 9h00

---

## 👥 Équipe du projet & répartition des tâches

| Bloc | Responsable | Périmètre technique | Périmètre rédactionnel |
| :--- | :--- | :--- | :--- |
| **Bloc 1 — Données & Orchestration** | **Youssef Hmamouch** | `config.py`, `preprocessing.py`, `01_exploration.ipynb`, `main.py`, pré-traitement anti-fuite, scénarios T0/T1/T2, figures 1–4 | Pages liminaires, Introduction générale, Chapitre Données |
| **Bloc 2 — Modèles simples** | **Mohamed Bouhadi** | KNN, Naive Bayes, Arbre de décision, figures 5–6 | État de l'art, algorithmes KNN/NB/DT, références |
| **Bloc 3 — Modèles avancés** | **Nada Belokda** | SVM, MLP, comparaison finale, matrices de confusion, figures 7–9 | Algorithmes SVM/MLP, méthodologie, résultats supervisés |
| **Bloc 4 — Clustering** | **Zayd Oulaarbi** | K-means, CAH, profils d'étudiants, figures 10–12 | Algorithmes clustering, résultats non supervisés, discussion, conclusion |

---

## 📌 1. Présentation générale du projet

Le décrochage universitaire est un enjeu majeur pour les établissements d'enseignement supérieur (perte pour l'étudiant, l'institution et la société). Ce projet exploite le jeu de données public **UCI n° 697 — *Predict Students' Dropout and Academic Success*** (4 424 étudiants, 36 variables explicatives, 3 classes cibles) afin de :

1. **Prédire le devenir d'un étudiant** : `Dropout` (abandon), `Enrolled` (encore inscrit), `Graduate` (diplômé).
2. **Répondre à une question originale** : *À quel moment la prédiction devient-elle fiable ?* En comparant **3 scénarios temporels** :
   - **T0** : à l'inscription (22 variables)
   - **T1** : après le 1ᵉʳ semestre (31 variables)
   - **T2** : après le 2ᵉ semestre (38 variables)
3. **Explorer les profils types** sans utiliser la cible via **K-means** et **Classification Ascendante Hiérarchique (CAH)**.
4. **Comparer 5 algorithmes supervisés** avec réglage rigoureux des hyper-paramètres : KNN, Naive Bayes, Arbre de décision, SVM, MLP.

**Contraintes strictes respectées :**
- Bibliothèques autorisées uniquement : `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`, `scipy`.
- Reproductibilité totale : `random_state = 42`, chemins relatifs via `pathlib`.
- **Zéro fuite d'information** (*data leakage*) : tout pré-traitement est encapsulé dans un `Pipeline` scikit-learn ajusté uniquement sur `X_train`.

---

## 🗂️ 2. Arborescence du dépôt

```text
projet_decrochage/
├── data/
│   ├── data.csv                        # Dataset UCI n° 697 brut (séparateur ';')
│   └── processed/                      # Découpage train/test stratifié (généré par Bloc 1)
│       ├── X_train.csv                 # 3 539 lignes × 38 colonnes
│       ├── X_test.csv                  # 885 lignes × 38 colonnes
│       ├── y_train.csv
│       └── y_test.csv
├── src/
│   ├── __init__.py
│   ├── config.py                       # [Bloc 1 - Youssef] Configuration centrale
│   ├── preprocessing.py                # [Bloc 1 - Youssef] Pipeline anti-fuite
│   ├── supervised.py                   # [Blocs 2 & 3 - Mohamed & Nada]
│   ├── clustering.py                   # [Bloc 4 - Zayd]
│   └── evaluation.py                   # [Bloc 3 - Nada]
├── notebooks/
│   ├── 01_exploration.ipynb            # [Bloc 1 - Youssef] EDA & figures 1–4
│   ├── 02_knn_nb_arbre.ipynb           # [Bloc 2 - Mohamed]
│   ├── 03_svm_mlp_comparaison.ipynb    # [Bloc 3 - Nada]
│   └── 04_clustering.ipynb             # [Bloc 4 - Zayd]
├── results/
│   ├── figures/                        # 12 figures PNG haute résolution (300 dpi)
│   │   ├── fig1_distribution_cible.png         # [Youssef]
│   │   ├── fig2_boxplots_cles.png              # [Youssef]
│   │   ├── fig3_heatmap_correlations.png       # [Youssef]
│   │   ├── fig4_acp_2d.png                     # [Youssef]
│   │   └── fig5_... à fig12_...                # [Mohamed, Nada, Zayd]
│   └── tables/                         # Résultats CSV
│       ├── describe_stats.csv                  # [Youssef] Statistiques descriptives
│       ├── supervised_results_T0_T1_T2.csv     # [Nada]
│       ├── clustering_results.csv              # [Zayd]
│       └── cluster_profiles.csv                # [Zayd]
├── rapport/
│   └── main.tex                        # Rapport LaTeX complet (template rapportENSIAS)
├── main.py                             # [Bloc 1 - Youssef] Orchestration bout-en-bout
├── requirements.txt                    # Dépendances Python
├── .gitignore                          # Exclusion de .venv, __pycache__, etc.
└── README.md                           # Ce fichier
