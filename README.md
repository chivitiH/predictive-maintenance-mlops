# 🛠️ Maintenance Prédictive Industrielle — Pipeline MLOps Complet

## 📌 Objectif du projet

Ce projet met en œuvre un **pipeline MLOps complet de maintenance prédictive** afin d’anticiper les pannes de machines industrielles à partir de données de capteurs.

Pour chaque machine, le système permet de :

* estimer une **probabilité de panne**,
* sur un **horizon temporel court (24 heures)**,
* fournir une information **lisible et exploitable par des équipes métier**.

Les résultats sont accessibles via un **dashboard interactif Streamlit**, et le pipeline est **orchestrable avec Airflow**.

---

## 🏭 Cas métier : Maintenance Prédictive (PdM)

La maintenance prédictive (PdM) vise à **intervenir avant la panne**, en analysant les signaux issus des capteurs des machines.

Elle se distingue :

* de la maintenance corrective (après panne),
* de la maintenance préventive (basée sur un calendrier fixe).

Les principaux bénéfices sont :

* réduction des arrêts non planifiés,
* diminution des coûts de maintenance,
* amélioration de la disponibilité des équipements.

---

## 📊 Données utilisées

Jeu de données industriel simulé, inspiré de cas réels.

### Capteurs (mesures horaires)

* `volt` : tension électrique
* `rotate` : vitesse de rotation
* `pressure` : pression
* `vibration` : vibration mécanique

### Autres informations

* historique des pannes,
* opérations de maintenance,
* métadonnées machines.

---

## 🧠 Approche Machine Learning

### 1️⃣ Feature Engineering (ML classique)

Les séries temporelles sont transformées en données tabulaires via :

* des agrégations temporelles glissantes (moyenne, écart-type, min, max),
* plusieurs fenêtres temporelles,
* une construction sans fuite temporelle (time-aware).

---

### 2️⃣ Modèle principal — XGBoost

XGBoost est utilisé comme **modèle principal de production** :

* très performant sur données tabulaires,
* robuste au déséquilibre de classes,
* interprétable (analyse SHAP),
* rapide en entraînement et en inférence.

---

### 3️⃣ Modèle complémentaire — CNN 1D temporel

Un réseau de neurones convolutionnel 1D est entraîné sur des **séquences de capteurs sur 72 heures** :

* capture des motifs temporels fins,
* entraînement GPU avec précision mixte (FP16),
* apporte un **signal complémentaire** au modèle tabulaire.

Le CNN n’est pas retenu comme modèle principal, mais comme **optimisation possible**.

---

### 4️⃣ Fusion des scores

Une fusion tardive des scores XGBoost et CNN est évaluée :

* permet de réduire le volume d’alertes à recall constant,
* montre un gain opérationnel réel,
* reste simple et interprétable.

---

## 📈 Résultats principaux

* **AUC XGBoost ≈ 0.97**
* Environ **75 % des pannes potentielles détectées**
* Taux d’alertes maîtrisé (< 7 %)
* CNN seul moins performant, mais complémentaire

### Décision finale

XGBoost est utilisé comme **modèle de production**,
le CNN servant de **couche d’optimisation optionnelle**.

---

## 🧩 Architecture MLOps

Le pipeline couvre l’ensemble du cycle de vie ML :

* ingestion des données,
* préparation et feature engineering,
* entraînement des modèles,
* inférence batch,
* monitoring et retraining potentiel.

Un diagramme MLOps est fourni dans :

```
diagrams/mlops_diagram.md
```

---

## ⏱️ Orchestration avec Airflow

Le pipeline est orchestré via un **DAG Airflow** simulant une exécution quotidienne :

* préparation des données,
* entraînement conditionnel des modèles,
* inférence batch,
* génération des scores de risque.

Fichier :

```
orchestration/airflow_dag.py
```

---

## 📊 Dashboard Streamlit

Un dashboard interactif permet de :

* sélectionner une machine,
* visualiser la probabilité de panne,
* suivre l’évolution du risque dans le temps,
* afficher les signaux des capteurs.

Lancement :

```
streamlit run app/streamlit_app.py
```

---

## 📁 Structure du projet

```
PredictiveMaintenance/
├── app/                # Dashboard Streamlit
├── pipelines/          # Scripts ML (1 script = 1 étape)
├── orchestration/      # DAG Airflow
├── diagrams/           # Diagramme MLOps
├── models/             # Modèles entraînés
├── data/               # Données (raw / processed / results)
├── config.py
└── README.md
```

---

## 🔍 Interprétabilité & Monitoring

* Analyse SHAP pour identifier les facteurs de risque
* Surveillance du drift de données
* Retraining déclenchable en cas de dégradation des performances

---

## 🚧 Limites et améliorations possibles

* Prédictions multi-horizons (24h / 48h / 72h)
* Modèles spécialisés par type de panne
* Calibration avancée des probabilités
* Déploiement temps réel
* Alerting automatisé

---

## 🎯 Conclusion

Ce projet démontre :

* une **approche industrielle réaliste**,
* un **pipeline MLOps complet**,
* des choix de modèles **fondés sur les résultats**,
* une séparation claire entre **ML, orchestration et visualisation**.

Il est conçu comme un **projet de niveau Machine Learning Engineer confirmé**.