# Optimisation de portefeuilles financiers par clustering

Application et code du projet : comparaison de trois portefeuilles (1/N, Markowitz, K-means)
sur 49 portefeuilles sectoriels américains, avec backtest mensuel sans donnée future.

## Contenu
- `app.py` : application Streamlit (groupes, portefeuilles, performance)
- `moteur.py` : fonctions du projet (données, K-means, Markowitz, backtest, indicateurs)
- `precalcul.py` : calcule le backtest de test et l'enregistre dans `resultats/`
- `data/` : `49_Industry_Portfolios_Daily.csv` (Kenneth French) et `DTB3.csv` (FRED)
- `resultats/` : rendements et turnovers du backtest (créés par `precalcul.py`)

## Lancer en local
    pip install -r requirements.txt
    python precalcul.py          # une seule fois (environ une minute)
    streamlit run app.py

## Déploiement (Streamlit Community Cloud)
1. Mettre tout le dossier dans un dépôt GitHub public.
2. Sur share.streamlit.io, se connecter avec GitHub, cliquer sur « New app ».
3. Choisir le dépôt, la branche principale et le fichier `app.py`, puis « Deploy ».
