import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
os.environ["OMP_NUM_THREADS"] = "1"          # évite un avertissement de scikit-learn sous Windows

import warnings
warnings.filterwarnings("ignore")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.decomposition import PCA

import moteur as m

CRISES = {"Test entier": ("2007-01-01", None),
          "Crise 2008": ("2008-09-01", "2009-03-31"),
          "Crise 2020": ("2020-02-15", "2020-04-30")}

st.set_page_config(page_title="Portefeuilles par clustering", layout="wide")
st.title("Optimisation de portefeuilles financiers par clustering")
st.caption("49 portefeuilles sectoriels américains (Kenneth French) · taux sans risque DTB3 (FRED) · "
           "comparaison de 1/N, Markowitz et K-means")


@st.cache_data
def charger():
    return m.charger_donnees("data/49_Industry_Portfolios_Daily.csv", "data/DTB3.csv")


@st.cache_data
def charger_backtest():
    rendements = pd.read_csv("resultats/rendements_test.csv", index_col=0, parse_dates=True)
    turnovers = pd.read_csv("resultats/turnovers_test.csv", index_col=0, parse_dates=True)
    return rendements, turnovers


rend, rf_jour = charger()

# ------------------------------------------------------------------ barre latérale
st.sidebar.header("Date de rééquilibrage")
date_min = rend.index[m.FENETRE].date()
date_choisie = st.sidebar.date_input("Choisis une date", value=pd.Timestamp("2020-03-02").date(),
                                     min_value=date_min, max_value=rend.index[-1].date())
date = pd.Timestamp(date_choisie)
fen = rend[rend.index < date].tail(m.FENETRE)               # seulement le passé
rf_fen = rf_jour.loc[fen.index]
st.sidebar.write(f"Fenêtre d'estimation : {fen.index[0].date()} → {fen.index[-1].date()} "
                 f"({len(fen)} jours, avant la date choisie)")

onglet_groupes, onglet_portefeuilles, onglet_performance = st.tabs(
    ["1. Les groupes", "2. Les portefeuilles", "3. La performance"])

# ------------------------------------------------------------------ onglet 1
with onglet_groupes:
    groupes, X, centres = m.regrouper(fen)
    st.subheader("Regroupement des secteurs par K-means")
    st.write(f"Nombre de groupes retenu par la silhouette (entre 3 et 8) : **{groupes.nunique()}**")

    gauche, droite = st.columns(2)
    with gauche:
        for g in sorted(groupes.unique()):
            secteurs = groupes[groupes == g].index
            st.markdown(f"**Groupe {g}** ({len(secteurs)} secteurs) : " + ", ".join(secteurs))
        st.write("Caractéristiques moyennes de chaque groupe :")
        st.dataframe(m.calculer_caracteristiques(fen).groupby(groupes).mean().round(3))
    with droite:
        points = PCA(n_components=2).fit_transform(X)
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.scatter(points[:, 0], points[:, 1], c=groupes.values, cmap="tab10")
        for i, secteur in enumerate(fen.columns):
            ax.annotate(secteur, (points[i, 0], points[i, 1]), fontsize=7)
        ax.set_title("Les secteurs et leurs groupes (projection PCA)")
        st.pyplot(fig)

# ------------------------------------------------------------------ onglet 2
with onglet_portefeuilles:
    st.subheader("Poids de chaque méthode à cette date")
    poids = pd.DataFrame({nom: fonction(fen, rf_fen) for nom, fonction in m.METHODES.items()})

    cov = fen.cov().values
    lignes = []
    for nom in poids.columns:
        w = poids[nom].values
        vol = np.sqrt(w @ cov @ w)
        lignes.append({"Méthode": nom,
                       "Secteurs investis": int((w > 0.0001).sum()),
                       "Poids maximal": w.max(),
                       "Volatilité (sur la fenêtre)": vol * np.sqrt(252),
                       "Diversification": (w @ np.sqrt(np.diag(cov))) / vol})
    st.dataframe(pd.DataFrame(lignes).set_index("Méthode").round(3))

    choix = st.selectbox("Portefeuille à afficher", list(poids.columns), index=2)
    serie = poids[choix]
    serie = serie[serie > 0.0001].sort_values()
    fig, ax = plt.subplots(figsize=(7, max(3, 0.22 * len(serie))))
    ax.barh(serie.index, serie.values)
    ax.set_title(f"Poids du portefeuille : {choix}")
    st.pyplot(fig)

# ------------------------------------------------------------------ onglet 3
with onglet_performance:
    st.subheader("Performance hors échantillon (backtest mensuel, 2007-2026)")
    try:
        rendements_bruts, turnovers = charger_backtest()
    except FileNotFoundError:
        st.warning("Les résultats ne sont pas calculés : lance d'abord « python precalcul.py ».")
        st.stop()

    col1, col2 = st.columns(2)
    cout = col1.slider("Coût de transaction (points de base)", 0, 50, 0)
    periode = col2.selectbox("Période", list(CRISES.keys()))
    debut, fin = CRISES[periode]
    fin = fin or str(rend.index[-1].date())

    lignes, courbes = [], {}
    for nom in rendements_bruts.columns:
        r_net = m.appliquer_couts(rendements_bruts[nom], turnovers[nom], cout).loc[debut:fin]
        rf = rf_jour.loc[r_net.index]
        courbes[nom] = (1 + r_net).cumprod()
        lignes.append({"Méthode": nom,
                       "Rendement cumulé": courbes[nom].iloc[-1] - 1,
                       "Rendement annualisé": m.rendement_annualise(r_net),
                       "Volatilité": m.volatilite_annualisee(r_net),
                       "Sharpe": m.ratio_sharpe(r_net, rf),
                       "Sortino": m.ratio_sortino(r_net, rf),
                       "Drawdown max": m.drawdown_maximal(r_net),
                       "Turnover moyen": turnovers[nom].loc[debut:fin].mean(),
                       "Diversification réalisée": m.diversification_realisee(r_net, rend, debut, fin)})
    st.dataframe(pd.DataFrame(lignes).set_index("Méthode").round(3))
    if periode != "Test entier":
        st.caption("Sur une période courte, le rendement annualisé et le Sharpe sont à lire avec prudence.")

    echelle_log = st.checkbox("Échelle logarithmique", value=True)
    fig, ax = plt.subplots(figsize=(10, 4))
    for nom, courbe in courbes.items():
        ax.plot(courbe.index, courbe.values, label=nom)
    if echelle_log:
        ax.set_yscale("log")
    ax.legend()
    ax.set_title(f"Valeur de 1 DH investi au début de la période ({periode}, coûts : {cout} pb)")
    st.pyplot(fig)

with st.expander("À propos de la méthode et des limites"):
    st.markdown("""
- **Données** : rendements journaliers de 49 secteurs (Kenneth French), taux sans risque DTB3 (FRED).
- **Aucune donnée future** : à chaque rééquilibrage (1er jour de bourse du mois), seuls les 756 jours précédents sont utilisés.
- **K-means** : regroupement sur la distance √((1 − corrélation) / 2), nombre de groupes entre 3 et 8 choisi par la silhouette ;
  poids ∝ 1/volatilité entre groupes puis dans chaque groupe.
- **Limites** : une seule base de données, deux crises seulement, écarts de Sharpe non testés statistiquement.
""")
