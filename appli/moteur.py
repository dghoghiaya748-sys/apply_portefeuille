"""Moteur du projet : données, caractéristiques, portefeuilles, backtest et indicateurs.

Toutes les fonctions de portefeuille reçoivent uniquement des rendements PASSÉS
(la fenêtre d'estimation) et renvoient des poids positifs dont la somme vaut 1.
"""
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

warnings.filterwarnings("ignore")

FENETRE = 756          # 3 ans de bourse


# ---------------------------------------------------------------- données
def charger_donnees(chemin_french, chemin_dtb3):
    """Rendements journaliers (décimaux) des 49 secteurs depuis 1972 et taux sans risque journalier."""
    brut = pd.read_csv(chemin_french, skiprows=9, nrows=26360)      # premier tableau du fichier
    brut = brut.rename(columns={"Unnamed: 0": "Date"})
    brut["Date"] = pd.to_datetime(brut["Date"].astype(str), format="%Y%m%d")
    brut = brut.set_index("Date")

    rend = brut.replace([-99.99, -999], np.nan) / 100               # codes d'absence -> NaN, % -> décimal
    rend = rend.loc["1972-01-01":]

    dtb3 = pd.read_csv(chemin_dtb3, parse_dates=["observation_date"], index_col="observation_date")
    taux_annuel = dtb3["DTB3"].ffill().reindex(rend.index)          # dernier taux connu (jamais le futur)
    rf_jour = taux_annuel / 100 / 252
    return rend, rf_jour


# ---------------------------------------------------------------- caractéristiques
def calculer_caracteristiques(fenetre):
    marche = fenetre.mean(axis=1)
    beta = pd.Series({s: fenetre[s].cov(marche) / marche.var() for s in fenetre.columns})
    richesse = (1 + fenetre).cumprod()
    return pd.DataFrame({
        "Rendement annuel": fenetre.mean() * 252,
        "Volatilité annuelle": fenetre.std() * np.sqrt(252),
        "Bêta": beta,
        "Skewness": fenetre.skew(),
        "Drawdown max": (richesse / richesse.cummax() - 1).min(),
    })


# ---------------------------------------------------------------- clustering
def regrouper(fenetre, k_min=3, k_max=8):
    """K-means sur la matrice de distance d = racine((1 - corrélation) / 2).
    Le nombre de groupes est celui qui maximise la silhouette entre k_min et k_max."""
    X = np.sqrt((1 - fenetre.corr()) / 2).values
    meilleur_score = -1
    for k in range(k_min, k_max + 1):
        modele = KMeans(n_clusters=k, n_init=10, random_state=0).fit(X)
        score = silhouette_score(X, modele.labels_)
        if score > meilleur_score:
            meilleur_score, meilleur_modele = score, modele
    groupes = pd.Series(meilleur_modele.labels_, index=fenetre.columns, name="Groupe")
    return groupes, X, meilleur_modele.cluster_centers_


def former_groupes(fenetre, k_min=3, k_max=8):
    return regrouper(fenetre, k_min, k_max)[0]


# ---------------------------------------------------------------- portefeuilles
def poids_equipondere(fenetre, rf_fenetre=None):
    return pd.Series(1 / fenetre.shape[1], index=fenetre.columns)


def portefeuille_markowitz(fenetre, rf_fenetre):
    """Maximise le ratio de Sharpe (moyennes et covariances de la fenêtre), sans vente à découvert."""
    mu = fenetre.mean().values * 252
    cov = fenetre.cov().values * 252
    rf = rf_fenetre.mean() * 252
    n = len(mu)

    def moins_sharpe(w):
        return -(w @ mu - rf) / np.sqrt(w @ cov @ w)

    resultat = minimize(moins_sharpe, np.full(n, 1 / n), method="SLSQP",
                        bounds=[(0, 1)] * n,
                        constraints={"type": "eq", "fun": lambda w: w.sum() - 1})
    if not resultat.success:
        return pd.Series(1 / n, index=fenetre.columns)
    poids = np.clip(resultat.x, 0, None)
    return pd.Series(poids / poids.sum(), index=fenetre.columns)


def portefeuille_kmeans(fenetre, rf_fenetre=None, nb_representants=49, k_min=3, k_max=8):
    """1) groupes K-means ; 2) représentants = secteurs les plus proches du centre du groupe ;
    3) poids dans le groupe proportionnels à 1/volatilité ; 4) poids entre groupes : 1/volatilité
    du rendement du groupe ; 5) poids final = poids du groupe x poids dans le groupe."""
    groupes, X, centres = regrouper(fenetre, k_min, k_max)

    poids_interne, rendements_groupes = {}, {}
    for g in sorted(groupes.unique()):
        positions = np.where(groupes.values == g)[0]
        ecarts = np.linalg.norm(X[positions] - centres[g], axis=1)
        ecarts = pd.Series(ecarts, index=fenetre.columns[positions]).sort_values()
        representants = ecarts.head(nb_representants).index

        inverse_vol = 1 / fenetre[representants].std()
        poids_interne[g] = inverse_vol / inverse_vol.sum()
        rendements_groupes[g] = fenetre[representants] @ poids_interne[g]

    rendements_groupes = pd.DataFrame(rendements_groupes)
    inverse_vol_groupes = 1 / rendements_groupes.std()
    poids_groupes = inverse_vol_groupes / inverse_vol_groupes.sum()

    poids_final = pd.Series(0.0, index=fenetre.columns)
    for g in poids_interne:
        poids_final[poids_interne[g].index] = poids_interne[g] * poids_groupes[g]
    return poids_final


METHODES = {
    "1/N": poids_equipondere,
    "Markowitz": portefeuille_markowitz,
    "K-means (tous les secteurs)": portefeuille_kmeans,
}


# ---------------------------------------------------------------- backtest
def backtest(donnees, rf, fonction_poids, debut, fin, fenetre_jours=FENETRE):
    """Rééquilibrage au 1er jour de bourse de chaque mois, avec les seules données antérieures.
    Renvoie les rendements BRUTS (avant coûts), le turnover de chaque rééquilibrage
    et la diversification moyenne (mesurée sur la fenêtre passée)."""
    periode = donnees.loc[debut:fin]
    dates_rebal = periode.groupby(periode.index.to_period("M")).head(1).index
    fin_periode = periode.index[-1] + pd.Timedelta(days=1)

    rendements, turnovers, diversifications = [], {}, []
    poids_derives = None

    for i, date in enumerate(dates_rebal):
        passe = donnees[donnees.index < date].tail(fenetre_jours)       # strictement avant la date
        poids = fonction_poids(passe, rf.loc[passe.index])

        cov = passe.cov().values
        w = poids.values
        diversifications.append((w @ np.sqrt(np.diag(cov))) / np.sqrt(w @ cov @ w))

        if poids_derives is not None:
            turnovers[date] = (poids - poids_derives).abs().sum()

        date_suivante = dates_rebal[i + 1] if i + 1 < len(dates_rebal) else fin_periode
        jours = periode[(periode.index >= date) & (periode.index < date_suivante)]

        poids_courants = poids.copy()
        for jour, r in jours.iterrows():
            r_brut = (poids_courants * r).sum()
            rendements.append((jour, r_brut))
            poids_courants = poids_courants * (1 + r) / (1 + r_brut)     # les poids dérivent
        poids_derives = poids_courants

    return pd.Series(dict(rendements)).sort_index(), pd.Series(turnovers), np.mean(diversifications)


def appliquer_couts(rendements, turnovers, cout_bps):
    """Retire turnover x coût au rendement du premier jour de chaque mois (1 pb = 0,01 %)."""
    net = rendements.copy()
    turnovers = turnovers.dropna()
    net.loc[turnovers.index] -= turnovers * cout_bps / 10000
    return net


# ---------------------------------------------------------------- indicateurs
def rendement_annualise(r):
    return (1 + r).prod() ** (252 / len(r)) - 1


def volatilite_annualisee(r):
    return r.std() * np.sqrt(252)


def ratio_sharpe(r, rf):
    exces = r - rf
    return exces.mean() / exces.std() * np.sqrt(252)


def ratio_sortino(r, rf):
    exces = r - rf
    baisse = np.sqrt((np.minimum(exces, 0) ** 2).mean())
    return exces.mean() / baisse * np.sqrt(252)


def drawdown_maximal(r):
    richesse = (1 + r).cumprod()
    return (richesse / richesse.cummax() - 1).min()


def diversification_realisee(r, donnees, debut, fin):
    """Volatilité moyenne d'un secteur divisée par la volatilité du portefeuille (1 = aucun gain)."""
    return donnees.loc[debut:fin].std().mean() / r.loc[debut:fin].std()
