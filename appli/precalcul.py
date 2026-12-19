"""Calcule une fois pour toutes le backtest de la période de test et l'enregistre dans resultats/.
Lancer : python precalcul.py   (quelques minutes)"""
import time

import pandas as pd

import moteur as m

DEBUT_TEST = "2007-01-01"

rend, rf_jour = m.charger_donnees("data/49_Industry_Portfolios_Daily.csv", "data/DTB3.csv")
fin_test = str(rend.index[-1].date())

rendements, turnovers = {}, {}
debut = time.time()
for nom, fonction in m.METHODES.items():
    r, t, _ = m.backtest(rend, rf_jour, fonction, DEBUT_TEST, fin_test)
    rendements[nom], turnovers[nom] = r, t
    print(nom, "terminé en", round(time.time() - debut), "s")

pd.DataFrame(rendements).to_csv("resultats/rendements_test.csv")
pd.DataFrame(turnovers).to_csv("resultats/turnovers_test.csv")
print("Fichiers enregistrés dans resultats/")
