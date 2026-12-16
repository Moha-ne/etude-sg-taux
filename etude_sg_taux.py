#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Projet Banque et intermédiation financière
Étude : lien entre les taux du marché (€STR) et le cours de l'action Société Générale, 2015-2025.

Ce script :
  1. télécharge les taux sur le portail de données de la BCE (€STR, EONIA, Euribor 3 mois, taux français à 10 ans) ;
  2. télécharge les cours mensuels de Société Générale (GLE.PA) et du CAC 40 (^FCHI) avec yfinance ;
  3. construit un jeu de données mensuel (132 mois, janvier 2015 à décembre 2025) ;
  4. calcule statistiques, tests de stationnarité, corrélations et régressions ;
  5. enregistre tableaux (CSV) et graphiques (PNG) dans le dossier « resultats ».

Lancement :   python etude_sg_taux.py
Si yfinance est bloqué, télécharger à la main les deux CSV mensuels sur Yahoo Finance
(onglet « Historical Data », fréquence Monthly) puis lancer :
              python etude_sg_taux.py --gle GLE.PA.csv --cac FCHI.csv

Installation si besoin :  pip install pandas numpy matplotlib statsmodels scipy requests yfinance
"""
import argparse
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import pandas as pd
import requests
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.diagnostic import acorr_breusch_godfrey, het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import durbin_watson, jarque_bera
from statsmodels.tsa.stattools import adfuller

# --------------------------------------------------------------------------
# Paramètres
# --------------------------------------------------------------------------
DEBUT_ESTIMATION = "2015-01"     # premier mois de rendement
FIN_ESTIMATION = "2025-12"       # dernier mois
DEBUT_TELECHARGEMENT = "2014-12-01"  # un mois de plus pour calculer les variations de janvier 2015
FIN_TELECHARGEMENT = "2025-12-31"
ECART_EONIA_ESTR = 0.085         # points de pourcentage : €STR = EONIA - 8,5 pb (écart officiel de la transition)
DATE_ESTR = "2019-10-01"         # première date de publication de l'€STR
DATE_RUPTURE = "2022-01"         # début du cycle de hausse des taux de la BCE (test de rupture)
RETARDS_HAC = 3

BCE = "https://data-api.ecb.europa.eu/service/data"
SERIES_BCE = {
    "estr":  ("EST/B.EU000A2X2A25.WT",               "Taux court €STR (quotidien)"),
    "eonia": ("EON/D.EONIA_TO.RATE",                 "EONIA (quotidien)"),
    "eur3m": ("FM/M.U2.EUR.RT.MM.EURIBOR3MD_.HSTA",  "Euribor 3 mois (mensuel)"),
    "oat10": ("IRS/M.FR.L.L40.CI.0000.EUR.N.Z",      "Taux d'intérêt à long terme, France (10 ans, mensuel)"),
}

DOSSIER_DONNEES = Path("donnees_brutes")
DOSSIER_SORTIE = Path("resultats")
DOSSIER_DONNEES.mkdir(exist_ok=True)
DOSSIER_SORTIE.mkdir(exist_ok=True)

BLEU = "#1f3a5f"
PETROLE = "#2a7a8c"
GRIS = "#555555"
BORDEAUX = "#8c2a3a"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 130,
})


# --------------------------------------------------------------------------
# 1. Données BCE
# --------------------------------------------------------------------------
def telecharger_bce(nom, debut, fin):
    """Télécharge une série de la BCE (avec cache local) et renvoie une Series datée."""
    cle, _ = SERIES_BCE[nom]
    fichier = DOSSIER_DONNEES / f"bce_{nom}.csv"
    if not fichier.exists():
        url = f"{BCE}/{cle}?startPeriod={debut}&endPeriod={fin}&format=csvdata"
        for essai in range(1, 4):
            try:
                rep = requests.get(url, timeout=180)
                rep.raise_for_status()
                fichier.write_bytes(rep.content)
                break
            except Exception as exc:  # réseau lent ou coupé : on réessaie
                print(f"  [BCE] {nom}: essai {essai}/3 échoué ({exc})")
                time.sleep(3)
        else:
            sys.exit(f"Impossible de télécharger {nom} depuis la BCE.")
    df = pd.read_csv(fichier, usecols=["TIME_PERIOD", "OBS_VALUE"])
    df["date"] = pd.to_datetime(df["TIME_PERIOD"])
    return df.set_index("date")["OBS_VALUE"].astype(float).sort_index().rename(nom)


def construire_taux():
    estr = telecharger_bce("estr", DATE_ESTR, FIN_TELECHARGEMENT)
    eonia = telecharger_bce("eonia", DEBUT_TELECHARGEMENT, "2019-09-30")
    eonia = eonia[eonia.index < pd.Timestamp(DATE_ESTR)] - ECART_EONIA_ESTR
    court = pd.concat([eonia, estr[estr.index >= pd.Timestamp(DATE_ESTR)]]).sort_index()
    court_m = court.groupby(court.index.to_period("M")).mean().rename("taux_court")

    def mensuel(nom):
        s = telecharger_bce(nom, DEBUT_TELECHARGEMENT, FIN_TELECHARGEMENT)
        s.index = s.index.to_period("M")
        return s[~s.index.duplicated()].rename(nom)

    taux = pd.concat([court_m, mensuel("eur3m"), mensuel("oat10")], axis=1)
    taux.columns = ["taux_court", "euribor3m", "oat10"]
    return taux.loc["2014-12":FIN_ESTIMATION]


# --------------------------------------------------------------------------
# 2. Cours de bourse
# --------------------------------------------------------------------------
def lire_csv_yahoo(chemin):
    df = pd.read_csv(chemin)
    col_date = [c for c in df.columns if c.lower().startswith("date")][0]
    col_prix = "Adj Close" if "Adj Close" in df.columns else "Close"
    df[col_date] = pd.to_datetime(df[col_date])
    s = pd.to_numeric(df[col_prix], errors="coerce")
    s.index = df[col_date].dt.to_period("M")
    return s.dropna()


def telecharger_prix(ticker, chemin_csv=None):
    if chemin_csv:
        return lire_csv_yahoo(chemin_csv)
    try:
        import yfinance as yf
    except ImportError:
        sys.exit("yfinance n'est pas installé : pip install yfinance (ou fournir les CSV avec --gle et --cac).")
    brut = yf.download(ticker, start=DEBUT_TELECHARGEMENT, end="2026-01-01", interval="1mo",
                       auto_adjust=True, progress=False)
    if brut is None or brut.empty:
        sys.exit(f"Aucune donnée reçue pour {ticker}. Téléchargez le CSV sur Yahoo Finance et utilisez --gle / --cac.")
    prix = brut["Close"]
    if isinstance(prix, pd.DataFrame):
        prix = prix.iloc[:, 0]
    prix.index = pd.to_datetime(prix.index).to_period("M")
    return prix.dropna()


# --------------------------------------------------------------------------
# 3. Jeu de données
# --------------------------------------------------------------------------
def construire_jeu(gle, cac, taux):
    df = taux.copy()
    df["prix_sg"] = gle
    df["cac40"] = cac
    df = df.loc["2014-12":FIN_ESTIMATION]
    df["r_sg"] = np.log(df["prix_sg"]).diff() * 100        # rendement mensuel en %
    df["r_cac"] = np.log(df["cac40"]).diff() * 100
    df["d_court"] = df["taux_court"].diff()                 # variations en points de pourcentage
    df["d_euribor"] = df["euribor3m"].diff()
    df["d_oat"] = df["oat10"].diff()
    df["d_court_L1"] = df["d_court"].shift(1)
    df = df.loc[DEBUT_ESTIMATION:FIN_ESTIMATION].dropna(subset=["r_sg", "r_cac", "d_court", "d_oat"])
    return df


# --------------------------------------------------------------------------
# 4. Analyses
# --------------------------------------------------------------------------
def ols(y, X, nom):
    X = sm.add_constant(X)
    res = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": RETARDS_HAC})
    return res


def ligne_modele(res, nom):
    lignes = []
    for var in res.params.index:
        lignes.append({"modele": nom, "variable": var, "coef": res.params[var],
                       "ecart_type_HAC": res.bse[var], "t": res.tvalues[var],
                       "p_value": res.pvalues[var]})
    lignes.append({"modele": nom, "variable": "R2", "coef": res.rsquared})
    lignes.append({"modele": nom, "variable": "R2_ajuste", "coef": res.rsquared_adj})
    lignes.append({"modele": nom, "variable": "N", "coef": res.nobs})
    return lignes


def test_chow(y, X, date_rupture):
    X = sm.add_constant(X)
    avant = y.index < pd.Period(date_rupture)
    k = X.shape[1]
    n = len(y)
    ssr_total = sm.OLS(y, X).fit().ssr
    ssr_1 = sm.OLS(y[avant], X[avant]).fit().ssr
    ssr_2 = sm.OLS(y[~avant], X[~avant]).fit().ssr
    F = ((ssr_total - ssr_1 - ssr_2) / k) / ((ssr_1 + ssr_2) / (n - 2 * k))
    return F, 1 - stats.f.cdf(F, k, n - 2 * k), int(avant.sum()), int((~avant).sum())


def analyser(df):
    sortie = []

    def p(txt=""):
        print(txt)
        sortie.append(txt)

    p("=" * 70)
    p("ÉTUDE : €STR ET COURS DE SOCIÉTÉ GÉNÉRALE")
    p(f"Période : {df.index[0]} à {df.index[-1]}  ({len(df)} observations mensuelles)")
    p("=" * 70)

    # Statistiques descriptives
    desc = df[["r_sg", "r_cac", "d_court", "d_euribor", "d_oat", "taux_court", "euribor3m", "oat10"]].describe().T
    desc.to_csv(DOSSIER_SORTIE / "statistiques_descriptives.csv")
    p("\n1. STATISTIQUES DESCRIPTIVES\n" + desc.round(3).to_string())

    # Stationnarité
    p("\n2. TESTS DE STATIONNARITÉ (ADF, H0 = racine unitaire)")
    lignes = []
    niveaux = {"log cours SG": np.log(df["prix_sg"]), "taux court": df["taux_court"], "OAT 10 ans": df["oat10"]}
    diffs = {"rendement SG": df["r_sg"], "variation taux court": df["d_court"], "variation OAT 10 ans": df["d_oat"]}
    for nom, s in {**niveaux, **diffs}.items():
        stat, pv = adfuller(s.dropna(), autolag="AIC")[:2]
        lignes.append({"serie": nom, "ADF": stat, "p_value": pv, "stationnaire_5pct": pv < 0.05})
    adf = pd.DataFrame(lignes)
    adf.to_csv(DOSSIER_SORTIE / "tests_adf.csv", index=False)
    p(adf.round(4).to_string(index=False))
    p("Lecture : les niveaux ne sont en général pas stationnaires, les variations le sont : on travaille donc en variations.")

    # Corrélations
    p("\n3. CORRÉLATIONS")
    lignes = []
    paires = [("Niveaux : taux court vs cours SG", df["taux_court"], df["prix_sg"]),
              ("Variations : Δ taux court vs rendement SG", df["d_court"], df["r_sg"]),
              ("Variations : Δ Euribor 3M vs rendement SG", df["d_euribor"], df["r_sg"]),
              ("Variations : Δ OAT 10 ans vs rendement SG", df["d_oat"], df["r_sg"]),
              ("Rendement CAC 40 vs rendement SG", df["r_cac"], df["r_sg"])]
    for nom, a, b in paires:
        rp, pp = stats.pearsonr(a, b)
        rs, ps = stats.spearmanr(a, b)
        lignes.append({"paire": nom, "pearson": rp, "p_pearson": pp, "spearman": rs, "p_spearman": ps})
    cor = pd.DataFrame(lignes)
    cor.to_csv(DOSSIER_SORTIE / "correlations.csv", index=False)
    p(cor.round(4).to_string(index=False))

    # Régressions
    p("\n4. RÉGRESSIONS (erreurs standard robustes HAC / Newey-West, %d retards)" % RETARDS_HAC)
    modeles = {}
    y = df["r_sg"]
    modeles["M1 : Δ taux court"] = ols(y, df[["d_court"]], "M1")
    modeles["M2 : + rendement CAC 40"] = ols(y, df[["d_court", "r_cac"]], "M2")
    modeles["M3 : + Δ OAT 10 ans (modèle retenu)"] = ols(y, df[["d_court", "d_oat", "r_cac"]], "M3")
    d1 = df.dropna(subset=["d_court_L1"])
    modeles["M4 : M3 + Δ taux court retardé"] = ols(d1["r_sg"], d1[["d_court", "d_court_L1", "d_oat", "r_cac"]], "M4")
    toutes = []
    for nom, res in modeles.items():
        toutes += ligne_modele(res, nom)
        p(f"\n--- {nom} ---")
        p(res.summary().tables[1].as_text())
        p(f"R2 = {res.rsquared:.4f}   R2 ajusté = {res.rsquared_adj:.4f}   N = {int(res.nobs)}")
    pd.DataFrame(toutes).to_csv(DOSSIER_SORTIE / "regressions.csv", index=False)

    # Colinéarité
    p("\n5. COLINÉARITÉ (VIF, modèle avec taux court, Euribor, OAT et CAC)")
    Xc = sm.add_constant(df[["d_court", "d_euribor", "d_oat", "r_cac"]])
    vif = pd.DataFrame({"variable": Xc.columns[1:],
                        "VIF": [variance_inflation_factor(Xc.values, i) for i in range(1, Xc.shape[1])]})
    vif.to_csv(DOSSIER_SORTIE / "vif.csv", index=False)
    p(vif.round(3).to_string(index=False))
    p("Lecture : un VIF supérieur à 5-10 justifie de ne garder qu'un seul taux court dans le modèle.")

    # Diagnostics du modèle retenu
    res3 = modeles["M3 : + Δ OAT 10 ans (modèle retenu)"]
    X3 = sm.add_constant(df[["d_court", "d_oat", "r_cac"]])
    res3_mco = sm.OLS(y, X3).fit()
    bp = het_breuschpagan(res3_mco.resid, X3)
    bg = acorr_breusch_godfrey(res3_mco, nlags=6)[:2]
    jb = jarque_bera(res3_mco.resid)
    p("\n6. DIAGNOSTICS DU MODÈLE RETENU (M3)")
    p(f"Breusch-Pagan (hétéroscédasticité) : LM = {bp[0]:.3f}, p = {bp[1]:.4f}")
    p(f"Breusch-Godfrey 6 retards (autocorrélation) : LM = {bg[0]:.3f}, p = {bg[1]:.4f}")
    p(f"Jarque-Bera (normalité des résidus) : JB = {jb[0]:.3f}, p = {jb[1]:.4f}")
    p(f"Durbin-Watson : {durbin_watson(res3_mco.resid):.3f}")

    # Rupture
    p("\n7. STABILITÉ : AVANT / APRÈS LE DÉBUT DU CYCLE DE HAUSSE DES TAUX (%s)" % DATE_RUPTURE)
    F, pv, n1, n2 = test_chow(y, df[["d_court", "r_cac"]], DATE_RUPTURE)
    p(f"Test de Chow (modèle M2) : F = {F:.3f}, p = {pv:.4f}  (n avant = {n1}, n après = {n2})")
    sous = []
    for nom, masque in {"Avant 2022 (taux bas ou négatifs)": df.index < pd.Period(DATE_RUPTURE),
                        "Depuis 2022 (hausse puis plateau)": df.index >= pd.Period(DATE_RUPTURE)}.items():
        sub = df[masque]
        r = ols(sub["r_sg"], sub[["d_court", "r_cac"]], nom)
        sous += ligne_modele(r, nom)
        p(f"\n{nom} : n = {int(r.nobs)}")
        p(r.summary().tables[1].as_text())
    pd.DataFrame(sous).to_csv(DOSSIER_SORTIE / "regressions_sous_periodes.csv", index=False)

    (DOSSIER_SORTIE / "resume_etude.txt").write_text("\n".join(sortie), encoding="utf-8")
    return modeles


# --------------------------------------------------------------------------
# 5. Graphiques
# --------------------------------------------------------------------------
def graphiques(df, modeles):
    x = df.index.to_timestamp()

    # G1 : niveaux
    fig, ax1 = plt.subplots(figsize=(9, 4.2))
    ax1.plot(x, df["prix_sg"], color=BLEU, lw=1.8, label="Cours de Société Générale (EUR, gauche)")
    ax1.set_ylabel("Cours (EUR)")
    ax2 = ax1.twinx()
    ax2.plot(x, df["taux_court"], color=BORDEAUX, lw=1.8, label="Taux court : EONIA - 8,5 pb puis €STR (%, droite)")
    ax2.set_ylabel("Taux (%)")
    ax2.spines["right"].set_visible(True)
    ax2.grid(False)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", frameon=False, fontsize=8.5)
    ax1.set_title("Cours de Société Générale et taux court, 2015-2025", loc="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(DOSSIER_SORTIE / "g1_niveaux.png")
    plt.close(fig)

    # G2 : nuage de points
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    avant = df.index < pd.Period(DATE_RUPTURE)
    ax.scatter(df.loc[avant, "d_court"], df.loc[avant, "r_sg"], s=22, color=PETROLE, alpha=0.8, label="Avant 2022")
    ax.scatter(df.loc[~avant, "d_court"], df.loc[~avant, "r_sg"], s=22, color=BORDEAUX, alpha=0.8, label="Depuis 2022")
    m1 = modeles["M1 : Δ taux court"]
    xs = np.linspace(df["d_court"].min(), df["d_court"].max(), 50)
    ax.plot(xs, m1.params["const"] + m1.params["d_court"] * xs, color=GRIS, lw=1.5, label="Droite MCO (M1)")
    ax.axhline(0, color="black", lw=0.6)
    ax.axvline(0, color="black", lw=0.6)
    ax.set_xlabel("Variation mensuelle du taux court (points de %)")
    ax.set_ylabel("Rendement mensuel de l'action SG (%)")
    ax.set_title("Rendement de SG et variation du taux court", loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(DOSSIER_SORTIE / "g2_nuage.png")
    plt.close(fig)

    # G3 : corrélation glissante
    roll = df["d_court"].rolling(24).corr(df["r_sg"])
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.plot(x, roll, color=BLEU, lw=1.8)
    ax.axhline(0, color="black", lw=0.6)
    ax.axvline(pd.Period(DATE_RUPTURE).to_timestamp(), color=BORDEAUX, ls="--", lw=1)
    ax.set_ylim(-1, 1)
    ax.set_ylabel("Corrélation")
    ax.set_title("Corrélation glissante sur 24 mois : variation du taux court et rendement de SG",
                 loc="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(DOSSIER_SORTIE / "g3_correlation_glissante.png")
    plt.close(fig)

    # G4 : coefficients du modèle retenu
    res = modeles["M3 : + Δ OAT 10 ans (modèle retenu)"]
    noms = {"d_court": "Δ taux court (€STR)", "d_oat": "Δ OAT 10 ans", "r_cac": "Rendement CAC 40"}
    var = [v for v in res.params.index if v != "const"]
    coef = res.params[var]
    ic = res.conf_int().loc[var]
    fig, ax = plt.subplots(figsize=(6.8, 3.2))
    ypos = np.arange(len(var))[::-1]
    ax.errorbar(coef, ypos, xerr=[coef - ic[0], ic[1] - coef], fmt="o", color=BLEU, ecolor=GRIS, capsize=4)
    ax.axvline(0, color="black", lw=0.6)
    ax.set_yticks(ypos)
    ax.set_yticklabels([noms[v] for v in var])
    ax.set_xlabel("Coefficient estimé et intervalle de confiance à 95 %")
    ax.set_title("Modèle retenu (M3) : effet sur le rendement mensuel de SG", loc="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(DOSSIER_SORTIE / "g4_coefficients.png")
    plt.close(fig)


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gle", help="CSV Yahoo mensuel de GLE.PA (sinon téléchargement yfinance)")
    ap.add_argument("--cac", help="CSV Yahoo mensuel du CAC 40 (sinon téléchargement yfinance)")
    args, _ = ap.parse_known_args()

    print("Téléchargement des taux (BCE)...")
    taux = construire_taux()
    print("Téléchargement des cours...")
    gle = telecharger_prix("GLE.PA", args.gle)
    cac = telecharger_prix("^FCHI", args.cac)
    df = construire_jeu(gle, cac, taux)
    df.to_csv(DOSSIER_SORTIE / "jeu_de_donnees_mensuel.csv")
    modeles = analyser(df)
    graphiques(df, modeles)
    print(f"\nTerminé. Fichiers dans le dossier : {DOSSIER_SORTIE.resolve()}")


if __name__ == "__main__":
    main()
