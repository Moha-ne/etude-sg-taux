# Société Générale : taux du marché et cours de l'action

Projet de groupe du cours « Banque et intermédiation financière » (MBA 1 Finance & Data Performance, ESLSCA).
Enseignant : David DOSSO.

Auteurs : MOUSSA MOHA Mohamed, DIATTA Longin, AGOURAM Mehdi, ANTANINAS Jérome.

## Question

Existe-t-il une relation entre les taux du marché monétaire (€STR) et le cours de l'action Société Générale, de 2015 à 2025 ?

## Ce que fait le script

`etude_sg_taux.py` :

1. télécharge les taux sur le portail de données de la BCE (€STR, EONIA, Euribor 3 mois, taux français à 10 ans) ;
2. télécharge les cours mensuels de Société Générale (GLE.PA) et du CAC 40 avec yfinance ;
3. construit un jeu de données mensuel (132 observations, de janvier 2015 à décembre 2025) ;
4. calcule les tests de stationnarité, les corrélations et les régressions ;
5. enregistre les tableaux et les graphiques dans un dossier `resultats/`.

## Utilisation

```
pip install -r requirements.txt
python etude_sg_taux.py
```

## Contenu du dépôt

- `etude_sg_taux.py` : le script d'analyse
- `resultats/jeu_de_donnees_mensuel.csv` : le jeu de données mensuel utilisé dans le rapport
- `resultats/graphique_*.png` : les graphiques (niveaux, nuage de points et coefficients, corrélation glissante sur 24 mois)
- `rapport/Rapport_SG_refinancement_et_taux.pdf` : le rapport rendu

## Sources des données

- Banque centrale européenne, portail de données : https://data.ecb.europa.eu
- Yahoo Finance : https://finance.yahoo.com/quote/GLE.PA/
