# Challenge ENS x CFM : prédire le rendement de fin de séance (actions américaines)

Projet du Master 2 Ingénierie Économique et Financière (Université de Rennes, 2025-2026), réalisé en binôme par Aquilas Yoboué et Ange Kouamé sur la plateforme Challenge Data de l'ENS (challenge proposé par CFM).

## Problème

Pour une action et un jour donnés, on observe 53 rendements calculés toutes les 5 minutes (`r0` à `r52`). Il faut prédire `reod`, le rendement entre la dernière barre observée et la clôture, en trois classes : baisse (-1), neutre (0), hausse (+1). La métrique est l'exactitude (*accuracy*). Le benchmark officiel du challenge est de 41,74 %.

## Méthode

1. **Variables** : 35 variables construites à partir des 53 rendements, soit 88 au total. Statistiques globales (moyenne, écart-type, asymétrie, kurtosis, quantiles), trajectoire cumulée (rendement total, plus haut, plus bas), changements de signe, RSI simplifié, statistiques par fenêtre (ouverture, milieu, fin de séance), ratio de volatilité, accélération du momentum, autocorrélation d'ordre 1, pente de la trajectoire.
2. **Réglage** : LightGBM optimisé par Optuna (50 essais, échantillonneur TPE).
3. **Modèle final** : vote pondéré (probabilités moyennes) de LightGBM (poids 3), ExtraTrees, RandomForest et XGBoost.
4. **Validation** : validation croisée à 5 blocs, groupée par jour (`GroupKFold`).

## Résultats (validation croisée sur 843 299 observations d'entraînement)

| Modèle | Exactitude | Écart-type entre blocs |
|---|---|---|
| LightGBM réglé | 45,58 % | 0,47 point |
| Vote pondéré (modèle retenu) | 46,01 % | 0,37 point |

Sur le dernier bloc de validation (167 681 observations), la classe neutre est la mieux reconnue (rappel de 61 %) ; les classes baisse et hausse le sont moins (rappels de 37 % et 32 %).

## Limites

- **Groupement de la validation.** Les blocs sont constitués par jour, alors que le jeu de test du challenge ne partage aucune action avec l'entraînement. Un groupement par action reproduirait mieux cette situation, et l'estimation de 46 % est peut-être optimiste.
- **Score officiel.** Les 46 % sont un score de validation croisée sur l'entraînement, pas un classement du challenge ; ils ne se comparent pas directement au benchmark de 41,74 %.
- **Décalage entre entraînement et test.** Les prédictions sur le test se répartissent en 40,6 % de baisse, 20,8 % de neutre et 38,6 % de hausse. La classe neutre est donc rare dans les prédictions : cela peut venir de la pondération `class_weight='balanced'` ou d'une distribution différente du test.
- **Pas de validation chronologique.** Aucune validation glissante (*walk-forward*) ni purge n'est utilisée.
- Pas de coûts de transaction ni de calibration des probabilités : ce n'est pas une stratégie de trading, seulement un exercice de classification.

## Reproduire

Les données du challenge (`x_train.csv`, `y_train.csv`, `x_test.csv`) ne sont pas publiées ici ; elles se téléchargent sur la plateforme Challenge Data de l'ENS après inscription au challenge. Placer les trois fichiers à côté du notebook, puis :

```
pip install pandas numpy scikit-learn lightgbm xgboost optuna matplotlib seaborn
jupyter notebook notebook_challenge_ens_cfm.ipynb
```
