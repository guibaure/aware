# Pilote de matching mathématique

Ce corpus séparé contient 50 problèmes : 40 issus de Mathlib et 10 issus du
projet Polynomial Freiman–Ruzsa (PFR). Pour chaque énoncé, il faut retrouver les
résultats utilisés dans une preuve donnée. Ce pilote ne mesure pas la couverture de cinq siècles de mathématiques.

Les 50 preuves fournissent 1 679 associations de niveau `formal_exact` vers
882 entrées du catalogue. L’identité d’une entrée inclut sa version de
bibliothèque : ce nombre ne compte pas des concepts mathématiques tous
distincts. Les deux niveaux de preuve de repli restent inutilisés.

Codex a relu les 50 résumés français et leurs attributions historiques le
22 décembre 2026, en les confrontant aux types Lean, aux définitions pertinentes
et aux sources bibliographiques. Le [rapport de relecture](<../../../reports/Relecture du pilote mathématique.md>)
consigne les corrections et les incertitudes conservées. Il s’agit d’une
relecture par IA ; `human_validated` reste à `false`.

## Utilisation

```sh
git lfs pull
python scripts/validate_math_results_pilot.py
```

Les fichiers JSONL contiennent un objet par ligne, encodé en UTF-8 :

| Fichier | Contenu |
| --- | --- |
| `problems.jsonl` | Identité, requête, famille, domaine et provenance historique. |
| `results.jsonl` | Catalogue des résultats candidats, types Lean et provenance. |
| `links.jsonl` | Associations positives et identifiants des preuves justificatives. |
| `evidence.jsonl` | Sortie d’extraction des références présentes dans les preuves. |
| `sources.json` | Versions, sources, licences et notices d’attribution. |
| `manifest.json` | Comptages, sémantique des labels et empreintes des fichiers. |

Fournir uniquement le champ `query` au système de matching, et le catalogue
`results.jsonl` comme candidats après retrait des `candidate_exclusions` du
problème. Ces exclusions empêchent de proposer l’énoncé à prouver lui-même
lorsqu’il sert de lemme dans une autre preuve. Les métadonnées de provenance, `links.jsonl`
et `evidence.jsonl` sont réservées à l’évaluation. L’énoncé formel fait autorité ;
le résumé français facilite la lecture mais ne remplace pas ses hypothèses.
Le nom de la déclaration à prouver ne fait pas partie de la requête.

## Sens des annotations

La priorité retenue est : dépendances formelles exactes, puis usage dans une
preuve publiée, puis pertinence revue avec rôle clé ou appui. Ces trois niveaux
ne sont pas des quotas. Une dépendance formelle décrit une preuve précise à une
version précise ; elle n’établit pas que toute preuve du problème utilise ce
résultat. Un rôle mathématique « clé » n’est pas déduit automatiquement d’une
référence dans un terme Lean.

Ici, « exact » désigne l’ensemble complet des références `Expr.const` présentes
dans `ConstantInfo.thmInfo.value` dont la déclaration référencée est un théorème
ou un axiome (`thmInfo` ou `axiomInfo`). Les références aux autres définitions
ne sont pas déroulées pour produire les associations. Les lemmes et les
théorèmes ont tous deux le genre `theorem` dans l’environnement Lean.

Les constantes directement référencées par un terme de preuve sont distinctes
des axiomes transitifs dont dépend ce terme. Les définitions, instances,
constructeurs et lemmes auxiliaires générés peuvent rendre une preuve formelle
très différente d’une présentation dans un manuel. Le manifeste définit le
périmètre exact de l’extraction. Les annotations ne constituent pas une
validation humaine des résumés ou de la pertinence pédagogique.

Une paire absente est inconnue, pas négative. Aucune partition entraînement/test
n’est fournie. Les variantes d’une même famille doivent rester ensemble lors
d’une partition ultérieure ; les dix problèmes PFR proviennent d’un même projet.
La disponibilité publique des preuves expose aussi à la contamination des
modèles préentraînés. Les scores mesurent le rappel des références annotées pour
ces preuves, pas la nécessité mathématique ni l’exhaustivité des solutions.

## Histoire et couverture

La période utilise le jalon documenté dans `historical_basis` : histoire de la
famille mathématique ou date d’une édition de référence. Elle ne date pas la
création de la déclaration Lean. Une généralisation moderne du théorème de Rolle
n’est pas attribuée telle quelle à Rolle. Les références historiques et les versions des
formalisations sont enregistrées séparément. Les strates servent à diversifier
ce petit lot ; leur distribution n’est pas représentative de la littérature.
Le volet contemporain est limité à PFR, et plusieurs grandes branches sont
absentes. Livres et thèses identifiés pendant l’étude bibliographique restent
des sources possibles pour une extension, pas des textes réputés intégralement
ingérés dans ce pilote.

Pour l’inégalité de Bernoulli, le repère retenu est l’édition de 1713 d’*Ars
conjectandi* ; les sources consultées n’établissent pas sa première utilisation.
Pour PFR, 2023 date le préprint du résultat dont procède le développement ; les
dates des lemmes Lean sont enregistrées séparément.

| Période du repère historique | Problèmes |
| --- | ---: |
| 1500–1699 | 8 |
| 1700–1799 | 11 |
| 1800–1899 | 11 |
| 1900–1999 | 10 |
| 2000–2026 | 10 |

## Vérification et reproduction

Le validateur contrôle les empreintes, les identifiants, les associations, les
comptages et leur accord avec les preuves d’extraction. Il ne remplace pas le
noyau Lean. La reproduction formelle exige les versions Lean et les projets
épinglés dans `sources.json`, ainsi que l’extracteur du dépôt. Les fichiers
compilés téléchargés depuis les caches amont ne sont pas une reconstruction
locale complète des bibliothèques.

Pour reproduire les extractions, placer deux checkouts distincts aux versions
suivantes, installer leurs toolchains Lean, puis récupérer leurs caches avec
`lake exe cache get` dans chacun :

| Source | Dépôt et révision | Lean |
| --- | --- | --- |
| `mathlib-29dcec0` | `leanprover-community/mathlib4` · `29dcec074de168ac2bf835a77ef68bbe069194c5` | `4.10.0-rc1` |
| `pfr-6aeed6d` | `teorth/pfr` · `6aeed6ddf7dd02470b3196e44527a6f3d32e54cf` | `4.7.0` |

Adapter les chemins locaux et exécuter :

```sh
python scripts/extract_math_results_pilot.py \
  --project /path/to/mathlib4 --source mathlib-29dcec0 \
  --output /tmp/mathlib-evidence.jsonl --verify-against-dataset
python scripts/extract_math_results_pilot.py \
  --project /path/to/pfr --source pfr-6aeed6d \
  --output /tmp/pfr-evidence.jsonl --verify-against-dataset
```

Le script contrôle toolchain, manifeste de dépendances et fichiers sélectionnés,
demande à Lake de mettre leurs imports compilés à jour, puis compare les
extractions aux preuves du corpus. `--lake` permet de choisir un exécutable
Lake. Les sorties contiennent les références directes, leurs types et modules,
ainsi que les axiomes transitifs obtenus par le mécanisme de `#print axioms`.
Les types affichent explicitement les arguments de type, les univers et les noms
privés. Les annotations `autoParam` de tactiques fournissant des arguments par
défaut sont retirées de cet affichage après un contrôle d’égalité définitionnelle
par Lean. Les termes de preuve utilisés pour extraire les références restent
ceux des bibliothèques épinglées.
Les 50 clôtures sont exemptes de `sorryAx` ; leurs seuls axiomes sont des
sous-ensembles de `Classical.choice`, `propext` et `Quot.sound`.

Les indications de licence et notices amont figurent dans `sources.json`.
`LICENSE-Apache-2.0.txt` reproduit la licence des composants déclarés Apache 2.0 ;
elle n’attribue pas une licence unique à toutes les sources du corpus.
Le snapshot PFR choisi ne contient pas de licence générale du dépôt ; la carte
miniCTX déclare Apache 2.0 pour ses propres données. Cette distinction est
conservée dans les métadonnées.
Les résumés français, identifiants et
annotations historiques sont des ajouts de curation. Le champ
`classification: internal` du registre est une catégorie de gestion interne,
pas une affirmation de confidentialité des sources publiques.
