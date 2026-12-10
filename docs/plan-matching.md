# AWARE · Workflow de matching indépendant du domaine

## Révision prioritaire du plan

Les étapes nommées sont ordonnées et en nombre libre. Chaque étape reçoit le catalogue admissible, la requête, les candidats courants et les résultats antérieurs. Elle peut rechercher, fusionner, filtrer ou reclasser, y compris via un client API injecté. Valider chaque sortie et tracer les échecs sans rejouer les appels.


L’interface commune est `MatchingWorkflow` dans `src/aware/matching/workflow.py`. Elle reçoit un catalogue indexé, des requêtes métier et une stratégie. Un appel traite une requête ou un lot. Le résultat conserve les identifiants, scores, statuts et diagnostics de `Pipeline`. Aucune annotation ni conversion en texte n’est obligatoire.

1. Accepter un `Pipeline` existant ou construire une stratégie avec `MatchingWorkflow.from_scorer` à partir de fonctions Python. Appliquer la règle d’admissibilité avant préparation. Une exclusion explicite prime sur le score. Un score nul reste valide et `None` écarte le candidat.
2. Mutualiser la préparation entre requêtes de même catalogue admissible via `run_excluding`. Conserver l’ordre initial. Réserver ce regroupement aux stratégies indépendantes de la composition du lot.
3. Proposer le classement lexical comme stratégie optionnelle. Conserver la projection Lean, les fichiers et les preuves dans l’exemple. L’évaluation reste indépendante du workflow.
4. Vérifier les préférences réciproques de profils fictifs, des intervalles de versions pour un inventaire fictif, les documents et les 100 classements du pilote. Aucun changement de cœur ne doit être nécessaire pour passer d’un cas à l’autre.

Les sections suivantes détaillent la stratégie lexicale et le pilote. Le workflow commun ci-dessus remplace les appels directs au filtrage dans les adaptateurs.

## 1. Expérience attendue

Depuis la racine du dépôt, après installation des dépendances de développement avec uv, les deux usages fonctionnent hors ligne, sans Lean.

```bash
# Recherche proposée
uv run python -m aware.examples.math_pilot --problem math-001 --top-k 5

# Évaluation existante à conserver
uv run python -m aware.examples.math_pilot --output rankings.json
```

La recherche affiche cinq lignes, avec le rang, l’identifiant versionné, le nom Lean et le score, séparés par des tabulations. La première ligne attendue affiche le score arrondi à six décimales.

```text
1	result-57fd2f1daaa3be3a	Cubic.eq_sum_three_roots	0.978243
```

En Python, l’objet chargé sert à plusieurs recherches sans relire les fichiers.

```python
from aware.examples.math_pilot import load_pilot

pilot = load_pilot("data/math-pilot")
hits = pilot.search("math-001", top_k=5)
assert hits[0].name == "Cubic.eq_sum_three_roots"
```

Un score mesure une proximité lexicale. Seule l’évaluation indique si la preuve fournie cite le résultat. Une paire sans annotation garde un statut inconnu (`data/math-pilot/README.md:66`).

## 2. Point de départ vérifié

Dépôt `guibaure/aware`, branche locale `example/math-pilot`, base `dev` à `ed25539e90a72de390ec85744a1a3435b158ee21`. Environnement observé — Bash, Python 3.12.14, uv 0.13.9.

**Le commit de base seul ne suffit pas.** Lors de l’examen, le fichier README racine était modifié. Le corpus, les fichiers de l’exemple, ses tests et sa documentation étaient locaux, tout comme les consignes et les skills importés. Travailler dans cette copie ou restaurer ces entrées avant de commencer. Les numéros de ligne désignent cette version.

| Constat | Conséquence pour la conception |
|---|---|
| `src/aware/examples/math_pilot.py:46-67` recalcule les fréquences pour chaque requête, même en mode recouvrement, et coupe à 50. | Préparer les statistiques une fois par catalogue admissible et distinguer la limite de recherche des rangs d’évaluation. |
| `src/aware/examples/math_pilot.py:83` déduit l’identité du texte. `src/aware/matching/engine.py:130-134` rejette deux identités égales. | Deux problèmes de même texte doivent garder des identifiants distincts. L’erreur a été reproduite avec deux chaînes identiques. |
| `src/aware/examples/math_pilot.py:94-124` lie la recherche aux fichiers d’évaluation et traite une liste vide comme une erreur. `main` recharge les fichiers pour chaque méthode à la ligne 139. | Séparer le chargement, le classement et l’évaluation. Lire une fois chaque fichier requis par commande. |
| `tests/unit/test_math_pilot.py:6-25` appelle directement `pipeline(True)` et `evaluate(root, weighted)`. | Garder ces deux fonctions comme adaptateurs de compatibilité et conserver les assertions. |
| `pyproject.toml:41-42` limite le paquet à `src/aware`. | Fournir le corpus séparément via `--data` hors du dépôt. Garder le paquet sans dépendance d’exécution supplémentaire. |

### Pourquoi neuf lots

Les 50 problèmes ont 9 ensembles d’exclusions distincts. Un lot de 42 utilise les 882 résultats. Chacun des 8 autres retire un résultat différent. Trois stratégies ont des conséquences observables.

| Stratégie | Avantage | Limite et décision |
|---|---|---|
| Une exécution par problème | Sert de référence simple. | 50 préparations par méthode. Conserver cette voie pour une recherche isolée. |
| Un catalogue complet, filtré après le calcul | Une seule préparation. | Écarter cette solution. Le résultat exclu influence les poids et peut occuper une place dans la sélection. |
| Un lot par ensemble d’exclusions | Respecte la règle du corpus dès la préparation et réutilise `run_batch`. | Retenir cette solution. Elle impose de restituer l’ordre des problèmes après regroupement. |

**Contre-exemple observé.** Pour `math-045`, le calcul IDF sur le catalogue complet classe l’énoncé exclu `result-e9fd36f2cf655631` en tête. Après retrait tardif, `result-185bc54f9a9d96dd` arrive deuxième. Après retrait avant calcul, la deuxième place revient à `result-6a1a9194d3b6534a`, cité dans la preuve. Les huit cas avec exclusion changent d’ordre avec le filtrage tardif, même en comparant uniquement les rangs communs.

L’essai par lots avec le moteur actuel reproduit les 100 listes ordonnées. Passer de 50 à 9 préparations représente une réduction de 82 % de leur nombre. Le temps gagné reste à mesurer. Si chaque requête possède un catalogue différent, le regroupement ne réduit plus ce nombre.

## 3. Contrats et limites

### Frontière entre le cœur et l’exemple

| Composant proposé | Entrée et résultat | Décisions laissées à l’appelant |
|---|---|---|
| `aware.matching.lexical.lexical_pipeline` | Textes et fonctions de projection → `Pipeline` standard | Découpage, identité de la requête, choix de la méthode lexicale et limite |
| `aware.matching.eligibility.run_excluding` | Pipeline existant, catalogue d’objets, requêtes et exclusions par identifiant → résultats ordonnés | Motif des exclusions, nature des objets et stratégie de classement |
| `aware.evaluation.recall_at_k` | Identifiants ordonnés, ensemble de références et K → proportion ou valeur indéfinie | Origine des annotations, seuils et politique de publication |

Ces trois fonctions s’utilisent séparément. Un autre moteur peut remplacer la recherche lexicale sans modifier le filtrage ou la métrique. Les modules génériques n’importent aucun exemple. Les valeurs de K et les chemins proviennent toujours de l’appelant. Le pilote choisit seul les champs JSONL, les valeurs 5 et 50, les seuils de rappel, les contrôles du manifeste et la présentation. Garder le registre et les composants actuels pour les stratégies personnalisées.

### Chemin des données

1. **Adaptateur du pilote** — Lire le manifeste, les problèmes et les résultats. Garder les noms à part pour l’affichage. Projeter le catalogue en `id → formal_type` et fournir séparément les exclusions de chaque requête. Utiliser l’identifiant du problème pour le suivi et uniquement `query.formal_statement` pour le calcul (`data/math-pilot/README.md:36-42`).
2. **Moteur générique** — Filtrer chaque catalogue avant sa préparation. Transformer les textes en ensembles de termes. Préparer les statistiques du catalogue admissible. Retourner des `Candidate` avec `scores["similarity"]`. Le moteur ignore les fichiers, la provenance, les noms et les annotations.
3. **Recherche** — Enrichir les candidats avec leur nom et leur rang. Terminer ici, même si les fichiers d’évaluation sont absents.
4. **Évaluation** — Après les deux classements, lire les références une fois, contrôler leur cohérence, puis calculer les rappels. Écrire le rapport seulement après validation des deux méthodes.

### Contrat de calcul

Pour une requête Q et un document D, utiliser des ensembles de termes distincts. `overlap` vaut la taille de leur intersection. Pour `idf_cosine`, N compte les documents admissibles et df(t) ceux qui contiennent le terme t.

```text
w(t) = 1 + ln((1 + N) / (1 + df(t)))   si df(t) > 0
w(t) = 1                               sinon
M(S) = somme des w(t)² pour t dans S
score(Q, D) = M(Q ∩ D) / √(M(Q) × M(D))   si Q ∩ D est non vide
score(Q, D) = 0                            sinon
```

Conserver `math.fsum`, le calcul de la racine du produit et les scores non arrondis pour le tri. Trier par score décroissant puis identifiant croissant, y compris à score nul. Retourner au plus `min(top_k, N)` éléments, sans dédupliquer les noms. Le corpus contient 94 noms présents dans deux environnements.

### Périmètre de la livraison

Le plan traite la recherche, l’évaluation reproductible et leur documentation. Il conserve les contrats de `Pipeline`, le stockage et les exemples existants. La reprise SQLite et une représentation structurelle Lean restent des pistes distinctes. Si des campagnes longues exigent une reprise, respecter la réservation de chaque cas avant exécution dans `src/aware/benchmark.py:187`. Aucun changement de base de données, service, modèle externe ou publication du corpus n’est nécessaire.

## 4. Feuille de route

Toutes les commandes partent de la racine d’AWARE, dans le même shell Bash. Les chemins de tests nommés ci-dessous sont les cibles des contrôles. Les commandes S1 à S6 sont proposées pour l’implémentation. En cas d’échec, arrêter les étapes dépendantes, corriger la première divergence et rejouer le contrôle. Conserver les références de S0.

### S0 · Fixer la référence locale — R1, R3, R4

Prérequis — disposer de la copie décrite en section 2, de uv et du corpus complet. Avant toute modification de code, exécuter les commandes suivantes.

```bash
git status --short --branch
git rev-parse HEAD
uv sync --locked
refdir=$(mktemp -d)
uv run python -m aware.examples.math_pilot --output "$refdir/before.json"
uv run pytest -q tests/unit/test_math_pilot.py
```

Vérifier les trois tests et les valeurs de la section 5. Si un fichier manque ou si l’état de départ diverge, identifier la révision et le jeu de données avant de poursuivre. Ne pas recalculer une nouvelle référence pour absorber la divergence.

**S0.1 · Régression.** Créer `tests/integration/test_math_pilot.py` avec `test_rankings_reference`. Utiliser les deux appels existants à `evaluate` et les empreintes de la section 5. Vérifier les six rappels, les 50 identifiants de problèmes et les 50 rangs distincts par liste. Laisser intact `tests/unit/test_math_pilot.py`.

**S0.2 · Vérification.** Lancer `uv run pytest -q tests/integration/test_math_pilot.py -k rankings_reference`. Les deux méthodes doivent passer avant extraction.

### S1 · Construire un classement réutilisable — R2

Prérequis — S0. Créer `src/aware/matching/lexical.py` et `tests/unit/test_lexical.py`. Importer directement depuis `aware.matching.lexical` pour limiter les changements d’interface.

1. Définir `Method = Literal["overlap", "idf_cosine"]` dans le module lexical. Créer `lexical_pipeline(*, tokenize: Callable[[str], Iterable[str]], tokenizer_id: str, query_id: Callable[[object], str], query_text: Callable[[object], str], method: Method, top_k: int) -> Pipeline`. Refuser un identifiant de transformation vide, une méthode inconnue et toute limite autre qu’un entier strictement positif. Rejeter aussi les booléens.
2. Assembler `PipelineSpec`, `ComponentRegistry` et `BuilderPreparation`. Le catalogue est un `Mapping[str, str]`. Transmettre `query_id` et `query_projection=query_text` au constructeur existant (`src/aware/matching/preparation.py:101-111`). L’appelant peut ainsi conserver ses propres objets, y compris deux requêtes de même texte avec des identifiants distincts.
3. Définir la représentation catalogue par la version de transformation et la méthode. Préparer les ensembles avec `frozenset(tokenize(text))`. En mode IDF seulement, précalculer les poids au carré et les masses des documents. Le composant de recherche applique la section 3 et renvoie un `CandidateBatch`. Garder ces calculs locaux au lot pour éviter toute réutilisation entre catalogues différents.
4. Tester avec `str.split`, sans import du pilote. Pour les documents `a="red blue"`, `b="red"` et la requête `"red"`, le recouvrement rend `a, b` par égalité et le cosinus rend `b, a` avec un premier score de 1. Retirer `b` et vérifier que le score de `a` devient `1 / sqrt(2)`. Tester aussi deux identifiants pour le même texte, le catalogue vide, une requête sans termes, une limite supérieure à N et les arguments refusés.

**Contrôle** — `uv run pytest -q tests/unit/test_lexical.py tests/unit/test_matching.py tests/unit/test_preparation.py`. Les tests du moteur existant doivent rester verts. Si le test de retrait échoue, vérifier la portée des statistiques avant d’intégrer le pilote.

### S2 · Ouvrir la recherche sans annotations — R1, R2

Prérequis — S1. Modifier `src/aware/examples/math_pilot.py` et compléter `tests/integration/test_math_pilot.py`.

1. Conserver `symbols` et son expression régulière à la ligne 36. Remplacer `LeanRetriever` par l’appel à la fabrique de S1 avec `tokenizer_id="lean-identifiers-v1"`. Pour une recherche du pilote, projeter un couple `(id, énoncé)` en identifiant et texte. Pour l’appel historique avec une chaîne, garder son SHA-256 UTF-8 comme identifiant dans l’adaptateur. Conserver `pipeline(weighted: bool)` comme raccourci à 50 candidats, avec `True` pour IDF et `False` pour le recouvrement.
2. Ajouter `load_pilot(root: str | Path) -> Pilot`. Lire les octets de chaque fichier requis une fois, comparer le SHA-256 au manifeste puis décoder en UTF-8. Utiliser des noms fixes connus du chargeur. Ignorer tout chemin supplémentaire déclaré dans un manifeste externe. Pour la recherche, seuls `manifest.json`, `problems.jsonl` et `results.jsonl` sont nécessaires.
3. Construire les index sans écraser un doublon. Contrôler les identifiants non vides, les types des textes, les noms et les exclusions. Refuser un identifiant inconnu dans les exclusions. Signaler le fichier et le numéro de ligne en cas d’erreur de données.
4. Filtrer le catalogue avant l’appel à `Pipeline.run` pour une recherche isolée. S3 mutualise ce filtrage pour les lots. Ajouter `Pilot.search(problem_id: str, *, method: Method = "idf_cosine", top_k: int = 5) -> tuple[Hit, ...]`. Définir `Hit(rank: int, id: str, name: str, score: float)` immuable avec rang à partir de 1. Lever `KeyError` pour un problème inconnu et `ValueError` pour un paramètre invalide. Retourner un tuple vide si le catalogue admissible est vide. En cas d’échec du moteur, lever `RuntimeError` avec problème, étape et message.
5. Tester deux appels après chargement en rendant les fichiers indisponibles. Vérifier le premier résultat de la section 1. Avec une copie temporaire, modifier la provenance et le résumé, recalculer seulement les empreintes des fichiers modifiés et vérifier les mêmes identifiants et scores. Tester séparément un octet altéré sans mise à jour de l’empreinte, un doublon et une exclusion inconnue.

**Contrôle** — `uv run pytest -q tests/unit/test_math_pilot.py tests/integration/test_math_pilot.py`. Les appels historiques et les recherches sans annotations doivent tous réussir. Toute lecture des preuves durant la recherche invalide cette étape.

### S3 · Regrouper les recherches sans changer les rangs — R2, R3

Prérequis — S2. Ajouter un utilitaire indépendant et l’utiliser dans `src/aware/examples/math_pilot.py` pour la recherche et l’évaluation. Ajouter les contrôles du pilote à `tests/integration/test_math_pilot.py`.

**S3.1 · Exécution générique.** Créer `src/aware/matching/eligibility.py` et `tests/unit/test_eligibility.py`.

```python
def run_excluding(
    pipeline: Pipeline,
    catalogue: Mapping[str, object],
    queries: Sequence[object],
    *,
    excluded_by_id: Mapping[str, Collection[str]],
) -> tuple[PipelineResult, ...]: ...
```

1. Lire les identifiants avec `pipeline.preparation.query_id`. Avant tout appel, rejeter par `ValueError` les identifiants vides ou dupliqués, les clés de requêtes inconnues, les chaînes isolées comme collections et les exclusions absentes du catalogue. Une clé omise signifie zéro exclusion. Deux occurrences du même identifiant de requête restent invalides, quel que soit leur texte.
2. Grouper par ensemble immuable d’exclusions. Préserver l’ordre relatif des requêtes et celui des candidats dans chaque groupe. Appeler `pipeline.run_batch` avec une copie filtrée du dictionnaire. Restituer les `PipelineResult` dans l’ordre initial, y compris les échecs et leurs diagnostics. Refuser un candidat retourné hors de la vue admissible. Une séquence de requêtes vide rend `()` sans exécution.
3. Limiter cet utilitaire aux pipelines qui acceptent un catalogue indexé par identifiant et dont les résultats restent indépendants des autres requêtes du lot. Cette propriété est à vérifier par l’appelant pour les préparations collectives. Garder `Pipeline.run_batch` inchangé pour les autres usages.
4. Tester les entrées invalides, les groupes entrelacés, le catalogue entièrement exclu, l’absence de mutation et le rejet d’un identifiant inventé. Lancer `uv run pytest -q tests/unit/test_eligibility.py`. En cas de doublon, aucun groupe ne doit avoir été exécuté.

**S3.2 · Vérification croisée.** Dans le nouveau fichier `tests/integration/test_document_eligibility.py`, utiliser `Document`, `ReviewRule` et `document_pipeline` de `src/aware/examples/document_review.py:47-99` sans modifier cet exemple. Donner aux règles `privacy` et `security` leur propre nom comme mot-clé. Les documents d1 et d2 contiennent chacun `security privacy`, d3 contient `expense`. Exclure `privacy` seulement pour d2. Deux lots doivent rendre, dans l’ordre d1, d2, d3, les listes `[privacy, security]`, `[security]`, `[]`. Ce résultat a été vérifié en composant manuellement les deux lots. Lancer `uv run pytest -q tests/integration/test_document_eligibility.py`.

**S3.3 · Intégration du pilote.**

1. Convertir les exclusions des problèmes demandés en `excluded_by_id`, appeler `run_excluding` sur les couples de S2 et récupérer les résultats dans l’ordre du fichier.
2. Faire passer `evaluate(root: Path, weighted: bool)` par cette fonction avec une limite de 50. Pour `main`, charger le pilote une fois et exécuter les deux méthodes sur cette même entrée. Après les deux classements, lire les liens une seule fois pour les deux méthodes. S4 complète leur validation.
3. Compter les appels à `BuilderPreparation.prepare_catalogue` dans le test avec un espion qui délègue à l’original. Attendre 9 appels par méthode, un catalogue de 882 et huit de 881. Vérifier que les lots ont respectivement 42 requêtes et huit fois une requête. Vérifier les deux premiers identifiants IDF de `math-045` dans l’ordre `result-6a30d4ac9ad538d4`, `result-6a1a9194d3b6534a`.

**Contrôle** — `uv run pytest -q tests/integration/test_math_pilot.py`. En cas de divergence avec S0, comparer d’abord le premier problème et le premier rang différents, puis les exclusions et les scores non arrondis. Aucun seuil de durée ne remplace la vérification des rangs.

### S4 · Contrôler les références et le rappel — R2, R4

Prérequis — S3. Le calcul du rappel est indépendant du domaine. Le contrôle des preuves appartient au pilote.

**S4.1 · Calcul générique.** Dans `src/aware/evaluation.py`, ajouter `recall_at_k(ranked: Sequence[str], reference: AbstractSet[str] | None, k: int) -> float | None` avec `AbstractSet` importé de `typing`. Refuser un K non entier, booléen ou inférieur à 1, une chaîne à la place d’une collection, des identifiants vides ou un classement avec doublons. Retourner `None` si la référence manque ou est vide. Sinon, diviser le nombre d’identifiants de référence présents dans les K premiers par la taille de la référence, même si K est plus grand que le classement.

Créer `tests/unit/test_recall.py`. Avec `("a", "x", "b")` et `{"a", "b"}`, attendre 0,5 aux rangs 1 et 2, puis 1 aux rangs 3 et 10. Vérifier 0 pour un classement vide avec références, `None` pour les deux cas indéfinis et `ValueError` pour les entrées invalides. Lancer `uv run pytest -q tests/unit/test_recall.py`.

**Test de bout en bout sans le pilote.** Ajouter à `tests/unit/test_eligibility.py` un cas qui assemble les trois fonctions de la section 3 avec les documents de S1, deux requêtes distinctes de texte `red`, le cosinus et une limite de 1. Retirer `b` pour la seconde. Vérifier les premiers résultats `b` puis `a` et des rappels à 1 de 0 puis 1 pour la même référence `{"a"}`. Lancer `uv run pytest -q tests/unit/test_eligibility.py tests/unit/test_recall.py`.

**S4.2 · Intégrité du pilote.** Dans `src/aware/examples/math_pilot.py`, ajouter `_load_references`. Vérifier les empreintes des liens, des preuves et de `sources.json` avant évaluation des classements. Pour l’archive originale de sept fichiers, l’absence de `LICENSE-Apache-2.0.txt` provoque aujourd’hui une `FileNotFoundError` reproduite. Décision proposée pour l’usage local — avertir une fois sur stderr si seule cette notice manque. Si elle est présente, vérifier son empreinte. Documenter la réserve de redistribution PFR (`data/math-pilot/README.md:144`).

- Contrôler les effectifs du manifeste, les identifiants uniques, le niveau `formal_exact`, les liens sans doublon et l’absence de référence exclue. Vérifier que chaque preuve correspond au problème et à sa source.
- Reconstruire les triplets `(problem_id, result_id, evidence_id)` depuis `proof.direct_results`, en résolvant chaque entrée par `(evidence.source_id, direct_result.name)` dans l’index `(result.source_id, result.declaration_name)`. Refuser une clé ambiguë ou inconnue. Comparer les ensembles de triplets et les effectifs. Les 1 679 triplets concordent dans la copie examinée.
- Tester une preuve rattachée au mauvais problème, un lien dupliqué, une annotation retirée et une référence exclue. Mettre à jour les empreintes des copies de test pour atteindre les contrôles de contenu. Garder les originaux intacts.

**S4.3 · Agrégation.** Dans le même module, créer un `EvaluationCase` par problème et un `EvaluationResult` par méthode et par cas. Conserver les identifiants ordonnés. Renseigner `recall_at_1`, `recall_at_10` et `recall_at_50` puis utiliser `state_metrics` (`src/aware/evaluation.py:102-129`). Chaque problème a le même poids.

| Résultat du moteur | Traitement |
|---|---|
| `completed` | Calculer le rappel sur les candidats finaux. |
| `empty_retrieval`, `match_rejected`, `reranker_abstained` | Conserver respectivement `empty`, `rejected`, `abstained`. Compter zéro pour une référence connue et non vide. |
| `execution_failed` | Propager le diagnostic avec méthode, problème et étape. Interrompre la production du rapport, même si des candidats intermédiaires sont présents. |

Une métrique indéfinie est omise du dictionnaire de métriques. Pour le pilote complet, exiger un dénominateur de 50 par rang et par méthode avant export. Cette règle empêche une hausse artificielle de la moyenne quand un cas disparaît. Conserver le contrat Python de `evaluate` avec les rangs entiers et la sérialisation JSON décrite en S5.

**Contrôle S4.2–S4.3** — Compléter `tests/integration/test_math_pilot.py`, simuler une panne de recherche et les statuts du tableau, puis lancer `uv run pytest -q tests/unit/test_recall.py tests/unit/test_math_pilot.py tests/integration/test_math_pilot.py`. La comparaison complète doit échouer explicitement si une référence manque ou si une méthode échoue.

### S5 · Livrer une commande simple — R1, R4, R5

Prérequis — S4. Modifier `main` dans `src/aware/examples/math_pilot.py:134`. Ajouter les tests de commande à `tests/integration/test_math_pilot.py` via `subprocess.run` et `sys.executable`.

| Invocation | Contrat proposé |
|---|---|
| `--problem ID` | Recherche seule. `--method` accepte `overlap` ou `idf_cosine` par défaut. `--top-k` vaut 5 par défaut. Sortie de la section 1, sans annotations. |
| Sans `--problem` | Comparaison des deux méthodes à 50 candidats. Préserver la sortie console et `--output` facultatif. En JSON, chaque méthode garde `macro_recall` avec clés `"1"`, `"10"`, `"50"` et `rankings` avec les champs `id`, `name`, `annotated`. |
| Dans les deux modes | `--data` prend un chemin et vaut `data/math-pilot` par défaut. Succès avec code 0. |

Signaler sur stderr avec code 2 un problème inconnu, une option invalide, `--output` en recherche, ou `--method` et `--top-k` employés sans problème. Fixer les valeurs par défaut après validation des combinaisons. Pour une erreur de lecture, d’intégrité, d’exécution ou d’écriture, retourner 1 avec un diagnostic. En cas d’échec en amont de l’export, un rapport préexistant doit rester intact.

Tester le mode recherche avec les trois fichiers requis, la comparaison avec les sept fichiers originaux, puis avec la notice restaurée. Vérifier les codes 0, 1 et 2, la première ligne attendue, les cinq résultats et la conservation d’un fichier témoin après erreur de données. Lancer `uv run pytest -q tests/integration/test_math_pilot.py`. Corriger tout écart avant de documenter la commande.

### S6 · Vérifier la livraison — R1 à R5

Prérequis — S5 et le répertoire temporaire S0. Mettre à jour `docs/math-pilot.md:3-26` et le paragraphe de `README.md:162` avec les deux commandes, la distinction entre scores et références et les fichiers requis selon le mode. Lancer les contrôles de la section 6.

## 5. Matrice d’acceptation

| Exigence | Étapes | Preuve attendue |
|---|---|---|
| R1 · Recherche autonome | S0, S2, S5 | `math-001` donne cinq candidats sans liens ni preuves, avec le bon premier identifiant. Deux recherches utilisent le même chargement. |
| R2 · Réutilisation | S1 à S4 | Les trois fonctions se composent sans le pilote. La revue documentaire garde son propre moteur. Les noms de fichiers et champs du pilote restent dans l’exemple. |
| R3 · Exactitude des lots | S0, S3 | 9 préparations par méthode, zéro fuite d’exclusion, 100 listes ordonnées identiques. |
| R4 · Évaluation fiable | S0, S4, S5 | 1 679 triplets concordants, six dénominateurs de 50, six rappels conformes, aucun rapport incomplet publié. |
| R5 · Compatibilité | S5, S6 | Anciennes fonctions et structure JSON conservées. Commandes du guide vérifiées et contrôles du projet documentés. |

Référence mesurée sur `math-results-pilot-v1`, avec 50 problèmes, 882 candidats et 50 preuves. Les valeurs sont des proportions, avec un écart absolu admis de `1e-12` pour la moyenne.

| Méthode | Rappel moyen à 1 | À 10 | À 50 |
|---|---:|---:|---:|
| `overlap` | 0.12217836189707983 | 0.25358204402024465 | 0.3245134901357817 |
| `idf_cosine` | 0.1261482031669211 | 0.28814238585452157 | 0.4137664761485292 |

Douze problèmes ont plus de 50 références, dont 161 pour `math-045`. En moyennant `min(50, n) / n` sur les problèmes, où n désigne le nombre de références du problème, le plafond du rappel moyen à 50 est de **89,01 %**. Ces mesures portent sur des preuves particulières et ne permettent pas de conclure à la nécessité d’un lemme.

Pour chaque méthode, construire `ids = {q: [c["id"] for c in rows] for q, rows in report["rankings"].items()}`. Calculer `hashlib.sha256(json.dumps(ids, sort_keys=True, separators=(",", ":")).encode()).hexdigest()`. L’ordre de chaque liste compte.

- `overlap` — `c1bd934914ba3d37f2a536fae524630dc2db76883b17bf025602ab6bfaa3a9a1`
- `idf_cosine` — `4c43c2f7903375fdc1fb3a34b4759c7fb8e7cf39de08dfdf922bbdd6042de836`

## 6. Contrôles finaux et limites

**Déjà exécuté pendant la planification.** La synchronisation verrouillée, la commande d’évaluation, les trois tests du pilote et mypy sur 17 fichiers ont réussi. La suite actuelle a donné 141 tests réussis et 88,74 % de couverture. Les deux contrôles Ruff sur `src tests` passent. Les essais ponctuels sur les exclusions, les neuf lots, les références et la notice absente ont utilisé la version actuelle.

**À exécuter après S5.** Dans le shell de S0, comparer les sorties après désérialisation. Les rangs et annotations exigent une égalité exacte. Si le shell a été fermé, utiliser le répertoire contenant le rapport original, sans le régénérer depuis le code modifié.

```bash
uv run python -m aware.examples.math_pilot --problem math-001 --top-k 5
uv run python -m aware.examples.math_pilot --output "$refdir/after.json"
uv run python - "$refdir" <<'PY'
import json
import math
import sys
from pathlib import Path

root = Path(sys.argv[1])
before = json.loads((root / "before.json").read_text(encoding="utf-8"))
after = json.loads((root / "after.json").read_text(encoding="utf-8"))
assert before.keys() == after.keys()
for method, old in before.items():
    new = after[method]
    assert old.keys() == new.keys()
    assert old["rankings"] == new["rankings"]
    assert old["macro_recall"].keys() == new["macro_recall"].keys()
    for k, value in old["macro_recall"].items():
        assert math.isclose(value, new["macro_recall"][k], rel_tol=0, abs_tol=1e-12)
PY
uv run ruff check src tests
uv run ruff format --check src tests
uv run mypy
uv run pytest --cov
uv run ruff check .
uv run ruff format --check .
```

**Écart local connu.** Les deux dernières commandes échouent déjà dans cette copie. Ruff signale 597 erreurs et 77 fichiers à reformater. Les mêmes contrôles avec `--extend-exclude .claude` passent. Les fichiers d’instructions importés sont locaux. Les laisser intacts et distinguer ce diagnostic du résultat de la CI.

Avant intégration, exécuter les contrôles complets sur la copie candidate contenant les fichiers destinés à la livraison. La CI déclare Python 3.10 à 3.14 et vérifie aussi la construction du paquet (`.github/workflows/ci.yml:26-59`). Les commandes suivantes vérifient le paquet dans un répertoire de sortie neuf.

```bash
uv build --out-dir "$refdir/dist"
uv run --isolated --no-project --with "$refdir"/dist/*.whl python -c "import aware"
```

**Décision de livraison.** Exiger R1 à R5, mypy strict, au moins 85 % de couverture et les contrôles complets sur la copie candidate. En cas d’écart, conserver le rapport S0 et isoler la première étape fautive. Revenir à la dernière étape validée sans toucher au corpus. La nouvelle interface, le paquet modifié et la matrice multi-version restent à vérifier. La redistribution du corpus complet reste une décision distincte compte tenu de la licence PFR.
