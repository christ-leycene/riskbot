# RiskBot — Partie C (interface Streamlit)

Cette partie fournit l'interface utilisateur et l'intégration des modules A et B.
Elle ne contient aucune donnée de démonstration ni aucun risque fictif.

## Contrats d'intégration attendus

Les noms de fichiers ci-dessous sont les noms convenus provisoirement pour l'intégration.
Si votre équipe choisit d'autres noms, adaptez uniquement les imports au début de `app.py`.

### Membre A

Fichier `document_pipeline.py` :

```python
def extract_and_chunk(file_path: str) -> list[str]:
    ...
```

La fonction reçoit le chemin d'un fichier PDF/DOCX temporaire et retourne une liste de chunks texte.

### Membre B

Fichier `schemas.py` : doit exposer `Risk` et `RiskList`.

Fichier `risk_engine.py` :

```python
def extract_risks(chunks: list[str], criteria: str) -> RiskList:
    ...
```

Le résultat doit contenir une liste de risques. Chaque risque doit exposer au minimum :
- `description`
- `likelihood`
- `impact`
- `evidence`
- `criteria_matched`

Pour les indicateurs de niveau, l'interface reconnaît `severity`, `risk_level`, `level` ou `score`.
Les niveaux usuels `High/Medium/Low` (ou leurs équivalents français) sont pris en charge.

Pour que la matrice soit traçable, `likelihood` et `impact` doivent être des valeurs numériques
ou des catégories usuelles telles que Low/Medium/High/Very High, Faible/Moyen/Élevé/Très élevé.

## Installation sous Windows (PowerShell)

Depuis le dossier du projet :

```powershell
py -3.10 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Ajoutez les fichiers livrés par A et B à la racine du même projet.

## Lancement

```powershell
streamlit run app.py
```

## Flux réel

1. L'utilisateur importe un PDF ou DOCX.
2. L'interface enregistre temporairement le fichier.
3. `extract_and_chunk()` (A) extrait et découpe son contenu.
4. `extract_risks()` (B) analyse les chunks selon le critère fourni.
5. L'interface affiche exclusivement les risques retournés par B.
6. Le tableau CSV et la matrice Plotly sont construits à partir de ces résultats.

## Important

- Aucun jeu de risques fictifs n'est intégré.
- L'interface ne lance pas Ollama directement : c'est la responsabilité du module B.
- Les noms des modules et les champs exacts de `Risk` / `RiskList` doivent être confirmés avec A et B.
- Le document de cadrage RiskBot demande à C d'importer `Risk` et `RiskList` depuis `schemas.py`, sans les redéfinir.
