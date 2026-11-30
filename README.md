# Screenshot classification

This branch contains two controlled supervised-learning experiments and one category-only application. It uses RapidOCR, a frozen CLIP image encoder, logistic regression and linear SVM.

- **Experiment A** learns from labeled team screenshots.
- **Experiment B** adds source-labeled MASC and Enrico training images.
- Both use the same team cross-validation folds and internal holdout.

[Read the complete experiment report](reports/team-first/REPORT.md).

## Setup

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then clone this branch.

```bash
git clone --branch experiment/team-first-classification https://github.com/suchithotturu/screenshot-action-classifier.git
cd screenshot-action-classifier
./setup.sh
```

Windows x64 setup uses PowerShell.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1
```

Both setups create a project-local Python 3.12 environment and download a checksum-verified CLIP checkpoint. OCR models come with the pinned RapidOCR package. Classification runs locally.

Both fitted classifiers and their SHA-256 checksums are included. A fresh checkout can run classification after setup downloads CLIP and installs RapidOCR.

| Model | Fitted artifact | Deployment role |
|---|---|---|
| B — team + MASC/Enrico | models/classifier.joblib | Application default |
| A — team only | models/A_team_only/classifier.joblib | Comparison model |

B is the user's post-evaluation deployment choice for broader coverage across the tested team and public collections. The original validation rule selected A. [Deployment record](models/DEPLOYMENT.json).

The model owner approved publishing the fitted artifacts, including the TF-IDF vocabulary learned from personal screenshots. Raw screenshots and OCR transcripts remain in local storage.

## Data

Use a directory containing category subfolders. Accepted names are the stable IDs below or their displayed names. Any folder named Raw is excluded during preparation.

| Folder ID | Category |
|---|---|
| chat | Messages & conversations |
| social_meme | Social & entertainment |
| map_place | Places & recommendations |
| shopping_product | Products & offers |
| article_reading | Reading & information |
| receipt_confirmation | Receipts & confirmations |
| app_screen | App screens |
| other | Miscellaneous |

An optional metadata JSON maps relative filenames to an original filename, a previously_seen boolean and an optional group ID. Known related images should share a group ID. Existing filename package hashes also group related captures. Unknown app and contributor identities remain a limitation.

Public sources use fixed source categories and frozen historical partitions listed in [public_sources.csv](research/public_sources.csv). Supply the original MASC archive and Enrico screenshot archive locally, then extract the selected images.

```bash
.venv/bin/python -m research.prepare_sources --raw data/raw --output data/public-sources
```

Required archive names are masc.zip and enrico-screens.zip. Source links and attribution are in [THIRD_PARTY.md](THIRD_PARTY.md).

## Prepare, train and evaluate

```bash
.venv/bin/python -m classifier prepare --team "/path/to/labeled-screenshots" --public data/public-sources/public-input.json --output data/my-study
.venv/bin/python -m classifier train data/my-study
.venv/bin/python -m classifier evaluate data/my-study --publish
```

On Windows, use .venv\Scripts\python.exe in these commands.

Preparation audits duplicates and labels, keeps previously seen groups in development, reserves about one fifth of eligible fresh groups and assigns three development folds. It rejects a split without category support. A prepared study directory cannot be silently overwritten.

Training fits vocabulary and scaling inside each training fold. Experiment B adds only eligible public training images and excludes public groups related to that fold's validation images. The same fixed search evaluates both experiments. Model selection finishes before holdout evaluation starts.

Evaluation writes results.json and predictions.csv. The --publish option installs the validation-selected classifier under models/classifier.joblib. An explicit --deploy override records a separate deployment decision without rewriting the validation result. The current B deployment was chosen after inspecting the broader combined diagnostic, so that diagnostic is exploratory. This collection was inspected before the rebuild, so its reserved subset is an internal holdout.

To reproduce the current explicit deployment choice after evaluation:

```bash
.venv/bin/python -m classifier evaluate data/my-study --publish --deploy B_team_plus_public --deployment-reason "Broader coverage across the tested collections"
```

## Classify

```bash
.venv/bin/python -m classifier predict "/path/to/new-images" --output data/categories.json
.venv/bin/python -m classifier app
```

To use A for a comparison, pass --model models/A_team_only/classifier.joblib to the predict command.

The app accepts a local folder, shows image previews by predicted category and exports a CSV. Processing errors have a separate state. Miscellaneous is a learned category. Every displayed category comes directly from the selected supervised model.

## Code map

| Module | Responsibility |
|---|---|
| classifier/labels.py | Eight categories and deterministic public-source mappings |
| classifier/data.py | Image audit, duplicate/app grouping and frozen splits |
| classifier/features.py | Pixel-derived OCR, CLIP and numeric measurements |
| classifier/learning.py | Train-fitted transforms, weighting and fitted artifacts |
| classifier/experiment.py | Cross-validation, selection and held-out evaluation |
| classifier/production.py | Normal category-only inference |
| app.py | Folder classification and result browsing |

The earlier annotation, owner-purpose, action-routing, synthetic-generation and legacy inbox implementations are retained in the history of main. [Historical version](https://github.com/suchithotturu/screenshot-action-classifier/tree/c6c07c921d64ac16ecc9b2829b3361899ba6ec3f).

## Verification

```bash
.venv/bin/python -m pytest -q
```

Tests cover split isolation, validation-only vocabulary exclusion, sample weights, manifest integrity, source-label provenance, OCR coordinates, file links and model reload through the inference entry point.
