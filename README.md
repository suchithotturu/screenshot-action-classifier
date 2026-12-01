# Screenshot classification

A local prototype that organizes saved screenshots into **eight categories approximating intention**. Products can be revisited for comparison, receipts kept for reference, and social or entertainment content found again later. The supervised target is the screenshot category; we do not predict a person's private intent.

The app uses local RapidOCR text extraction, a frozen CLIP image encoder, and a trained linear classifier. Choose a folder, classify images, browse category previews, and export CSV. There are no Qwen calls during preparation of the approved batch, training, or classification.

## Current development run

[Read the detailed data-to-results report](reports/reviewed-public/REPORT.md). The [classifier comparison](reports/classifier-benchmark/REPORT.md) gives validation and held-out results for linear SVM, logistic regression, RBF SVM, Random Forest, and Gaussian Naive Bayes.

We compare two ways of constructing the prototype:

- **A: specialist** — trained on 303 team development screenshots.
- **B: broader training** — the same team data plus 473 public training images, totaling 776.

Both use the same frozen team folds, feature search, algorithms, and weighting rules. From the 80 approved shopping/social screenshots, 30 per category enter training and 10 per category are reserved for evaluation, with whole known app identities kept together. All original study assignments are preserved.

| New run | Team test: 61 | Public test: 103 | Mixed test: 164 | Mixed macro-F1 |
|---|---:|---:|---:|---:|
| A | 86.9% | 66.0% | 73.8% | 0.660 |
| B | 82.0% | 85.4% | 84.1% | 0.757 |

A remains the team-validation winner. **This branch deploys expanded B for broader tested coverage**, matching the project's goal. Compared on the same evaluation images, it improves the new shopping/social public subset from 40% to 80% versus the previous B, but loses one correct team prediction and regresses on the old public collection. The full report preserves those tradeoffs. This is an explicit post-evaluation deployment decision, not proof of universal or unseen-app generalization.

The 61 team images are an internal test, not a validation set for choosing configurations. They have been inspected and evaluated during earlier development. Team app metadata is incomplete. Public images comprise 62.8% of the mixed diagnostic, so that score depends on the chosen mixture.

[Previous run and results](reports/team-first/REPORT.md) · [New split audit](reports/reviewed-public/extension-audit.json) · [Deployment record](models/DEPLOYMENT.json)

## Setup and run

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then clone this branch:

```bash
git clone --branch experiment/reviewed-public-expansion https://github.com/suchithotturu/screenshot-action-classifier.git
cd screenshot-action-classifier
./setup.sh
```

Windows x64 setup uses PowerShell:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1
```

Launch with `Launch.command` on Mac or `Launch-Windows.cmd` on Windows, or run:

```bash
.venv/bin/python -m classifier app
.venv/bin/python -m classifier predict "/path/to/screenshots" --output data/categories.json
```

On Windows, replace `.venv/bin/python` with `.venv\Scripts\python.exe`. Both setups install pinned dependencies and download a checksum-verified CLIP checkpoint. OCR models come with the pinned RapidOCR package. Classification then runs locally. Native Windows execution has not been tested in this run.

## Included fitted models

| Artifact | Role |
|---|---|
| `models/classifier.joblib` | Expanded B; this branch's app default |
| `models/reviewed-public/A_team_only/classifier.joblib` | New A; specialist comparison |
| `models/reviewed-public/B_team_plus_public/classifier.joblib` | New B; same bytes as default |
| `models/previous_B/classifier.joblib` | Previous B; original coverage comparison |
| `models/A_team_only/classifier.joblib` | Previous A; identical predictions to new A |

Every fitted model has a SHA-256 sidecar. To compare the previous B:

```bash
.venv/bin/python -m classifier predict "/path/to/screenshots" --model models/previous_B/classifier.joblib
```

The user approved publication of fitted artifacts, including learned TF-IDF vocabulary. Raw team screenshots, personal filenames, and OCR transcripts remain local. Public screenshot bytes also remain local; the frozen source inventories and archive extraction code are included.

## Categories and data

Use category subfolders named with these IDs or their displayed names. Any `Raw` folder is excluded.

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

[Original public inventory](research/public_sources.csv) fixes the original MASC/Enrico source mappings. [Reviewed public inventory](research/reviewed_public.csv) records approved image-specific product/social labels, original source labels, app identities, archive members, byte hashes, and frozen train/test assignments. MASC List/Home/Profile and Enrico MediaPlayer are not globally remapped to those categories.

Optional team metadata maps relative filenames to `original_name`, `previously_seen`, and a `group` identifier. Known related captures should share a group. Source metadata is used for provenance and grouping; classifier input features come from pixels.

## Reproduce preparation, training, and evaluation

Exact reproduction requires the private team collection and its prepared base study. Public metadata alone cannot reconstruct private training inputs. All fitted weights needed for inference are included.

Acquire the original source archives described in [THIRD_PARTY.md](THIRD_PARTY.md) as `data/raw/masc.zip` and `data/raw/enrico-screens.zip`. To construct a baseline using your own labeled folder:

```bash
.venv/bin/python -m research.prepare_sources --raw data/raw --output data/public-sources
.venv/bin/python -m classifier prepare --team "/path/to/labeled-screenshots" --public data/public-sources/public-input.json --output data/my-base-study
```

For our exact frozen base, the expanded run uses:

```bash
.venv/bin/python -m research.extend_public --base-study data/team-first/study --raw data/raw --output data/reviewed-public/study
.venv/bin/python -m classifier train data/reviewed-public/study
.venv/bin/python -m classifier evaluate data/reviewed-public/study
.venv/bin/python -m pytest -q
```

The extension fails on incompatible app reservations or duplicate images; it never changes existing assignments to make additions fit. For a different personal base, use a new output directory and review any collision instead of altering the frozen experiment. Preparation cannot silently overwrite an existing study.

Training fits vocabulary/scaling within each fold, removes public rows related to that fold's validation groups, and runs 66 configurations per strategy. The same RapidOCR/CLIP extractor and saved transforms serve inference. Training and evaluation block Python network connections.

`evaluate` without `--publish` writes results without changing the app default. An explicit deployment override records the validation winner separately. This branch's deployment command was:

```bash
.venv/bin/python -m classifier evaluate data/reviewed-public/study --publish --deploy B_team_plus_public --deployment-reason "Broader tested coverage with documented regressions; previous B retained"
```

## Code and verification

| Module | Responsibility |
|---|---|
| `classifier/data.py` | Label provenance, duplicate/group audit, frozen data |
| `research/extend_public.py` | Append approved public images without changing the base split |
| `classifier/features.py` | Pixel-derived OCR, CLIP, and 15 numeric measurements |
| `classifier/learning.py` | Training-fitted transforms, sample weights, LR/SVM, saved artifacts |
| `classifier/experiment.py` | Common A/B search and reserved evaluation |
| `classifier/production.py`, `app.py` | Folder inference and category browsing |
| `research/report.py` | Generate the prototype-development report from measured outputs |

Sixteen regression tests passed. Both new artifacts replayed all 164 saved evaluation predictions after reload; new A matched previous A on those images. Real-image folder and Streamlit checks cover classification, category filtering, CSV control, corrupt-image errors, and unsupported-file handling. [Verification record](reports/reviewed-public/verification.json).

The presentation, main branch, and previous experiment branch were left unchanged. Earlier annotation, synthetic-data, and other development attempts remain in historical commits.
