# Building a useful screenshot classifier

Experiment report · November 30, 2026 · Reviewed-public expansion

## 1. Purpose and practical outcome

A screenshot preserves something worth revisiting, but a camera roll gives little help finding it later. The prototype groups saved screenshots into eight useful categories that approximate possible intention. A product page can support comparing or buying later; a receipt can support keeping a record. We evaluate the supplied category, rather than claiming to infer a person’s private intention.

The project goal is a working, understandable local classifier. A and B are two training strategies used to develop that prototype: a specialist trained on team examples and a broader model trained on team plus compatible public examples. Public-versus-private data is not the product objective.

| Strategy | Training images | Team accuracy | Mixed accuracy | Mixed macro-F1 |
|---|---|---|---|---|
| A: team specialist | 303 | 86.9% | 73.8% | 0.660 |
| B: broader training | 776 | 82.0% | 84.1% | 0.757 |

**Finding:** expanded B covers the tested mixture better than A, while A remains stronger on team screenshots. Relative to the previous B, the new B improves on the newly reserved shopping/social examples but regresses on the original evaluation collection. This is a coverage tradeoff, rather than a uniform improvement.

**Application decision:** this new branch deploys the expanded B in line with the user’s broader-coverage prototype goal. Its gain on newly covered public styles and on the expanded mixture comes with regressions on the original collection. This is an explicit post-evaluation tradeoff, not the validation winner or proof of universal generalization. The previous B is retained as a runnable comparison; main and the previous branch are unchanged.

## 2. Eight categories as intention approximations

| Target ID | Displayed category | Possible use, not an owner-intent label |
|---|---|---|
| app_screen | App screens | Keep an application state or controls |
| article_reading | Reading & information | Read or reference information |
| chat | Messages & conversations | Revisit a conversation |
| map_place | Places & recommendations | Remember a place or recommendation |
| other | Miscellaneous | Keep content outside the specific categories |
| receipt_confirmation | Receipts & confirmations | Keep proof or confirmation |
| shopping_product | Products & offers | Compare a product or offer later |
| social_meme | Social & entertainment | Revisit or share social/entertainment content |

Each screenshot receives one category. Mixed-content screenshots can be ambiguous. Miscellaneous is a learned category; processing errors are reported separately. There is no screenshot-versus-photo gate, owner-purpose head, action-routing rule, or extra annotation-model decision during classification.

## 3. Data engineering and sources

| Data portion | Incoming | Unique used in study | Training role | Evaluation role |
|---|---|---|---|---|
| Team category folders | 374 | 364 | 303 development images | 61 internal-test images |
| Original MASC/Enrico selection | 598 | 578 | 413 public supplements | 83 eligible public test images; other historical reservations retained |
| Approved expansion | 80 | 80 | 60 public supplements | 20 newly reserved public images |
| Total | 1052 | 1022 | A: 303; B: 776 | 61 team + 103 public = 164 evaluated images |

The team folders supply labels for all eight classes. Raw is excluded. The original 598 public records consist of 540 MASC and 58 Enrico examples. Thirty duplicates were excluded during original preparation: ten team copies and twenty public copies. The remaining 942 original records were retained byte-for-byte as manifest records in this extension.

The original public mappings remain Chat → Messages, Map → Places, Setting → App screens, and Enrico news → Reading. The 80 added images comprise 69 MASC and 11 Enrico screenshots. They were visually shortlisted by the assistant and approved by the user as two 40-image batches. This batch approval is not an independent multi-annotator annotation study.

The added targets are image-specific reviewed labels. For example, a MASC List screen can show shopping results or social posts. We retain List as the original source label and record the approved category separately. We do not map every List, Home, Profile, or MediaPlayer screen to one target.

Public images become additional labeled training rows. We do not compare a team screenshot to a public screenshot to obtain its answer. Public hierarchy text was useful for candidate discovery; classifier OCR is extracted from image pixels. Source names, apps, filenames, and labels never enter the feature matrix.

No Qwen labels or corrections enter this run. There were no annotation-model API calls, no synthetic screenshots, and no CORD, Flowers, or Screen2Words examples. The public interfaces are older Android UIs, which limits their style match to current team screenshots.

[MASC authors and release](https://github.com/Ali-Aahmed/MASC-Dataset) · [Enrico authors and data](https://github.com/luileito/enrico) · [Frozen reviewed inventory](../../research/reviewed_public.csv)

| Public source / cohort | Training | Reserved reviewed test |
|---|---|---|
| masc | 54 | 15 |
| enrico | 6 | 5 |

## 4. Cleaning, grouping, and frozen allocations

The existing duplicate rule compares byte hashes and decoded RGB-pixel hashes, then conservative near duplicates: aspect ratio within 3%, 64-bit difference-hash distance at most four, and 8×8 RGB mean absolute difference at most seven. All 80 additions passed comparisons against every existing study image and against one another under this rule. This heuristic cannot guarantee removal of all semantically repeated captures.

Existing rows, labels, group IDs, partitions, and cross-validation folds were copied without re-running the team splitter. The extension rejects duplicate IDs/images, mixed train/test assignments for one added app, collisions with reserved groups, and new evaluation apps already present in known original fitting groups.

Before fitting, whole app identities were allocated to exactly ten product and ten social test images. Eligible evaluation apps were absent from known original fitting groups. With seed 513, a deterministic subset search matched those category counts while favoring more distinct app identities. The resulting twenty evaluation images represent twenty app identities. No model scores entered allocation. All images from each added app stay on the same side; the remaining sixty images use 33 app identities across the two categories.

App identity is obtained from MASC activity metadata, or for some Enrico images from the dominant resource-ID package prefix. The latter is an inference recorded in the inventory. The guard provides separation for known metadata; it does not establish complete app separation from the team data. All 61 team test images lack app-family tags.

| Added category | Approved | Training | Reserved public test |
|---|---|---|---|
| Products & offers | 40 | 30 | 10 |
| Social & entertainment | 40 | 30 | 10 |

## 5. Training and evaluation data by category

| Category | Team development | Public training | Team test | Public test |
|---|---|---|---|---|
| App screens | 39 | 127 | 4 | 20 |
| Reading & information | 24 | 40 | 5 | 9 |
| Messages & conversations | 21 | 117 | 5 | 24 |
| Places & recommendations | 25 | 129 | 5 | 30 |
| Miscellaneous | 17 | 0 | 3 | 0 |
| Receipts & confirmations | 47 | 0 | 12 | 0 |
| Products & offers | 93 | 30 | 22 | 10 |
| Social & entertainment | 37 | 30 | 5 | 10 |

The public training pool now has 473 images and covers six categories. Receipts and miscellaneous continue to rely on team training examples. The public pool is not equal-count balanced. The existing class-loss weighting handles imbalance across the combined training set.

| Fold | Team fit | Team validation | Public additions in B |
|---|---|---|---|
| 1 | 221 | 82 | 473 |
| 2 | 201 | 102 | 470 |
| 3 | 184 | 119 | 473 |

The 303 development images support model selection. The 61 team test images do not select configurations. Sixty previously exposed team images remain in development. Three grouped validation folds retain their original memberships. Public rows linked to a fold’s validation groups are excluded from fitting that fold.

The original collection was inspected and its holdout scored in previous runs. Accordingly, this remains an internal repeated-use evaluation. The new twenty public test images were reserved before this run’s training, but came from an inspected and user-approved candidate collection. They are not an independently collected team screenshot test.

## 6. Features and the data representation

| Block | Construction / width |
|---|---|
| Words | OCR word unigram/bigram TF-IDF; min_df=2; up to 3,000 dimensions |
| Characters | OCR character-boundary 3–5-gram TF-IDF; min_df=2; up to 1,500 dimensions |
| CLIP image vector | Frozen ViT-B/32 image encoder; 512 normalized values |
| Numeric | 15 measurements; training-standardized, then normalized as a block |

The numeric measurements are: words, characters, digits, dates, times, currencies, urls, task_words, buy_words, ocr_coverage, ocr_blocks, width, height, aspect, empty_text.

RapidOCR reads image pixels locally on CPU. CLIP uses the existing checksum-verified quantized ONNX encoder with aspect-preserving padding to 224×224. We do not fine-tune CLIP or classify by similarity to CLIP text prompts. The supervised head learns category weights on the concatenated numerical vector.

Vocabulary, inverse-document frequency, and numeric scaling are fitted inside each training fold. Validation/test images cannot add vocabulary or change scaling. At inference, the saved transforms and supervised classifier are reused.

### Worked public training record

Review record `P01`: source `masc`, original UI label `Home`, approved target `shopping_product`, partition `supplement`. Source and label fields remain metadata/target, not X columns.

OCR excerpt: `3:51 Banggood TAKEMETOOUTDOOR 50 SLASH OVER ActivityTime:28thNov-26thDec Findanewversion to installupdatenow! `. CLIP excerpt: `-0.0529, 0.0381, -0.0121`. The expanded B transform produces 5,027 columns.

Example weighted TF-IDF entries: `word:15 = 0.1043`; `word:20 = 0.1060`; `word:21 = 0.0747`; `word:26 = 0.0702`.

These are actual values from a training example, used to explain representation rather than demonstrate test accuracy.

## 7. Algorithms and configuration selection

Logistic regression uses regularized multiclass log loss. Linear SVM uses one-versus-rest squared hinge loss. Both learn linear class scores from the engineered representation. A majority-class predictor provides a simple reference. SVM scores are not presented as calibrated probabilities.

Both A and B run the same prespecified search: five feature conditions; logistic regression and linear SVM; C ∈ {0.1, 1, 10}; fused word weights ∈ {0.5, 1, 2}. Character weight is half the word weight; numeric weight is 0.25. This gives 66 configurations per strategy, each fitted over the same three team folds. The two selected configurations are each refitted once: 398 total fits. Convergence warnings are treated as errors.

Public base loss weight sums to half the team training count. Class balancing is then applied and total loss weight normalized to the team count. Thus the weighting rule stays fixed while individual weights adapt to the expanded class counts. Public examples can also change the learned vocabulary.

Select by mean fold macro-F1, then smaller fold variation, fewer columns, and fixed candidate order. This chooses configurations before any reserved evaluation. No additional search was run after inspecting this run’s test results.

| Strategy | Condition | Algorithm | C | Text weight | CV macro-F1 | Fold SD | Columns |
|---|---|---|---|---|---|---|---|
| A: team specialist | word_clip | linear_svm | 1.0 | 1.0 | 0.812 | 0.060 | 3512 |
| B: broader training | word_char_clip_numeric | linear_svm | 10.0 | 0.5 | 0.804 | 0.052 | 5027 |

| Feature condition | Best A CV macro-F1 | Best B CV macro-F1 |
|---|---|---|
| words | 0.681 | 0.694 |
| clip | 0.753 | 0.734 |
| word_clip | 0.812 | 0.796 |
| word_char_clip | 0.808 | 0.790 |
| word_char_clip_numeric | 0.811 | 0.804 |

| Algorithm | Best A CV macro-F1 | Best B CV macro-F1 |
|---|---|---|
| logistic_regression | 0.808 | 0.796 |
| linear_svm | 0.812 | 0.804 |

The validation rule selects **A: team specialist**. The mean difference is small relative to fold variability. A’s selected configuration and its predictions reproduce the previous A exactly. B’s selected regularization and text weight differ from the previous run, so changes between the old and expanded B reflect the complete selection procedures, not a fixed-configuration causal test of added images.

## 8. Results on identical reserved images

### Team internal test: all eight categories

| Model | Correct / n | Accuracy | Macro-F1 over supported target categories |
|---|---|---|---|
| A: team specialist | 53/61 | 86.9% | 0.767 |
| B: broader training | 50/61 | 82.0% | 0.672 |

### Original public diagnostic: four categories

| Model | Correct / n | Accuracy | Macro-F1 over supported target categories |
|---|---|---|---|
| A: team specialist | 51/83 | 61.4% | 0.535 |
| B: broader training | 72/83 | 86.7% | 0.841 |

### New shopping/social public test: two categories

| Model | Correct / n | Accuracy | Macro-F1 over supported target categories |
|---|---|---|---|
| A: team specialist | 17/20 | 85.0% | 0.894 |
| B: broader training | 16/20 | 80.0% | 0.885 |

### All public test images: six categories

| Model | Correct / n | Accuracy | Macro-F1 over supported target categories |
|---|---|---|---|
| A: team specialist | 68/103 | 66.0% | 0.595 |
| B: broader training | 88/103 | 85.4% | 0.818 |

### Combined team + public diagnostic: all eight categories

| Model | Correct / n | Accuracy | Macro-F1 over supported target categories |
|---|---|---|---|
| A: team specialist | 121/164 | 73.8% | 0.660 |
| B: broader training | 138/164 | 84.1% | 0.757 |

Supported macro-F1 averages the classes present in that evaluation subset; it is not directly comparable across subsets with different supported classes. Predictions outside those classes still count as accuracy errors. The machine-readable results also retain fixed-eight-class macro-F1.

Public images account for 103/164 = 62.8% of the combined set. The mixture was specified before this run’s fitting. Its score describes that composition, not an arbitrary future camera roll.

The training-majority baseline scores 22/61 = 36.1% accuracy and 0.066 macro-F1 on the team test.

| Model | Team accuracy 95% interval | Team macro-F1 95% bootstrap interval |
|---|---|---|
| A: team specialist | 76.2%–93.2% | 0.599–0.889 |
| B: broader training | 70.5%–89.6% | 0.502–0.795 |

Wilson accuracy intervals and 2,000 image-level bootstrap resamples for macro-F1 illustrate uncertainty. They do not model residual app/contributor clustering. There was no predeclared numerical non-inferiority margin, so “reasonably close” remains a prototype tradeoff rather than a formal statistical finding.

### Per-category team performance

| Category | n | A precision | A recall | A F1 | B precision | B recall | B F1 |
|---|---|---|---|---|---|---|---|
| App screens | 4 | 0.667 | 0.500 | 0.571 | 0.500 | 0.250 | 0.333 |
| Reading & information | 5 | 0.750 | 0.600 | 0.667 | 0.667 | 0.400 | 0.500 |
| Messages & conversations | 5 | 1.000 | 1.000 | 1.000 | 0.833 | 1.000 | 0.909 |
| Places & recommendations | 5 | 0.800 | 0.800 | 0.800 | 0.600 | 0.600 | 0.600 |
| Miscellaneous | 3 | 0.500 | 0.333 | 0.400 | 0.333 | 0.333 | 0.333 |
| Receipts & confirmations | 12 | 0.857 | 1.000 | 0.923 | 0.857 | 1.000 | 0.923 |
| Products & offers | 22 | 0.957 | 1.000 | 0.978 | 0.957 | 1.000 | 0.978 |
| Social & entertainment | 5 | 0.800 | 0.800 | 0.800 | 0.800 | 0.800 | 0.800 |

### Per-category public performance

| Category | n | A F1 | B F1 |
|---|---|---|---|
| App screens | 20 | 0.618 | 0.878 |
| Reading & information | 9 | 0.167 | 0.526 |
| Messages & conversations | 24 | 0.400 | 0.851 |
| Places & recommendations | 30 | 0.931 | 0.967 |
| Products & offers | 10 | 0.889 | 0.947 |
| Social & entertainment | 10 | 0.562 | 0.737 |

## 9. Previous B versus expanded B on the same images

The previous fitted B was replayed on all 164 current evaluation images without refitting. This avoids comparing its old 144-image score directly with the new model’s 164-image score.

| Fixed evaluation membership | Previous B accuracy | Expanded B accuracy | Change, percentage points |
|---|---|---|---|
| Team: 61 | 83.6% | 82.0% | -1.6 |
| Original public: 83 | 91.6% | 86.7% | -4.8 |
| New reviewed public: 20 | 40.0% | 80.0% | +40.0 |
| Original mixture: 144 | 88.2% | 84.7% | -3.5 |
| Expanded mixture: 164 | 82.3% | 84.1% | +1.8 |

The additional coverage is useful on the twenty reviewed public examples, but performance declines on the original team/public mixture. A changed selected SVM configuration, altered vocabulary/weights, limited sample counts, and older UI styles may contribute. These are possible explanations; no intervention established their causal importance. The report preserves both improvements and regressions.

## 10. Errors and limitations

| Evaluation | True category | Predicted category | Errors |
|---|---|---|---|
| public_test | App screens | Messages & conversations | 2 |
| public_test | Reading & information | Places & recommendations | 1 |
| public_test | Reading & information | Receipts & confirmations | 1 |
| public_test | Reading & information | Social & entertainment | 2 |
| public_test | Messages & conversations | App screens | 3 |
| public_test | Messages & conversations | Reading & information | 1 |
| public_test | Places & recommendations | Messages & conversations | 1 |
| public_test | Products & offers | Reading & information | 1 |
| public_test | Social & entertainment | Reading & information | 3 |
| team_test | App screens | Places & recommendations | 1 |
| team_test | App screens | Miscellaneous | 2 |
| team_test | Reading & information | Messages & conversations | 1 |
| team_test | Reading & information | Places & recommendations | 1 |
| team_test | Reading & information | Products & offers | 1 |
| team_test | Places & recommendations | Reading & information | 1 |
| team_test | Places & recommendations | Social & entertainment | 1 |
| team_test | Miscellaneous | Receipts & confirmations | 2 |
| team_test | Social & entertainment | App screens | 1 |

| Reviewed example | True category | Prediction |
|---|---|---|
| P15 | Products & offers | Reading & information |
| S32 | Social & entertainment | Reading & information |
| S37 | Social & entertainment | Reading & information |
| S39 | Social & entertainment | Reading & information |

- Category correctness is measured against supplied folders and batch-approved labels. Mixed-content definitions and independent label agreement remain open issues.

- The team holdout has been inspected and scored in earlier development. It is not a fresh independent test. Several classes contain only three to five team test examples.

- Known app grouping is enforced where metadata exists; all 61 team test images lack app-family tags. Complete unseen-app or unseen-contributor performance is unproven.

- Added source app identities inferred from Enrico resource IDs can be imperfect. Duplicate heuristics also miss some related images.

- Public UIs are older Android screens. Rendering, language, app chrome, merchant style, and repeated templates can become shortcuts. No causal shortcut-learning test was performed.

- The new public test contains ten images per added class. Large-looking changes there can depend on a few examples. Candidate selection and test composition determine what it covers.

- The configuration search can adapt to the reused team validation folds. A/B models may use different feature settings, so their comparison measures complete training procedures.

- Retrieval usefulness and actual personal intent were not evaluated in a user study. Native Windows execution remains unverified.

## 11. Working application and published models

The normal app flow remains: choose a local folder → decode screenshots → extract OCR/CLIP/numeric features → apply saved transforms → predict a category → browse previews/filter/export CSV. No training happens when a folder is classified. Qwen and other annotation services are absent from the runtime.

| Artifact | Role |
|---|---|
| models/classifier.joblib | Expanded B; this branch’s app default |
| models/A_team_only/classifier.joblib | Previous A comparison (same predictions as new A) |
| models/previous_B/classifier.joblib | Previous B comparison |
| models/reviewed-public/A_team_only/classifier.joblib | New run A |
| models/reviewed-public/B_team_plus_public/classifier.joblib | New run expanded B; same bytes as app default |

The default implements the user’s broader-coverage preference after reviewing the measured tradeoff. A remains the team-validation winner. Both selected candidates and the previous B can be used directly with --model. The deployment record preserves this distinction and all observed regressions. All raw team screenshots, personal filenames, and OCR transcripts remain local. Public screenshot bytes also remain local; source inventories and archive extraction code are published. Fitted-model publication, including learned vocabulary, was previously approved by the user.

## 12. Implementation changes and verification

- Small public-loader extension: accept approved, reviewer-attributed, hash-bound image-specific labels while retaining the original strict source mappings.

- One preparation helper appends the reviewed data to an immutable base study, preserving original assignments and rejecting collisions.

- Evaluation adds legacy/reviewed public breakdowns, validates frozen evaluation counts, and checks both public and team image hashes against training membership. Cohort breakdowns do not duplicate predictions in pooled metrics.

- Features, classifier implementations, parameter grid, class weighting, and application UI are unchanged. The report generator now derives numbers from saved outputs and frames the work around the prototype.

- 16 regression tests passed. Both newly published artifacts reproduced all 164 evaluation predictions after reload. New A matched the previous A on all 164 images.

- The real folder-inference entry point reproduced predictions for three public images and separately handled one corrupt image and one unsupported file.

- Training/evaluation blocked Python network connections; Qwen calls were zero. No further fitting or split/configuration changes followed test inspection.

- Main and the previous experiment branch are unchanged. The old report is retained as the previous run, rather than rewritten with new results.

## 13. Reproduction

Inference works from the published weights after the existing Mac or Windows setup. Exact training reproduction also requires the local private team images and prepared base study. The repository cannot independently reproduce those private inputs from a fresh clone.

Download the MASC and Enrico archives linked in THIRD_PARTY.md into data/raw. The reviewed inventory fixes each image’s archive member, approved category, app identity, byte hash, and train/test assignment.

```bash
# Extend the exact existing study; do not re-split its team images.
.venv/bin/python -m research.extend_public --base-study data/team-first/study --raw data/raw --output data/reviewed-public/study
.venv/bin/python -m classifier train data/reviewed-public/study
.venv/bin/python -m classifier evaluate data/reviewed-public/study
.venv/bin/python -m pytest -q

# Use the expanded B explicitly; it is also this branch’s app default.
.venv/bin/python -m classifier predict "/path/to/screenshots" --model models/reviewed-public/B_team_plus_public/classifier.joblib --output data/expanded-results.json
```

On Windows, replace .venv/bin/python with .venv\Scripts\python.exe. Prepared directories cannot be silently overwritten; choose a new output path for a new run.

Parent manifest SHA-256: `8a5d397aa44b35ece07368ad582f2ab42bddd5a98c84e981cc9ac1a7da033d28`.

Expanded manifest SHA-256: `838860d1b4a05330efbd18b91e8f61af60b829176a8d4fb7ae4135b9fcb31851`.

Feature contract: `v1.2/letterbox224/tiles1800-overlap160/RapidOCR-ONNXRuntime1.4.4/PP-OCRv4-default-cpu-v1/583fd1110a514667812fee7d684952aaf82a99b959760c8d7dca7e0ab9839299/ort1.23.2/PIL13.0.0`.

The next useful test is a separately collected, independently labeled batch of current screenshots with app/contributor identifiers. Freeze the selected pipeline and category definitions before collecting and scoring it.

## Supporting files

- [Frozen protocol](protocol.json) and [extension audit](extension-audit.json)

- [All 132 configuration results](cross-validation.csv)

- [Anonymized split assignments](split-assignments.csv)

- [Anonymized predictions](predictions.csv) and [aggregate scores](results.json)

- [Verification and previous-model replay](verification.json)

- [Approved public inventory](../../research/reviewed_public.csv)

- [Previous run](../team-first/REPORT.md)
