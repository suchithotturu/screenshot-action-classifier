# Team-first screenshot classification

Experiment report · November 30, 2026

## 1. Result and decision

**The application now deploys Experiment B, trained on team screenshots plus MASC and Enrico. The user selected it after evaluation for broader coverage across the two tested sources. The original cross-validation rule selected Experiment A.**

A correctly classified 53/61 team holdout images (86.9%), with macro-F1 0.767. B correctly classified 51/61 (83.6%), with macro-F1 0.704. Cross-validation means were 0.812 for A and 0.805 for B.

On the pooled 144-image team and public diagnostic, B scored 88.2% accuracy versus A's 72.2%. That post-hoc source mixture motivated the user's deployment preference. It is an exploratory deployment decision. All original splits, fitted models and evaluation scores are preserved.

These are internal-holdout results. The collection was examined in a preceding evaluation, and several categories have only three to five test examples. The results support a working prototype and a comparison on this collection. A new independently collected test batch is needed for a stronger generalization claim.

## 2. Research question and scope

Does supplementing team-labeled screenshots with deterministically mapped public UI examples improve category classification on held-out team screenshots?

The application predicts one of eight content categories. It uses one feature extractor and one selected supervised classifier. The displayed category is the model's prediction.

The active branch removes owner-purpose and usefulness targets, suggested actions, screenshot-detection gating, OCR category overrides, annotation queues, Qwen/Ollama runtime integration, the legacy inbox, handcrafted visual-feature experiments and synthetic-generation workflows. Historical implementations remain in main's Git history and a local source backup.

## 3. Data sources and their exact roles

| Source | Incoming images | Role | Label construction |
|---|---:|---|---|
| Team Drive category folders | 374 | Primary development and internal test | Preserve the supplied folder labels |
| MASC fixed sample | 540 | Supplemental public training and reserved public diagnostics | Chat → chat; Map → map_place; Setting → app_screen |
| Enrico selected news screens | 58 | Supplemental reading training and reserved public diagnostics | news → article_reading |

Raw was excluded. The current Drive inventory matched the previously downloaded 374 images with no added IDs or changed category assignments.

Public source labels were read directly from the original selection metadata. Existing Qwen corrections and annotation fields were ignored. No LLM assigned or revised labels in this study. MASC and Enrico images become additional labeled training rows in Experiment B. They never provide the answer for a team image by nearest-neighbor matching.

CORD, Flowers, Screen2Words and synthetic images are excluded from both experiments. The frozen incoming public sample has 598 records before duplicate cleaning. Earlier reports counted a different canonical collection, so their source totals should not be substituted for this run's inventory.

[MASC source](https://github.com/Ali-Aahmed/MASC-Dataset) · [Enrico source](https://userinterfaces.aalto.fi/enrico/)

## 4. Cleaning, grouping and label policy

All images were decoded as oriented RGB. The audit checked exact byte hashes, decoded-pixel hashes and conservative visual near duplicates. Near matches required aspect ratios within 3%, a 64-bit difference-hash distance of at most four and an 8×8 RGB mean absolute difference of at most seven.

Conflicting team labels within a duplicate group would be excluded. A duplicate group containing a team image retains the team label and excludes its public copies. One representative is retained per duplicate group. This run removed 30 duplicate records, comprising 10 team copies and 20 public copies. No decode failures or duplicate-label conflicts occurred.

Grouping also links explicit metadata groups, repeated filename package hashes, public app identifiers and the frozen historical public groups. Two filename hashes were verified against public package names: Google Maps and Uber Eats. Other repeated filename hashes are treated as capture families. Unknown apps and contributors remain unmeasured.

Sixty previously used team images were identified from earlier local prediction history and forced into development, together with their linked groups. The supplied folder labels were preserved throughout fitting and scoring. Category ambiguity and the independence of their original assignment remain limitations.

## 5. Frozen partitions

| Team category | Original files | Development | Internal test |
|---|---:|---:|---:|
| App screens | 43 | 39 | 4 |
| Reading & information | 29 | 24 | 5 |
| Messages & conversations | 26 | 21 | 5 |
| Places & recommendations | 30 | 25 | 5 |
| Miscellaneous | 20 | 17 | 3 |
| Receipts & confirmations | 68 | 47 | 12 |
| Products & offers | 116 | 93 | 22 |
| Social & entertainment | 42 | 37 | 5 |
| **Total** | **374** | **303** | **61** |

The 61 test images are about 20% of the 304 eligible fresh unique images. Development includes the other 243 fresh images plus 60 earlier app-run images. Test images occupy 61 separate tracked groups. Development has 276 tracked groups, with zero group overlap with the test.

A fixed five-fold stratified group allocation supplied candidate holdouts. The selected feasible fold was closest to 20% by image count and covered every category. That choice used labels and groups only. No model predictions entered split construction.

| Cross-validation fold | Team training images | Team validation images | Public additions in B |
|---|---:|---:|---:|
| 1 | 221 | 82 | 413 |
| 2 | 201 | 102 | 412 |
| 3 | 184 | 119 | 413 |

Each fold covers all eight categories in training and validation. Folds have unequal image counts because related groups stay together. The primary selection metric is the unweighted mean of the three fold macro-F1 values.

| Public source | Supplemental pool | Reserved public rows |
|---|---:|---:|
| MASC | 373 | 147 |
| Enrico | 40 | 18 |
| **Total** | **413** | **165** |

Public validation/test partitions retain their historical reservation. A public group associated with a reserved source image cannot enter the supplemental pool. Public groups overlapping the team test are also reserved. During cross-validation, supplemental groups overlapping that fold's team validation groups are excluded. One such image is excluded in the second fold.

## 6. Inputs and supervised algorithms

| Condition | Input construction |
|---|---|
| OCR words | Training-fitted word unigram/bigram TF-IDF, up to 3,000 columns, minimum document frequency 2 |
| CLIP | Frozen CLIP ViT-B/32 image encoder, 512 L2-normalized values |
| Words + CLIP | Concatenate the preceding blocks |
| Words + characters + CLIP | Add training-fitted character 3–5-gram TF-IDF, up to 1,500 columns |
| Above + numeric | Add 15 training-standardized numeric values, then L2-normalize that block |

RapidOCR reads image pixels on CPU. CLIP uses the existing checksum-verified quantized ONNX checkpoint with aspect-preserving padding to 224×224. Filenames, category folders, source metadata, labels and prior annotations are excluded from classifier inputs.

The numeric measures are word count, character count, digit matches, date-pattern matches, time-pattern matches, currency matches, URL matches, task-keyword matches, buying-keyword matches, OCR coverage, OCR block count, width, height, aspect ratio and empty-text flag. These are pattern counts and image measurements.

Logistic regression and linear SVM were compared under the same protocol. C was selected from 0.1, 1 and 10. Fused conditions tested text-block weights of 0.5, 1 and 2 relative to CLIP. Character weight was half the word weight. The normalized numeric block had weight 0.25. Vocabulary, IDF and scaling were fitted separately within each training fold.

Public base sample weights in B sum to half the team training count. Sample weights are then balanced across the eight classes and normalized so the total loss weight equals the team training count in both experiments. This keeps total loss weight comparable across experiments despite different row counts. Public vocabulary can still influence which text features are retained.

## 7. Model selection

Each experiment evaluated 66 configurations across three fixed folds, giving 198 fold fits. Each winner was refitted once on development data. All 398 fits converged, with convergence warnings treated as errors.

| Experiment | Selected condition | Algorithm | C | Text weight | CV macro-F1 mean | Fold standard deviation | Final training images | Columns |
|---|---|---|---:|---:|---:|---:|---:|---:|
| A — team only | word_clip | linear_svm | 1.0 | 1.0 | 0.812 | 0.060 | 303 | 3,512 |
| B — team + MASC/Enrico | word_char_clip_numeric | linear_svm | 1.0 | 1.0 | 0.805 | 0.055 | 716 | 5,027 |

Best cross-validation result within each feature condition follows. Each cell includes its own prespecified algorithm and parameter search.

| Feature condition | A mean macro-F1 | B mean macro-F1 |
|---|---:|---:|
| words | 0.681 | 0.667 |
| clip | 0.753 | 0.758 |
| word_clip | 0.812 | 0.780 |
| word_char_clip | 0.808 | 0.801 |
| word_char_clip_numeric | 0.811 | 0.805 |

| Algorithm, best searched configuration | A mean macro-F1 | B mean macro-F1 |
|---|---:|---:|
| logistic_regression | 0.808 | 0.788 |
| linear_svm | 0.812 | 0.805 |

Within the same words + CLIP, SVM, C=1, text-weight=1 configuration, A scored 0.812 and B scored 0.780 in cross-validation. The selected B pipeline uses a different feature set. The selected-model comparison therefore measures the two complete training procedures under a common search. The matched configuration gives a more direct supplemental-data comparison.

The A winning folds scored 0.873, 0.834, 0.730.
The B winning folds scored 0.826, 0.859, 0.729.

The difference between the winning validation means is small relative to fold variability. The predefined rule selected A. The later user-directed deployment choice of B is recorded separately. These results do not establish that supplementation is universally beneficial or harmful.

## 8. Internal test results

| Model | Correct | Accuracy | Macro-F1 | Accuracy 95% interval | Macro-F1 bootstrap 95% interval |
|---|---:|---:|---:|---|---|
| A — team only | 53/61 | 86.9% | 0.767 | 76.2%–93.2% | 0.599–0.889 |
| B — team + MASC/Enrico | 51/61 | 83.6% | 0.704 | 72.4%–90.8% | 0.546–0.827 |
| Training-majority baseline | 22/61 | 36.1% | 0.066 | — | — |

Accuracy intervals use Wilson's method. Macro-F1 intervals use 2,000 image bootstrap resamples with seed 513. They assume image independence after tracked grouping. Unknown app and contributor clustering is excluded from those intervals. Small class counts make the estimates imprecise.

| Category | Test images | A precision | A recall | A F1 | B F1 |
|---|---:|---:|---:|---:|---:|
| App screens | 4 | 0.667 | 0.500 | 0.571 | 0.333 |
| Reading & information | 5 | 0.750 | 0.600 | 0.667 | 0.667 |
| Messages & conversations | 5 | 1.000 | 1.000 | 1.000 | 1.000 |
| Places & recommendations | 5 | 0.800 | 0.800 | 0.800 | 0.600 |
| Miscellaneous | 3 | 0.500 | 0.333 | 0.400 | 0.333 |
| Receipts & confirmations | 12 | 0.857 | 1.000 | 0.923 | 0.923 |
| Products & offers | 22 | 0.957 | 1.000 | 0.978 | 0.978 |
| Social & entertainment | 5 | 0.800 | 0.800 | 0.800 | 0.800 |

A confusion matrix uses rows as supplied labels and columns as predictions.

| True / predicted | App | Read | Chat | Place | Misc | Receipt | Product | Social |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| App screens | 2 | 0 | 0 | 0 | 1 | 0 | 0 | 1 |
| Reading & information | 0 | 3 | 0 | 1 | 0 | 0 | 1 | 0 |
| Messages & conversations | 0 | 0 | 5 | 0 | 0 | 0 | 0 | 0 |
| Places & recommendations | 0 | 1 | 0 | 4 | 0 | 0 | 0 | 0 |
| Miscellaneous | 0 | 0 | 0 | 0 | 1 | 2 | 0 | 0 |
| Receipts & confirmations | 0 | 0 | 0 | 0 | 0 | 12 | 0 | 0 |
| Products & offers | 0 | 0 | 0 | 0 | 0 | 0 | 22 | 0 |
| Social & entertainment | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 4 |

## 9. Reserved public diagnostic

The diagnostic contains 83 historically reserved source images in four supported categories, after excluding groups present in either model's training. It was evaluated after selection and did not choose a model.

| Model | Correct | Public accuracy | Macro-F1 across four supported classes |
|---|---:|---:|---:|
| A — team only | 51/83 | 61.4% | 0.535 |
| B — team + MASC/Enrico | 76/83 | 91.6% | 0.905 |

Supplementation improved the public-domain diagnostic while the team-only model did better on the team holdout. That is evidence of a domain tradeoff on these samples. The public diagnostic covers fewer categories and has a different class mix, so its accuracy should be interpreted separately.

### Combined team and public diagnostic

The combined diagnostic pools the existing 61 team predictions and 83 MASC/Enrico predictions. It uses 144 images and requires no additional training. Macro-F1 is recomputed from the pooled predictions.

| Model | Team accuracy | MASC/Enrico accuracy | Combined correct | Combined accuracy | Combined macro-F1 |
|---|---:|---:|---:|---:|---:|
| A — team only | 86.9% | 61.4% | 104/144 | 72.2% | 0.634 |
| B — team + MASC/Enrico | 83.6% | 91.6% | 127/144 | 88.2% | 0.810 |

This pooled summary was added after inspecting the separate results. Public images account for 83/144, or 57.6%, of its composition. Both selected models use exactly the same images. A remains the validation winner. The user subsequently chose B for deployment based on the broader tested mixture.

B's stronger pooled result supports broader coverage across these two tested sources. A still performs better on the team collection. Because the selected A and B models use different feature sets, their pooled difference reflects the complete training procedures. The matched-configuration validation comparison above isolates supplementation more directly. Additional screenshots from independently labeled contributors and apps would be needed to assess broader generalization.

## 10. Application and verification

The application uses the published B model trained on 303 team development images plus 413 public training images, totaling 716 examples. It is linear SVM with 3,000 word TF-IDF values, 1,500 character TF-IDF values, 512 CLIP values and 15 numeric values, totaling 5,027 columns. A is also published as a comparison model. Miscellaneous is a learned category.

The app shows category results, large previews, filtering, pagination, processing errors and CSV export. A fresh checkout includes both fitted models and their checksums. Setup downloads the shared CLIP encoder and installs RapidOCR.

There is no second category decision from OCR rules and no purpose or action inference. The raw model category is the displayed category.

- 10 automated regression tests passed.
- Both published artifacts replayed all 144 held-out predictions identically after reload. The default folder-inference entry point reproduced B's 61 team-test predictions.
- Real-image Streamlit checks covered startup, folder classification, category filtering and the CSV export control.
- A corrupt image produced a processing error and an unsupported file was skipped.
- Runtime setup verified the OCR checkpoints, CLIP checkpoint and fitted classifier checksum.
- Training and evaluation blocked Python network connections. Qwen calls were zero.
- Dependencies were reduced from 71 installed packages to a pinned 56-package Mac environment. A 59-package Windows lock resolved successfully. Native Windows execution remains unverified.

An initial publication smoke check caught a missing atomic-write import. It was corrected, and evaluation replay and artifact loading were verified. No data split, fitted configuration or scoring rule changed after test inspection. The deployment choice later changed from A to B at the user's request.

The user explicitly approved public redistribution of both fitted models, including learned TF-IDF vocabulary from personal screenshots. The branch includes those artifacts and their checksums, code, deterministic source metadata, the protocol, anonymized assignments, full cross-validation tables and anonymized test predictions. Raw images, OCR transcripts and original image filenames remain local.

## 11. Limitations

- The collection was inspected before the rebuild. This is an internal evaluation with documented splits.
- Folder membership is the supplied answer. Independent annotation and a formal disagreement study are unavailable.
- Capture-family and duplicate grouping are incomplete proxies for app, conversation and contributor identity.
- Several categories have three to five test images. Their perfect or poor scores can change substantially with a few examples.
- MASC source labels describe screen function, which can differ from the team's content interpretation. Enrico reading support is small.
- Public source styles and personal app styles differ. Style shortcuts remain possible. No causal shortcut-learning intervention was performed.
- The fixed search can overfit three validation folds. The difference between A and B validation means is small.
- Published TF-IDF vocabularies can retain words from personal screenshots. The owner approved redistribution of these fitted artifacts.
- B was chosen for deployment after evaluation. Its combined score describes the observed mixture and is not an untouched estimate of performance following a predeclared deployment rule.

## 12. Reproduce and extend

The commands used for this local study were:

```bash
.venv/bin/python -m classifier prepare --team data/personal-study/images --public data/team-first/public-input.json --metadata data/team-first/team-metadata.json --output data/team-first/study
.venv/bin/python -m classifier train data/team-first/study
.venv/bin/python -m classifier evaluate data/team-first/study --publish
.venv/bin/python -m classifier evaluate data/team-first/study --publish --deploy B_team_plus_public --deployment-reason "Broader coverage across the tested collections"
.venv/bin/python -m pytest -q
```

The repository README explains acquisition and generic input folders. Exact reproduction requires the private prepared manifest and team images. Preparation saves labels, source provenance, file hashes, groups, folds and partitions before fitting.

Manifest SHA-256: `8a5d397aa44b35ece07368ad582f2ab42bddd5a98c84e981cc9ac1a7da033d28`.
Feature contract: `v1.2/letterbox224/tiles1800-overlap160/RapidOCR-ONNXRuntime1.4.4/PP-OCRv4-default-cpu-v1/583fd1110a514667812fee7d684952aaf82a99b959760c8d7dca7e0ab9839299/ort1.23.2/PIL13.0.0`.

The next confirmatory step is a newly collected, independently labeled batch with agreed category definitions and app/contributor identifiers. Freeze the trained pipeline before scoring it. Additional development data should emphasize the categories with weak or uncertain support.

## Supporting files

- [Frozen protocol](protocol.json)
- [All cross-validation configurations](cross-validation.csv)
- [Anonymized split assignments](split-assignments.csv)
- [Anonymized held-out predictions](predictions.csv)
- [Aggregate test metrics](results.json)
- [Verification record](verification.json)
- [Deployment decision](deployment.json)
