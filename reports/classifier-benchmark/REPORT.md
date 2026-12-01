# Additional classification methods on the frozen A/B experiment

Supplementary benchmark · November 30, 2026 · `experiment/reviewed-public-expansion`

## 1. Purpose and scope

The goal remains a working screenshot organizer with eight categories approximating intention. This benchmark asks whether three additional classifier methods work on the existing fused representations. The original data, A/B selection, fitted SVMs, reports and application default are preserved byte-for-byte. No slide edits or deployment changes are made.

**This is a conditional classifier comparison.** A uses its saved words + CLIP representation and text weight 1.0. B uses its saved words + characters + CLIP + numeric representation and text weight 0.5. Random Forest, Gaussian NB and RBF SVM use the same representation as the linear SVM within each strategy. Feature selection inherited from the earlier SVM search may favor that baseline. These results do not establish which algorithm would win after an equally broad feature search of its own.

## 2. Data and frozen partitions

A fits 303 team development images. B fits those 303 plus 473 public images, for 776 total. Public images come from the same MASC/Enrico mappings and approved reviewed additions described in the [original report](../reviewed-public/REPORT.md). No images, labels, source mappings, groups or partitions are added or changed.

| Fold | Team fit | Team validation | Public added to B |
|---|---|---|---|
| 1 | 221 | 82 | 473 |
| 2 | 201 | 102 | 470 |
| 3 | 184 | 119 | 473 |

Evaluation uses the same 61 team images, 103 public images and their 164-image mixture. The public test covers six categories; receipts and miscellaneous have no public test examples. Mixed is a pooled summary, not an independent third test. All these holdouts have been used in previous development, so the extra comparisons are exploratory internal evidence.

## 3. What is held constant

- Exact frozen manifest, group memberships and three team validation folds.
- Training-only word/character vocabulary, IDF and numeric scaling in each fold.
- The original public sample weighting and class-loss balancing.
- Fixed SVM-selected features and matrix values shared by the three additional methods.
- Mean fold macro-F1 for selection, followed by a full-development refit.
- All parameters selected and saved before accessing held-out feature caches.

Existing cached OCR, 512-value CLIP vectors and numeric measures are read only. Cache misses fail the run instead of extracting features. Gaussian NB receives a dense copy with exactly the same values and columns; other methods receive sparse matrices. There is no PCA, feature removal, shifting or clipping of negative values.

## 4. Methods and fixed search grids

| Method | Why include it | Grid |
|---|---|---|
| Random Forest | Tree ensemble with nonlinear interactions | 200 trees; depth None/12/24; leaf size 1/3; sqrt feature sampling (6) |
| Gaussian Naive Bayes | Different distributional assumptions; simple probabilistic baseline | Variance smoothing 1e-11, 1e-9, 1e-7 (3) |
| RBF-kernel SVM | Nonlinear boundary on the same fused representation | C 0.1/1/10 × gamma scale/0.1/1 (9) |

All methods accept the original sample weights. Gaussian NB is used instead of Multinomial NB because CLIP and standardized features can be negative. Its conditional-independence/Gaussian assumptions need not fit sparse TF-IDF well. A low score is an observed limitation under this representation, not proof that every Naive Bayes formulation is unsuitable.

There are 18 configurations per strategy, each evaluated on three folds: 108 new-model validation fits, plus six final fits. Six fixed-configuration SVM validation replays provide a positive control. Ties use smaller fold standard deviation, then candidate order. Seeds are 513 where relevant. Convergence warnings abort instead of being silently scored. The search grids and configuration choices were saved before this benchmark's fitting.

**Logistic regression extension:** refit each strategy's best logistic configuration from the original 33-candidate-per-algorithm search, without a new search. A uses words + characters + CLIP, text weight 1.0, C = 10 (5,012 columns). B adds numeric features, text weight 1.0, C = 10 (5,027 columns). LR is an original best-pipeline comparison, rather than part of the strictly matched SVM-feature comparison. Its data, folds, sample weights and held-out cohorts are identical. Six validation replays confirm the original fold scores; two full-development refits supply the previously unmeasured test results. Earlier methods were not rerun or changed.

## 5. Metric meanings

**Accuracy** is correct category predictions divided by all images. **Macro-F1** averages category F1 equally; each F1 balances precision (how often a predicted category is correct) and recall (how many examples of a category are recovered). Fixed-eight-class macro-F1 is reported throughout. On public-only data, absent target classes receive zero F1, so that score should be compared within that cohort. Machine-readable results also include supported-category macro-F1.

## 6. Cross-validation results

| Strategy | Method | Mean accuracy | Mean macro-F1 | Selected parameters |
|---|---|---|---|---|
| A | Existing linear SVM | 85.9% | 0.812 | Original fixed configuration |
| A | Logistic regression (original selected) | 85.8% | 0.808 | {"C": 10.0, "algorithm": "logistic_regression", "condition": "word_char_clip", "text_weight": 1.0} |
| A | Random Forest | 76.7% | 0.675 | {"max_depth": null, "max_features": "sqrt", "min_samples_leaf": 3, "n_estimators": 200} |
| A | Gaussian Naive Bayes | 62.5% | 0.528 | {"var_smoothing": 1e-09} |
| A | RBF-kernel SVM | 84.6% | 0.782 | {"C": 10.0, "gamma": 0.1} |
| B | Existing linear SVM | 86.8% | 0.804 | Original fixed configuration |
| B | Logistic regression (original selected) | 86.0% | 0.796 | {"C": 10.0, "algorithm": "logistic_regression", "condition": "word_char_clip_numeric", "text_weight": 1.0} |
| B | Random Forest | 76.4% | 0.665 | {"max_depth": 12, "max_features": "sqrt", "min_samples_leaf": 3, "n_estimators": 200} |
| B | Gaussian Naive Bayes | 64.4% | 0.520 | {"var_smoothing": 1e-11} |
| B | RBF-kernel SVM | 85.5% | 0.787 | {"C": 10.0, "gamma": "scale"} |

The SVM validation macro-F1 values reproduce the original saved fold values within 1e-12. Accuracy and macro-F1 here are unweighted means across three differently sized validation folds. They are not pooled test results.

## 7. Results on identical held-out cohorts

### Team internal test

| Strategy | Method | Correct / n | Accuracy | Macro-F1 |
|---|---|---|---|---|
| A | Existing linear SVM | 53/61 | 86.9% | 0.767 |
| A | Logistic regression (original selected) | 52/61 | 85.2% | 0.740 |
| A | Random Forest | 47/61 | 77.0% | 0.616 |
| A | Gaussian Naive Bayes | 45/61 | 73.8% | 0.604 |
| A | RBF-kernel SVM | 51/61 | 83.6% | 0.713 |
| B | Existing linear SVM | 50/61 | 82.0% | 0.672 |
| B | Logistic regression (original selected) | 51/61 | 83.6% | 0.710 |
| B | Random Forest | 49/61 | 80.3% | 0.672 |
| B | Gaussian Naive Bayes | 43/61 | 70.5% | 0.457 |
| B | RBF-kernel SVM | 50/61 | 82.0% | 0.679 |

### Public internal test

| Strategy | Method | Correct / n | Accuracy | Macro-F1 |
|---|---|---|---|---|
| A | Existing linear SVM | 68/103 | 66.0% | 0.446 |
| A | Logistic regression (original selected) | 63/103 | 61.2% | 0.399 |
| A | Random Forest | 60/103 | 58.3% | 0.333 |
| A | Gaussian Naive Bayes | 40/103 | 38.8% | 0.266 |
| A | RBF-kernel SVM | 63/103 | 61.2% | 0.420 |
| B | Existing linear SVM | 88/103 | 85.4% | 0.613 |
| B | Logistic regression (original selected) | 87/103 | 84.5% | 0.604 |
| B | Random Forest | 86/103 | 83.5% | 0.577 |
| B | Gaussian Naive Bayes | 63/103 | 61.2% | 0.396 |
| B | RBF-kernel SVM | 86/103 | 83.5% | 0.605 |

### Team + public mixture

| Strategy | Method | Correct / n | Accuracy | Macro-F1 |
|---|---|---|---|---|
| A | Existing linear SVM | 121/164 | 73.8% | 0.660 |
| A | Logistic regression (original selected) | 115/164 | 70.1% | 0.649 |
| A | Random Forest | 107/164 | 65.2% | 0.539 |
| A | Gaussian Naive Bayes | 85/164 | 51.8% | 0.434 |
| A | RBF-kernel SVM | 114/164 | 69.5% | 0.653 |
| B | Existing linear SVM | 138/164 | 84.1% | 0.757 |
| B | Logistic regression (original selected) | 138/164 | 84.1% | 0.774 |
| B | Random Forest | 135/164 | 82.3% | 0.745 |
| B | Gaussian Naive Bayes | 106/164 | 64.6% | 0.500 |
| B | RBF-kernel SVM | 136/164 | 82.9% | 0.770 |

## 8. Interpretation

**Main finding:** under these fixed representations and search grids, the existing linear SVM retains the highest mean validation macro-F1 in both A and B. The additional methods therefore provide evidence for retaining the existing validation-selected classifiers, without changing any original numbers.

**A:** the validation-selected strongest of the three new methods is RBF-kernel SVM. It scores 83.6% team accuracy and 69.5% mixed accuracy. Its selection used validation macro-F1, not these test scores.

**B:** the validation-selected strongest of the three new methods is RBF-kernel SVM. It scores 82.0% team accuracy and 82.9% mixed accuracy. Its selection used validation macro-F1, not these test scores.

**An important metric tradeoff in B:** RBF SVM has mixed macro-F1 0.770, compared with 0.757 for linear SVM, while its accuracy is 82.9% versus 84.1% (136 versus 138 correct out of 164). Equal category weighting and overall correctness can rank methods differently. We retain this improvement in the report; it does not override the validation selection or establish a significant advantage on a fresh population.

**Logistic regression in B:** team accuracy is 83.6%, public accuracy 84.5%, and mixed accuracy 84.1%. It matches linear SVM's 138/164 mixed correct predictions, with one additional correct team prediction and one fewer correct public prediction. Its mixed macro-F1 is 0.774, versus 0.757 for linear SVM. This makes it a useful alternative, while linear SVM remains the original validation winner. These new repeated-use test results do not trigger a deployment change.

Every tried configuration is retained in cross-validation.csv. A method that scores poorly remains in the report. Results distinguish measured behavior from explanations: sparse high-dimensional input, correlated feature blocks and the methods' inductive assumptions are possible reasons for differences, not established causes.

The app still deploys the original expanded linear SVM B. This benchmark does not automatically replace it even if another method has a higher internal score. Reused validation folds, representations selected in an earlier SVM search, a small repeatedly inspected test set, incomplete team app metadata and uneven category coverage limit any ranking. A fresh independently collected test is needed for an unbiased assessment of a later model choice.

## 9. Preservation and verification

- 73 pre-existing tracked/study files remained byte-identical, including original reports and fitted models.
- 940 cached feature files remained byte-identical.
- Both original SVMs exactly reproduced all 164 saved evaluation predictions and original aggregate accuracy/F1.
- Six supplementary model artifacts reproduced all 164 predictions after reload.
- Feature matrices were fingerprinted before/after estimator fits and were unchanged.
- The saved new-model selection remained unchanged after test access.
- No app-default, production-code or dependency changes.
- Zero network calls, Qwen calls, OCR extractions or CLIP extractions.

Measured model-comparison time: 42.8 seconds, excluding initial cache/hash loading. Model files remain under ignored local data/classifier-benchmark-models. No new fitted models are published by this script.

The logistic extension additionally verifies the original LR validation scores, preserves every previous result and CSV record, locks its selection before test access, and replays both saved LR models exactly on all 164 evaluation images. Its timing is separate from the initial three-method benchmark time above.

## 10. Reproduce

Exact reproduction requires the same private team images, prepared study, valid feature caches and pinned environment. A fresh clone cannot reconstruct private training inputs. From the repository root, choose a new unused output directory:

```bash
.venv/bin/python -m research.classifier_benchmark \
  --study data/reviewed-public/study \
  --output reports/classifier-benchmark-replication
.venv/bin/python -m pytest -q
```

On Windows use `.venv\Scripts\python.exe` in place of `.venv/bin/python`. Output directories cannot be overwritten silently. CPU execution was measured on this Mac; native Windows execution of this benchmark was not performed.

To add only the original selected logistic models to an already completed three-method benchmark, use the same command with `--add-logistic`. This runs only six LR validation replays and two final LR refits. An already completed logistic extension is rejected to prevent accidental reruns.

Base commit: `68e2b6d619a9d7b1e421a2a035ac91e2160a2454`. Manifest SHA-256: `838860d1b4a05330efbd18b91e8f61af60b829176a8d4fb7ae4135b9fcb31851`.

## Files and primary references

- [Frozen supplemental protocol](protocol.json)
- [Full candidate scores](cross-validation.csv) and [selection](selection.json)
- [Anonymized fold audit and matrix fingerprints](fold-audit.json)
- [Aggregate metrics](results.json) and [anonymized predictions](predictions.csv)
- [Preservation and model replay checks](verification.json)
- [Original A/B report](../reviewed-public/REPORT.md)
- [Random Forest documentation](https://scikit-learn.org/1.7/modules/generated/sklearn.ensemble.RandomForestClassifier.html)
- [Gaussian NB documentation](https://scikit-learn.org/1.7/modules/generated/sklearn.naive_bayes.GaussianNB.html)
- [RBF SVM documentation](https://scikit-learn.org/1.7/modules/generated/sklearn.svm.SVC.html)
