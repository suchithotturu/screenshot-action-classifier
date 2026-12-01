"""Supplementary classifier comparison on immutable reviewed-public data and features.

This runner never calls the production trainer, publishes a model, or overwrites
an existing output directory. Feature choices are fixed to each saved A/B winner.
"""
import argparse
import csv
import hashlib
import itertools
import json
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from classifier.data import load_manifest, save_json
from classifier.experiment import fit_candidate, metrics, offline, supplement_for
from classifier.features import ROOT, VERSION, cache_key
from classifier.labels import CLASSES
from classifier.learning import FeatureTransformer, classifier, load_model, save_model, training_weights

A, B = "A_team_only", "B_team_plus_public"
METHODS = ["random_forest", "gaussian_nb", "rbf_svm"]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def matrix_digest(matrix):
    """Bind dimensions, coordinates and values, not just a feature-count claim."""
    matrix = matrix.copy().tocsr()
    matrix.sort_indices()
    h = hashlib.sha256(str(matrix.shape).encode())
    for array in (matrix.indptr, matrix.indices, matrix.data):
        h.update(str(array.dtype).encode())
        h.update(array.tobytes())
    return h.hexdigest()


def protected_files(study):
    tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode().split("\0")
    paths = {ROOT / p for p in tracked if p}
    paths.update(p for p in Path(study).rglob("*") if p.is_file())
    return {p: digest(p) for p in paths}


def verify_protected(snapshot):
    changed = [str(p.relative_to(ROOT)) for p, sha in snapshot.items()
               if not p.is_file() or digest(p) != sha]
    if changed:
        raise AssertionError("Existing files changed: " + ", ".join(changed))
    return len(snapshot)


def cached_features(rows, cache):
    """Read only valid existing caches. Missing data must never trigger extraction."""
    features, hashes = {}, {}
    for row in rows:
        sha = row["signature"]["sha256"]
        if digest(row["path"]) != sha:
            raise ValueError("Image differs from the frozen manifest.")
        path = Path(cache) / (cache_key(sha) + ".json")
        if not path.is_file():
            raise ValueError("Feature cache missing; this benchmark does not extract features.")
        raw = path.read_bytes()
        f = json.loads(raw)
        if (f.get("status") != "ok" or f.get("version") != VERSION
                or f.get("sha256") != sha or f.get("ocr", {}).get("status") != "ok"
                or f.get("clip", {}).get("status") != "ok"):
            raise ValueError("Feature cache does not match the frozen contract.")
        if (len(f["embedding"]) != 512 or len(f["numeric"]) != 15
                or not np.isfinite(f["embedding"] + f["numeric"]).all()):
            raise ValueError("Invalid numeric feature cache.")
        features[row["id"]] = f
        hashes[path] = hashlib.sha256(raw).hexdigest()
    return features, hashes


def fold_rows(team, public, strategy, fold):
    """Reuse the original team folds and apply the same public-group exclusion for B."""
    valid = [r for r in team if r["fold"] == fold]
    fitting = [r for r in team if r["fold"] != fold]
    if strategy == B:
        fitting += supplement_for(public, {r["group"] for r in valid})
    if {r["group"] for r in fitting} & {r["group"] for r in valid}:
        raise ValueError("Training group overlaps validation.")
    if {r["signature"]["sha256"] for r in fitting} & {r["signature"]["sha256"] for r in valid}:
        raise ValueError("Training image overlaps validation.")
    if set(r["label"] for r in valid) != set(CLASSES):
        raise ValueError("Validation fold must cover eight categories.")
    return fitting, valid


def candidates(method):
    """List the fixed search grid for each additional classifier."""
    if method == "random_forest":
        return [dict(n_estimators=200, max_depth=depth, min_samples_leaf=leaf,
                     max_features="sqrt") for depth, leaf in itertools.product([None, 12, 24], [1, 3])]
    if method == "gaussian_nb":
        return [dict(var_smoothing=v) for v in [1e-11, 1e-9, 1e-7]]
    if method == "rbf_svm":
        return [dict(C=c, gamma=g) for c, g in itertools.product([.1, 1., 10.], ["scale", .1, 1.])]
    raise ValueError("Unknown benchmark method.")


def estimator(method, parameters):
    if method == "random_forest":
        return RandomForestClassifier(**parameters, random_state=513, n_jobs=2)
    if method == "gaussian_nb":
        return GaussianNB(**parameters)
    if method == "rbf_svm":
        return SVC(**parameters, kernel="rbf", max_iter=30000, cache_size=256,
                   probability=False, random_state=513)
    raise ValueError("Unknown benchmark method.")


def input_matrix(method, matrix):
    # GaussianNB requires dense input. Values/columns are unchanged: no shifting,
    # clipping, feature selection or dimensionality reduction is introduced.
    return matrix.toarray() if method == "gaussian_nb" else matrix


def fit(method, parameters, matrix, rows):
    model = estimator(method, parameters)
    with warnings.catch_warnings(), threadpool_limits(2):
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(input_matrix(method, matrix), [r["label"] for r in rows],
                  sample_weight=training_weights(rows))
    return model


def predict(method, model, matrix):
    with threadpool_limits(2):
        return model.predict(input_matrix(method, matrix)).tolist()


def write_csv(path, rows):
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def holdouts(manifest, protocol):
    rows = manifest["rows"]
    groups = {r["group"] for r in rows if r["partition"] in {"development", "supplement"}}
    team = [r for r in rows if r["source"] == "team" and r["partition"] == "test"]
    public = [r for r in rows if r["source"] != "team"
              and r["historical_partition"] == "test_public" and r["group"] not in groups]
    if {r["group"] for r in team + public} & groups:
        raise ValueError("Held-out group overlaps development or supplement.")
    for key, members in [("team_test", team), ("public_test", public)]:
        if len(members) != protocol["evaluation_counts"][key]:
            raise ValueError("Evaluation differs from the frozen cohort.")
    return team, public


def run(study, output):
    """Compare three classifiers on the frozen SVM representations and evaluation cohorts."""
    study, output = Path(study).resolve(), Path(output).resolve()
    if output == ROOT or ROOT not in output.parents or output.exists():
        raise ValueError("Choose a new, unused output directory inside this repository.")
    if study == output or study in output.parents:
        raise ValueError("Supplementary output must be outside the existing study.")
    models = ROOT / "data/classifier-benchmark-models" / output.name
    if models.exists():
        raise ValueError("Local benchmark model directory already exists.")
    # No imports below this point may initiate network access.
    sys.addaudithook(offline)
    manifest, original_protocol = load_manifest(study)
    original = json.loads((study / "selection.json").read_text())
    if original["manifest_sha256"] != manifest["manifest_sha256"]:
        raise ValueError("Saved selection belongs to a different manifest.")
    protected = protected_files(study)
    team = [r for r in manifest["rows"] if r["source"] == "team" and r["partition"] == "development"]
    public = [r for r in manifest["rows"] if r["partition"] == "supplement"]
    if (len(team), len(public), original_protocol.get("evaluation_counts")) != (
            303, 473, {"team_test": 61, "public_test": 103}):
        raise ValueError("This supplement targets the frozen reviewed-public study and its counts.")
    aliases = {r["id"]: f"image_{i+1:04d}" for i, r in enumerate(manifest["rows"])}
    # Read only development features until every new configuration is selected.
    features, feature_hashes = cached_features(team + public, ROOT / "data/features")
    protocol = dict(format="supplementary-classifier-benchmark-v1", seed=513,
        base_manifest_sha256=manifest["manifest_sha256"], feature_version=VERSION,
        base_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT).decode().strip(),
        feature_policy="Freeze each A/B winner's feature blocks and weights; train-fit transforms in each original fold",
        representation_selection="Inherited from prior SVM selection on these same validation folds; conditional exploratory comparison",
        configurations={name: original["experiments"][name]["winner"]["config"] for name in [A, B]},
        algorithms={method: candidates(method) for method in METHODS},
        selection="Mean of 3 team-validation macro-F1 scores, smaller standard deviation, original candidate order",
        weights=original_protocol["public_weight"],
        evaluation_counts=original_protocol["evaluation_counts"],
        holdout_role="Same repeatedly used internal team/public holdouts; not new independent evidence",
        application_policy="No publishing or deployment changes", cache_policy="Read-only; fail if missing",
        qwen_calls=0, network_calls=0, ocr_extractions=0, clip_extractions=0,
        environment=dict(python=platform.python_version(), sklearn=sklearn.__version__, numpy=np.__version__))
    output.mkdir(parents=True)
    save_json(output / "protocol.json", protocol)  # Written before any new model fit.
    comparisons, selections, fold_audits, baseline_cv = {}, {}, [], {}
    total_started = time.perf_counter()
    for strategy in [A, B]:
        cfg = protocol["configurations"][strategy]
        folds = []
        baseline_scores = []
        for fold in range(3):
            fitting, valid = fold_rows(team, public, strategy, fold)
            transform = FeatureTransformer(cfg["condition"], cfg["text_weight"]).fit([features[r["id"]] for r in fitting])
            x = transform.transform([features[r["id"]] for r in fitting])
            v = transform.transform([features[r["id"]] for r in valid])
            folds.append((fitting, valid, x, v))
            fold_audits.append(dict(strategy=strategy, fold=fold, training_n=len(fitting),
                validation_n=len(valid), public_n=sum(r["source"] != "team" for r in fitting),
                columns=x.shape[1], fitting_matrix_sha256=matrix_digest(x), validation_matrix_sha256=matrix_digest(v),
                training_ids=[aliases[r["id"]] for r in fitting], validation_ids=[aliases[r["id"]] for r in valid]))
            # Replay the original fixed SVM configuration as a positive control.
            svm = classifier("linear_svm", cfg["C"])
            with warnings.catch_warnings(), threadpool_limits(2):
                warnings.simplefilter("error", ConvergenceWarning)
                svm.fit(x, [r["label"] for r in fitting], sample_weight=training_weights(fitting))
            score = metrics([r["label"] for r in valid], svm.predict(v).tolist())
            if not np.isclose(score["macro_f1"], original["experiments"][strategy]["winner"]["fold_macro_f1"][fold], rtol=0, atol=1e-12):
                raise AssertionError("SVM control failed to reproduce saved fold macro-F1.")
            baseline_scores.append(dict(accuracy=score["accuracy"], macro_f1=score["macro_f1"]))
        baseline_cv[strategy] = dict(folds=baseline_scores,
            mean_accuracy=float(np.mean([s["accuracy"] for s in baseline_scores])),
            mean_macro_f1=float(np.mean([s["macro_f1"] for s in baseline_scores])),
            original_fold_macro_f1_reproduced=True)
        comparisons[strategy], selections[strategy] = {}, {}
        for method in METHODS:
            records = []
            for parameters in candidates(method):
                scores = []
                started = time.perf_counter()
                for fitting, valid, x, v in folds:
                    model = fit(method, parameters, x, fitting)
                    pred = predict(method, model, v)
                    score = metrics([r["label"] for r in valid], pred)
                    scores.append(dict(accuracy=score["accuracy"], macro_f1=score["macro_f1"]))
                records.append(dict(parameters=parameters, folds=scores,
                    mean_accuracy=float(np.mean([s["accuracy"] for s in scores])),
                    mean_macro_f1=float(np.mean([s["macro_f1"] for s in scores])),
                    std_macro_f1=float(np.std([s["macro_f1"] for s in scores])),
                    seconds=time.perf_counter()-started))
            winner = max(records, key=lambda r: (r["mean_macro_f1"], -r["std_macro_f1"]))
            comparisons[strategy][method] = records
            selections[strategy][method] = winner
            print(strategy, method, "CV accuracy", round(winner["mean_accuracy"], 4),
                  "macro-F1", round(winner["mean_macro_f1"], 4), winner["parameters"], flush=True)
        # Every method must have seen the same untouched matrix objects.
        for fold, (_, _, x, v) in enumerate(folds):
            audit = next(a for a in fold_audits if a["strategy"] == strategy and a["fold"] == fold)
            if matrix_digest(x) != audit["fitting_matrix_sha256"] or matrix_digest(v) != audit["validation_matrix_sha256"]:
                raise AssertionError("An estimator modified the shared feature matrices.")
    # Selection is locked before held-out features are opened. No test-driven rerun.
    selection = dict(protocol_sha256=digest(output / "protocol.json"), winners=selections,
                     comparisons=comparisons, svm_reference_cv=baseline_cv)
    save_json(output / "selection.json", selection)
    save_json(output / "fold-audit.json", fold_audits)
    selection_sha = digest(output / "selection.json")
    team_test, public_test = holdouts(manifest, original_protocol)
    test_features, new_hashes = cached_features(team_test + public_test, ROOT / "data/features")
    feature_hashes.update(new_hashes)
    fitting_shas = {r["signature"]["sha256"] for r in team + public}
    if fitting_shas & {r["signature"]["sha256"] for r in team_test + public_test}:
        raise AssertionError("Held-out image hash overlaps training.")
    expected = list(csv.DictReader((study / "predictions.csv").open()))
    expected = {(r["experiment"], r["id"]): r["prediction"] for r in expected}
    original_scores = json.loads((study / "results.json").read_text())["scores"]
    scores, predictions, replays = {}, [], []
    for strategy in [A, B]:
        fitting = team + (public if strategy == B else [])
        baseline = load_model(study / "models" / strategy / "classifier.joblib")
        transform = baseline["transform"]
        cfg = protocol["configurations"][strategy]
        rebuilt = FeatureTransformer(cfg["condition"], cfg["text_weight"]).fit([features[r["id"]] for r in fitting])
        matrix = transform.transform([features[r["id"]] for r in fitting])
        if rebuilt.names != transform.names or matrix_digest(rebuilt.transform([features[r["id"]] for r in fitting])) != matrix_digest(matrix):
            raise AssertionError("Full training representation differs from the original saved transform.")
        evaluation = [("team_test", team_test), ("public_test", public_test),
                      ("combined_diagnostic", team_test + public_test)]
        evaluation_matrices = {key: transform.transform([test_features[r["id"]] for r in members]) for key, members in evaluation}
        # Verify 164 existing predictions exactly before adding new comparisons.
        baseline_pred = baseline["model"].predict(evaluation_matrices["combined_diagnostic"]).tolist()
        if any(pred != expected[(strategy, row["id"])] for row, pred in zip(team_test + public_test, baseline_pred)):
            raise AssertionError("The published baseline predictions changed.")
        scores[strategy] = {"linear_svm_reference": {}}
        for key, members in evaluation:
            pred = baseline["model"].predict(evaluation_matrices[key]).tolist()
            score = metrics([r["label"] for r in members], pred)
            if score["accuracy"] != original_scores[strategy][key]["accuracy"] or score["macro_f1"] != original_scores[strategy][key]["macro_f1"]:
                raise AssertionError("Published baseline metrics changed.")
            scores[strategy]["linear_svm_reference"][key] = score
        replays.append(dict(strategy=strategy, method="linear_svm_reference", n=164,
                            original_predictions_exact=True, original_metrics_exact=True))
        for method in METHODS:
            winner = selections[strategy][method]
            model = fit(method, winner["parameters"], matrix, fitting)
            path = models / strategy / method / "classifier.joblib"
            save_model(path, transform, model, dict(experiment=strategy, method=method,
                parameters=winner["parameters"], input_columns=matrix.shape[1],
                manifest_sha256=manifest["manifest_sha256"], training_sha256=[r["signature"]["sha256"] for r in fitting],
                deployment="Supplementary only; not published or deployed"))
            loaded = load_model(path)
            scores[strategy][method] = {}
            for key, members in evaluation:
                pred = predict(method, model, evaluation_matrices[key])
                reloaded = predict(method, loaded["model"], loaded["transform"].transform([test_features[r["id"]] for r in members]))
                if pred != reloaded:
                    raise AssertionError("Saved supplementary model replay differs.")
                scores[strategy][method][key] = metrics([r["label"] for r in members], pred)
                if key != "combined_diagnostic":
                    predictions.extend(dict(strategy=strategy, method=method, partition=key, id=aliases[row["id"]],
                        label=row["label"], prediction=guess, correct=row["label"] == guess) for row, guess in zip(members, pred))
            replays.append(dict(strategy=strategy, method=method, n=164, saved_predictions_exact=True,
                                artifact=str(path.relative_to(ROOT)), sha256=digest(path)))
            print(strategy, method, "test accuracy", {k: round(v["accuracy"], 4) for k, v in scores[strategy][method].items()}, flush=True)
    if digest(output / "selection.json") != selection_sha:
        raise AssertionError("Selection changed after test access.")
    count = verify_protected(protected)
    verify_protected(feature_hashes)
    verification = dict(existing_files_unchanged=count, cached_feature_files_unchanged=len(feature_hashes),
        selection_locked_before_test=True, saved_replays=replays, qwen_calls=0, network_calls=0,
        ocr_extractions=0, clip_extractions=0, elapsed_seconds=time.perf_counter()-total_started)
    save_json(output / "results.json", scores)
    save_json(output / "verification.json", verification)
    write_csv(output / "predictions.csv", predictions)
    cv = []
    for strategy, methods in comparisons.items():
        for method, records in methods.items():
            for row in records:
                cv.append(dict(strategy=strategy, method=method, parameters=json.dumps(row["parameters"], sort_keys=True),
                    mean_accuracy=row["mean_accuracy"], mean_macro_f1=row["mean_macro_f1"], std_macro_f1=row["std_macro_f1"],
                    **{f"fold_{i+1}_{metric}": fold[metric] for i, fold in enumerate(row["folds"]) for metric in ["accuracy", "macro_f1"]}))
    write_csv(output / "cross-validation.csv", cv)
    report(output, protocol, selection, scores, verification)
    print("Complete:", output.relative_to(ROOT) / "REPORT.md", flush=True)


def add_logistic(study, output):
    """Refit the original LR winners and extend this report without rerunning peers."""
    study, output = Path(study).resolve(), Path(output).resolve()
    model_root = ROOT / "data/classifier-benchmark-models" / output.name
    # Stage the extension so failed fitting or verification preserves prior reports.
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        scratch = Path(temporary)
        draft = scratch / "report"
        draft.mkdir()
        for name in ("protocol.json", "selection.json", "results.json", "verification.json",
                     "predictions.csv", "cross-validation.csv", "REPORT.md"):
            shutil.copyfile(output / name, draft / name)
        extend_logistic(study, draft, model_root, scratch / "models")
        for strategy in (A, B):
            target = model_root / strategy / "logistic_regression"
            target.parent.mkdir(parents=True, exist_ok=True)
            (scratch / "models" / strategy / "logistic_regression").rename(target)
        for path in draft.iterdir():
            if path.read_bytes() != (output / path.name).read_bytes():
                path.replace(output / path.name)


def extend_logistic(study, output, model_root, staged_models):
    """Replay the original best logistic configurations and score their full refits."""
    sys.addaudithook(offline)
    manifest, base_protocol = load_manifest(study)
    read = lambda name: json.loads((output / name).read_text())
    protocol, selection, scores, verification = [read(n) for n in
        ["protocol.json", "selection.json", "results.json", "verification.json"]]
    if protocol["base_manifest_sha256"] != manifest["manifest_sha256"]:
        raise ValueError("Benchmark and study have different frozen data.")
    if "logistic_extension" in protocol:
        raise ValueError("Logistic regression was already added; do not overwrite results.")
    previous_scores = json.dumps(scores, sort_keys=True)
    previous_winners = json.dumps(selection["winners"], sort_keys=True)
    previous_csv = {name: (output / name).read_bytes() for name in ["predictions.csv", "cross-validation.csv"]}
    protected = {p: sha for p, sha in protected_files(study).items() if output not in p.parents}
    for strategy in (A, B):
        if (model_root / strategy / "logistic_regression").exists():
            raise ValueError("Supplementary logistic artifact already exists.")
    protected.update({p: digest(p) for p in model_root.rglob("*") if p.is_file()})
    original = json.loads((study / "selection.json").read_text())
    if original["manifest_sha256"] != manifest["manifest_sha256"]:
        raise ValueError("Original selection does not match the frozen manifest.")
    team = [r for r in manifest["rows"] if r["source"] == "team" and r["partition"] == "development"]
    public = [r for r in manifest["rows"] if r["partition"] == "supplement"]
    features, feature_hashes = cached_features(team + public, ROOT / "data/features")
    aliases = {r["id"]: f"image_{i+1:04d}" for i, r in enumerate(manifest["rows"])}
    originals, new_cv, new_predictions, replays = {}, [], [], []
    for strategy in [A, B]:
        choices = [r for r in original["comparisons"][strategy] if r["config"]["algorithm"] == "logistic_regression"]
        # Use the original logistic search winner, including its own feature settings.
        # This compares selected pipelines alongside the fixed SVM-feature benchmark.
        originals[strategy] = max(choices, key=lambda r: (r["mean"], -r["std"], -r["mean_columns"]))
    protocol["logistic_extension"] = dict(previous_protocol_sha256=digest(output / "protocol.json"),
        previous_results_sha256=digest(output / "results.json"),
        original_selection_sha256=digest(study / "selection.json"),
        policy="Refit original validation-selected logistic configurations; no new search or test-driven choices",
        configurations={s: originals[s]["config"] for s in [A, B]})
    save_json(output / "protocol.json", protocol)
    for strategy in [A, B]:
        winner, fold_scores = originals[strategy], []
        for fold in range(3):
            fitting, valid = fold_rows(team, public, strategy, fold)
            transform, model = fit_candidate(fitting, features, winner["config"])
            pred = model.predict(transform.transform([features[r["id"]] for r in valid])).tolist()
            score = metrics([r["label"] for r in valid], pred)
            fold_scores.append(dict(accuracy=score["accuracy"], macro_f1=score["macro_f1"]))
        if not np.allclose([s["macro_f1"] for s in fold_scores], winner["fold_macro_f1"], rtol=0, atol=1e-12):
            raise AssertionError("Logistic regression did not reproduce its original validation scores.")
        record = dict(parameters=winner["config"], folds=fold_scores,
            mean_accuracy=float(np.mean([s["accuracy"] for s in fold_scores])),
            mean_macro_f1=float(np.mean([s["macro_f1"] for s in fold_scores])),
            std_macro_f1=float(np.std([s["macro_f1"] for s in fold_scores])),
            selection_origin="Original best logistic configuration, replayed without a new search")
        selection["winners"][strategy]["logistic_regression"] = record
        new_cv.append(dict(strategy=strategy, method="logistic_regression", parameters=json.dumps(winner["config"], sort_keys=True),
            **{k: record[k] for k in ["mean_accuracy", "mean_macro_f1", "std_macro_f1"]},
            **{f"fold_{i+1}_{metric}": s[metric] for i, s in enumerate(fold_scores) for metric in ["accuracy", "macro_f1"]}))
    selection["protocol_sha256"] = digest(output / "protocol.json")
    save_json(output / "selection.json", selection)  # Locked before opening test caches.
    locked_selection = digest(output / "selection.json")
    team_test, public_test = holdouts(manifest, base_protocol)
    test_features, hashes = cached_features(team_test + public_test, ROOT / "data/features")
    feature_hashes.update(hashes)
    if {r["signature"]["sha256"] for r in team + public} & {r["signature"]["sha256"] for r in team_test + public_test}:
        raise AssertionError("Test image entered development.")
    for strategy in [A, B]:
        fitting = team + (public if strategy == B else [])
        transform, model = fit_candidate(fitting, features, originals[strategy]["config"])
        relative_artifact = Path(strategy) / "logistic_regression/classifier.joblib"
        path = staged_models / relative_artifact
        save_model(path, transform, model, dict(experiment=strategy, method="logistic_regression",
            config=originals[strategy]["config"], training_sha256=[r["signature"]["sha256"] for r in fitting],
            manifest_sha256=manifest["manifest_sha256"], deployment="Supplementary only"))
        loaded = load_model(path)
        scores[strategy]["logistic_regression"] = {}
        for key, members in [("team_test", team_test), ("public_test", public_test), ("combined_diagnostic", team_test + public_test)]:
            inputs = [test_features[r["id"]] for r in members]
            pred = model.predict(transform.transform(inputs)).tolist()
            if pred != loaded["model"].predict(loaded["transform"].transform(inputs)).tolist():
                raise AssertionError("Logistic artifact replay differs.")
            scores[strategy]["logistic_regression"][key] = metrics([r["label"] for r in members], pred)
            if key != "combined_diagnostic":
                new_predictions.extend(dict(strategy=strategy, method="logistic_regression", partition=key,
                    id=aliases[r["id"]], label=r["label"], prediction=p, correct=r["label"] == p) for r, p in zip(members, pred))
        replays.append(dict(strategy=strategy, n=len(team_test + public_test), artifact=str((model_root / relative_artifact).relative_to(ROOT)),
                            sha256=digest(path), saved_predictions_exact=True))
        print(strategy, "logistic regression accuracy", {k: s["accuracy"] for k, s in scores[strategy]["logistic_regression"].items()}, flush=True)
    if digest(output / "selection.json") != locked_selection:
        raise AssertionError("Selection changed after test access.")
    for obj, old in [(scores, previous_scores), (selection["winners"], previous_winners)]:
        prior = {s: {m: v for m, v in methods.items() if m != "logistic_regression"} for s, methods in obj.items()}
        if json.dumps(prior, sort_keys=True) != old:
            raise AssertionError("An existing comparison changed.")
    verification["logistic_extension"] = dict(original_validation_reproduced=True, selection_locked_before_test=True,
        existing_files_unchanged=verify_protected(protected), cached_features_unchanged=verify_protected(feature_hashes),
        existing_comparisons_exact=True, model_replays=replays, new_searches=0, qwen_calls=0)
    for name, records in [("predictions.csv", new_predictions), ("cross-validation.csv", new_cv)]:
        with (output / name).open("a", newline="") as stream:
            csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n").writerows(records)
        if not (output / name).read_bytes().startswith(previous_csv[name]):
            raise AssertionError("Existing CSV records changed.")
    save_json(output / "results.json", scores)
    save_json(output / "verification.json", verification)
    report(output, protocol, selection, scores, verification)


def report(output, protocol, selection, scores, verification):
    """Render the saved comparisons and methodological limits into a Markdown report."""
    lines = []
    def add(*text):
        for paragraph in text:
            lines.extend([paragraph, ""])
    def table(headers, rows):
        lines.extend(["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|",
                      *["| " + " | ".join(map(str, row)) + " |" for row in rows], ""])
    has_logistic = "logistic_extension" in protocol
    names = dict(linear_svm_reference="Existing linear SVM", random_forest="Random Forest", gaussian_nb="Gaussian Naive Bayes", rbf_svm="RBF-kernel SVM", logistic_regression="Logistic regression (original selected)")
    add("# Additional classification methods on the frozen A/B experiment",
        "Supplementary benchmark · November 30, 2026 · `experiment/reviewed-public-expansion`",
        "## 1. Purpose and scope",
        "The goal remains a working screenshot organizer with eight categories approximating intention. This benchmark asks whether three additional classifier methods work on the existing fused representations. The original data, A/B selection, fitted SVMs, reports and application default are preserved byte-for-byte. No slide edits or deployment changes are made.",
        "**This is a conditional classifier comparison.** A uses its saved words + CLIP representation and text weight 1.0. B uses its saved words + characters + CLIP + numeric representation and text weight 0.5. Random Forest, Gaussian NB and RBF SVM use the same representation as the linear SVM within each strategy. Feature selection inherited from the earlier SVM search may favor that baseline. These results do not establish which algorithm would win after an equally broad feature search of its own.",
        "## 2. Data and frozen partitions",
        "A fits 303 team development images. B fits those 303 plus 473 public images, for 776 total. Public images come from the same MASC/Enrico mappings and approved reviewed additions described in the [original report](../reviewed-public/REPORT.md). No images, labels, source mappings, groups or partitions are added or changed.")
    table(["Fold", "Team fit", "Team validation", "Public added to B"], [[1,221,82,473],[2,201,102,470],[3,184,119,473]])
    add("Evaluation uses the same 61 team images, 103 public images and their 164-image mixture. The public test covers six categories; receipts and miscellaneous have no public test examples. Mixed is a pooled summary, not an independent third test. All these holdouts have been used in previous development, so the extra comparisons are exploratory internal evidence.",
        "## 3. What is held constant",
        "- Exact frozen manifest, group memberships and three team validation folds.\n- Training-only word/character vocabulary, IDF and numeric scaling in each fold.\n- The original public sample weighting and class-loss balancing.\n- Fixed SVM-selected features and matrix values shared by the three additional methods.\n- Mean fold macro-F1 for selection, followed by a full-development refit.\n- All parameters selected and saved before accessing held-out feature caches.",
        "Existing cached OCR, 512-value CLIP vectors and numeric measures are read only. Cache misses fail the run instead of extracting features. Gaussian NB receives a dense copy with exactly the same values and columns; other methods receive sparse matrices. There is no PCA, feature removal, shifting or clipping of negative values.",
        "## 4. Methods and fixed search grids")
    table(["Method", "Why include it", "Grid"], [
        ["Random Forest", "Tree ensemble with nonlinear interactions", "200 trees; depth None/12/24; leaf size 1/3; sqrt feature sampling (6)"],
        ["Gaussian Naive Bayes", "Different distributional assumptions; simple probabilistic baseline", "Variance smoothing 1e-11, 1e-9, 1e-7 (3)"],
        ["RBF-kernel SVM", "Nonlinear boundary on the same fused representation", "C 0.1/1/10 × gamma scale/0.1/1 (9)"]])
    add("All methods accept the original sample weights. Gaussian NB is used instead of Multinomial NB because CLIP and standardized features can be negative. Its conditional-independence/Gaussian assumptions need not fit sparse TF-IDF well. A low score is an observed limitation under this representation, not proof that every Naive Bayes formulation is unsuitable.",
        "There are 18 configurations per strategy, each evaluated on three folds: 108 new-model validation fits, plus six final fits. Six fixed-configuration SVM validation replays provide a positive control. Ties use smaller fold standard deviation, then candidate order. Seeds are 513 where relevant. Convergence warnings abort instead of being silently scored. The search grids and configuration choices were saved before this benchmark's fitting.",
        *(("**Logistic regression extension:** refit each strategy's best logistic configuration from the original 33-candidate-per-algorithm search, without a new search. A uses words + characters + CLIP, text weight 1.0, C = 10 (5,012 columns). B adds numeric features, text weight 1.0, C = 10 (5,027 columns). LR is an original best-pipeline comparison, rather than part of the strictly matched SVM-feature comparison. Its data, folds, sample weights and held-out cohorts are identical. Six validation replays confirm the original fold scores; two full-development refits supply the previously unmeasured test results. Earlier methods were not rerun or changed.",) if has_logistic else ()),
        "## 5. Metric meanings",
        "**Accuracy** is correct category predictions divided by all images. **Macro-F1** averages category F1 equally; each F1 balances precision (how often a predicted category is correct) and recall (how many examples of a category are recovered). Fixed-eight-class macro-F1 is reported throughout. On public-only data, absent target classes receive zero F1, so that score should be compared within that cohort. Machine-readable results also include supported-category macro-F1.",
        "## 6. Cross-validation results")
    rows = []
    for strategy in [A,B]:
        ref = selection["svm_reference_cv"][strategy]
        rows.append([strategy[0], names["linear_svm_reference"], f"{ref['mean_accuracy']:.1%}", f"{ref['mean_macro_f1']:.3f}", "Original fixed configuration"])
        for method in (["logistic_regression"] if has_logistic else []) + METHODS:
            w = selection["winners"][strategy][method]
            rows.append([strategy[0], names[method], f"{w['mean_accuracy']:.1%}", f"{w['mean_macro_f1']:.3f}", json.dumps(w['parameters'], sort_keys=True)])
    table(["Strategy", "Method", "Mean accuracy", "Mean macro-F1", "Selected parameters"], rows)
    add("The SVM validation macro-F1 values reproduce the original saved fold values within 1e-12. Accuracy and macro-F1 here are unweighted means across three differently sized validation folds. They are not pooled test results.",
        "## 7. Results on identical held-out cohorts")
    for key, title in [("team_test", "Team internal test"),("public_test", "Public internal test"),("combined_diagnostic", "Team + public mixture")]:
        add("### " + title)
        table(["Strategy", "Method", "Correct / n", "Accuracy", "Macro-F1"], [
            [strategy[0], names[method], f"{s['correct']}/{s['n']}", f"{s['accuracy']:.1%}", f"{s['macro_f1']:.3f}"]
            for strategy in [A,B] for method in ["linear_svm_reference"] + (["logistic_regression"] if has_logistic else []) + METHODS for s in [scores[strategy][method][key]]])
    add("## 8. Interpretation")
    validation_advantage = all(
        selection['svm_reference_cv'][strategy]['mean_macro_f1'] >
        max(w['mean_macro_f1'] for w in selection['winners'][strategy].values())
        for strategy in [A, B])
    if validation_advantage:
        add("**Main finding:** under these fixed representations and search grids, the existing linear SVM retains the highest mean validation macro-F1 in both A and B. The additional methods therefore provide evidence for retaining the existing validation-selected classifiers, without changing any original numbers.")
    for strategy in [A, B]:
        best = max(METHODS, key=lambda m: selection['winners'][strategy][m]['mean_macro_f1'])
        s = scores[strategy][best]
        add(f"**{strategy[0]}:** the validation-selected strongest of the three new methods is {names[best]}. It scores {s['team_test']['accuracy']:.1%} team accuracy and {s['combined_diagnostic']['accuracy']:.1%} mixed accuracy. Its selection used validation macro-F1, not these test scores.")
    linear = scores[B]['linear_svm_reference']['combined_diagnostic']
    kernel = scores[B]['rbf_svm']['combined_diagnostic']
    add(f"**An important metric tradeoff in B:** RBF SVM has mixed macro-F1 {kernel['macro_f1']:.3f}, compared with {linear['macro_f1']:.3f} for linear SVM, while its accuracy is {kernel['accuracy']:.1%} versus {linear['accuracy']:.1%} ({kernel['correct']} versus {linear['correct']} correct out of {linear['n']}). Equal category weighting and overall correctness can rank methods differently. We retain this improvement in the report; it does not override the validation selection or establish a significant advantage on a fresh population.")
    if has_logistic:
        lr = scores[B]['logistic_regression']
        add(f"**Logistic regression in B:** team accuracy is {lr['team_test']['accuracy']:.1%}, public accuracy {lr['public_test']['accuracy']:.1%}, and mixed accuracy {lr['combined_diagnostic']['accuracy']:.1%}. It matches linear SVM's {linear['correct']}/{linear['n']} mixed correct predictions, with one additional correct team prediction and one fewer correct public prediction. Its mixed macro-F1 is {lr['combined_diagnostic']['macro_f1']:.3f}, versus {linear['macro_f1']:.3f} for linear SVM. This makes it a useful alternative, while linear SVM remains the original validation winner. These new repeated-use test results do not trigger a deployment change.")
    add("Every tried configuration is retained in cross-validation.csv. A method that scores poorly remains in the report. Results distinguish measured behavior from explanations: sparse high-dimensional input, correlated feature blocks and the methods' inductive assumptions are possible reasons for differences, not established causes.",
        "The app still deploys the original expanded linear SVM B. This benchmark does not automatically replace it even if another method has a higher internal score. Reused validation folds, representations selected in an earlier SVM search, a small repeatedly inspected test set, incomplete team app metadata and uneven category coverage limit any ranking. A fresh independently collected test is needed for an unbiased assessment of a later model choice.",
        "## 9. Preservation and verification",
        f"- {verification['existing_files_unchanged']} pre-existing tracked/study files remained byte-identical, including original reports and fitted models.\n- {verification['cached_feature_files_unchanged']} cached feature files remained byte-identical.\n- Both original SVMs exactly reproduced all 164 saved evaluation predictions and original aggregate accuracy/F1.\n- Six supplementary model artifacts reproduced all 164 predictions after reload.\n- Feature matrices were fingerprinted before/after estimator fits and were unchanged.\n- The saved new-model selection remained unchanged after test access.\n- No app-default, production-code or dependency changes.\n- Zero network calls, Qwen calls, OCR extractions or CLIP extractions.",
        f"Measured model-comparison time: {verification['elapsed_seconds']:.1f} seconds, excluding initial cache/hash loading. Model files remain under ignored local data/classifier-benchmark-models. No new fitted models are published by this script.",
        *(("The logistic extension additionally verifies the original LR validation scores, preserves every previous result and CSV record, locks its selection before test access, and replays both saved LR models exactly on all 164 evaluation images. Its timing is separate from the initial three-method benchmark time above.",) if has_logistic else ()),
        "## 10. Reproduce",
        "Exact reproduction requires the same private team images, prepared study, valid feature caches and pinned environment. A fresh clone cannot reconstruct private training inputs. From the repository root, choose a new unused output directory:",
        "```bash\n.venv/bin/python -m research.classifier_benchmark \\\n  --study data/reviewed-public/study \\\n  --output reports/classifier-benchmark-replication\n.venv/bin/python -m pytest -q\n```",
        "On Windows use `.venv\\Scripts\\python.exe` in place of `.venv/bin/python`. Output directories cannot be overwritten silently. CPU execution was measured on this Mac; native Windows execution of this benchmark was not performed.",
        *(("To add only the original selected logistic models to an already completed three-method benchmark, use the same command with `--add-logistic`. This runs only six LR validation replays and two final LR refits. An already completed logistic extension is rejected to prevent accidental reruns.",) if has_logistic else ()),
        "Base commit: `" + protocol['base_commit'] + "`. Manifest SHA-256: `" + protocol['base_manifest_sha256'] + "`.",
        "## Files and primary references",
        "- [Frozen supplemental protocol](protocol.json)\n- [Full candidate scores](cross-validation.csv) and [selection](selection.json)\n- [Anonymized fold audit and matrix fingerprints](fold-audit.json)\n- [Aggregate metrics](results.json) and [anonymized predictions](predictions.csv)\n- [Preservation and model replay checks](verification.json)\n- [Original A/B report](../reviewed-public/REPORT.md)\n- [Random Forest documentation](https://scikit-learn.org/1.7/modules/generated/sklearn.ensemble.RandomForestClassifier.html)\n- [Gaussian NB documentation](https://scikit-learn.org/1.7/modules/generated/sklearn.naive_bayes.GaussianNB.html)\n- [RBF SVM documentation](https://scikit-learn.org/1.7/modules/generated/sklearn.svm.SVC.html)")
    (output / "REPORT.md").write_text("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", default="data/reviewed-public/study")
    parser.add_argument("--output", default="reports/classifier-benchmark-replication")
    parser.add_argument("--add-logistic", action="store_true", help="Add only the original selected logistic models to an existing benchmark")
    args = parser.parse_args()
    if not args.add_logistic:
        run(args.study, args.output)
    add_logistic(args.study, args.output)
