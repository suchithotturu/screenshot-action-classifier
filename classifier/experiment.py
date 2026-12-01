"""Two fixed experiments with team-only model selection and a separate evaluation."""
import csv
import hashlib
import itertools
import json
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from threadpoolctl import threadpool_limits

from .data import load_manifest, save_json
from .features import ROOT, atomic, extract
from .labels import CLASSES
from .learning import DEFAULT_MODEL, FeatureTransformer, classifier, training_weights, save_model, load_model
from .locking import exclusive


def offline(event, args):
    if event in ("socket.connect", "socket.getaddrinfo"):
        raise RuntimeError("Network calls are disabled during training and evaluation.")


def features_for(rows):
    """Check frozen image hashes and obtain local features indexed by image ID."""
    def one(row):
        raw = Path(row["path"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != row["signature"]["sha256"]:
            raise ValueError("Image changed after freezing: " + row["id"])
        values = extract(raw, ROOT / "data/features")
        if values["status"] != "ok":
            raise ValueError("Feature extraction failed: " + row["id"])
        return row["id"], values
    with ThreadPoolExecutor(3) as pool:
        return dict(pool.map(one, rows))


def candidates(protocol):
    """Enumerate the protocol's feature, algorithm, weight, and C combinations."""
    configs = []
    for condition in protocol["feature_conditions"]:
        weights = protocol["text_block_weights"] if condition.startswith("word_") else [1.]
        for weight, algorithm, regularization in itertools.product(
                weights, protocol["algorithms"], protocol["regularization_C"]):
            configs.append(dict(condition=condition, text_weight=weight,
                                algorithm=algorithm, C=regularization))
    return configs


def fit_candidate(rows, features, config):
    """Fit preprocessing and a weighted classifier using only the supplied training rows."""
    transform = FeatureTransformer(config["condition"], config["text_weight"])
    transform.fit([features[r["id"]] for r in rows])
    matrix = transform.transform([features[r["id"]] for r in rows])
    fitted = classifier(config["algorithm"], config["C"])
    with warnings.catch_warnings(), threadpool_limits(2):
        warnings.simplefilter("error", ConvergenceWarning)
        fitted.fit(matrix, [r["label"] for r in rows], sample_weight=training_weights(rows))
    return transform, fitted


def supplement_for(public, validation_groups):
    """Exclude public groups that match the current validation groups."""
    return [r for r in public if r["group"] not in validation_groups]


def train(folder):
    """Select each A/B configuration on three team folds, then refit on development data."""
    folder = Path(folder)
    sys.addaudithook(offline)
    manifest, protocol = load_manifest(folder)
    with (folder / "study.lock").open("a") as lock:
        exclusive(lock, blocking=False)
        if (folder / "selection.json").exists():
            raise ValueError("Selection already exists. Evaluate it or prepare a new study directory.")
        team = [r for r in manifest["rows"] if r["source"] == "team" and r["partition"] == "development"]
        public = [r for r in manifest["rows"] if r["partition"] == "supplement"]
        # Holdout features and targets never enter this phase.
        features = features_for(team + public)
        comparisons, fitted_paths = {}, {}
        for experiment in protocol["experiments"]:
            comparisons[experiment] = []
            for index, config in enumerate(candidates(protocol)):
                scores, dimensions, supplements = [], [], []
                # Both strategies use the same team validation rows. Only B adds
                # eligible public images to the fitting portion of each fold.
                for fold in range(3):
                    valid = [r for r in team if r["fold"] == fold]
                    fitting = [r for r in team if r["fold"] != fold]
                    validation_groups = {r["group"] for r in valid}
                    additions = supplement_for(public, validation_groups) if experiment == "B_team_plus_public" else []
                    fitting += additions
                    if {r["group"] for r in fitting} & validation_groups:
                        raise AssertionError("Training group entered validation.")
                    transform, model = fit_candidate(fitting, features, config)
                    predicted = model.predict(transform.transform([features[r["id"]] for r in valid]))
                    scores.append(float(f1_score([r["label"] for r in valid], predicted,
                                                 labels=CLASSES, average="macro", zero_division=0)))
                    dimensions.append(len(transform.names))
                    supplements.append(len(additions))
                comparisons[experiment].append(dict(
                    config=config, fold_macro_f1=scores, mean=float(np.mean(scores)),
                    std=float(np.std(scores)), mean_columns=float(np.mean(dimensions)),
                    public_rows_by_fold=supplements))
                if (index+1) % 12 == 0:
                    print(experiment, index+1, "configurations evaluated", flush=True)
            # Prefer mean category-balanced F1, then lower fold variability,
            # then fewer columns. Exact ties retain the fixed candidate order.
            winner = max(comparisons[experiment], key=lambda r: (r["mean"], -r["std"], -r["mean_columns"]))
            fitting = team + (public if experiment == "B_team_plus_public" else [])
            transform, model = fit_candidate(fitting, features, winner["config"])
            path = folder / "models" / experiment / "classifier.joblib"
            metadata = dict(experiment=experiment, config=winner["config"],
                            validation_mean_macro_f1=winner["mean"], validation_std=winner["std"],
                            team_training_n=len(team), public_training_n=len(fitting)-len(team),
                            input_columns=len(transform.names), manifest_sha256=manifest["manifest_sha256"],
                            training_sha256=[r["signature"]["sha256"] for r in fitting])
            save_model(path, transform, model, metadata)
            fitted_paths[experiment] = dict(path=str(path), winner=winner, metadata=metadata)
            print(experiment, "selected", winner["config"], winner["mean"], flush=True)
        preferred = max(protocol["experiments"], key=lambda name: (
            fitted_paths[name]["winner"]["mean"], -fitted_paths[name]["winner"]["std"],
            -fitted_paths[name]["winner"]["mean_columns"]))
        # Written before evaluation opens any holdout image or target.
        save_json(folder / "selection.json", dict(
            preferred=preferred, experiments=fitted_paths, comparisons=comparisons,
            manifest_sha256=manifest["manifest_sha256"], qwen_calls=0, network_calls=0))
        return preferred


def metrics(labels, predicted):
    """Report accuracy, category metrics, and both fixed-eight and supported-class F1."""
    return dict(n=len(labels), correct=sum(a == b for a, b in zip(labels, predicted)),
                accuracy=float(accuracy_score(labels, predicted)),
                macro_f1=float(f1_score(labels, predicted, labels=CLASSES, average="macro", zero_division=0)),
                supported_macro_f1=float(f1_score(labels, predicted, labels=sorted(set(labels)), average="macro", zero_division=0)),
                classes=CLASSES, matrix=confusion_matrix(labels, predicted, labels=CLASSES).tolist(),
                per_class=classification_report(labels, predicted, labels=CLASSES, output_dict=True, zero_division=0))


def intervals(labels, predicted):
    """Estimate image-level uncertainty with Wilson accuracy and bootstrap F1 intervals."""
    n = len(labels)
    correct = np.asarray(labels) == np.asarray(predicted)
    p, z = float(correct.mean()), 1.959963984540054
    center = (p+z*z/(2*n))/(1+z*z/n)
    half = z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    rng = np.random.default_rng(513)
    y, pred, values = np.asarray(labels), np.asarray(predicted), []
    for _ in range(2000):
        indices = rng.integers(0, n, n)
        values.append(f1_score(y[indices], pred[indices], labels=CLASSES, average="macro", zero_division=0))
    return dict(accuracy_wilson_95=[center-half, center+half],
                macro_f1_bootstrap_95=np.quantile(values, [.025, .975]).tolist(),
                assumption="Image-level intervals; residual app/contributor clustering is unmeasured.")


def evaluate(folder, publish=False, deployment="validation", reason=""):
    """Score saved A/B models on reserved cohorts and optionally record a deployment."""
    folder = Path(folder)
    if deployment not in ("validation", "A_team_only", "B_team_plus_public"):
        raise ValueError("Unknown deployment choice.")
    if not publish and (deployment != "validation" or reason):
        raise ValueError("Deployment options require --publish.")
    sys.addaudithook(offline)
    manifest, protocol = load_manifest(folder)
    selection = json.loads((folder / "selection.json").read_text())
    if selection["manifest_sha256"] != manifest["manifest_sha256"]:
        raise ValueError("The selected models belong to a different split.")
    test = [r for r in manifest["rows"] if r["source"] == "team" and r["partition"] == "test"]
    public = [r for r in manifest["rows"] if r["source"] != "team" and r["historical_partition"] == "test_public"]
    # Public diagnostics exclude groups present in either model's development training.
    fitting_groups = {r["group"] for r in manifest["rows"] if r["partition"] in ("development", "supplement")}
    public = [r for r in public if r["group"] not in fitting_groups]
    for name, rows in [("team_test", test), ("public_test", public)]:
        expected = protocol.get("evaluation_counts", {}).get(name, len(rows))
        if expected != len(rows):
            raise ValueError("Evaluation membership differs from the frozen protocol.")
    features = features_for(test + public)
    results, outputs = {}, []
    for name, fitted in selection["experiments"].items():
        bundle = load_model(fitted["path"])
        trained = set(bundle["metadata"]["training_sha256"])
        if trained & {r["signature"]["sha256"] for r in test + public}:
            raise AssertionError("A test image entered training.")
        results[name] = {}
        for partition, rows in [("team_test", test), ("public_test", public)]:
            if not rows:
                continue
            matrix = bundle["transform"].transform([features[r["id"]] for r in rows])
            predicted = bundle["model"].predict(matrix).tolist()
            values = metrics([r["label"] for r in rows], predicted)
            if partition == "team_test":
                values["intervals"] = intervals([r["label"] for r in rows], predicted)
            results[name][partition] = values
            for row, guess in zip(rows, predicted):
                outputs.append(dict(experiment=name, partition=partition, id=row["id"],
                                    label=row["label"], prediction=guess, correct=guess == row["label"]))
        reviewed_ids = {r["id"] for r in public if r.get("cohort") == "reviewed_expansion"}
        if reviewed_ids:
            predictions = [r for r in outputs if r["experiment"] == name]
            for cohort, members in [
                ("public_legacy", [r for r in predictions if r["partition"] == "public_test" and r["id"] not in reviewed_ids]),
                ("public_reviewed", [r for r in predictions if r["id"] in reviewed_ids]),
                ("legacy_combined_diagnostic", [r for r in predictions if r["id"] not in reviewed_ids]),
            ]:
                if members:
                    results[name][cohort] = metrics([r["label"] for r in members], [r["prediction"] for r in members])
        print(name, results[name]["team_test"]["correct"], "/", len(test),
              "team test F1", results[name]["team_test"]["macro_f1"], flush=True)
        combined = [row for row in outputs if row["experiment"] == name]
        results[name]["combined_diagnostic"] = metrics(
            [row["label"] for row in combined], [row["prediction"] for row in combined])
        results[name]["combined_diagnostic"]["interpretation"] = protocol.get("combined_interpretation", (
            "Post-hoc pooled summary of team and public holdouts. The source mixture "
            "determines its meaning. Excluded from the original validation selection; "
            "any later deployment override is recorded separately."))
    # Choose the baseline category from development labels before scoring it.
    majority = max(CLASSES, key=lambda label: sum(r["label"] == label for r in manifest["rows"]
                                                if r["partition"] == "development"))
    results["majority_baseline"] = metrics([r["label"] for r in test], [majority]*len(test))
    save_json(folder / "results.json", dict(preferred=selection["preferred"], scores=results,
                                           manifest_sha256=manifest["manifest_sha256"], qwen_calls=0, network_calls=0))
    with (folder / "predictions.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(outputs[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(outputs)
    # Record the deployed choice separately from the validation winner so an
    # explicit application decision remains visible in the experiment record.
    if publish:
        chosen = selection["preferred"] if deployment == "validation" else deployment
        source = Path(selection["experiments"][chosen]["path"])
        target = DEFAULT_MODEL
        atomic(target, source.read_bytes())
        atomic(target.with_suffix(".sha256"), source.with_suffix(".sha256").read_bytes())
        save_json(target.parent / "DEPLOYMENT.json", dict(
            experiment=chosen, validation_selected=selection["preferred"],
            decision_basis="validation_macro_f1" if deployment == "validation" else "explicit_post_evaluation_choice",
            reason=reason, manifest_sha256=manifest["manifest_sha256"],
            model_sha256=hashlib.sha256(source.read_bytes()).hexdigest()))
    return results
