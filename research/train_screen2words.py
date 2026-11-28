"""Does Screen2Words help? Train the eight-category model with and without it, on the same splits.

Both runs use one grouped train/validation/test assignment, computed once with all images and
then frozen. The "without" run ignores every Screen2Words keyword-labeled screen, so the only
difference between the two models is the added data. Both are scored on the same test images
with source labels (MASC, Enrico, CORD, flowers). Shopping and social have no source-labeled test
images, so those classes are compared on held-out keyword labels instead (machine-label agreement).

Models go to models/experiments/ (git-ignored) and reports to reports/screen2words/training/,
so the shipped models and published reports are never touched. No Qwen calls, no network.

Run:
    CLASSIFIER_OCR=rapidocr .venv/bin/python -m research.train_screen2words
    CLASSIFIER_OCR=rapidocr .venv/bin/python -m research.train_screen2words --compare-only   # reuse saved runs
"""
import json

from classifier import dataset, splits
from classifier.features import ROOT, OCR_BACKEND, atomic, extract
from classifier.learning import load_model, metrics, train
from classifier import store

MODELS = ROOT/"models"/"experiments"
REPORTS = ROOT/"reports"/"screen2words"/"training"


def keyword_labeled(doc):
    return doc["labels"]["target_provenance"]["content_type"].get("method") == "screen2words_keywords"


def agreement_on_keyword_test(c, model_path):
    """Score a saved model on held-out Screen2Words test screens against their keyword labels."""
    bundle = load_model(model_path)
    head = bundle["tasks"]["content_type"]
    # Split assignments live in the splits table, not in each record's status
    split_of = {r["id"]: r["partition"] for r in c.execute("SELECT id, partition FROM splits")}
    docs = [d for d in dataset.all_docs(c) if split_of.get(d["id"]) == "test_public" and keyword_labeled(d)]
    rows = [extract(dataset.image_path(d).read_bytes(), store.DATA/"features", False, True) for d in docs]
    y = [d["labels"]["content_type"] for d in docs]
    pred = head["model"].predict(head["transform"].transform(rows))
    return metrics(y, pred, sorted(set(y) | set(head["model"].classes_)))


def summarize(audit, agreement):
    ct = audit["tasks"]["content_type"]
    chosen = next(r for r in ct["comparisons"] if r["algorithm"] == ct["selected"]["algorithm"]
                  and r["features"] == ct["selected"]["features"])
    test = ct["tests"]["test_public"]
    def f1_by_class(report):  # skip sklearn's "macro avg" / "weighted avg" rows and absent classes
        return {k: round(v["f1-score"], 3) for k, v in report.items()
                if isinstance(v, dict) and "avg" not in k and v.get("support", 0) > 0}
    per_class, agree_per_class = f1_by_class(test["per_class"]), f1_by_class(agreement["per_class"])
    return dict(
        training_id=audit["training_id"],
        selected=f'{ct["selected"]["algorithm"]} on {ct["selected"]["features"]}',
        train_counts=ct["counts"]["train"],
        validation_macro_f1=round(chosen["validation"]["macro_f1"], 3),
        validation_n=chosen["validation"]["n"],
        test_source_labeled=dict(n=test["n"], accuracy=round(test["accuracy"], 3),
                                 supported_macro_f1=round(test["supported_macro_f1"], 3), f1_per_class=per_class),
        test_keyword_labeled=dict(n=agreement["n"], agreement=round(agreement["accuracy"], 3),
                                  macro_f1=round(agreement["supported_macro_f1"], 3), f1_per_class=agree_per_class),
    )


def train_both(c):
    # 1. With Screen2Words. This run also creates and freezes the split used by both runs.
    with_audit = train(c, MODELS/"with-screen2words", REPORTS/"with-screen2words")
    print("trained with Screen2Words:", with_audit["training_id"], flush=True)

    # 2. Without: the same frozen split, with Screen2Words keyword-labeled screens ignored everywhere.
    original = splits.eligible
    splits.eligible = lambda doc, task, allow_pseudo=False: None if keyword_labeled(doc) else original(doc, task, allow_pseudo)
    try:
        without_audit = train(c, MODELS/"without-screen2words", REPORTS/"without-screen2words")
    finally:
        splits.eligible = original
    print("trained without Screen2Words:", without_audit["training_id"], flush=True)
    splits.prepare(c)  # rewrite data/splits/*.jsonl for the full dataset again
    return with_audit, without_audit


def main(compare_only=False):
    if OCR_BACKEND != "rapidocr":
        raise ValueError("Run with CLASSIFIER_OCR=rapidocr (the features were extracted with RapidOCR).")
    c = dataset.connect()
    if compare_only:  # reuse the two saved trainings
        with_audit, without_audit = (json.loads((REPORTS/name/"results.json").read_text())
                                     for name in ("with-screen2words", "without-screen2words"))
    else:
        with_audit, without_audit = train_both(c)

    result = {
        "note": ("Same frozen grouped split for both runs. Source-labeled test images are identical. Validation "
                 "differs (the with-run also validates on keyword labels), so validation scores are not comparable. "
                 "Keyword-labeled test agreement is against machine labels, not human-checked answers."),
        "with_screen2words": summarize(with_audit, agreement_on_keyword_test(c, MODELS/"with-screen2words/classifier.joblib")),
        "without_screen2words": summarize(without_audit, agreement_on_keyword_test(c, MODELS/"without-screen2words/classifier.joblib")),
    }
    atomic(REPORTS/"comparison.json", (json.dumps(result, indent=2) + "\n").encode())
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    import sys
    main(compare_only="--compare-only" in sys.argv[1:])
