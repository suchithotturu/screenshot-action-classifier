"""Train-only feature transforms and the two supervised classifiers."""
import hashlib
import io
from pathlib import Path

import joblib
import numpy as np
import sklearn
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.svm import LinearSVC

from .features import ROOT, VERSION, NUMERIC, atomic
from .labels import CLASSES

DEFAULT_MODEL = ROOT / "models/classifier.joblib"


class FeatureTransformer:
    """Learn text vocabularies and scaling on fitting rows, then assemble feature blocks."""
    def __init__(self, condition, text_weight=1.):
        self.condition = condition
        self.text_weight = text_weight
        self.words = None
        self.characters = None
        self.numeric = None
        self.names = []

    # Each fold supplies its own fitting rows so vocabulary, IDF, and scaling
    # cannot learn from the validation or test images.
    def fit(self, rows):
        texts = [row["ocr"]["text"] for row in rows]
        if self.condition != "clip":
            self.words = TfidfVectorizer(ngram_range=(1, 2), max_features=3000,
                                        min_df=2, sublinear_tf=True)
            try:
                self.words.fit(texts)
                self.names.extend("word:" + name for name in self.words.get_feature_names_out())
            except ValueError as error:
                if "empty vocabulary" not in str(error) and "no terms remain" not in str(error).lower():
                    raise
                self.words = None
                self.names.append("empty_word_vocabulary")
        if "char" in self.condition:
            self.characters = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                             max_features=1500, min_df=2, sublinear_tf=True)
            try:
                self.characters.fit(texts)
                self.names.extend("char:" + name for name in self.characters.get_feature_names_out())
            except ValueError as error:
                if "empty vocabulary" not in str(error) and "no terms remain" not in str(error).lower():
                    raise
                self.characters = None
        if "clip" in self.condition:
            self.names.extend("clip_" + str(i) for i in range(512))
        if "numeric" in self.condition:
            self.numeric = StandardScaler().fit([row["numeric"] for row in rows])
            self.names.extend(NUMERIC)
        return self

    # Reuse the learned columns for every prediction. Block weights control
    # the relative contribution of text, CLIP, and numeric measurements.
    def transform(self, rows):
        parts = []
        if self.condition != "clip":
            words = (self.words.transform([r["ocr"]["text"] for r in rows])
                     if self.words is not None else sparse.csr_matrix((len(rows), 1)))
            parts.append(words * self.text_weight)
        if self.characters is not None:
            parts.append(self.characters.transform([r["ocr"]["text"] for r in rows]) * self.text_weight * .5)
        if "clip" in self.condition:
            parts.append(sparse.csr_matrix([r["embedding"] for r in rows]))
        if self.numeric is not None:
            values = normalize(self.numeric.transform([r["numeric"] for r in rows]), norm="l2")
            parts.append(sparse.csr_matrix(values * .25))
        return sparse.hstack(parts, format="csr")


def classifier(algorithm, regularization):
    """Construct the supervised classifier with a fixed seed and the requested C."""
    if algorithm == "logistic_regression":
        return LogisticRegression(C=regularization, max_iter=2000, random_state=513)
    if algorithm == "linear_svm":
        return LinearSVC(C=regularization, dual="auto", max_iter=30000, random_state=513)
    raise ValueError("Unknown classifier: " + algorithm)


def training_weights(rows):
    """Balance class loss and keep total weight equal to the team fitting count."""
    labels = np.asarray([r["label"] for r in rows])
    team = np.asarray([r["source"] == "team" for r in rows])
    count = int(team.sum())
    if count == 0 or set(labels[team]) != set(CLASSES):
        raise ValueError("Training requires all eight team categories.")
    base = np.ones(len(rows))
    # Set public loss mass to half the team mass before class balancing.
    if (~team).any():
        base[~team] = .5 * count / int((~team).sum())
    # Each class receives equal effective mass. Both experiments retain the
    # same total loss weight, making C comparable despite supplemental images.
    weights = np.zeros(len(rows))
    for label in CLASSES:
        selected = labels == label
        weights[selected] = base[selected] * count / (len(CLASSES) * base[selected].sum())
    return weights


def save_model(path, transform, model, metadata):
    """Bundle the fitted transform and classifier with metadata and a checksum."""
    artifact = dict(format="team-first-v1", feature_version=VERSION,
                    sklearn=sklearn.__version__, transform=transform, model=model, metadata=metadata)
    buffer = io.BytesIO()
    joblib.dump(artifact, buffer, compress=3)
    raw = buffer.getvalue()
    atomic(path, raw)
    atomic(Path(path).with_suffix(".sha256"), (hashlib.sha256(raw).hexdigest() + "\n").encode())
    return artifact


def load_model(path=None):
    """Check artifact integrity, software compatibility, and the eight output classes."""
    path = Path(path or DEFAULT_MODEL)
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != path.with_suffix(".sha256").read_text().strip():
        raise ValueError("Classifier checksum mismatch.")
    bundle = joblib.load(io.BytesIO(raw))
    if bundle.get("format") != "team-first-v1" or bundle.get("feature_version") != VERSION:
        raise ValueError("Incompatible fitted classifier. Use this branch's setup and model.")
    if bundle.get("sklearn") != sklearn.__version__:
        raise ValueError("Install this branch's pinned scikit-learn version.")
    if list(bundle["model"].classes_) != CLASSES:
        raise ValueError("The fitted classifier must cover all eight categories.")
    return bundle
