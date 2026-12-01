import hashlib

import numpy as np
import pytest
from scipy import sparse

from classifier.labels import CLASSES
from research import classifier_benchmark as benchmark


def test_benchmark_rejects_related_team_images_across_validation():
    team = [dict(id=f"{label}-{fold}", label=label, source="team", fold=fold,
                 group=f"group-{label}-{fold}", signature={"sha256": f"hash-{label}-{fold}"})
            for label in CLASSES for fold in range(3)]
    team[1]["group"] = team[0]["group"]
    with pytest.raises(ValueError, match="group overlaps validation"):
        benchmark.fold_rows(team, [], benchmark.A, 0)


def test_benchmark_refuses_cache_miss_instead_of_extracting(tmp_path):
    image = tmp_path / "image.png"
    image.write_bytes(b"cache-only test")
    row = dict(id="one", path=str(image),
               signature={"sha256": hashlib.sha256(image.read_bytes()).hexdigest()})
    with pytest.raises(ValueError, match="does not extract features"):
        benchmark.cached_features([row], tmp_path / "missing-cache")


@pytest.mark.parametrize("method", benchmark.METHODS)
def test_additional_methods_accept_signed_fused_features_and_roundtrip(tmp_path, method):
    # Signed continuous coordinates alongside sparse columns, with all 8 targets.
    from classifier.learning import FeatureTransformer, load_model, save_model
    features = [dict(ocr={"text": label}, numeric=[0.] * 15,
                     embedding=(np.eye(512)[i] * 2 - .05).tolist())
                for i, label in enumerate(CLASSES) for _ in range(2)]
    rows = [dict(label=label, source="team") for label in CLASSES for _ in range(2)]
    transform = FeatureTransformer("word_clip").fit(features)
    matrix = transform.transform(features)
    original = benchmark.matrix_digest(matrix)
    parameters = benchmark.candidates(method)[0]
    model = benchmark.fit(method, parameters, matrix, rows)
    pred = benchmark.predict(method, model, matrix)
    assert len(pred) == len(rows)
    assert set(pred) == set(CLASSES)
    assert benchmark.matrix_digest(matrix) == original
    path = tmp_path / "classifier.joblib"
    save_model(path, transform, model, {"supplementary": True})
    restored = load_model(path)
    assert benchmark.predict(method, restored["model"], restored["transform"].transform(features)) == pred


def test_gaussian_dense_copy_preserves_negative_values_and_columns():
    original = sparse.csr_matrix([[0., -.4, .1], [2., 0., -.7]])
    dense = benchmark.input_matrix("gaussian_nb", original)
    np.testing.assert_array_equal(dense, original.toarray())
    dense[0, 1] = 99.
    assert original[0, 1] == -.4


def test_failed_logistic_extension_preserves_completed_benchmark(tmp_path, monkeypatch):
    output = tmp_path / "comparison"
    output.mkdir()
    originals = {name: name.encode() for name in (
        "protocol.json", "selection.json", "results.json", "verification.json",
        "predictions.csv", "cross-validation.csv", "REPORT.md")}
    for name, content in originals.items():
        (output / name).write_bytes(content)

    def fail_during_fit(study, draft, model_root, staged_models):
        (draft / "protocol.json").write_text("extended protocol")
        raise ValueError("failed verification")

    monkeypatch.setattr(benchmark, "extend_logistic", fail_during_fit)
    with pytest.raises(ValueError, match="failed verification"):
        benchmark.add_logistic(tmp_path / "study", output)
    assert {p.name: p.read_bytes() for p in output.iterdir()} == originals
