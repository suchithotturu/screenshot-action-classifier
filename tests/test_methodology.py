import json

import numpy as np
import pytest
from PIL import Image

from classifier import data, features, learning
from classifier.labels import CLASSES


def row(label, index, **extra):
    return dict(id=f"{label}-{index}", label=label, source="team",
                group=f"{label}-{index}", previously_seen=index == 0, **extra)


def test_split_keeps_prior_exposure_and_groups_out_of_holdout():
    rows = [row(label, index) for label in CLASSES for index in range(12)]
    rows.append(dict(rows[0], id="related", previously_seen=False))
    data.partition_team(rows)
    test = [r for r in rows if r["partition"] == "test"]
    dev = [r for r in rows if r["partition"] == "development"]
    assert not {r["group"] for r in test} & {r["group"] for r in dev}
    assert not any(r["previously_seen"] for r in test)
    assert set(r["label"] for r in test) == set(CLASSES)
    for fold in range(3):
        assert not {r["group"] for r in dev if r["fold"] == fold} & {
            r["group"] for r in dev if r["fold"] != fold}


def test_tfidf_and_scaling_do_not_learn_validation_text():
    train = [dict(ocr={"text": "training training common"}, numeric=[0.]*15, embedding=[1.]+[0.]*511),
             dict(ocr={"text": "training common"}, numeric=[2.]*15, embedding=[1.]+[0.]*511)]
    transform = learning.FeatureTransformer("word_char_clip_numeric").fit(train)
    vocabulary = dict(transform.words.vocabulary_)
    means = transform.numeric.mean_.copy()
    unseen = dict(ocr={"text": "secretvalidationtoken"}, numeric=[1000.]*15, embedding=[1.]+[0.]*511)
    matrix = transform.transform([unseen])
    assert "secretvalidationtoken" not in transform.words.vocabulary_
    assert vocabulary == transform.words.vocabulary_
    np.testing.assert_array_equal(means, transform.numeric.mean_)
    assert matrix.shape[1] == len(transform.names)
    numeric = matrix.toarray()[0, -15:]
    assert np.linalg.norm(numeric) == pytest.approx(.25)


def test_public_weights_preserve_total_loss_and_class_balance():
    team = [row(label, i) for label in CLASSES for i in range(3)]
    public = [dict(id=str(i), label="chat", source="masc") for i in range(60)]
    combined = team + public
    weights = learning.training_weights(combined)
    assert weights.sum() == pytest.approx(len(team))
    for label in CLASSES:
        assert sum(w for r, w in zip(combined, weights) if r["label"] == label) == pytest.approx(3.)


def test_manifest_mutation_is_detected(tmp_path):
    manifest = dict(feature_version=features.VERSION, seed=513, rows=[])
    import hashlib
    digest = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    data.save_json(tmp_path/"manifest.json", dict(manifest, manifest_sha256=digest))
    data.save_json(tmp_path/"protocol.json", {"manifest_sha256": digest})
    data.load_manifest(tmp_path)
    data.save_json(tmp_path/"manifest.json", dict(manifest, seed=999, manifest_sha256=digest))
    with pytest.raises(ValueError, match="changed"):
        data.load_manifest(tmp_path)


def test_source_mapping_rejects_pseudo_labels(tmp_path):
    file = tmp_path/"public.json"
    file.write_text(json.dumps([dict(source="masc", source_label="Chat", label="chat", label_origin="pseudo")]))
    with pytest.raises(ValueError, match="source mapping"):
        data.public_rows(file)


def test_supplement_removes_validation_app_groups():
    from classifier.experiment import supplement_for
    public = [dict(id="overlap", group="validation-app"), dict(id="allowed", group="other-app")]
    assert supplement_for(public, {"validation-app"}) == [public[1]]


def test_rapidocr_bgr_boxes_match_feature_contract(monkeypatch):
    def engine(image):
        assert list(image[0, 0]) == [0, 0, 255]
        return [([[20, 10], [180, 10], [180, 40], [20, 40]], "Add to cart", .93)], None
    monkeypatch.setattr(features, "portable_ocr", lambda *args: engine)
    result = features.ocr(Image.new("RGB", (200, 100), "red"))
    assert result[0]["box"] == pytest.approx([.1, .1, .8, .3])


def test_read_image_rejects_links(tmp_path):
    from classifier.ingest import read_image
    original = tmp_path/"image.png"
    original.write_bytes(b"test")
    link = tmp_path/"link.png"
    link.symlink_to(original)
    with pytest.raises(ValueError):
        read_image(tmp_path, link)


def test_model_roundtrip_predicts_through_folder_entry(tmp_path, monkeypatch):
    from classifier import production
    train = [dict(ocr={"text": label}, numeric=[0.]*15,
                  embedding=np.eye(512)[i].tolist())
             for i, label in enumerate(CLASSES)]
    rows = [dict(label=label, source="team") for label in CLASSES]
    transform = learning.FeatureTransformer("clip").fit(train)
    model = learning.classifier("linear_svm", 1.)
    model.fit(transform.transform(train), CLASSES, sample_weight=learning.training_weights(rows))
    path = tmp_path/"model.joblib"
    learning.save_model(path, transform, model, {"experiment": "fixture"})
    folder = tmp_path/"input"
    folder.mkdir()
    Image.new("RGB", (30, 50)).save(folder/"screen.png")
    (folder/"broken.jpg").write_bytes(b"corrupt")
    (folder/"notes.txt").write_text("unsupported")
    def extracted(raw, cache):
        if raw == b"corrupt":
            raise ValueError("Unreadable image")
        return dict(train[0], status="ok")
    monkeypatch.setattr(production, "extract", extracted)
    first = production.predict_folder(folder, path)
    second = production.predict_folder(folder, path)
    assert first == second
    assert [r["status"] for r in first["items"]] == ["error", "skipped", "ok"]
    assert first["items"][-1]["category"] == CLASSES[0]


def test_explicit_deployment_keeps_validation_winner_record(tmp_path, monkeypatch):
    from classifier import experiment
    import hashlib
    fixtures = [dict(status="ok", ocr={"text": label}, numeric=[0.]*15,
                     embedding=np.eye(512)[i].tolist())
                for i, label in enumerate(CLASSES)]
    transform = learning.FeatureTransformer("clip").fit(fixtures)
    model = learning.classifier("linear_svm", 1.)
    model.fit(transform.transform(fixtures), CLASSES)
    paths = {}
    for name in ("A_team_only", "B_team_plus_public"):
        path = tmp_path / name / "classifier.joblib"
        learning.save_model(path, transform, model, {"experiment": name, "training_sha256": []})
        paths[name] = {"path": str(path)}
    selection = dict(preferred="A_team_only", manifest_sha256="fixture", experiments=paths)
    data.save_json(tmp_path/"selection.json", selection)
    rows = [dict(id=str(i), source="team", partition="test", group=str(i), label=label,
                 signature={"sha256": hashlib.sha256(str(i).encode()).hexdigest()})
            for i, label in enumerate(CLASSES)]
    monkeypatch.setattr(experiment, "load_manifest", lambda path: (dict(rows=rows, manifest_sha256="fixture"), {}))
    monkeypatch.setattr(experiment, "features_for", lambda rows: {str(i): f for i, f in enumerate(fixtures)})
    monkeypatch.setattr(experiment, "intervals", lambda *args: {})
    target = tmp_path/"published/classifier.joblib"
    monkeypatch.setattr(experiment, "DEFAULT_MODEL", target)
    experiment.evaluate(tmp_path, publish=True, deployment="B_team_plus_public", reason="Broader tested coverage")
    assert learning.load_model(target)["metadata"]["experiment"] == "B_team_plus_public"
    assert json.loads((tmp_path/"selection.json").read_text())["preferred"] == "A_team_only"
    decision = json.loads((target.parent/"DEPLOYMENT.json").read_text())
    assert decision["validation_selected"] == "A_team_only"
    assert decision["decision_basis"] == "explicit_post_evaluation_choice"
