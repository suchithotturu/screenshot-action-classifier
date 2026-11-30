import copy
import hashlib
import json

import pytest
import numpy as np
from PIL import Image

from classifier import data, experiment, learning
from classifier.labels import CLASSES
from research.extend_public import append_reviewed


def image(tmp_path, name, color):
    path = tmp_path / name
    Image.new("RGB", (30, 60), color).save(path)
    return path


def reviewed(path, name="new", split="train", family="new-app"):
    return dict(id=name, source="masc", source_label="List", label="social_meme",
                label_origin="human_reviewed", review_status="approved", reviewer="user",
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(), path=str(path), app=family,
                app_family="package-hash:" + hashlib.md5(family.encode()).hexdigest(),
                historical_partition=split, previously_seen=False)


def base_fixture(tmp_path):
    family = "package-hash:" + hashlib.md5(b"existing-app").hexdigest()
    row = dict(id="team:first", source="team", label="shopping_product", partition="development",
               fold=2, group="existing-app", app_family=family, group_links=[family],
               signature=data.image_signature(image(tmp_path,"original.png","red").read_bytes()))
    return dict(rows=[row], manifest_sha256="parent", feature_version="fixture", excluded=[]), {}


def test_reviewed_label_is_image_specific_and_hash_checked(tmp_path):
    path = image(tmp_path, "approved.png", "blue")
    record = reviewed(path)
    manifest = tmp_path/"public.json"
    manifest.write_text(json.dumps([record]))
    assert data.public_rows(manifest)[0]["label"] == "social_meme"
    record["review_status"] = "pending"
    manifest.write_text(json.dumps([record]))
    with pytest.raises(ValueError, match="approval"):
        data.public_rows(manifest)
    record["review_status"] = "approved"
    manifest.write_text(json.dumps([record]))
    Image.new("RGB", (30, 60), "green").save(path)
    with pytest.raises(ValueError, match="approved hash"):
        data.public_rows(manifest)


def test_extension_preserves_all_original_rows_and_folds(tmp_path):
    base, protocol = base_fixture(tmp_path)
    before = copy.deepcopy(base)
    additions = [reviewed(image(tmp_path,"train.png","blue")),
                 reviewed(image(tmp_path,"test.png","green"),"holdout","test_public","held-app")]
    result, updated = append_reviewed(base, protocol, additions)
    assert base == before
    assert result["rows"][:1] == before["rows"]
    assert [r["partition"] for r in result["rows"][1:]] == ["supplement", "public_reserved"]
    assert updated["original_assignments_preserved"] is True
    assert result["rows"][0]["fold"] == 2


def test_extension_rejects_test_app_present_in_original_training(tmp_path):
    base, protocol = base_fixture(tmp_path)
    addition = reviewed(image(tmp_path,"test.png","blue"),"held","test_public","existing-app")
    with pytest.raises(ValueError, match="frozen partition"):
        append_reviewed(base, protocol, [addition])


def test_extension_rejects_training_app_reserved_in_original_study(tmp_path):
    base, protocol = base_fixture(tmp_path)
    base["rows"][0]["partition"] = "test"
    addition = reviewed(image(tmp_path,"train.png","blue"),family="existing-app")
    with pytest.raises(ValueError, match="frozen partition"):
        append_reviewed(base, protocol, [addition])


def test_extension_rejects_split_app_and_duplicate_images(tmp_path):
    base, protocol = base_fixture(tmp_path)
    first = reviewed(image(tmp_path,"one.png","blue"))
    second = reviewed(image(tmp_path,"two.png","green"),"two","test_public")
    with pytest.raises(ValueError, match="wholly"):
        append_reviewed(base, protocol, [first, second])
    second = reviewed(tmp_path/"one.png", "two", family="another-app")
    with pytest.raises(ValueError, match="duplicates"):
        append_reviewed(base, protocol, [first, second])


def test_evaluation_cohorts_do_not_double_count_predictions(tmp_path, monkeypatch):
    fixtures = [dict(status="ok", ocr={"text": label}, numeric=[0.]*15,
                     embedding=np.eye(512)[i].tolist()) for i,label in enumerate(CLASSES)]
    transform = learning.FeatureTransformer("clip").fit(fixtures)
    model = learning.classifier("linear_svm", 1.)
    model.fit(transform.transform(fixtures), CLASSES)
    path = tmp_path/"classifier.joblib"
    learning.save_model(path, transform, model, {"training_sha256": []})
    names=["A_team_only", "B_team_plus_public"]
    data.save_json(tmp_path/"selection.json", dict(preferred=names[0], manifest_sha256="fixture",
                   experiments={name:dict(path=str(path)) for name in names}))
    rows=[dict(id=str(i),source="team",partition="test",group=str(i),label=label,
               signature={"sha256":str(i)}) for i,label in enumerate(CLASSES)]
    for cohort in [None,"reviewed_expansion"]:
        for label in ["shopping_product","social_meme"]:
            i=len(rows)
            rows.append(dict(id=str(i),source="masc",partition="public_reserved",group=str(i),
                             label=label,historical_partition="test_public",cohort=cohort,
                             signature={"sha256":str(i)}))
    protocol=dict(evaluation_counts=dict(team_test=8,public_test=4),combined_interpretation="Frozen before fitting")
    monkeypatch.setattr(experiment,"load_manifest",lambda p:(dict(rows=rows,manifest_sha256="fixture"),protocol))
    monkeypatch.setattr(experiment,"features_for",lambda rs:{r["id"]:fixtures[CLASSES.index(r["label"])] for r in rs})
    monkeypatch.setattr(experiment,"intervals",lambda *a:{})
    result=experiment.evaluate(tmp_path)
    for name in names:
        assert result[name]["public_legacy"]["n"] == 2
        assert result[name]["public_reviewed"]["n"] == 2
        assert result[name]["legacy_combined_diagnostic"]["n"] == 10
        assert result[name]["combined_diagnostic"]["n"] == 12
        assert result[name]["combined_diagnostic"]["interpretation"] == "Frozen before fitting"
