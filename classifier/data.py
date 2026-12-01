"""Audited image records and frozen team-only folds."""
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

from .features import ROOT, VERSION, atomic, decode
from .ingest import FORMATS
from .labels import CLASSES, FOLDER_LABELS, SOURCE_MAP

SEED = 513


def save_json(path, value):
    atomic(path, json.dumps(value, indent=2, allow_nan=False).encode())


class Groups:
    """Track connected duplicate images and known app groups before splitting."""
    def __init__(self, ids):
        self.parent = {key: key for key in ids}

    def find(self, key):
        while key != self.parent[key]:
            self.parent[key] = self.parent[self.parent[key]]
            key = self.parent[key]
        return key

    def union(self, first, second):
        a, b = self.find(first), self.find(second)
        self.parent[max(a, b)] = min(a, b)


def image_signature(raw):
    """Describe exact bytes, decoded pixels, and coarse appearance for duplicate checks."""
    image, _ = decode(raw)
    small = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
    return {
        "sha256": hashlib.sha256(raw).hexdigest(),
        "pixels": hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest(),
        "width": image.width, "height": image.height,
        "dhash": np.packbits(small[:, 1:] > small[:, :-1]).tobytes().hex(),
        "rgb": np.asarray(image.resize((8, 8), Image.Resampling.BILINEAR)).tolist(),
    }


def similar(first, second):
    """Flag exact duplicates or very similar images using fixed visual thresholds."""
    if first["sha256"] == second["sha256"] or first["pixels"] == second["pixels"]:
        return True
    ratio = first["width"] / first["height"] / (second["width"] / second["height"])
    if abs(ratio - 1) >= .03:
        return False
    if (int(first["dhash"], 16) ^ int(second["dhash"], 16)).bit_count() > 4:
        return False
    a, b = np.asarray(first["rgb"], dtype="int16"), np.asarray(second["rgb"], dtype="int16")
    return float(np.abs(a-b).mean()) <= 7


def folder_rows(folder, metadata):
    """Read team category folders as labels and retain optional grouping metadata."""
    root = Path(folder).expanduser().resolve(strict=True)
    records, excluded = [], []
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if "raw" in [part.casefold() for part in relative.parts]:
            continue
        if not path.is_file():
            continue
        if path.is_symlink() or path.resolve() != path or path.suffix.lower() not in FORMATS:
            excluded.append({"file": str(relative), "reason": "Link or unsupported file"})
            continue
        label = FOLDER_LABELS.get(relative.parts[0].casefold())
        if label is None:
            excluded.append({"file": str(relative), "reason": "Unrecognized category folder"})
            continue
        info = metadata.get(relative.as_posix(), {})
        name = info.get("original_name", path.name)
        family = re.search(r"_([0-9a-f]{32})\.[^.]+$", name)
        records.append({
            "id": "team:" + relative.as_posix(), "path": str(path), "label": label,
            "source": "team", "label_origin": "folder", "source_label": relative.parts[0],
            "previously_seen": bool(info.get("previously_seen", False)),
            "app_family": info.get("group") or ("package-hash:" + family.group(1) if family else None),
        })
    return records, excluded


def public_rows(path):
    """Validate public labels against source mappings or approved image reviews."""
    records = []
    for row in json.loads(Path(path).read_text()):
        key = (row["source"], row["source_label"])
        reviewed = row.get("label_origin") == "human_reviewed"
        if reviewed:
            if (row["source"] not in {"masc", "enrico"} or row["label"] not in CLASSES
                    or row.get("review_status") != "approved" or not row.get("reviewer")
                    or not re.fullmatch(r"[0-9a-f]{64}", row.get("sha256", ""))):
                raise ValueError("Reviewed public records require approval, reviewer, category and image hash.")
        elif key not in SOURCE_MAP or row.get("label_origin") != "source_mapping" or row["label"] != SOURCE_MAP[key]:
            raise ValueError("Public records require the original source mapping.")
        image = Path(row["path"])
        image = image if image.is_absolute() else ROOT / "data" / image
        if reviewed and hashlib.sha256(image.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError("Reviewed public image does not match its approved hash.")
        records.append({
            **row, "id": "public:" + row["id"], "path": str(image.resolve(strict=True)),
            "previously_seen": False,
            "app_family": "package-hash:" + hashlib.md5(row["app"].encode()).hexdigest(),
        })
    return records


def partition_team(team):
    """Pre-exposed groups stay in development; labels only balance a fixed holdout."""
    exposed_groups = {r["group"] for r in team if r["previously_seen"]}
    fresh = [r for r in team if r["group"] not in exposed_groups]
    if set(r["label"] for r in fresh) != set(CLASSES):
        raise ValueError("Fresh groups must cover all eight categories.")
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    candidates = list(splitter.split(fresh, [r["label"] for r in fresh], [r["group"] for r in fresh]))
    # This choice sees category counts only. It never sees a model or prediction.
    feasible = [test for _, test in candidates if set(fresh[i]["label"] for i in test) == set(CLASSES)]
    if not feasible:
        raise ValueError("No feasible five-fold group holdout covers all categories.")
    test_indices = min(feasible, key=lambda indices: abs(len(indices)/len(fresh)-.2))
    heldout = {fresh[i]["group"] for i in test_indices}
    for row in team:
        row["partition"] = "test" if row["group"] in heldout else "development"
    development = [r for r in team if r["partition"] == "development"]
    folds = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED)
    for fold, (_, valid) in enumerate(folds.split(
            development, [r["label"] for r in development], [r["group"] for r in development])):
        for i in valid:
            development[i]["fold"] = fold
    for fold in range(3):
        valid = [r for r in development if r["fold"] == fold]
        train = [r for r in development if r["fold"] != fold]
        if set(r["label"] for r in valid) != set(CLASSES) or set(r["label"] for r in train) != set(CLASSES):
            raise ValueError("Each cross-validation partition must cover all categories.")
    return team


def prepare(folder, public_manifest, metadata_path, output):
    """Audit labels and duplicates, assign grouped splits, and freeze the study protocol."""
    output = Path(output)
    if (output / "manifest.json").exists():
        raise ValueError("Prepared split already exists. Reuse it for fitting or choose a new output directory.")
    metadata = json.loads(Path(metadata_path).read_text()) if metadata_path else {}
    team, excluded = folder_rows(folder, metadata)
    rows = team + public_rows(public_manifest)
    for row in rows:
        try:
            row["signature"] = image_signature(Path(row["path"]).read_bytes())
        except (OSError, ValueError) as error:
            excluded.append({"id": row["id"], "reason": "Decode failed: " + str(error)})
    rows = [r for r in rows if "signature" in r]
    # Find duplicate components before assigning any train/test memberships.
    duplicate = Groups([r["id"] for r in rows])
    for i, row in enumerate(rows):
        for other in rows[:i]:
            if similar(row["signature"], other["signature"]):
                duplicate.union(row["id"], other["id"])
    members = defaultdict(list)
    for row in rows:
        members[duplicate.find(row["id"])].append(row)
    kept = []
    for group, values in members.items():
        team_values = [r for r in values if r["source"] == "team"]
        eligible = team_values or values
        if len({r["label"] for r in eligible}) > 1:
            excluded.extend({"id": r["id"], "reason": "Conflicting duplicate labels"} for r in values)
            continue
        representative = min(eligible, key=lambda r: r["id"])
        representative["previously_seen"] = any(r["previously_seen"] for r in eligible)
        representative["duplicate_group"] = group
        representative["reserved_source_duplicate"] = any(
            r["source"] != "team" and r["historical_partition"] != "train" for r in values)
        representative["group_links"] = sorted({
            link for r in values for link in (r.get("app_family"), r.get("group")) if link
        })
        kept.append(representative)
        excluded.extend({"id": r["id"], "reason": "Duplicate or public overlap with team image"}
                        for r in values if r is not representative)
    # Link known related captures and app identities so a group travels together.
    # Unknown app metadata still limits how much overlap this can detect.
    groups = Groups([r["id"] for r in kept])
    first = {}
    for row in kept:
        for link in row["group_links"]:
            groups.union(row["id"], first.setdefault(link, row["id"]))
    for row in kept:
        row["group"] = groups.find(row["id"])
    reserved_public = {r["group"] for r in kept if r["reserved_source_duplicate"]}
    team = partition_team([r for r in kept if r["source"] == "team"])
    heldout_groups = {r["group"] for r in team if r["partition"] == "test"}
    for row in kept:
        if row["source"] != "team":
            eligible = (row["historical_partition"] == "train"
                        and row["group"] not in reserved_public | heldout_groups)
            row["partition"] = "supplement" if eligible else "public_reserved"
    # Save the split and planned search together. The manifest digest detects
    # later changes to labels, images, groups, and partition assignments.
    manifest = {"feature_version": VERSION, "seed": SEED, "rows": kept, "excluded": excluded}
    content = json.dumps(manifest, sort_keys=True).encode()
    manifest["manifest_sha256"] = hashlib.sha256(content).hexdigest()
    protocol = {
        "manifest_sha256": manifest["manifest_sha256"], "seed": SEED,
        "experiments": ["A_team_only", "B_team_plus_public"],
        "primary_metric": "Mean of three team-validation macro-F1 scores",
        "test_role": "Internal holdout; collection was examined in a preceding evaluation",
        "label_policy": "Team folder labels and deterministic MASC/Enrico source mappings",
        "feature_conditions": ["words", "clip", "word_clip", "word_char_clip", "word_char_clip_numeric"],
        "algorithms": ["logistic_regression", "linear_svm"],
        "regularization_C": [.1, 1., 10.],
        "text_block_weights": [.5, 1., 2.],
        "numeric_weight": .25, "character_relative_weight": .5,
        "public_weight": "Base public mass is 0.5 times team training mass, then balance classes and normalize total weight to team training count.",
        "tie_break": "Mean macro-F1, smaller standard deviation, fewer columns, fixed candidate order",
        "deployment": "Choose A or B by validation only, refit on development rows; keep test excluded",
        "unsupported_claims": "No independent new test, no owner intent, no calibrated confidence, no complete contributor isolation",
    }
    save_json(output / "manifest.json", manifest)
    save_json(output / "protocol.json", protocol)
    counts = Counter((r["source"], r["partition"]) for r in kept)
    print("Prepared", dict(counts), "excluded", len(excluded), flush=True)
    return manifest


def load_manifest(folder):
    """Verify the frozen data hash and feature version before reusing a study."""
    path = Path(folder)
    manifest = json.loads((path / "manifest.json").read_text())
    protocol = json.loads((path / "protocol.json").read_text())
    value = dict(manifest)
    digest = value.pop("manifest_sha256")
    if hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest() != digest:
        raise ValueError("Prepared data changed after the split was frozen.")
    if protocol["manifest_sha256"] != digest or manifest["feature_version"] != VERSION:
        raise ValueError("Protocol or feature version does not match the frozen data.")
    return manifest, protocol
