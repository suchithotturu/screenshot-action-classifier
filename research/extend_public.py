"""Append approved public images without changing any existing group, split or fold."""
import argparse
import copy
import csv
import hashlib
import json
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from classifier.data import image_signature, load_manifest, public_rows, save_json, similar
from classifier.features import ROOT, atomic


def append_reviewed(base, protocol, additions):
    """Fail on collisions instead of repairing a frozen study using test information."""
    rows = copy.deepcopy(base["rows"])
    original = copy.deepcopy(rows)
    identifiers = {r["id"] for r in rows}
    by_link = defaultdict(set)
    for row in rows:
        for link in [row.get("app_family"), *row.get("group_links", [])]:
            if link:
                by_link[link].add(row["group"])
    fitting_groups = {r["group"] for r in rows if r["partition"] in {"development", "supplement"}}
    reserved_groups = {r["group"] for r in rows if r["partition"] in {"test", "public_reserved"}}
    decisions = {}
    for incoming in additions:
        row = copy.deepcopy(incoming)
        if row["id"] in identifiers:
            raise ValueError("Reviewed image ID already exists in the study.")
        identifiers.add(row["id"])
        if row["label_origin"] != "human_reviewed" or row["review_status"] != "approved":
            raise ValueError("Only approved reviewed additions are supported.")
        split = row["historical_partition"]
        if split not in {"train", "test_public"}:
            raise ValueError("Reviewed split must be train or test_public.")
        family = row["app_family"]
        if not row.get("app") or family in decisions and decisions[family] != split:
            raise ValueError("An app must stay wholly in one reviewed partition.")
        decisions[family] = split
        old_groups = by_link.get(family, set())
        if len(old_groups) > 1:
            raise ValueError("Addition would merge existing groups.")
        group = next(iter(old_groups), "reviewed-app:" + family.split(":", 1)[1])
        if (split == "test_public" and group in fitting_groups
                or split == "train" and group in reserved_groups):
            raise ValueError("Reviewed app overlaps an incompatible frozen partition.")
        # Reject collisions with the frozen base or an earlier approved addition.
        signature = image_signature(Path(row["path"]).read_bytes())
        if any(similar(signature, old["signature"]) for old in rows):
            raise ValueError("Reviewed image duplicates an existing or added image.")
        row.update(signature=signature, group=group, duplicate_group=row["id"],
                   group_links=[family], reserved_source_duplicate=split != "train",
                   partition="supplement" if split == "train" else "public_reserved",
                   cohort="reviewed_expansion")
        rows.append(row)
    assert rows[:len(original)] == original
    if ({r["group"] for r in rows if r["partition"] in {"development", "supplement"}}
            & {r["group"] for r in rows if r["partition"] == "test"
               or r.get("cohort") == "reviewed_expansion" and r["historical_partition"] == "test_public"}):
        raise ValueError("A held-out group entered training.")
    manifest = {k: copy.deepcopy(v) for k, v in base.items() if k != "manifest_sha256"}
    manifest.update(rows=rows, parent_manifest_sha256=base["manifest_sha256"])
    manifest["manifest_sha256"] = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    updated = copy.deepcopy(protocol)
    updated.update(manifest_sha256=manifest["manifest_sha256"],
        project_goal="Working screenshot classifier with eight content categories approximating intention",
        comparison="A specialist trained on team images; B trained on team plus compatible public images",
        label_policy="Supplied team folders, original source mappings, and user-approved image-specific public labels",
        parent_manifest_sha256=base["manifest_sha256"], original_assignments_preserved=True,
        reviewed_split_policy="Frozen before fitting; whole known app identities; new evaluation apps absent from known base training groups",
        combined_interpretation="Prespecified pooled internal diagnostic. Its composition is fixed before this run's fitting; it measures coverage on this tested mixture, not universal or unseen-app generalization.",
        deployment="Validation selects each A/B configuration. Preserve the existing application default while assessing this run.")
    return manifest, updated


def prepare(base_study, raw, output, inventory):
    """Verify approved archive images and append them to an existing frozen study."""
    output, raw, inventory = Path(output), Path(raw), Path(inventory)
    if output.exists():
        raise ValueError("Choose a new output directory; prepared studies are immutable.")
    base, protocol = load_manifest(base_study)
    records = []
    archives = {name: zipfile.ZipFile(raw/filename) for name, filename in
                [("masc", "masc.zip"), ("enrico", "enrico-screens.zip")]}
    try:
        for item in csv.DictReader(inventory.open()):
            if not item.get("approval"):
                raise ValueError("The reviewed inventory must record user approval.")
            if not re.fullmatch(r"(?:masc|enrico)_\d+", item["id"]):
                raise ValueError("Invalid source image ID.")
            payload = archives[item["source"]].read(item["archive_member"])
            if hashlib.sha256(payload).hexdigest() != item["sha256"]:
                raise ValueError("Archive image differs from the approved image.")
            image = output.parent/"reviewed-images"/(item["id"]+".jpg")
            atomic(image, payload)
            records.append(dict(item, path=str(image.resolve()), label_origin="human_reviewed",
                                review_status="approved", reviewer="project user; batch approved in chat"))
    finally:
        for archive in archives.values():
            archive.close()
    staging = output.parent/"reviewed-input.json"
    save_json(staging, records)
    manifest, updated = append_reviewed(base, protocol, public_rows(staging))
    updated["reviewed_inventory_sha256"] = hashlib.sha256(inventory.read_bytes()).hexdigest()
    # Public evaluation uses the historical test rows that are outside all fitting groups.
    fitting = {r["group"] for r in manifest["rows"] if r["partition"] in {"development", "supplement"}}
    updated["evaluation_counts"] = dict(
        team_test=sum(r["source"] == "team" and r["partition"] == "test" for r in manifest["rows"]),
        public_test=sum(r["source"] != "team" and r["historical_partition"] == "test_public"
                        and r["group"] not in fitting for r in manifest["rows"]))
    save_json(output/"manifest.json", manifest)
    save_json(output/"protocol.json", updated)
    audit = dict(base_rows=len(base["rows"]), added_rows=len(records),
                 original_assignments_preserved=manifest["rows"][:len(base["rows"])] == base["rows"],
                 reviewed_counts={f"{label}/{split}": n for (label, split), n in Counter(
                     (r["label"], r["historical_partition"]) for r in records).items()},
                 evaluation_counts=updated["evaluation_counts"],
                 no_duplicate_matches=True, no_known_training_evaluation_app_overlap=True)
    save_json(output/"extension-audit.json", audit)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-study", required=True)
    parser.add_argument("--raw", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--inventory", default=str(ROOT/"research/reviewed_public.csv"))
    args = parser.parse_args()
    prepare(args.base_study, args.raw, args.output, args.inventory)
