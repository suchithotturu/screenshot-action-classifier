"""Write the human-readable study report and anonymized supporting tables."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from classifier.data import save_json
from classifier.features import ROOT, VERSION
from classifier.labels import CLASSES, NAMES


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def build(study, output):
    study, output = Path(study), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((study/"manifest.json").read_text())
    protocol = json.loads((study/"protocol.json").read_text())
    selection = json.loads((study/"selection.json").read_text())
    result = json.loads((study/"results.json").read_text())
    verification = json.loads((study/"verification.json").read_text())
    deployment = json.loads((ROOT/"models/DEPLOYMENT.json").read_text())
    rows = manifest["rows"]
    team = [r for r in rows if r["source"] == "team"]
    names = {"A_team_only": "A — team only", "B_team_plus_public": "B — team + MASC/Enrico"}
    a, b = "A_team_only", "B_team_plus_public"
    a_test, b_test = result["scores"][a]["team_test"], result["scores"][b]["team_test"]
    a_cv, b_cv = selection["experiments"][a]["winner"], selection["experiments"][b]["winner"]
    lines = [
        "# Team-first screenshot classification",
        "",
        "Experiment report · November 30, 2026",
        "",
        "## 1. Result and decision",
        "",
        "**The application now deploys Experiment B, trained on team screenshots plus MASC and Enrico. The user selected it after evaluation for broader coverage across the two tested sources. The original cross-validation rule selected Experiment A.**",
        "",
        f"A correctly classified {a_test['correct']}/{a_test['n']} team holdout images ({a_test['accuracy']:.1%}), with macro-F1 {a_test['macro_f1']:.3f}. B correctly classified {b_test['correct']}/{b_test['n']} ({b_test['accuracy']:.1%}), with macro-F1 {b_test['macro_f1']:.3f}. Cross-validation means were {a_cv['mean']:.3f} for A and {b_cv['mean']:.3f} for B.",
        "",
        "On the pooled 144-image team and public diagnostic, B scored 88.2% accuracy versus A's 72.2%. That post-hoc source mixture motivated the user's deployment preference. It is an exploratory deployment decision. All original splits, fitted models and evaluation scores are preserved.",
        "",
        "These are internal-holdout results. The collection was examined in a preceding evaluation, and several categories have only three to five test examples. The results support a working prototype and a comparison on this collection. A new independently collected test batch is needed for a stronger generalization claim.",
        "",
        "## 2. Research question and scope",
        "",
        "Does supplementing team-labeled screenshots with deterministically mapped public UI examples improve category classification on held-out team screenshots?",
        "",
        "The application predicts one of eight content categories. It uses one feature extractor and one selected supervised classifier. The displayed category is the model's prediction.",
        "",
        "The active branch removes owner-purpose and usefulness targets, suggested actions, screenshot-detection gating, OCR category overrides, annotation queues, Qwen/Ollama runtime integration, the legacy inbox, handcrafted visual-feature experiments and synthetic-generation workflows. Historical implementations remain in main's Git history and a local source backup.",
        "",
        "## 3. Data sources and their exact roles",
        "",
        "| Source | Incoming images | Role | Label construction |",
        "|---|---:|---|---|",
        "| Team Drive category folders | 374 | Primary development and internal test | Preserve the supplied folder labels |",
        "| MASC fixed sample | 540 | Supplemental public training and reserved public diagnostics | Chat → chat; Map → map_place; Setting → app_screen |",
        "| Enrico selected news screens | 58 | Supplemental reading training and reserved public diagnostics | news → article_reading |",
        "",
        "Raw was excluded. The current Drive inventory matched the previously downloaded 374 images with no added IDs or changed category assignments.",
        "",
        "Public source labels were read directly from the original selection metadata. Existing Qwen corrections and annotation fields were ignored. No LLM assigned or revised labels in this study. MASC and Enrico images become additional labeled training rows in Experiment B. They never provide the answer for a team image by nearest-neighbor matching.",
        "",
        "CORD, Flowers, Screen2Words and synthetic images are excluded from both experiments. The frozen incoming public sample has 598 records before duplicate cleaning. Earlier reports counted a different canonical collection, so their source totals should not be substituted for this run's inventory.",
        "",
        "[MASC source](https://github.com/Ali-Aahmed/MASC-Dataset) · [Enrico source](https://userinterfaces.aalto.fi/enrico/)",
        "",
        "## 4. Cleaning, grouping and label policy",
        "",
        "All images were decoded as oriented RGB. The audit checked exact byte hashes, decoded-pixel hashes and conservative visual near duplicates. Near matches required aspect ratios within 3%, a 64-bit difference-hash distance of at most four and an 8×8 RGB mean absolute difference of at most seven.",
        "",
        "Conflicting team labels within a duplicate group would be excluded. A duplicate group containing a team image retains the team label and excludes its public copies. One representative is retained per duplicate group. This run removed 30 duplicate records, comprising 10 team copies and 20 public copies. No decode failures or duplicate-label conflicts occurred.",
        "",
        "Grouping also links explicit metadata groups, repeated filename package hashes, public app identifiers and the frozen historical public groups. Two filename hashes were verified against public package names: Google Maps and Uber Eats. Other repeated filename hashes are treated as capture families. Unknown apps and contributors remain unmeasured.",
        "",
        "Sixty previously used team images were identified from earlier local prediction history and forced into development, together with their linked groups. The supplied folder labels were preserved throughout fitting and scoring. Category ambiguity and the independence of their original assignment remain limitations.",
        "",
        "## 5. Frozen partitions",
        "",
        "| Team category | Original files | Development | Internal test |",
        "|---|---:|---:|---:|",
    ]
    original_counts = Counter(r["label"] for r in json.loads((ROOT/"data/team-first/drive-inventory.json").read_text()))
    for label in CLASSES:
        dev = sum(r["label"] == label and r["partition"] == "development" for r in team)
        test = sum(r["label"] == label and r["partition"] == "test" for r in team)
        lines.append(f"| {NAMES[label]} | {original_counts[label]} | {dev} | {test} |")
    lines += [
        "| **Total** | **374** | **303** | **61** |",
        "",
        "The 61 test images are about 20% of the 304 eligible fresh unique images. Development includes the other 243 fresh images plus 60 earlier app-run images. Test images occupy 61 separate tracked groups. Development has 276 tracked groups, with zero group overlap with the test.",
        "",
        "A fixed five-fold stratified group allocation supplied candidate holdouts. The selected feasible fold was closest to 20% by image count and covered every category. That choice used labels and groups only. No model predictions entered split construction.",
        "",
        "| Cross-validation fold | Team training images | Team validation images | Public additions in B |",
        "|---|---:|---:|---:|",
    ]
    for fold in range(3):
        dev = [r for r in team if r["partition"] == "development"]
        valid = [r for r in dev if r["fold"] == fold]
        lines.append(f"| {fold+1} | {len(dev)-len(valid)} | {len(valid)} | {b_cv['public_rows_by_fold'][fold]} |")
    lines += [
        "",
        "Each fold covers all eight categories in training and validation. Folds have unequal image counts because related groups stay together. The primary selection metric is the unweighted mean of the three fold macro-F1 values.",
        "",
        "| Public source | Supplemental pool | Reserved public rows |",
        "|---|---:|---:|",
        "| MASC | 373 | 147 |",
        "| Enrico | 40 | 18 |",
        "| **Total** | **413** | **165** |",
        "",
        "Public validation/test partitions retain their historical reservation. A public group associated with a reserved source image cannot enter the supplemental pool. Public groups overlapping the team test are also reserved. During cross-validation, supplemental groups overlapping that fold's team validation groups are excluded. One such image is excluded in the second fold.",
        "",
        "## 6. Inputs and supervised algorithms",
        "",
        "| Condition | Input construction |",
        "|---|---|",
        "| OCR words | Training-fitted word unigram/bigram TF-IDF, up to 3,000 columns, minimum document frequency 2 |",
        "| CLIP | Frozen CLIP ViT-B/32 image encoder, 512 L2-normalized values |",
        "| Words + CLIP | Concatenate the preceding blocks |",
        "| Words + characters + CLIP | Add training-fitted character 3–5-gram TF-IDF, up to 1,500 columns |",
        "| Above + numeric | Add 15 training-standardized numeric values, then L2-normalize that block |",
        "",
        "RapidOCR reads image pixels on CPU. CLIP uses the existing checksum-verified quantized ONNX checkpoint with aspect-preserving padding to 224×224. Filenames, category folders, source metadata, labels and prior annotations are excluded from classifier inputs.",
        "",
        "The numeric measures are word count, character count, digit matches, date-pattern matches, time-pattern matches, currency matches, URL matches, task-keyword matches, buying-keyword matches, OCR coverage, OCR block count, width, height, aspect ratio and empty-text flag. These are pattern counts and image measurements.",
        "",
        "Logistic regression and linear SVM were compared under the same protocol. C was selected from 0.1, 1 and 10. Fused conditions tested text-block weights of 0.5, 1 and 2 relative to CLIP. Character weight was half the word weight. The normalized numeric block had weight 0.25. Vocabulary, IDF and scaling were fitted separately within each training fold.",
        "",
        "Public base sample weights in B sum to half the team training count. Sample weights are then balanced across the eight classes and normalized so the total loss weight equals the team training count in both experiments. This keeps total loss weight comparable across experiments despite different row counts. Public vocabulary can still influence which text features are retained.",
        "",
        "## 7. Model selection",
        "",
        "Each experiment evaluated 66 configurations across three fixed folds, giving 198 fold fits. Each winner was refitted once on development data. All 398 fits converged, with convergence warnings treated as errors.",
        "",
        "| Experiment | Selected condition | Algorithm | C | Text weight | CV macro-F1 mean | Fold standard deviation | Final training images | Columns |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name in [a, b]:
        info = selection["experiments"][name]
        winner, meta = info["winner"], info["metadata"]
        config = winner["config"]
        lines.append(f"| {names[name]} | {config['condition']} | {config['algorithm']} | {config['C']} | {config['text_weight']} | {winner['mean']:.3f} | {winner['std']:.3f} | {meta['team_training_n']+meta['public_training_n']} | {meta['input_columns']:,} |")
    lines += ["", "Best cross-validation result within each feature condition follows. Each cell includes its own prespecified algorithm and parameter search.", "",
              "| Feature condition | A mean macro-F1 | B mean macro-F1 |", "|---|---:|---:|"]
    for condition in protocol["feature_conditions"]:
        best = [max(r["mean"] for r in selection["comparisons"][name] if r["config"]["condition"] == condition)
                for name in [a, b]]
        lines.append(f"| {condition} | {best[0]:.3f} | {best[1]:.3f} |")
    lines += ["", "| Algorithm, best searched configuration | A mean macro-F1 | B mean macro-F1 |", "|---|---:|---:|"]
    for algorithm in protocol["algorithms"]:
        best = [max(r["mean"] for r in selection["comparisons"][name] if r["config"]["algorithm"] == algorithm)
                for name in [a, b]]
        lines.append(f"| {algorithm} | {best[0]:.3f} | {best[1]:.3f} |")
    lines += [
        "",
        "Within the same words + CLIP, SVM, C=1, text-weight=1 configuration, A scored 0.812 and B scored 0.780 in cross-validation. The selected B pipeline uses a different feature set. The selected-model comparison therefore measures the two complete training procedures under a common search. The matched configuration gives a more direct supplemental-data comparison.",
        "",
        "The A winning folds scored " + ", ".join(f"{v:.3f}" for v in a_cv["fold_macro_f1"]) + ".",
        "The B winning folds scored " + ", ".join(f"{v:.3f}" for v in b_cv["fold_macro_f1"]) + ".",
        "",
        "The difference between the winning validation means is small relative to fold variability. The predefined rule selected A. The later user-directed deployment choice of B is recorded separately. These results do not establish that supplementation is universally beneficial or harmful.",
        "",
        "## 8. Internal test results",
        "",
        "| Model | Correct | Accuracy | Macro-F1 | Accuracy 95% interval | Macro-F1 bootstrap 95% interval |",
        "|---|---:|---:|---:|---|---|",
    ]
    for name in [a, b]:
        values = result["scores"][name]["team_test"]
        ci = values["intervals"]
        lines.append(f"| {names[name]} | {values['correct']}/{values['n']} | {values['accuracy']:.1%} | {values['macro_f1']:.3f} | {ci['accuracy_wilson_95'][0]:.1%}–{ci['accuracy_wilson_95'][1]:.1%} | {ci['macro_f1_bootstrap_95'][0]:.3f}–{ci['macro_f1_bootstrap_95'][1]:.3f} |")
    baseline = result["scores"]["majority_baseline"]
    lines += [f"| Training-majority baseline | {baseline['correct']}/{baseline['n']} | {baseline['accuracy']:.1%} | {baseline['macro_f1']:.3f} | — | — |",
              "",
              "Accuracy intervals use Wilson's method. Macro-F1 intervals use 2,000 image bootstrap resamples with seed 513. They assume image independence after tracked grouping. Unknown app and contributor clustering is excluded from those intervals. Small class counts make the estimates imprecise.",
              "",
              "| Category | Test images | A precision | A recall | A F1 | B F1 |",
              "|---|---:|---:|---:|---:|---:|"]
    for label in CLASSES:
        av, bv = a_test["per_class"][label], b_test["per_class"][label]
        lines.append(f"| {NAMES[label]} | {int(av['support'])} | {av['precision']:.3f} | {av['recall']:.3f} | {av['f1-score']:.3f} | {bv['f1-score']:.3f} |")
    lines += ["", "A confusion matrix uses rows as supplied labels and columns as predictions.", "",
              "| True / predicted | App | Read | Chat | Place | Misc | Receipt | Product | Social |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for label, values in zip(CLASSES, a_test["matrix"]):
        lines.append("| " + NAMES[label] + " | " + " | ".join(map(str, values)) + " |")
    lines += [
        "",
        "## 9. Reserved public diagnostic",
        "",
        "The diagnostic contains 83 historically reserved source images in four supported categories, after excluding groups present in either model's training. It was evaluated after selection and did not choose a model.",
        "",
        "| Model | Correct | Public accuracy | Macro-F1 across four supported classes |",
        "|---|---:|---:|---:|",
    ]
    for name in [a, b]:
        values = result["scores"][name]["public_test"]
        lines.append(f"| {names[name]} | {values['correct']}/{values['n']} | {values['accuracy']:.1%} | {values['supported_macro_f1']:.3f} |")
    lines += [
        "",
        "Supplementation improved the public-domain diagnostic while the team-only model did better on the team holdout. That is evidence of a domain tradeoff on these samples. The public diagnostic covers fewer categories and has a different class mix, so its accuracy should be interpreted separately.",
        "",
        "### Combined team and public diagnostic",
        "",
        "The combined diagnostic pools the existing 61 team predictions and 83 MASC/Enrico predictions. It uses 144 images and requires no additional training. Macro-F1 is recomputed from the pooled predictions.",
        "",
        "| Model | Team accuracy | MASC/Enrico accuracy | Combined correct | Combined accuracy | Combined macro-F1 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name in [a, b]:
        scores = result["scores"][name]
        combined = scores["combined_diagnostic"]
        lines.append(f"| {names[name]} | {scores['team_test']['accuracy']:.1%} | {scores['public_test']['accuracy']:.1%} | {combined['correct']}/{combined['n']} | {combined['accuracy']:.1%} | {combined['macro_f1']:.3f} |")
    lines += [
        "",
        "This pooled summary was added after inspecting the separate results. Public images account for 83/144, or 57.6%, of its composition. Both selected models use exactly the same images. A remains the validation winner. The user subsequently chose B for deployment based on the broader tested mixture.",
        "",
        "B's stronger pooled result supports broader coverage across these two tested sources. A still performs better on the team collection. Because the selected A and B models use different feature sets, their pooled difference reflects the complete training procedures. The matched-configuration validation comparison above isolates supplementation more directly. Additional screenshots from independently labeled contributors and apps would be needed to assess broader generalization.",
        "",
        "## 10. Application and verification",
        "",
        "The application uses the published B model trained on 303 team development images plus 413 public training images, totaling 716 examples. It is linear SVM with 3,000 word TF-IDF values, 1,500 character TF-IDF values, 512 CLIP values and 15 numeric values, totaling 5,027 columns. A is also published as a comparison model. Miscellaneous is a learned category.",
        "",
        "The app shows category results, large previews, filtering, pagination, processing errors and CSV export. A fresh checkout includes both fitted models and their checksums. Setup downloads the shared CLIP encoder and installs RapidOCR.",
        "",
        "There is no second category decision from OCR rules and no purpose or action inference. The raw model category is the displayed category.",
        "",
        f"- {verification['tests_passed']} automated regression tests passed.",
        "- Both published artifacts replayed all 144 held-out predictions identically after reload. The default folder-inference entry point reproduced B's 61 team-test predictions.",
        "- Real-image Streamlit checks covered startup, folder classification, category filtering and the CSV export control.",
        "- A corrupt image produced a processing error and an unsupported file was skipped.",
        "- Runtime setup verified the OCR checkpoints, CLIP checkpoint and fitted classifier checksum.",
        "- Training and evaluation blocked Python network connections. Qwen calls were zero.",
        "- Dependencies were reduced from 71 installed packages to a pinned 56-package Mac environment. A 59-package Windows lock resolved successfully. Native Windows execution remains unverified.",
        "",
        "An initial publication smoke check caught a missing atomic-write import. It was corrected, and evaluation replay and artifact loading were verified. No data split, fitted configuration or scoring rule changed after test inspection. The deployment choice later changed from A to B at the user's request.",
        "",
        "The user explicitly approved public redistribution of both fitted models, including learned TF-IDF vocabulary from personal screenshots. The branch includes those artifacts and their checksums, code, deterministic source metadata, the protocol, anonymized assignments, full cross-validation tables and anonymized test predictions. Raw images, OCR transcripts and original image filenames remain local.",
        "",
        "## 11. Limitations",
        "",
        "- The collection was inspected before the rebuild. This is an internal evaluation with documented splits.",
        "- Folder membership is the supplied answer. Independent annotation and a formal disagreement study are unavailable.",
        "- Capture-family and duplicate grouping are incomplete proxies for app, conversation and contributor identity.",
        "- Several categories have three to five test images. Their perfect or poor scores can change substantially with a few examples.",
        "- MASC source labels describe screen function, which can differ from the team's content interpretation. Enrico reading support is small.",
        "- Public source styles and personal app styles differ. Style shortcuts remain possible. No causal shortcut-learning intervention was performed.",
        "- The fixed search can overfit three validation folds. The difference between A and B validation means is small.",
        "- Published TF-IDF vocabularies can retain words from personal screenshots. The owner approved redistribution of these fitted artifacts.",
        "- B was chosen for deployment after evaluation. Its combined score describes the observed mixture and is not an untouched estimate of performance following a predeclared deployment rule.",
        "",
        "## 12. Reproduce and extend",
        "",
        "The commands used for this local study were:",
        "",
        "```bash",
        ".venv/bin/python -m classifier prepare --team data/personal-study/images --public data/team-first/public-input.json --metadata data/team-first/team-metadata.json --output data/team-first/study",
        ".venv/bin/python -m classifier train data/team-first/study",
        ".venv/bin/python -m classifier evaluate data/team-first/study --publish",
        ".venv/bin/python -m classifier evaluate data/team-first/study --publish --deploy B_team_plus_public --deployment-reason \"Broader coverage across the tested collections\"",
        ".venv/bin/python -m pytest -q",
        "```",
        "",
        "The repository README explains acquisition and generic input folders. Exact reproduction requires the private prepared manifest and team images. Preparation saves labels, source provenance, file hashes, groups, folds and partitions before fitting.",
        "",
        f"Manifest SHA-256: `{manifest['manifest_sha256']}`.",
        f"Feature contract: `{VERSION}`.",
        "",
        "The next confirmatory step is a newly collected, independently labeled batch with agreed category definitions and app/contributor identifiers. Freeze the trained pipeline before scoring it. Additional development data should emphasize the categories with weak or uncertain support.",
        "",
        "## Supporting files",
        "",
        "- [Frozen protocol](protocol.json)",
        "- [All cross-validation configurations](cross-validation.csv)",
        "- [Anonymized split assignments](split-assignments.csv)",
        "- [Anonymized held-out predictions](predictions.csv)",
        "- [Aggregate test metrics](results.json)",
        "- [Verification record](verification.json)",
        "- [Deployment decision](deployment.json)",
        "",
    ]
    (output/"REPORT.md").write_text("\n".join(lines))
    save_json(output/"protocol.json", protocol)
    save_json(output/"results.json", result)
    save_json(output/"verification.json", verification)
    save_json(output/"deployment.json", deployment)
    cv_rows = []
    for name, comparisons in selection["comparisons"].items():
        for item in comparisons:
            cv_rows.append(dict(experiment=name, **item["config"],
                                fold_1=item["fold_macro_f1"][0], fold_2=item["fold_macro_f1"][1],
                                fold_3=item["fold_macro_f1"][2], mean=item["mean"], std=item["std"],
                                mean_columns=item["mean_columns"]))
    write_csv(output/"cross-validation.csv", cv_rows)
    aliases = {r["id"]: f"image_{i+1:04d}" for i, r in enumerate(rows)}
    group_aliases = {group: f"group_{i+1:04d}" for i, group in enumerate(sorted({r["group"] for r in rows}))}
    write_csv(output/"split-assignments.csv", [
        dict(image=aliases[r["id"]], source=r["source"], label=r["label"], label_origin=r["label_origin"],
             partition=r["partition"], fold=r.get("fold", ""), group=group_aliases[r["group"]],
             previously_seen=r["previously_seen"]) for r in rows])
    predictions = list(csv.DictReader((study/"predictions.csv").open()))
    write_csv(output/"predictions.csv", [dict(r, id=aliases[r["id"]]) for r in predictions])
    print(output/"REPORT.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True)
    parser.add_argument("--output", default="reports/team-first")
    args = parser.parse_args()
    build(args.study, args.output)
