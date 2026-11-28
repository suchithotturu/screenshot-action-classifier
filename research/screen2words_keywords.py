"""Keyword labels for Screen2Words, and a check of how accurate they are.

Screen2Words gives every Rico screen 5 human-written captions ("login page of a social app").
We turn captions into a content label with whole-word keywords: a class scores one point per
caption that mentions it, and the top class wins only with at least MIN_CAPTIONS points and a
strict lead. Otherwise the screen gets no label.

About 6,000 Screen2Words screens are also in MASC (same Rico id, byte-identical image) and
MASC labeled them by hand. That gives a free accuracy check: run the rule on those screens and
compare with MASC. MASC only has three of our classes (chat, map_place, app_screen), so this
measures how often the rule mislabels those kinds of screens. It can't measure the precision of
shopping/social/article/receipt labels directly; the teammate spot-check does that.

Run:
    .venv/bin/python -m research.screen2words_keywords
Writes reports/screen2words/keyword-check.json and reports/screen2words/REPORT.md.
"""
import hashlib
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "reports" / "screen2words"

MIN_CAPTIONS = 2   # a class needs at least this many matching captions
PER_APP_CAP = 8    # same cap prepare_public.py uses for MASC, so a few big apps can't dominate a class
CLASS_CAP = 500    # most Screen2Words screens taken per class (the project brief's class cap)
RULE = "app_screen_competes"  # the rule chosen after the accuracy check below

# Keywords from the project brief (matched as whole words, case-insensitive)
KEYWORDS = {
    "chat": ["chat", "message", "messages", "messaging", "conversation", "inbox", "sms"],
    "social_meme": ["feed", "post", "posts", "timeline", "tweet", "tweets", "newsfeed", "social"],
    "map_place": ["map", "maps", "location", "directions", "navigation", "route", "nearby"],
    "shopping_product": ["product", "products", "cart", "checkout", "shopping", "price", "prices", "store", "buy"],
    "article_reading": ["news", "article", "articles", "story", "stories", "blog", "headlines", "reading"],
    "receipt_confirmation": ["receipt", "confirmation", "payment", "ticket", "tickets", "booking", "invoice",
                             "order summary", "transaction"],
}
# New: generic app screens compete too, so "login page of a social app" stops counting as social
APP_SCREEN_KEYWORDS = ["login", "log in", "sign in", "signin", "sign up", "signup", "register", "registration",
                       "welcome", "settings", "setting", "preferences", "menu", "password",
                       "home page", "homepage", "home screen"]

# Three versions of the rule, compared below
VARIANTS = {
    "brief": "Brief's 6 keyword groups only",
    "app_screen_competes": "+ app_screen keywords; app_screen can win and becomes the label",
    "app_screen_blocks": "+ app_screen keywords; if app_screen wins, the screen gets no label",
}

# MASC hand labels -> our classes (List, Profile and Search are excluded as ambiguous)
MASC_MAP = {"Chat": "chat", "Map": "map_place", "Login": "app_screen", "Setting": "app_screen",
            "Welcome": "app_screen", "Home": "app_screen", "Menu": "app_screen"}
TARGET_CLASSES = ["social_meme", "shopping_product", "article_reading", "receipt_confirmation"]


def pattern(words):
    return re.compile(r"\b(" + "|".join(re.escape(w) for w in words) + r")\b")


PATTERNS = {cls: pattern(words) for cls, words in KEYWORDS.items()}
APP_PATTERN = pattern(APP_SCREEN_KEYWORDS)


def keyword_label(captions, variant="app_screen_competes"):
    """Return (label or None, scores, matched words) for one screen's captions."""
    texts = [re.sub(r"[-_/]", " ", c.lower()) for c in captions]  # "log-in" -> "log in"
    patterns = dict(PATTERNS)
    if variant != "brief":
        patterns["app_screen"] = APP_PATTERN
    scores = {cls: sum(1 for t in texts if p.search(t)) for cls, p in patterns.items()}
    matched = sorted({m for t in texts for p in patterns.values() for m in p.findall(t)})
    ranked = sorted(scores.values(), reverse=True)
    top = max(scores, key=scores.get)
    if ranked[0] < MIN_CAPTIONS or ranked[0] == ranked[1]:
        return None, scores, matched          # too weak, or a tie
    if top == "app_screen" and variant == "app_screen_blocks":
        return None, scores, matched
    return top, scores, matched


def load_screen2words():
    """Captions and app names for every screen (no images), plus which parquet file holds each image."""
    files = sorted((RAW / "screen2words" / "data").glob("*.parquet"))
    frames = []
    for f in files:
        frame = pd.read_parquet(f, columns=["screenId", "captions", "app_package_name"])
        frame["file"] = f.name
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def rank(key):
    """Fixed pseudo-random order, the same hash prepare_public.py uses."""
    return hashlib.sha256(("513/" + str(key)).encode()).hexdigest()


def select(exclude_ids, per_app=PER_APP_CAP, per_class=CLASS_CAP):
    """Pick the Screen2Words screens to import, with their keyword labels and image bytes.

    exclude_ids: Rico ids MASC already has (MASC's hand labels cover those screens).
    Per class: at most per_app screens from any one app, then apps take turns until per_class.
    """
    import pyarrow.parquet as pq

    s2w = load_screen2words()
    s2w = s2w[~s2w.screenId.astype(str).isin({str(i) for i in exclude_ids})].copy()
    votes = s2w.captions.map(lambda c: keyword_label(list(c), RULE))
    s2w["label"] = votes.map(lambda v: v[0])
    s2w["scores"] = votes.map(lambda v: v[1])
    s2w["matched"] = votes.map(lambda v: v[2])
    s2w = s2w[s2w.label.notna() & s2w.app_package_name.notna()]

    chosen = []
    for label, rows in s2w.groupby("label"):
        per_app_lists = {}
        for app, app_rows in rows.groupby("app_package_name"):
            ordered = sorted(app_rows.itertuples(index=False), key=lambda r: rank(r.screenId))
            per_app_lists[app] = ordered[:per_app]
        turn_order = sorted(per_app_lists, key=rank)
        picked = []
        while len(picked) < per_class and any(per_app_lists.values()):
            for app in turn_order:
                if per_app_lists[app] and len(picked) < per_class:
                    picked.append(per_app_lists[app].pop(0))
        chosen += picked

    # Read only the chosen images, one parquet file at a time
    by_file = {}
    for r in chosen:
        by_file.setdefault(r.file, []).append(r)
    out = []
    for file, rows in sorted(by_file.items()):
        ids = [int(r.screenId) for r in rows]
        table = pq.read_table(RAW / "screen2words" / "data" / file, columns=["screenId", "image"],
                              filters=[("screenId", "in", ids)])
        images = {sid: img["bytes"] for sid, img in zip(table.column("screenId").to_pylist(),
                                                         table.column("image").to_pylist())}
        for r in rows:
            out.append(dict(screen_id=str(r.screenId), package=r.app_package_name, label=r.label,
                            scores=r.scores, matched=list(r.matched), captions=list(r.captions),
                            file=file, image=images[int(r.screenId)]))
    return sorted(out, key=lambda r: rank(r["screen_id"]))


def load_masc():
    masc = pd.read_csv(RAW / "masc" / "Labels.csv")
    masc.columns = ["screen_id", "masc_label"]
    return masc[~masc.screen_id.duplicated(keep=False)]  # 64 ids are listed twice with different labels


def capped_count(frame):
    """Screens per class after keeping at most PER_APP_CAP screens of a class from any one app."""
    return frame.groupby(["label", "app_package_name"]).size().clip(upper=PER_APP_CAP).groupby(level=0).sum()


def main():
    s2w, masc = load_screen2words(), load_masc()
    overlap = masc.merge(s2w, left_on="screen_id", right_on="screenId")
    overlap = overlap[overlap.masc_label.isin(MASC_MAP)].copy()   # only screens MASC maps to one of our classes
    overlap["masc_class"] = overlap.masc_label.map(MASC_MAP)
    new = s2w[~s2w.screenId.isin(masc.screen_id)].copy()          # screens MASC doesn't have
    print(f"Screen2Words screens: {len(s2w)} | in MASC with a usable hand label: {len(overlap)} | not in MASC: {len(new)}")

    results = {"settings": {"min_captions": MIN_CAPTIONS, "per_app_cap": PER_APP_CAP,
                            "app_screen_keywords": APP_SCREEN_KEYWORDS, "keywords": KEYWORDS},
               "overlap_screens": len(overlap), "new_screens": len(new), "variants": {}}

    for variant, description in VARIANTS.items():
        overlap["label"] = overlap.captions.map(lambda c: keyword_label(list(c), variant)[0])
        new["label"] = new.captions.map(lambda c: keyword_label(list(c), variant)[0])
        labeled = overlap[overlap.label.notna()]

        # How often the rule agrees with MASC, when it gives a label at all
        agree = (labeled.label == labeled.masc_class)
        # MASC chat/map/app screens that the rule pushed into one of the four classes we need most
        pulled = labeled[labeled.label.isin(TARGET_CLASSES)]
        pulled_by_label = {cls: pulled[pulled.label == cls].masc_label.value_counts().to_dict() for cls in TARGET_CLASSES}
        # Precision for the classes MASC can check directly
        precision = {cls: round(float((labeled[labeled.label == cls].masc_class == cls).mean()), 3)
                     for cls in ("chat", "map_place", "app_screen") if (labeled.label == cls).any()}

        counts_new = new.label.value_counts().to_dict()
        capped = capped_count(new[new.label.notna()]).to_dict()
        apps = new[new.label.notna()].groupby("label").app_package_name.nunique().to_dict()

        results["variants"][variant] = {
            "description": description,
            "overlap_labeled": int(len(labeled)),
            "overlap_coverage": round(len(labeled) / len(overlap), 3),
            "overlap_agreement": round(float(agree.mean()), 3),
            "precision_vs_masc": precision,
            "masc_screens_pulled_into_target_classes": int(len(pulled)),
            "pulled_by_label": pulled_by_label,
            "crosstab": pd.crosstab(labeled.masc_label, labeled.label).to_dict(orient="index"),
            "new_screens_per_class": {k: int(v) for k, v in counts_new.items()},
            "new_screens_per_class_capped": {k: int(v) for k, v in capped.items()},
            "new_apps_per_class": {k: int(v) for k, v in apps.items()},
        }
        r = results["variants"][variant]
        print(f"\n[{variant}] {description}")
        print(f"  on MASC screens: labels {r['overlap_labeled']}/{len(overlap)} ({r['overlap_coverage']:.0%}), "
              f"agrees with MASC {r['overlap_agreement']:.1%}; precision {precision}")
        print(f"  MASC chat/map/app screens wrongly put in social/shopping/article/receipt: {r['masc_screens_pulled_into_target_classes']}")
        print(f"  new screens per class (capped at {PER_APP_CAP}/app): {r['new_screens_per_class_capped']}")

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "keyword-check.json").write_text(json.dumps(results, indent=2) + "\n")
    write_report(results)
    print(f"\nWrote {OUT.relative_to(ROOT)}/keyword-check.json and REPORT.md")


def write_report(results):
    v = results["variants"]
    rows = []
    for name, r in v.items():
        rows.append(f"| {r['description']} | {r['overlap_coverage']:.0%} | {r['overlap_agreement']:.1%} | "
                    f"{r['masc_screens_pulled_into_target_classes']} |")
    classes = ["chat", "social_meme", "map_place", "shopping_product", "article_reading", "receipt_confirmation",
               "app_screen"]
    count_rows = []
    for cls in classes:
        cells = [f"{v[name]['new_screens_per_class_capped'].get(cls, 0):,}" for name in v]
        count_rows.append(f"| {cls} | " + " | ".join(cells) + " |")
    pulled = v["app_screen_competes"]["pulled_by_label"]
    pulled_lines = [f"- `{cls}`: {sum(d.values())} ({', '.join(f'{k} {n}' for k, n in sorted(d.items(), key=lambda x: -x[1]))})"
                    if d else f"- `{cls}`: 0" for cls, d in pulled.items()]
    text = f"""# Screen2Words keyword labels: accuracy check

Screen2Words captions are turned into labels with keywords (`research/screen2words_keywords.py`). A class needs at least {results['settings']['min_captions']} of the 5 captions and a strict lead, otherwise the screen gets no label.

## Checked against MASC hand labels

{results['overlap_screens']:,} Screen2Words screens are also in MASC with a usable hand label (chat, map_place or app_screen). Same Rico id, byte-identical image.

| Rule | Screens labeled | Agrees with MASC | MASC chat/map/app screens wrongly put in social, shopping, article or receipt |
|---|---:|---:|---:|
{chr(10).join(rows)}

MASC has no social, shopping, article or receipt class, so this can't measure those classes' precision directly. It does show how many plain app/chat/map screens leak into them (last column). With app_screen competing, those leaks are:

{chr(10).join(pulled_lines)}

## Screens available that MASC doesn't already have

After keeping at most {results['settings']['per_app_cap']} screens of a class from any one app:

| Class | {' | '.join(v[n]['description'] for n in v)} |
|---|{'---:|' * len(v)}
{chr(10).join(count_rows)}

Keyword labels go in as machine labels (training only). A teammate spot-check of about 30 per class turns checked screens into human labels that can be used for testing.
"""
    (OUT / "REPORT.md").write_text(text)


if __name__ == "__main__":
    main()
