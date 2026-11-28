import json
from concurrent.futures import ThreadPoolExecutor
from classifier import dataset, store
from classifier.features import encoder, extract
from classifier.schema import Snapshot

def apply_keyword_labels(c):
    """Screen2Words keyword labels become machine ("pseudo") labels, like saved Qwen suggestions:
    used for training and validation, reported only as machine-label agreement on test.
    A screen that already has a source label (e.g. MASC's hand label) keeps it."""
    count = 0
    with c:
        c.execute("BEGIN IMMEDIATE")
        for doc in dataset.all_docs(c):
            origin = next((s for s in doc["source"]["origins"] if s.get("keyword_label")), None)
            if origin is None or doc["labels"]["content_type"] is not None:
                continue
            doc["labels"]["content_type"] = origin["keyword_label"]
            doc["labels"]["target_provenance"]["content_type"] = dict(
                origin="pseudo", method="screen2words_keywords", rule=origin["keyword_rule"], at=store.now())
            doc["annotations"]["review"].update(state="auto_labeled", updated=store.now())
            Snapshot.model_validate(doc)
            dataset.put(c, doc)
            count += 1
    return count

def run():
    c = dataset.connect()
    index = json.loads((store.DATA/"raw/public-index.json").read_text())
    for row in index:
        src = row.copy()
        raw = (store.DATA/src.pop("path")).read_bytes()
        dataset.ingest_one(c,raw,src)
    print(f"{apply_keyword_labels(c)} Screen2Words keyword labels stored as machine labels",flush=True)
    docs = dataset.all_docs(c)
    print(f"{len(docs)} canonical images",flush=True)
    encoder()
    def one(doc):
        f = extract(dataset.image_path(doc).read_bytes(),store.DATA/"features")
        if f["status"]!="ok":
            raise RuntimeError(str({k:f[k].get("error") for k in ("ocr","clip")}))
    with ThreadPoolExecutor(4) as pool:
        for n,_ in enumerate(pool.map(one,docs),1):
            if n%100==0:
                print(n,flush=True)
if __name__=="__main__":
    run()
