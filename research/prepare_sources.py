"""Extract the frozen public sample and apply deterministic source labels."""
import argparse
import csv
import json
import zipfile
from pathlib import Path

from classifier.data import save_json
from classifier.features import ROOT, atomic
from classifier.labels import SOURCE_MAP


def prepare(raw, output):
    """Extract the fixed public inventory and map source categories to project labels."""
    raw, output = Path(raw), Path(output)
    rows = list(csv.DictReader((ROOT/"research/public_sources.csv").open()))
    index = []
    with zipfile.ZipFile(raw/"masc.zip") as masc, zipfile.ZipFile(raw/"enrico-screens.zip") as enrico:
        for row in rows:
            # Source labels provide supervised targets. They are not input features.
            label = SOURCE_MAP[(row["source"], row["source_label"])]
            sid = row["id"].split("_", 1)[1]
            payload = (masc.read(f"MASC_UI/MASC_UI/{row['source_label']}/{sid}.jpg")
                       if row["source"] == "masc" else enrico.read(f"screenshots/{sid}.jpg"))
            path = output/"images"/(row["id"]+".jpg")
            atomic(path, payload)
            index.append(dict(row, path=str(path.resolve()), label=label, label_origin="source_mapping"))
    save_json(output/"public-input.json", index)
    return output/"public-input.json"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", required=True, help="Directory containing the two source archives")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    print(prepare(args.raw, args.output))
