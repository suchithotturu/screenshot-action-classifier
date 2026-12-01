"""Category-only inference using the selected frozen supervised classifier."""
from pathlib import Path
from PIL import UnidentifiedImageError

from .features import ROOT, extract
from .ingest import enumerate_files, read_image
from .labels import NAMES
from .learning import load_model


def predict_image(bundle, raw):
    """Apply local feature extraction and the saved transform to predict one category."""
    features = extract(raw, ROOT / "data/features")
    if features["status"] != "ok":
        raise RuntimeError("OCR or image feature extraction failed.")
    # The saved vocabulary and scaling define exactly the columns seen in training.
    matrix = bundle["transform"].transform([features])
    category = str(bundle["model"].predict(matrix)[0])
    return dict(category=category, category_name=NAMES[category])


def predict_folder(folder, model_path=None, progress=None):
    """Load the fitted model once and return category results or per-file errors."""
    root = Path(folder).expanduser().resolve(strict=True)
    if not root.is_dir():
        raise ValueError("Choose an image folder.")
    bundle = load_model(model_path)
    files = list(enumerate_files(root))
    results = []
    for index, (path, state, note) in enumerate(files, 1):
        row = dict(path=str(path.relative_to(root)), status=state)
        if state == "pending":
            try:
                _, raw = read_image(root, path)
                row.update(predict_image(bundle, raw), status="ok")
            except UnidentifiedImageError:
                row.update(status="error", reason="Unreadable or corrupt image.")
            except (OSError, ValueError, RuntimeError) as error:
                row.update(status="error", reason=str(error))
        else:
            row["reason"] = note
        results.append(row)
        if progress:
            progress(index, len(files))
    return dict(model=bundle["metadata"]["experiment"], items=results)
