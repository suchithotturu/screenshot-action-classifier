"""Download and verify the shared CLIP encoder during setup, never prediction."""
import hashlib
import os
import tempfile
from pathlib import Path
import requests
from .features import ROOT, CLIP_SHA, portable_ocr
from .learning import DEFAULT_MODEL, load_model
from .labels import CLASSES

CLIP_URL = "https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/6ef1ebc/onnx/vision_model_quantized.onnx"


def prepare():
    target = ROOT/".models/clip/vision.onnx"
    target.parent.mkdir(parents=True,exist_ok=True)
    if not target.is_file() or hashlib.sha256(target.read_bytes()).hexdigest()!=CLIP_SHA:
        print("Downloading CLIP image encoder (about 89 MB)...",flush=True)
        temp = None
        try:
            with requests.get(CLIP_URL,stream=True,timeout=(20,120)) as response:
                response.raise_for_status()
                with tempfile.NamedTemporaryFile(dir=target.parent,delete=False) as out:
                    temp = Path(out.name)
                    digest = hashlib.sha256()
                    for chunk in response.iter_content(chunk_size=1024*1024):
                        out.write(chunk)
                        digest.update(chunk)
            if digest.hexdigest()!=CLIP_SHA:
                raise ValueError("CLIP checksum mismatch; retry setup.")
            os.replace(temp,target)
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)
    model_path = DEFAULT_MODEL
    portable_ocr()
    if not model_path.exists():
        print("OCR and CLIP are ready. Prepare your labeled data, train, and evaluate with --publish.")
        return
    checksum = model_path.with_suffix(".sha256").read_text().strip()
    if hashlib.sha256(model_path.read_bytes()).hexdigest()!=checksum:
        raise ValueError("Fitted classifier checksum mismatch. Restore it from the repository.")
    bundle = load_model()
    assert list(bundle["model"].classes_) == CLASSES
    print("Eight-category classifier ready with RapidOCR.")


if __name__=="__main__":
    prepare()
