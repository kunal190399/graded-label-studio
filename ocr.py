"""Extract and reconcile Tesseract and optional image-to-text field candidates."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from threading import BoundedSemaphore
import csv
import os
import shutil
import subprocess

from PIL import Image, ImageOps

from label import FIELDS, OCR_LANG, canonical, label_region, png_bytes

CONFIDENCE_THRESHOLD = 83
MAX_CONCURRENT_SCANS = BoundedSemaphore(2)


@dataclass(frozen=True)
class Candidate:
    value: str | None
    text: str
    confidence: float | None
    source: str
    needs_review: bool
    alternative: str | None = None


def tesseract_path():
    command = os.environ.get("TESSERACT_CMD", "tesseract")
    binary = shutil.which(command)
    if not binary:
        raise RuntimeError("Tesseract is unavailable. Install it or set TESSERACT_CMD to its path.")
    return binary


def field_crops(label):
    return {key: label.crop(box) for key, (_, box) in FIELDS.items()}


def read_tesseract(image, key, executable=None):
    gray = ImageOps.autocontrast(image.convert("L"), cutoff=1)
    gray = ImageOps.expand(gray.resize((gray.width * 2, gray.height * 2), Image.Resampling.LANCZOS),
                           border=16, fill=255)
    command = [executable or tesseract_path(), "stdin", "stdout", "-l", OCR_LANG, "--psm", "7"]
    if key in {"year", "grade", "card_number", "cert_id"}:
        whitelist = "0123456789" if key == "year" else "0123456789.," if key == "grade" else "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-"
        command.extend(["-c", f"tessedit_char_whitelist={whitelist}"])
    command.append("tsv")
    env = {**os.environ, "OMP_THREAD_LIMIT": "1"}
    try:
        result = subprocess.run(command, input=png_bytes(gray), capture_output=True, check=True, timeout=10, env=env)
    except subprocess.TimeoutExpired as error:
        raise RuntimeError("Tesseract timed out on this label.") from error
    except subprocess.CalledProcessError as error:
        raise RuntimeError("Tesseract could not read the label. Check that English traineddata is installed.") from error
    words = []
    for row in csv.DictReader(result.stdout.decode("utf-8", errors="replace").splitlines(), delimiter="\t"):
        text = (row.get("text") or "").strip()
        score = float(row.get("conf") or -1)
        if text and score >= 0:
            words.append((text, score))
    text = " ".join(word for word, _ in words)
    confidence = sum(score * len(word) for word, score in words) / max(1, sum(len(word) for word, _ in words))
    value = canonical(key, text)
    return Candidate(value, text, round(confidence, 2), "Tesseract",
                     value is None or confidence < CONFIDENCE_THRESHOLD)


def merge(key, primary, proposal):
    value = canonical(key, proposal)
    if value is None:
        return primary
    if primary.value is None:
        return Candidate(value, proposal, None, "TrOCR", True)
    if value.casefold() == primary.value.casefold():
        return Candidate(primary.value, primary.text, primary.confidence, "Tesseract + TrOCR", True)
    return Candidate(primary.value, primary.text, primary.confidence, "Tesseract", True, value)


def extract(image, layout="auto", vlm=None):
    label, mode = label_region(image, layout)
    crops = field_crops(label)
    executable = tesseract_path()
    with MAX_CONCURRENT_SCANS, ThreadPoolExecutor(max_workers=3) as worker:
        results = dict(zip(crops, worker.map(lambda key: read_tesseract(crops[key], key, executable), crops)))
    if vlm:
        uncertain = [key for key, value in results.items() if value.needs_review]
        if uncertain:
            proposals = vlm.read([crops[key] for key in uncertain])
            for key, proposal in zip(uncertain, proposals):
                results[key] = merge(key, results[key], proposal)
    return {
        "layout": mode,
        "engine": "Tesseract + TrOCR" if vlm else "Tesseract",
        "fields": {key: asdict(value) for key, value in results.items()},
    }
