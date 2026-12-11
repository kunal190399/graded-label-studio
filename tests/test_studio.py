from io import BytesIO
import csv

from fastapi.testclient import TestClient
from PIL import Image

from demo_scan import SAMPLES, sample_png
from label import PRINT_SIZE, decode_image
from ocr import Candidate, extract, merge
from service import app


def test_tesseract_slab_and_label_only():
    for layout in ("slab", "label"):
        result = extract(decode_image(sample_png("nebula", layout)), "auto")
        assert result["layout"] == layout
        assert {key: field["value"] for key, field in result["fields"].items()} == SAMPLES["nebula"]


def test_fallback_requires_review_and_preserves_a_conflicting_primary():
    invalid = Candidate(None, "garbled", 25, "Tesseract", True)
    supplied = merge("grade", invalid, "9.5")
    assert supplied.value == "9.5"
    assert supplied.source == "TrOCR" and supplied.needs_review
    primary = Candidate("9.5", "9.5", 42, "Tesseract", True)
    conflict = merge("grade", primary, "8")
    assert conflict.value == primary.value and conflict.alternative == "8" and conflict.needs_review
    assert merge("grade", primary, "14") == primary


def test_api_extraction_and_print_exports():
    with TestClient(app) as client:
        raw = client.get("/api/sample/nebula")
        assert raw.status_code == 200
        extraction = client.post("/api/extract", files={"image": ("sample.png", raw.content, "image/png")})
        assert extraction.status_code == 200
        assert extraction.json()["fields"]["grade"]["value"] == "9.5"
        fields = {**SAMPLES["nebula"], "grade": "9"}
        request = {"fields": fields}
        assert client.post("/api/export/json", json=request).json() == fields
        response = client.post("/api/export/csv", json=request)
        assert next(csv.DictReader(response.text.splitlines())) == fields
        response = client.post("/api/export/png", json=request)
        assert response.headers["content-disposition"].startswith("attachment")
        with Image.open(BytesIO(response.content)) as image:
            assert image.size == PRINT_SIZE
            assert round(image.info["dpi"][0]) == 600
        assert client.post("/api/export/png", json={"fields": {**fields, "grade": "11"}}).status_code == 422
