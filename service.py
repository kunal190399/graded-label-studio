"""FastAPI endpoints for extraction and print/export handling."""

from contextlib import asynccontextmanager
from typing import Annotated, Literal
import csv
from io import StringIO
import json
import os

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from demo_scan import SAMPLES, sample_png
from label import FIELDS, PRINT_DPI, PRINT_MM, ROOT, decode_image, png_bytes, render_label, validate
from ocr import extract, tesseract_path

MAX_UPLOAD = 10 * 1024 * 1024
Layout = Literal["auto", "slab", "label"]


@asynccontextmanager
async def lifespan(app):
    tesseract_path()
    checkpoint = os.environ.get("LABEL_VLM_CHECKPOINT")
    app.state.vlm = None
    if checkpoint:
        from vlm import TrOCR
        app.state.vlm = TrOCR(checkpoint, os.environ.get("LABEL_VLM_DEVICE", "cpu"))
    yield


app = FastAPI(title="Grade Label Studio", description="Graded-card OCR and print label rendering.", lifespan=lifespan)
app.mount("/ui", StaticFiles(directory=ROOT / "ui"), name="ui")


class LabelOutput(BaseModel):
    fields: dict[str, str] = Field(max_length=12)


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(ROOT / "ui" / "index.html")


@app.get("/api/studio")
def studio_info(request: Request):
    return {"engine": "Tesseract + TrOCR" if request.app.state.vlm else "Tesseract",
            "fields": [{"key": key, "label": label} for key, (label, _) in FIELDS.items()],
            "samples": [{"id": key, "title": fields["card_name"], "source": f"/api/sample/{key}"}
                        for key, fields in SAMPLES.items()],
            "print_mm": PRINT_MM, "dpi": PRINT_DPI}


@app.get("/api/sample/{sample_id}")
def sample(sample_id: str):
    if sample_id not in SAMPLES:
        raise HTTPException(404, "Unknown sample scan.")
    return Response(sample_png(sample_id), media_type="image/png")


@app.post("/api/extract")
async def read_label(
    request: Request,
    layout: Annotated[Layout, Form()] = "auto",
    sample_id: Annotated[str | None, Form()] = None,
    image: Annotated[UploadFile | None, File()] = None,
):
    if bool(sample_id) == (image is not None):
        raise HTTPException(422, "Provide one sample scan or an image file.")
    if image is not None:
        try:
            data = await image.read(MAX_UPLOAD + 1)
        finally:
            await image.close()
        if len(data) > MAX_UPLOAD:
            raise HTTPException(413, "Upload an image under 10 MB.")
    elif sample_id in SAMPLES:
        data = await run_in_threadpool(sample_png, sample_id)
        layout = "slab"
    else:
        raise HTTPException(404, "Unknown sample scan.")
    try:
        picture = await run_in_threadpool(decode_image, data)
        return await run_in_threadpool(extract, picture, layout, request.app.state.vlm)
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    except RuntimeError as error:
        raise HTTPException(503, str(error)) from error


@app.post("/api/export/{kind}")
def export(kind: Literal["png", "csv", "json"], label: LabelOutput, inline: bool = False):
    fields, errors = validate(label.fields)
    if errors:
        raise HTTPException(422, errors)
    disposition = "inline" if inline else "attachment"
    headers = {"Content-Disposition": f'{disposition}; filename="card-label.{kind}"'}
    if kind == "png":
        data = png_bytes(render_label(fields, print_size=True), dpi=PRINT_DPI)
        return Response(data, media_type="image/png", headers=headers)
    if kind == "csv":
        file = StringIO(newline="")
        writer = csv.DictWriter(file, fieldnames=list(FIELDS))
        writer.writeheader()
        writer.writerow({key: ("'" + value if value.startswith(("=", "+", "-", "@")) else value)
                         for key, value in fields.items()})
        return Response(file.getvalue(), media_type="text/csv", headers=headers)
    return Response(json.dumps(fields, indent=2, ensure_ascii=False) + "\n",
                    media_type="application/json", headers=headers)
