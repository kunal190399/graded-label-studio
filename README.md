# Grade Label Studio

Extract six fields from graded trading-card labels, review the values, and export consistent labels for catalogue printing. The app uses Tesseract for the initial read and can load a fine-tuned Hugging Face TrOCR checkpoint for uncertain fields.

![Grade Label Studio extracting six structured values from the Violet Nebula sample slab](docs/label-extraction.jpg)

![A print preview of the Ember Ridge label after the reviewer corrected the year](docs/label-print.jpg)

## Run locally

Use Python 3.12 and Tesseract 5 with the English data installed. On macOS, use `brew install tesseract`. On Debian or Ubuntu, use `sudo apt install tesseract-ocr tesseract-ocr-eng`.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
uvicorn service:app --host 127.0.0.1 --port 8000
```

Open [Grade Label Studio](http://127.0.0.1:8000/), choose a sample or upload a scan, and select **Extract fields**. Use the fictional Aster Archive layout on an aligned slab or crop the whole label to its edges. The six regions are defined in `label.py`. For a different label design, update the crop geometry and validate on representative scans.

**Preview label** uses the edited values. Download a nominal 60 × 20 mm PNG at 600 dpi (1417 × 472 px) or export a CSV or JSON record. The FastAPI [schema and request examples](http://127.0.0.1:8000/docs) are available while the app is running. Set `TESSERACT_CMD` to use a specific Tesseract executable.

## Reproduce the dataset and train

```sh
python -m pip install -r requirements-dev.txt
dvc repro
python -m pytest -q

python -m pip install -r requirements-vlm.txt
python train_vlm.py data/labels --output models/trocr-labels
LABEL_VLM_CHECKPOINT=models/trocr-labels uvicorn service:app --host 127.0.0.1 --port 8000
```

The DVC stage and lockfile version the seeded generation recipe, font and code dependencies, and the hashes for 72 synthetic images and their manifest. A clone can regenerate the fixture with `dvc repro`. The manifest records a train, validation or test split and a capture condition for each label.

Fine-tuning starts from `microsoft/trocr-small-printed` and updates the final decoder block and output projection on labelled field crops. The app queries TrOCR on missing or low-confidence Tesseract fields. An alternative reading is shown during review when the two engines disagree. A new TrOCR value still requires review.

## Validation

```sh
python dataset.py evaluate data/labels --split test
python dataset.py evaluate data/labels --split test --checkpoint models/trocr-labels
```

The demo test split contains 12 labels and 72 field instances. A four-update TrOCR smoke run (`--batch 2 --max-steps 4`) was used to exercise the hybrid path before taking the screenshots.

| Field | Tesseract precision | Tesseract recall | Hybrid precision | Hybrid recall |
| --- | ---: | ---: | ---: | ---: |
| Card name | 100.0% | 100.0% | 100.0% | 100.0% |
| Set | 100.0% | 100.0% | 100.0% | 100.0% |
| Year | 83.3% | 83.3% | 83.3% | 83.3% |
| Card number | 91.7% | 91.7% | 91.7% | 91.7% |
| Certification ID | 75.0% | 75.0% | 75.0% | 75.0% |
| Grade | 100.0% | 83.3% | 100.0% | 100.0% |

Field accuracy was **88.9%** for Tesseract and **91.7%** with TrOCR fallback. These figures count exact normalised values before manual review. Heavy compression produced the lowest accuracy in the fixture. The portfolio's 5,000-label result and manual-entry savings require the original data and workflow measurements.

See the [art and font credits](demo/ATTRIBUTION.md) for the sample visuals.
