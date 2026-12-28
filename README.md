# DocumentLens — Book Page Enhancement & OCR

A local image enhancement and OCR workbench derived from a Computer Vision **team coursework** project. This public-facing portfolio revision was built with AI assistance. The original OpenCV filter pipeline and Tesseract OCR implementation remain the foundation; the revision adds a responsive browser workbench, improved desktop controls, a reproducible synthetic demo and additional tests. See [project attribution](TEAM.md).

## Interface preview

![Actual DocumentLens workbench](docs/actual-interface.jpg)

*Actual before/after output on one self-authored synthetic page in the earlier verified run. The public demo uses a different synthetic seed; this is not a general accuracy benchmark.*

[Explore the full portfolio](https://ahmed-khater-datafolio.workspace-934913.chatgpt.site/#projects).

## Features

- Before/after image comparisons and OCR text; grayscale, Otsu and adaptive threshold modes.
- Orientation detection/manual rotation; symptom-based perspective, deskew, noise, illumination and contrast enhancement.
- Optional independent reference text for character and word error rates (CER/WER). Without ground truth, no accuracy score is shown.
- Export actual enhanced PNG and analysis JSON. Clipboard actions and a local browser UI.
- Original Tkinter desktop launcher retained. No external document upload service, account, database or paid API is required.

## Run locally

Install **Python 3.12** and **Tesseract OCR** with English language data. Check `tesseract --version`; Linux users also need Tkinter to use the optional desktop GUI. From the cloned repository root:

```bash
python -m pip install -r requirements.txt
python generate_demo.py
python web_app.py
```

The local browser app opens at `http://127.0.0.1:8765/`. Stop with Ctrl+C. To use a different port: `python web_app.py --port 8766`. Windows users may also run `SETUP_WINDOWS.bat`, then `START_WEB.bat`; the bundled demo is generated when first selected if necessary.

The original desktop interface is available using `python app.py` or `RUN_GUI.bat`. Use the **Try sample** button, or choose any supported image. The web and desktop interfaces execute the same original `run_document` pipeline. Both can process the bundled sample without sharing any personal or third-party book data.

## Reproducible synthetic demonstration

`generate_demo.py` draws a self-authored English practice page, applies deterministic mild noise and a 4.5° rotation and writes the image pair and reference text into `demo_data/`. The generated PNGs are intentionally not committed. This is an illustrative single-page test with known reference text, not a held-out benchmark, production accuracy estimate, or guarantee.

To create actual comparison evidence from the generated demo:

```bash
python -m tools.make_evidence
```

The resulting local `evidence/` folder includes the actual processed pixels, OCR results and a labeled comparison figure, not an AI image mock-up. Results and processing time depend on the Tesseract language data, libraries and machine. None of these generated outputs are tracked by Git.

## Tests

Public tests only use the self-authored sample, generated automatically if absent:

```bash
python -m tools.test_portfolio
python -m py_compile app.py document.py pipeline.py web_app.py generate_demo.py tools/test_portfolio.py
node --check web/app.js  # optional; requires Node.js
```

The four HTTP integration tests serve the actual UI and validate the real OCR pipeline: exact compatibility of demo pixels/text with the original engine, uploaded image and binary output, no reference-backed metric without reference, error handling, cross-origin and path restrictions. Tests run using a loopback server and actual local Tesseract OCR.

### Original coursework regression suite (private data, optional)

The original team project contained about 228 MiB of book/phone/receipt data and saved outputs. The pipeline and two original test files remain, but the corpus and reports are not distributed here. Authorized team members can temporarily add the original `dataset/` and `outputs/` directories from their privately retained archive and run:

```bash
python -m tools.test_project
python -m tools.test_gui    # requires a graphical display; Linux --screenshots additionally needs ImageMagick
```

Original full-dataset tests are not runnable from this public checkout alone. They passed six tests in the private portfolio revision, covering 115 paired stored pages, 40 synthetic examples, 115 custom challenges, real OCR/output orientation and consistency, and UI state safety. The web integration tests are independently runnable with no coursework data. Windows GUI behavior was not visually verified as part of this portfolio revision.

## Source layout

| File | Purpose |
|---|---|
| `pipeline.py`, `document.py` | Original team enhancement, preprocessing, OCR and evaluation metrics |
| `web_app.py`, `web/` | Local web workbench and input validation |
| `app.py` | Original desktop entry, portfolio UX refinements |
| `generate_demo.py`, `demo_data/challenge.txt` | Self-authored reproducible demo |
| `tools/test_portfolio.py` | Public integration tests |
| `tools/test_project.py`, `tools/test_gui.py` | Original suite; private corpus required |
| `demo.py`, `generate_degraded.py`, `evaluate.py` | Original CLI/coursework scripts |

This repository excludes original source-book images, coursework report, student identifiers, teammate personal details, runtime binaries, cache, private configuration, credentials and generated output. It does not redistribute the original dataset or report.
