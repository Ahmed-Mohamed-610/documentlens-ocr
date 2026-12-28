# DocumentLens — Book Page Enhancement & OCR

[![Automated verification](https://github.com/Ahmed-Mohamed-610/documentlens-ocr/actions/workflows/quality.yml/badge.svg?branch=main)](https://github.com/Ahmed-Mohamed-610/documentlens-ocr/actions/workflows/quality.yml)

A local image enhancement and OCR workbench derived from a Computer Vision **team coursework** project. This repository presents a tested portfolio revision of that project. The original OpenCV filter pipeline and Tesseract OCR implementation remain the foundation; the revision adds a responsive browser workbench, improved desktop controls, a reproducible synthetic demo and additional tests. See [project attribution](TEAM.md).

## Interface preview

![Actual DocumentLens workbench](docs/local-browser-desktop.jpg)

*Earlier verified desktop browser capture on the included self-authored synthetic page: Upright, Grayscale settings. Single-page demonstration, not a benchmark. [Mobile screenshot](docs/local-browser-mobile.jpg) and [earlier verified screenshot](docs/actual-interface.jpg) are retained.*

[Explore the full portfolio](https://ahmed-mohamed-610.github.io/portfolio/#projects).

## Features

- Before/after image comparisons and OCR text; grayscale, Otsu and adaptive threshold modes.
- Orientation detection/manual rotation; symptom-based perspective, deskew, noise, illumination and contrast enhancement.
- Optional independent reference text for character and word error rates (CER/WER). Without ground truth, no accuracy score is shown.
- Export actual enhanced PNG and analysis JSON. Clipboard actions and a local browser UI. Explicit session clearing resets image/text results and exports; changing the reference invalidates stale results immediately.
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
python -m tools.test_hardening
python -m py_compile app.py document.py pipeline.py web_app.py generate_demo.py tools/test_portfolio.py tools/test_hardening.py
node --check web/app.js  # optional; requires Node.js
```

The five HTTP integration tests serve the actual UI and validate the real OCR pipeline: exact compatibility of demo pixels/text with the original engine, uploaded image and binary output, no reference-backed metric without reference, error handling, cross-origin, DNS-rebinding Host checks, bounded concurrent processing, and path restrictions. Individual OCR subprocesses time out after 30 seconds. Tests run using a loopback server and actual local Tesseract OCR.

### Second revision: geometry, input boundary and result integrity

- Reject oversized or extremely narrow pages before expensive server-side OpenCV decoding; enforce a single supported image frame and verify the file structure. This avoids silently accepting multipage TIFF/animated WebP or geometry that collapses during resizing.
- Normalize to the pipeline's maximum side before automatic orientation scoring instead of retaining large rotated candidates. Preserve the original enhancement logic and verify the synthetic sample result.
- Order distinct corners around the centroid when a diamond-shaped quadrilateral ties the usual extrema. Blank/uniform pages no longer gain a false skew correction; refinement remains within the configured skew limit. Rotate binary masks with nearest-neighbor interpolation.
- Return a descriptive HTTP 504 when a Tesseract invocation times out; reject ambiguous HTTP body framing and incomplete requests. Set the socket deadline before header parsing; serialize first-use synthetic sample generation.
- Show both source and enhanced image dimensions. Keep the bundled reference fixed, reject BOM/whitespace-only references as absent, invalidate export and metrics on reference edits, and provide a Clear session control. Clearing removes browser output but an already-running local OCR job may finish on the server.
- Add ten targeted synthetic regressions and automated GitHub Actions checks alongside the original five HTTP tests. The enhanced browser acceptance test also checks reference editing, fixed demo reference and session clearing.

No original coursework dataset is needed for these checks.

### Original coursework regression suite (private data, optional)

The original team project contained about 228 MiB of book/phone/receipt data and saved outputs. The pipeline and two original test files remain, but the corpus and reports are not distributed here. Authorized team members can temporarily add the original `dataset/` and `outputs/` directories from their privately retained archive and run:

```bash
python -m tools.test_project
python -m tools.test_gui    # requires a graphical display; Linux --screenshots additionally needs ImageMagick
```

Original full-dataset tests are not runnable from this public checkout alone. They passed six tests in the private portfolio revision, covering 115 paired stored pages, 40 synthetic examples, 115 custom challenges, real OCR/output orientation and consistency, and UI state safety. The web integration tests are independently runnable with no coursework data. Windows GUI behavior was not visually verified as part of this portfolio revision.

### Verified rerun

With Python 3.12, Tesseract English data and the pinned dependencies, all five public HTTP tests, ten second-revision regressions and JavaScript syntax validation passed. On the bundled synthetic page in this environment, upright grayscale OCR CER changed from 2.16% to 0.24% after enhancement. This result is specific to one generated page and settings, not an independent accuracy benchmark.

### Optional browser acceptance test

With the core dependencies installed, install Playwright and its Chromium browser:

```bash
python -m pip install playwright
python -m playwright install chromium
python generate_demo.py
python web_app.py --port 8767 --no-browser
```

In a second terminal, run `python tools/test_browser.py`. This exercises the local HTTP application using headless Chromium on desktop and mobile viewports, tests the real OCR sample, checks file upload/reference-backed metrics, verifies PNG and JSON downloads, and writes screenshots under `evidence/browser/`. Set `CHROMIUM_BIN` only if selecting an existing compatible executable; otherwise use Playwright's installed Chromium.

Verified second-revision local rerun: desktop and mobile rendering passed, no mobile horizontal overflow or browser page errors, genuine sample CER 2.16% → 0.24%, upload without reference returned N/A metrics, editing the reference invalidated old results, and Clear session removed output. Current screenshots are generated by the browser test under `evidence/browser/`; the images above retain earlier verified captures. Browser tests are local, not hosted CI.

## Source layout

| File | Purpose |
|---|---|
| `pipeline.py`, `document.py` | Original team enhancement, preprocessing, OCR and evaluation metrics |
| `web_app.py`, `web/` | Local web workbench and input validation |
| `app.py` | Original desktop entry, portfolio UX refinements |
| `generate_demo.py`, `demo_data/challenge.txt` | Self-authored reproducible demo |
| `tools/test_portfolio.py`, `tools/test_hardening.py` | Public integration and hardening regression tests |
| `tools/test_project.py`, `tools/test_gui.py` | Original suite; private corpus required |
| `demo.py`, `generate_degraded.py`, `evaluate.py` | Original CLI/coursework scripts |

This repository excludes original source-book images, coursework report, student identifiers, teammate personal details, runtime binaries, cache, private configuration, credentials and generated output. It does not redistribute the original dataset or report.
