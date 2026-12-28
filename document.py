"""Shared input preparation and OCR for the GUI, demonstration and evaluation.
Raw OCR is measured after the same orientation and size normalization as enhanced OCR.
"""
from pathlib import Path
import os, re, shutil, sys
import cv2
import numpy as np
import pytesseract
from rapidfuzz.distance import Levenshtein
from pipeline import CFG, process_page, binarize

ROOT = Path(__file__).resolve().parent
OCR_CONFIG = "--oem 3 --psm 4"
OCR_TIMEOUT_SECONDS = 30
MIN_PAGE_SIDE = 40
MAX_PAGE_PIXELS = 40_000_000


class OCRTimeoutError(RuntimeError):
    """A Tesseract invocation exceeded its configured deadline."""


def _ocr_call(method, image, **kwargs):
    try:
        return method(image, timeout=OCR_TIMEOUT_SECONDS, **kwargs)
    except RuntimeError as exc:
        if str(exc) == "Tesseract process timeout":
            raise OCRTimeoutError("The OCR engine timed out. Try a smaller page or select Upright manually.") from exc
        raise


def validate_dimensions(width, height):
    """Reject pages too small or so narrow that normalization loses a page axis."""
    if min(width, height) < MIN_PAGE_SIDE or width * height > MAX_PAGE_PIXELS:
        raise ValueError("Use a page between 40 x 40 and 40 megapixels.")
    scale = min(1.0, CFG["max_side"] / max(width, height))
    if round(min(width, height) * scale) < MIN_PAGE_SIDE:
        raise ValueError("The page is too narrow after resizing. Crop it to a readable page.")
if not shutil.which("tesseract") and sys.platform == "win32":
    for base in (os.environ.get("ProgramFiles",r"C:\Program Files"),os.environ.get("ProgramFiles(x86)",r"C:\Program Files (x86)")):
        exe=Path(base)/"Tesseract-OCR"/"tesseract.exe"
        if exe.exists():
            pytesseract.pytesseract.tesseract_cmd=str(exe)
            break

def read_image(path):
    # imdecode supports Unicode paths on Windows.
    data = np.fromfile(str(path), np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Cannot read image: {path}")
    validate_dimensions(img.shape[1], img.shape[0])
    return img

def write_image(path, image):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    ok, data=cv2.imencode(path.suffix.lower(),image)
    if not ok:
        raise ValueError(f"Cannot encode image: {path}")
    data.tofile(str(path))

def resize(img, max_side):
    h,w=img.shape[:2]
    f=min(1,max_side/max(h,w))
    return img if f==1 else cv2.resize(img,(max(1,round(w*f)),max(1,round(h*f))),interpolation=cv2.INTER_AREA)

def rotate(img, degrees):
    if degrees==0: return img
    return cv2.rotate(img, {90:cv2.ROTATE_90_CLOCKWISE,180:cv2.ROTATE_180,270:cv2.ROTATE_90_COUNTERCLOCKWISE}[degrees])

def upright(img):
    # Upright portrait images and wide text crops need no automatic rotation.
    # Camera images in landscape orientation with page-like aspect ratios
    # are checked using identical short OCR reads in four directions.
    h,w=img.shape[:2]
    if not (1.06 < w/h < 1.75):
        return img,0
    def score(a):
        b=resize(a,900)
        t=_ocr_call(pytesseract.image_to_data,b,lang="eng",config="--oem 3 --psm 6",output_type=pytesseract.Output.DICT)
        return sum(sum(c.isalnum() for c in word)*max(0,float(conf))/100
                   for word,conf in zip(t["text"],t["conf"]) if word.strip())
    candidates=[(d,rotate(img,d)) for d in [0,90,180,270]]
    ranked=[(score(a),d,a) for d,a in candidates]
    best=max(ranked,key=lambda x:x[0])
    # Do not rotate marginally better candidates accidentally.
    return (best[2],best[1]) if best[0]>1.10*max(1,ranked[0][0]) else (img,0)

def prepare(img,orientation="Auto"):
    validate_dimensions(img.shape[1], img.shape[0])
    # Normalize before automatic OCR scoring (avoid full-resolution rotated copies).
    img = resize(img, CFG["max_side"])
    if orientation=="Auto":
        img,d=upright(img)
    else:
        d={"Upright":0,"90 CW":90,"180":180,"90 CCW":270}[orientation]
        img=rotate(img,d)
    return resize(img,CFG["max_side"]),d

def ocr(img):
    if img.ndim==3: img=cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
    return _ocr_call(pytesseract.image_to_string,img,lang="eng",config=OCR_CONFIG)

def normalize(text):
    return " ".join(text.replace("\ufeff","").split())

def scores(ref,hyp):
    a,b=normalize(ref),normalize(hyp)
    return (Levenshtein.distance(a,b)/max(1,len(a)),
            Levenshtein.distance(a.split(),b.split())/max(1,len(a.split())))

def aligned_receipt_cer(ref,hyp):
    refs=[normalize(x) for x in ref.splitlines() if normalize(x)]
    hyps=[normalize(x) for x in hyp.splitlines() if normalize(x)]
    used=set(); errors=0
    for line in refs:
        opts=[(Levenshtein.distance(line,x),i) for i,x in enumerate(hyps) if i not in used]
        if opts:
            dist,i=min(opts); used.add(i); errors+=dist
        else: errors+=len(line)
    return errors/max(1,sum(map(len,refs)))

def reference_path(path):
    path=Path(path)
    checks=[path.parent/"gt"/(path.stem+".txt"),path.with_suffix(".txt")]
    m=re.search(r"_D(\d+)_",path.name)
    if m and "smartdocqa" in path.parts:
        checks.append(path.parent.parent/"ground_truth"/f"page_{m.group(1)}.txt")
    return next((p for p in checks if p.exists()),None)

def run_document(img,orientation="Auto",with_text=True,output_mode="Grayscale"):
    prepared, degrees=prepare(img,orientation)
    gray,steps=process_page(prepared)
    binary=binarize(gray,"otsu")
    if output_mode=="Otsu":
        enhanced=binary;steps=steps+["Otsu segmentation"]
    elif output_mode=="Adaptive":
        enhanced=binarize(gray,"adaptive");steps=steps+["adaptive segmentation"]
    else:
        enhanced=gray;steps=steps+["grayscale OCR"]
    result={"prepared":prepared,"enhanced":enhanced,"binary":binary,"rotation":degrees,"steps":steps,"output_mode":output_mode}
    if with_text:
        result.update(raw_text=ocr(prepared),enhanced_text=ocr(enhanced))
    return result
