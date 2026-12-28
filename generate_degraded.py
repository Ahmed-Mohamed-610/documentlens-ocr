"""Reproducibly create labelled artificial degradation pairs from actual book scans.
Original sources remain untouched. PNG preserves the generated pixel-level damage.
"""
import csv
from pathlib import Path
import cv2
import numpy as np
from document import ROOT, read_image, write_image, run_document

BASE=ROOT/"dataset"/"fullpages"
OUT=ROOT/"dataset"/"synthetic"
TYPES=("gaussian_noise","salt_pepper","periodic_noise","blur","skew","shadow","low_contrast","perspective")
PARAMS={
 "gaussian_noise":"sigma=20, independent Gaussian grain",
 "salt_pepper":"3% isolated black/white pixels",
 "periodic_noise":"vertical sinusoid, period=8 px, amplitude=38",
 "blur":"Gaussian kernel 7x7, sigma=1.6",
 "skew":"4.5 degree in-plane rotation",
 "shadow":"smooth asymmetric illumination, 0.45-1.0 gain",
 "low_contrast":"linear compression, gain=0.34, offset=100",
 "perspective":"projective warp onto dark surround; full page remains visible",
}

def degrade(img, kind, seed):
    g=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    h,w=g.shape
    rng=np.random.default_rng(seed)
    f=g.astype(np.float32)
    if kind=="gaussian_noise":
        return np.clip(f+rng.normal(0,20,g.shape),0,255).astype(np.uint8)
    if kind=="salt_pepper":
        p=rng.random(g.shape); g[p<.015]=0; g[p>.985]=255; return g
    if kind=="periodic_noise":
        return np.clip(f+38*np.sin(np.arange(w)[None,:]*2*np.pi/8),0,255).astype(np.uint8)
    if kind=="blur": return cv2.GaussianBlur(g,(7,7),1.6)
    if kind=="skew":
        pad=cv2.copyMakeBorder(g,40,40,40,40,cv2.BORDER_CONSTANT,value=int(np.median(g)))
        ho,wo=pad.shape
        m=cv2.getRotationMatrix2D((wo/2,ho/2),4.5,1)
        return cv2.warpAffine(pad,m,(wo,ho),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
    if kind=="shadow":
        yy,xx=np.mgrid[0:h,0:w]
        gain=1-.55*np.exp(-((xx/(w*.7))**2+(yy/(h*.85))**2))
        return np.clip(f*gain,0,255).astype(np.uint8)
    if kind=="low_contrast": return np.clip(f*.34+100,0,255).astype(np.uint8)
    if kind=="perspective":
        # A simulated photo on a dark desk, with a light neutral paper border.
        g=cv2.copyMakeBorder(g,18,18,18,18,cv2.BORDER_CONSTANT,value=245)
        h,w=g.shape
        cw,ch=w+150,h+120
        src=np.float32([[0,0],[w-1,0],[w-1,h-1],[0,h-1]])
        dst=np.float32([[95,35],[cw-35,85],[cw-68,ch-32],[32,ch-70]])
        m=cv2.getPerspectiveTransform(src,dst)
        return cv2.warpPerspective(g,m,(cw,ch),borderValue=44)
    raise ValueError(kind)

def generate(sources, out, all_types, seed_base):
    """Create paired raw and enhanced PNGs and a reproducible manifest."""
    rows = []
    for i, source in enumerate(sorted(sources)):
        img = read_image(source)
        reference = source.parent/"gt"/(source.stem+".txt")
        kinds = TYPES if all_types else (TYPES[i % len(TYPES)],)
        for kind in kinds:
            seed = seed_base + i*100 + TYPES.index(kind)
            name = source.stem + "__" + kind
            raw = out/"raw"/(name+".png")
            enhanced = out/"enhanced"/(name+".png")
            binary = out/"binary"/(name+".png")
            write_image(raw, degrade(img, kind, seed))
            result = run_document(read_image(raw), with_text=False)
            write_image(enhanced, result["enhanced"])
            write_image(binary, result["binary"])
            gt = None
            if reference.exists():
                gt = out/"raw"/"gt"/(name+".txt")
                gt.parent.mkdir(parents=True, exist_ok=True)
                gt.write_text(reference.read_text(encoding="utf-8"), encoding="utf-8")
            rows.append(dict(
                id=name, source=source.relative_to(ROOT).as_posix(),
                book=source.stem.rsplit("_n",1)[0], type=kind,
                parameters=PARAMS[kind], seed=seed, origin="synthetic_from_real_scan",
                raw=raw.relative_to(ROOT).as_posix(), enhanced=enhanced.relative_to(ROOT).as_posix(),
                binary=binary.relative_to(ROOT).as_posix(),
                reference=gt.relative_to(ROOT).as_posix() if gt else "",
                steps="; ".join(result["steps"])))
    with (out/"manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer=csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"{out.name}: {len(rows)} labelled raw/enhanced/binary triples", flush=True)
    if out.name == "challenges":
        filters = ("Gaussian-weighted bilateral","selective median","notch","unsharp",
                   "deskew","shadow","gentle CLAHE","perspective")
        with (out/"coverage.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["degradation","images","intended_filter","activated"])
            for kind, token in zip(TYPES, filters):
                cases = [row for row in rows if row["type"] == kind]
                writer.writerow([kind, len(cases), token, sum(token in row["steps"] for row in cases)])


def main():
    # 40 controlled comparisons with reference text (five pages x eight types).
    generate(BASE.glob("*.jpg"), OUT, True, 20261221)
    # One simulated challenge for every original physical scan: 115 across 12 books.
    generate((ROOT/"dataset/pages").glob("*.jpg"), ROOT/"dataset/challenges", False, 20261222)


if __name__ == "__main__":
    main()
