"""Run the same prepared input / OCR configuration as the GUI on every supplied set.
Full texts, raw/enhanced CER and WER (where reference exists), and filter traces are exported.
Receipt CER is annotation-line-aligned and separate from whole-text CER.
"""
import argparse, csv, json, os, statistics, re
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
os.environ.setdefault("OMP_THREAD_LIMIT","1")
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
import cv2
import numpy as np
import pytesseract
from document import ROOT,read_image,write_image,run_document,reference_path,scores,aligned_receipt_cer,OCR_CONFIG,ocr

OUT=ROOT/"outputs"
def items():
    data=ROOT/"dataset"
    groups={"book_scans":"pages/*.jpg","book_crops":"regions/r*.jpg","whole_pages":"fullpages/*.jpg","smartdoc":"smartdocqa/images/*.jpg","receipts":"phone/*.jpg","synthetic":"synthetic/raw/*.png","challenges":"challenges/raw/*.png"}
    pmap={r["file"]:r["item"] for r in csv.DictReader((data/"provenance.csv").open(encoding="utf-8"))}
    region_index=data/"regions/provenance_verified.csv"
    if not region_index.exists(): region_index=data/"regions/index.csv"
    rmap={r["region"]:r["source"] for r in csv.DictReader(region_index.open(encoding="utf-8"))}
    for group,pattern in groups.items():
        for path in sorted(data.glob(pattern)):
            typ=path.stem.split("__")[-1] if group in ("synthetic","challenges") else ""
            book= pmap.get(path.name,"") if group in ("book_scans","whole_pages") else pmap.get(rmap.get(path.stem,""),"") if group=="book_crops" else path.stem.split("__")[0].rsplit("_n",1)[0] if group in ("synthetic","challenges") else ""
            doc="D"+re.search(r"_D(\d+)_",path.name).group(1) if group=="smartdoc" else ""
            ref=reference_path(path)
            yield (group,str(path),str(ref) if ref else "",typ,book,doc)

def output_paths(group, path):
    name = path.stem + ".png"
    data = ROOT/"dataset"
    if group == "book_scans":
        return data/"processed"/name, data/"binary"/name
    if group in ("synthetic","challenges"):
        return data/group/"enhanced"/name, data/group/"binary"/name
    return data/"supplementary_processed"/group/name, None

def evaluate(item):
    cv2.setNumThreads(1)
    group,path,ref,typ,book,doc=item
    path=Path(path)
    img=read_image(path)
    result=run_document(img)
    raw,enhanced=result["raw_text"],result["enhanced_text"]
    row={"group":group,"id":path.stem,"source":str(path.relative_to(ROOT)),"book":book,"document":doc,"degradation":typ,"rotation_deg":result["rotation"],"steps":"; ".join(result["steps"]),"metric":"","raw_cer":"","enhanced_cer":"","raw_wer":"","enhanced_wer":"","otsu_cer":"","raw_chars":len(raw),"enhanced_chars":len(enhanced)}
    if ref:
        reference=Path(ref).read_text(encoding="utf-8")
        if group=="receipts":
            row.update(metric="line-aligned CER",raw_cer=aligned_receipt_cer(reference,raw),enhanced_cer=aligned_receipt_cer(reference,enhanced))
        else:
            cer0,wer0=scores(reference,raw);cer1,wer1=scores(reference,enhanced)
            row.update(metric="whole-text CER/WER",raw_cer=cer0,enhanced_cer=cer1,raw_wer=wer0,enhanced_wer=wer1)
            if group in ("whole_pages","synthetic"):
                row["otsu_cer"]=scores(reference,ocr(result["binary"]))[0]
    enhanced_path, binary_path = output_paths(group, path)
    write_image(enhanced_path, result["enhanced"])
    row["enhanced_image"] = enhanced_path.relative_to(ROOT).as_posix()
    row["binary_image"] = ""
    if binary_path:
        write_image(binary_path, result["binary"])
        row["binary_image"] = binary_path.relative_to(ROOT).as_posix()
    return row,{"group":group,"id":path.stem,"source":row["source"],"reference":str(Path(ref).relative_to(ROOT)) if ref else None,"raw_text":raw,"enhanced_text":enhanced}

def summary(rows):
    def stat(sub):
        if not sub:return {}
        return {"n":len(sub),"raw_cer":statistics.mean(float(r["raw_cer"]) for r in sub),
                "enhanced_cer":statistics.mean(float(r["enhanced_cer"]) for r in sub),
                "better":sum(float(r["enhanced_cer"])<float(r["raw_cer"]) for r in sub),
                "worse":sum(float(r["enhanced_cer"])>float(r["raw_cer"]) for r in sub),
                "same":sum(float(r["enhanced_cer"])==float(r["raw_cer"]) for r in sub)}
    result={"ocr_config":OCR_CONFIG,"tesseract":str(pytesseract.get_tesseract_version()),"opencv":cv2.__version__,"counts":{},"groups":{},"synthetic_types":{}}
    for g in dict.fromkeys(r["group"] for r in rows):
        gr=[r for r in rows if r["group"]==g]
        result["counts"][g]=len(gr)
        result["groups"][g]=stat([r for r in gr if r["metric"]])
    for kind in dict.fromkeys(r["degradation"] for r in rows if r["group"]=="synthetic"):
        sub=[r for r in rows if r["group"]=="synthetic" and r["degradation"]==kind]
        result["synthetic_types"][kind]=stat(sub)
        result["synthetic_types"][kind]["otsu_cer"]=statistics.mean(float(r["otsu_cer"]) for r in sub)
    smart=[r for r in rows if r["group"]=="smartdoc"]
    page_rows=[]
    for d in sorted(set(r["document"] for r in smart)):
        sr=[r for r in smart if r["document"]==d]; ss=stat(sr)
        page_rows.append({"document":d,"raw_cer":ss["raw_cer"],"enhanced_cer":ss["enhanced_cer"]})
    if page_rows:
        result["smartdoc_per_document"]=stat(page_rows)
        with (OUT/"smartdoc_pages.csv").open("w",newline="",encoding="utf-8") as f:
            w=csv.DictWriter(f,fieldnames=page_rows[0].keys());w.writeheader();w.writerows(page_rows)
    return result

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--workers",type=int,default=4); ap.add_argument("--group",choices=["book_scans","book_crops","whole_pages","smartdoc","receipts","synthetic","challenges"]); args=ap.parse_args()
    OUT.mkdir(exist_ok=True)
    jobs=[it for it in items() if not args.group or it[0]==args.group]
    rows=[]
    suffix="_"+args.group if args.group else ""
    with (OUT/f"ocr_text{suffix}.jsonl").open("w",encoding="utf-8") as texts:
        with ProcessPoolExecutor(max_workers=max(1,args.workers)) as ex:
            for i,(r,t) in enumerate(ex.map(evaluate,jobs),1):
                rows.append(r); texts.write(json.dumps(t,ensure_ascii=False)+"\n")
                if i%10==0 or i==len(jobs): print(f"{i}/{len(jobs)} {r['group']}",flush=True)
    with (OUT/f"evaluation{suffix}.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    result=summary(rows)
    (OUT/f"summary{suffix}.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2))
if __name__=="__main__":main()
