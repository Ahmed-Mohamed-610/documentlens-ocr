"""Command-line demonstration of exactly the same workflow as the GUI."""
import argparse
from pathlib import Path
from document import read_image,write_image,run_document,reference_path,scores,aligned_receipt_cer
def main():
    p=argparse.ArgumentParser()
    p.add_argument("image")
    p.add_argument("--out")
    p.add_argument("--orientation",choices=["Auto","Upright","90 CW","180","90 CCW"],default="Auto")
    p.add_argument("--ref")
    p.add_argument("--output-mode",choices=["Grayscale","Otsu","Adaptive"],default="Grayscale")
    a=p.parse_args()
    path=Path(a.image)
    result=run_document(read_image(path),a.orientation,output_mode=a.output_mode)
    print("Rotation:",result["rotation"],"degrees")
    print("Filters:",", ".join(result["steps"]))
    ref=Path(a.ref) if a.ref else reference_path(path)
    if ref:
        gt=ref.read_text(encoding="utf-8")
        if "phone" in path.parts:
            before=aligned_receipt_cer(gt,result["raw_text"]);after=aligned_receipt_cer(gt,result["enhanced_text"])
            print(f"Line-aligned CER: {before:.2%} -> {after:.2%}")
        else:
            before=scores(gt,result["raw_text"]);after=scores(gt,result["enhanced_text"])
            print(f"CER: {before[0]:.2%} -> {after[0]:.2%}; WER: {before[1]:.2%} -> {after[1]:.2%}")
    print("\n--- Before OCR ---\n",result["raw_text"],"\n--- After OCR ---\n",result["enhanced_text"])
    out=Path(a.out) if a.out else path.with_name(path.stem+"_enhanced.png")
    write_image(out,result["enhanced"]);print("Saved",out)
if __name__=="__main__":main()
