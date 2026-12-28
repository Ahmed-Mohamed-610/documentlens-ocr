"""Headless integration tests; GUI widget rendering requires a real desktop."""
import csv,json,unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import cv2,numpy as np
from document import ROOT,read_image,write_image,run_document,reference_path,scores
from app import AppState
from generate_degraded import degrade, TYPES

def read_csv(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))

class ProjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data=ROOT/"dataset"
        cv2.setNumThreads(1)

    def test_all_115_saved_pairs(self):
        src=sorted((self.data/"pages").glob("*.jpg"))
        self.assertEqual(len(src),115)
        self.assertEqual(len(list((self.data/"processed").glob("*.png"))),115)
        self.assertEqual(len(list((self.data/"binary").glob("*.png"))),115)
        for p in src:
            r=run_document(read_image(p),with_text=False)
            e=cv2.imread(str(self.data/"processed"/(p.stem+".png")),cv2.IMREAD_GRAYSCALE)
            b=cv2.imread(str(self.data/"binary"/(p.stem+".png")),cv2.IMREAD_GRAYSCALE)
            self.assertTrue(np.array_equal(r["enhanced"],e),p.name)
            self.assertTrue(np.array_equal(r["binary"],b),p.name)
            self.assertTrue(set(np.unique(b)).issubset({0,255}),p.name)

    def test_all_synthetic_pairs(self):
        rows=read_csv((self.data/"synthetic/manifest.csv"))
        self.assertEqual(len(rows),40)
        self.assertEqual(set(Counter(r["type"] for r in rows).values()),{5})
        self.assertEqual(len(set(r["type"] for r in rows)),8)
        perspective=0
        for row in rows:
            p=ROOT/row["raw"]
            reference=ROOT/row["reference"]
            self.assertTrue(reference.exists())
            original=read_image(ROOT/row["source"]);changed=read_image(p)
            self.assertFalse(np.array_equal(original,changed))
            r=run_document(changed,with_text=False)
            e=cv2.imread(str(ROOT/row["enhanced"]),0)
            self.assertTrue(np.array_equal(r["enhanced"],e),p.name)
            b=cv2.imread(str(ROOT/row["binary"]),0)
            self.assertTrue(np.array_equal(r["binary"],b),p.name)
            if row["type"]=="perspective" and "perspective" in r["steps"]:perspective+=1
        self.assertEqual(perspective,5)

    def test_all_115_custom_challenges(self):
        rows = read_csv(self.data/"challenges/manifest.csv")
        self.assertEqual(len(rows), 115)
        self.assertEqual(len({r["book"] for r in rows}), 12)
        self.assertEqual({r["type"] for r in rows}, set(TYPES))
        self.assertEqual({r["source"] for r in rows}, {p.relative_to(ROOT).as_posix() for p in (self.data/"pages").glob("*.jpg")})
        self.assertEqual(len(list((self.data/"challenges/raw").glob("*.png"))),115)
        self.assertEqual(len(list((self.data/"challenges/enhanced").glob("*.png"))),115)
        coverage = read_csv(self.data/"challenges/coverage.csv")
        self.assertEqual(len(coverage),8)
        self.assertEqual(sum(int(r["images"]) for r in coverage),115)
        self.assertTrue(all(int(r["activated"]) == int(r["images"]) for r in coverage))
        for row in rows:
            source = read_image(ROOT/row["source"])
            raw = read_image(ROOT/row["raw"])
            actual = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
            expected = degrade(source, row["type"], int(row["seed"]))
            self.assertTrue(np.array_equal(actual, expected), row["id"])
            self.assertFalse(np.array_equal(actual, cv2.cvtColor(source,cv2.COLOR_BGR2GRAY)), row["id"])
            result = run_document(raw, with_text=False)
            for mode in ("enhanced","binary"):
                saved = cv2.imread(str(ROOT/row[mode]), 0)
                self.assertTrue(np.array_equal(result[mode], saved), row["id"])
            self.assertEqual("; ".join(result["steps"]), row["steps"])

    def test_gui_state_rejects_stale_result(self):
        state=AppState()
        paths=sorted((self.data/"fullpages").glob("*.jpg"))
        state.load(paths[0]); token=state.generation
        state.accept(token,{"enhanced":np.zeros((2,2)),"enhanced_text":"old"})
        self.assertIsNotNone(state.result)
        state.load(paths[1])
        self.assertIsNone(state.result)
        self.assertFalse(state.accept(token,{"enhanced_text":"late results"}))
        self.assertIsNone(state.result)
        self.assertEqual(state.path,paths[1])

    def test_orientation_and_ocr_modes(self):
        image=read_image(self.data/"smartdocqa/images/Sam_M_D5_L3_a5_b10.jpg")
        result=run_document(image)
        self.assertIn(result["rotation"],(90,270))
        self.assertGreater(len(result["enhanced_text"].strip()),50)
        image=read_image(self.data/"fullpages/fromupanishads00john_n0047.jpg")
        for mode in ["Otsu","Adaptive"]:
            r=run_document(image,"Upright",with_text=False,output_mode=mode)
            self.assertTrue(set(np.unique(r["enhanced"])).issubset({0,255}))
        self.assertEqual(scores("abc","abc")[0],0)
        with TemporaryDirectory() as d:
            out=Path(d)/"test.png";write_image(out,result["enhanced"])
            self.assertTrue(out.exists());self.assertIsNotNone(cv2.imread(str(out)))

    def test_output_records_and_sources(self):
        rows=read_csv((ROOT/"outputs/evaluation.csv"))
        counts=Counter(r["group"] for r in rows)
        self.assertEqual(dict(counts),{"book_scans":115,"book_crops":50,"whole_pages":5,"smartdoc":24,"receipts":30,"synthetic":40,"challenges":115})
        texts=[json.loads(l) for l in (ROOT/"outputs/ocr_text.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(texts),379)
        self.assertEqual(len({r["enhanced_image"] for r in rows}),379)
        self.assertTrue(all((ROOT/r["enhanced_image"]).is_file() for r in rows))
        self.assertTrue(all((ROOT/r["binary_image"]).is_file() for r in rows if r["binary_image"]))
        self.assertTrue(all("raw_text" in t and "enhanced_text" in t for t in texts))
        self.assertEqual(len({(t["group"],t["id"]) for t in texts}),379)
        prov=read_csv((self.data/"provenance.csv"))
        self.assertEqual(len(set(r["item"] for r in prov)),12)
        src=read_csv((self.data/"regions/provenance_verified.csv"))
        self.assertEqual(len(src),50)
        self.assertTrue(all((self.data/"pages"/r["source"]).is_file() for r in src))
        self.assertTrue(all(r["otsu_cer"] for r in rows if r["group"] in ("synthetic","whole_pages")))

if __name__=="__main__":
    unittest.main(verbosity=2)
