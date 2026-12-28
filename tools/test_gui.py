"""Real desktop GUI smoke test; runs widgets and OCR, with scripted file chooser paths.

Requires a graphical display. On Linux, optional --screenshots uses ImageMagick
import to capture the actual Tk window, not a reconstructed image.
"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import tkinter as tk
from unittest.mock import patch

import cv2
import numpy as np
from app import App
from document import ROOT, read_image

CASES = [
    ("01_perspective", "synthetic/raw/eveningswitholds00gbed_n0106__perspective.png"),
    ("02_skew", "synthetic/raw/fromupanishads00john_n0047__skew.png"),
    ("03_salt_pepper", "synthetic/raw/s0id11783720_n0367__salt_pepper.png"),
    ("04_phone_capture", "smartdocqa/images/Sam_M_D5_L3_a5_b10.jpg"),
    ("05_real_scan", "pages/collectionsfro00blan_n0091.jpg"),
    ("06_custom_challenge", "challenges/raw/holybiblecontain00buff_n0510__gaussian_noise.png"),
]

def wait_for_result(root, app):
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        root.update()
        if not app.busy and app.state.result is not None:
            root.update_idletasks()
            return app.state.result
        if not app.busy and app.state.result is None:
            raise AssertionError("GUI stopped before producing a result")
        time.sleep(.03)
    raise AssertionError("GUI processing timed out")

def screenshot(root, name):
    exe = shutil.which("import")
    if not exe:
        raise RuntimeError("ImageMagick import is required for --screenshots")
    path = ROOT / "outputs/screenshots" / (name + ".png")
    path.parent.mkdir(parents=True, exist_ok=True)
    root.update()
    subprocess.run([exe, "-window", str(root.winfo_id()), str(path)], check=True)
    assert path.stat().st_size > 10000
    return path.relative_to(ROOT).as_posix()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--screenshots", action="store_true")
    args = parser.parse_args()
    root = tk.Tk()
    app = App(root)
    root.update()
    records = []
    messages = []
    def unexpected_dialog(title, message):
        messages.append((title, message))
        raise AssertionError(f"{title}: {message}")
    try:
        assert str(app.run_btn.cget("state")) == "disabled"
        assert str(app.save_btn.cget("state")) == "disabled"
        with tempfile.TemporaryDirectory() as tmp, patch("app.messagebox.showerror", side_effect=unexpected_dialog):
            for label, filename in CASES:
                path = ROOT / "dataset" / filename
                with patch("app.filedialog.askopenfilename", return_value=str(path)):
                    app.open_btn.invoke()
                root.update()
                assert app.state.path == path
                assert app.state.result is None
                assert not app.text_boxes["raw"].get("1.0", "end-1c")
                assert str(app.save_btn.cget("state")) == "disabled"
                assert str(app.copy_btn.cget("state")) == "disabled"
                assert all(str(b.cget("state"))=="disabled" for b in app.text_copy_buttons)
                assert app.image_labels[0].image is not None
                app.run_btn.invoke()
                result = wait_for_result(root, app)
                assert app.image_labels[1].image is not None
                assert str(app.save_btn.cget("state")) == "normal"
                status = app.info.cget("text")
                if not filename.startswith(("pages/","challenges/")): assert "CER:" in status, status
                if "smartdocqa/" in filename: assert result["rotation"] in (90,270)
                for key in ("raw", "enhanced"):
                    assert app.text_boxes[key].get("1.0", "end-1c") == result[key+"_text"]
                    assert len(result[key+"_text"].strip()) > 20
                shot = screenshot(root, label) if args.screenshots else None
                app.copy_btn.invoke()
                root.update()
                assert root.clipboard_get() == result["enhanced_text"]
                app.text_copy_buttons[0].invoke()
                root.update()
                assert root.clipboard_get() == result["raw_text"]
                saved = Path(tmp) / (label + ".png")
                with patch("app.filedialog.asksaveasfilename", return_value=str(saved)):
                    app.save_btn.invoke()
                assert saved.exists()
                assert np.array_equal(cv2.imread(str(saved), cv2.IMREAD_GRAYSCALE), result["enhanced"])
                records.append({"case": filename, "mode": "Grayscale", "status": status,
                                "screenshot": shot, "copy_both": True, "saved_png_verified": True})
                print(f"PASS {filename}: {status}", flush=True)
            # Use the third, degraded page for both segmentation modes.
            with patch("app.filedialog.askopenfilename", return_value=str(ROOT/"dataset"/CASES[2][1])):
                app.open_btn.invoke()
            for mode in ("Otsu", "Adaptive"):
                app.output_mode.set(mode)
                app.run_btn.invoke()
                result = wait_for_result(root, app)
                assert set(np.unique(result["enhanced"])).issubset({0,255})
                assert len(result["enhanced_text"].strip()) > 20
                records.append({"case": CASES[2][1], "mode": mode, "binary_verified": True,
                                "status": app.info.cget("text")})
                print(f"PASS {mode} output mode (binary and OCR)", flush=True)
            # A smaller ordinary desktop should still show the entire control bar.
            root.geometry("1080x710")
            root.update()
            until=time.monotonic()+.6
            while time.monotonic()<until:
                root.update();time.sleep(.03)
            for label in app.image_labels:
                assert label.image.width() <= label.winfo_width()-4
                assert label.image.height() <= label.winfo_height()-4, (label.image.height(),label.winfo_height())
            assert app.save_btn.winfo_rootx()+app.save_btn.winfo_width() <= root.winfo_rootx()+root.winfo_width()
            assert app.text_boxes["enhanced"].winfo_rooty()+app.text_boxes["enhanced"].winfo_height() <= root.winfo_rooty()+root.winfo_height()
            print("PASS 1080x710 minimum window control layout and image fit", flush=True)
        assert not messages
        (ROOT/"outputs/gui_test_results.json").write_text(json.dumps({"platform": "Linux" if __import__("sys").platform.startswith("linux") else __import__("sys").platform,"test":"Actual Tk widgets; file paths injected into dialog callbacks; real OCR, clipboard, saves", "checks":records, "minimum_window_layout":"pass"}, indent=2), encoding="utf-8")
        print("All GUI smoke tests passed.", flush=True)
    finally:
        root.destroy()

if __name__ == "__main__":
    main()
