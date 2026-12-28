"""Isolated local product test; serve DocumentLens on 127.0.0.1:8767 first."""
from playwright.sync_api import sync_playwright, expect
from pathlib import Path
import json, os
ROOT=Path(__file__).resolve().parent.parent
OUT=Path(os.environ.get('DOCUMENTLENS_EVIDENCE',ROOT/'evidence/browser'))
OUT.mkdir(parents=True,exist_ok=True)
URL=os.environ.get('DOCUMENTLENS_URL','http://127.0.0.1:8767/')
fixture=Path(os.environ.get('DOCUMENTLENS_DEMO',ROOT/'demo_data/challenge.png'))
with sync_playwright() as p:
    browser=p.chromium.launch(executable_path=os.environ.get('CHROMIUM_BIN'),headless=True)
    errors=[]
    desktop=browser.new_page(viewport={'width':1440,'height':1050},device_scale_factor=1,accept_downloads=True)
    desktop.on('pageerror', lambda error: errors.append(str(error)))
    resp=desktop.goto(URL)
    assert resp.status==200
    expect(desktop.locator('#run')).to_be_disabled()
    desktop.locator('#orientation').select_option('Upright')
    desktop.get_by_role('button',name='Try included sample').click()
    expect(desktop.locator('#status')).to_contain_text('Complete.',timeout=90000)
    expect(desktop.locator('#rawimage')).to_be_visible()
    expect(desktop.locator('#enhancedimage')).to_be_visible()
    expect(desktop.locator('#enhancedtext')).to_contain_text('DOCUMENTLENS STUDY NOTES')
    assert desktop.locator('#reference').get_attribute('readonly') is not None
    expect(desktop.locator('#metadata')).to_contain_text('output')
    before=desktop.locator('#cerbefore').inner_text()
    after=desktop.locator('#cerafter').inner_text()
    assert before.endswith('%') and after.endswith('%'),(before,after)
    # Specific OCR values depend on local Tesseract/language data.
    desktop.screenshot(path=OUT/'DocumentLens_Browser_Desktop.png',full_page=True)
    with desktop.expect_download() as info:
        desktop.locator('#export').click()
    d=info.value
    result=json.loads(Path(d.path()).read_text())
    assert result['metrics'] and result['demo'] is True
    with desktop.expect_download() as info:
        desktop.locator('#saveimage').click()
    d=info.value
    assert Path(d.path()).read_bytes().startswith(b'\x89PNG')
    desktop.locator('#file').set_input_files(fixture)
    expect(desktop.locator('#run')).to_be_enabled()
    desktop.locator('#mode').select_option('Adaptive')
    desktop.locator('#run').click()
    expect(desktop.locator('#status')).to_contain_text('Complete.',timeout=90000)
    expect(desktop.locator('#cerbefore')).to_have_text('N/A')
    expect(desktop.locator('#cerafter')).to_have_text('N/A')
    # Typing reference text must immediately invalidate the previous analysis,
    # not leave export enabled until focus moves away.
    desktop.locator("summary").click()
    desktop.locator("#reference").fill((ROOT/"demo_data/challenge.txt").read_text())
    expect(desktop.locator("#export")).to_be_disabled()
    expect(desktop.locator("#cerafter")).to_have_text("—")
    desktop.locator("#run").click()
    expect(desktop.locator("#status")).to_contain_text("Complete.",timeout=90000)
    assert desktop.locator("#cerafter").inner_text().endswith("%")
    desktop.get_by_role("button",name="Clear session").click()
    expect(desktop.locator("#run")).to_be_disabled()
    expect(desktop.locator("#export")).to_be_disabled()
    expect(desktop.locator("#rawimage")).to_be_hidden()
    expect(desktop.locator("#enhancedtext")).to_have_text("No text yet.")
    expect(desktop.locator("#filename")).to_have_text("No source selected")
    mobile=browser.new_page(viewport={'width':390,'height':844},device_scale_factor=1,is_mobile=True,has_touch=True)
    mobile.on('pageerror',lambda error: errors.append(str(error)))
    assert mobile.goto(URL).status==200
    assert mobile.evaluate('document.documentElement.scrollWidth <= innerWidth')
    mobile.locator('#orientation').select_option('Upright')
    mobile.get_by_role('button',name='Try included sample').click()
    expect(mobile.locator('#status')).to_contain_text('Complete.',timeout=90000)
    expect(mobile.locator('#cerafter')).to_have_text(after)
    assert mobile.evaluate('document.documentElement.scrollWidth <= innerWidth')
    mobile.screenshot(path=OUT/'DocumentLens_Browser_Mobile.png',full_page=True)
    assert not errors,errors
    browser.close()
    print(f'Desktop 1440x1050, mobile 390x844 | bundled synthetic upright grayscale OCR {before} -> {after}')
    print('PASS: real UI renders, sample processing, raw/enhanced images and text, actual JSON/PNG downloads, reference edit invalidates stale analysis, clear removes outputs, actual upload without reference yields N/A metrics, mobile no horizontal overflow, no page errors')
