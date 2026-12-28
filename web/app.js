'use strict';
const $ = id => document.getElementById(id);
const controls = { file: $('file'), demo: $('demo'), run: $('run'), orientation: $('orientation'), mode: $('mode'), reference: $('reference') };
let selection = null;
let lastResult = null;
let busy = false;
let generation = 0;
let activeRequest = null;
const actions = ['saveimage', 'copyraw', 'copyenhanced', 'export'];
function status(message, error = false) { $('status').textContent = message; $('status').classList.toggle('error', error); }
function setBusy(value) { busy = value; controls.run.disabled = busy || !selection; controls.run.firstChild.textContent = busy ? 'Processing… ' : 'Run pipeline '; controls.run.setAttribute('aria-busy', String(busy)); }
function setActions(value) { actions.forEach(id => $(id).disabled = !value); }
function resetResult() {
  lastResult = null; setActions(false);
  for (const id of ['cerbefore', 'cerafter', 'elapsed']) $(id).textContent = '—';
  for (const id of ['raw', 'enhanced']) { const image = $(id + 'image'); image.hidden = true; image.removeAttribute('src'); $(id + 'empty').hidden = false; $(id + 'text').textContent = 'No text yet.'; }
  $('steps').replaceChildren(chip('Waiting for result'));
  $('metadata').textContent = 'The processed input and output appear here.';
  $('metricnote').textContent = 'CER means character error rate. Without known ground truth, accuracy is not inferred.';
}
function chip(text) { const node = document.createElement('span'); node.className = 'chip'; node.textContent = text; return node; }
function invalidate() { generation++; if (activeRequest) activeRequest.abort(); activeRequest = null; setBusy(false); resetResult(); }
function clearSession() {
  invalidate(); selection = null; controls.reference.value = ''; controls.reference.readOnly = false; controls.file.value = '';
  $('filename').textContent = 'No source selected'; $('clear').disabled = true;
  setBusy(false); status('Session cleared. Choose another image or the bundled sample.');
}
function selectFile(file) {
  if (!file) return;
  invalidate(); selection = null; controls.reference.value = ''; controls.reference.readOnly = false; $('clear').disabled = true;
  if (file.size > 18000000) { $('filename').textContent = 'No source selected'; status('The image exceeds 18 MB. Choose a smaller image.', true); setBusy(false); return; }
  selection = { demo: false, file }; $('clear').disabled = false; $('filename').textContent = file.name; status('Ready. Select the options and run the pipeline.'); setBusy(false);
}
function selectDemo() { invalidate(); selection = { demo: true }; controls.reference.value = ''; controls.reference.readOnly = true; $('clear').disabled = false; $('filename').textContent = 'challenge.png · bundled synthetic sample'; status('Synthetic reference included. Processing the sample…'); setBusy(false); run(); }
function readBase64(file) { return new Promise((resolve, reject) => { const reader = new FileReader(); reader.onerror = reject; reader.onload = () => resolve(String(reader.result).split(',')[1]); reader.readAsDataURL(file); }); }
function render(data) {
  lastResult = data;
  for (const [id, img, txt] of [['raw', data.raw_image, data.raw_text], ['enhanced', data.enhanced_image, data.enhanced_text]]) { $(id + 'image').src = 'data:image/png;base64,' + img; $(id + 'image').hidden = false; $(id + 'empty').hidden = true; $(id + 'text').textContent = txt || '(No text detected)'; }
  const percent = value => (value * 100).toFixed(2) + '%';
  $('cerbefore').textContent = data.metrics ? percent(data.metrics.cer_before) : 'N/A';
  $('cerafter').textContent = data.metrics ? percent(data.metrics.cer_after) : 'N/A';
  $('elapsed').textContent = data.seconds.toFixed(2) + 's';
  $('metadata').textContent = `${data.filename} · ${data.size.width} × ${data.size.height} source · ${data.enhanced_size.width} × ${data.enhanced_size.height} output · Orientation ${data.orientation}° · ${data.mode}`;
  $('steps').replaceChildren(...(data.steps.length ? data.steps : ['No additional filters']).map(chip));
  $('metricnote').textContent = data.metrics ? `Reference-backed result for this page only. WER: ${percent(data.metrics.wer_before)} → ${percent(data.metrics.wer_after)}. The input is orientation/size normalized before OCR.` : 'No reference text supplied; CER and WER cannot be calculated. OCR text is shown without an accuracy claim.';
  if (data.demo) controls.reference.value = data.reference;
  setActions(true);
  status('Complete. Inspect both pages and export the image or analysis.');
}
async function run() {
  if (!selection || busy) return;
  const mine = ++generation; const controller = new AbortController(); activeRequest = controller;
  resetResult(); setBusy(true); status('Enhancing the image and extracting both texts…');
  try {
    const selected = selection;
    const payload = { demo: selected.demo, orientation: controls.orientation.value, mode: controls.mode.value, reference: controls.reference.value };
    if (!payload.demo) { payload.name = selected.file.name; payload.image = await readBase64(selected.file); }
    if (mine !== generation) return;
    const response = await fetch('/api/process', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(payload), signal: controller.signal });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || 'Processing failed.');
    if (mine === generation) render(data);
  } catch (error) { if (mine === generation && error.name !== 'AbortError') status(error.message || 'Processing failed.', true); }
  finally { if (mine === generation) { activeRequest = null; setBusy(false); } }
}
function save(name, blob) { const a = document.createElement('a'); const url = URL.createObjectURL(blob); a.href = url; a.download = name; a.click(); setTimeout(() => URL.revokeObjectURL(url), 1000); }
function copy(id) { const text = $(id).textContent; if (navigator.clipboard && window.isSecureContext) return navigator.clipboard.writeText(text); const area = document.createElement('textarea'); area.value = text; document.body.append(area); area.select(); const ok = document.execCommand('copy'); area.remove(); if (!ok) return Promise.reject(Error('Clipboard unavailable.')); return Promise.resolve(); }
$('dropzone').addEventListener('click', () => controls.file.click());
controls.file.addEventListener('change', () => { selectFile(controls.file.files[0]); controls.file.value=''; });
for (const name of ['dragenter','dragover']) $('dropzone').addEventListener(name, event => { event.preventDefault(); $('dropzone').classList.add('drag'); });
for (const name of ['dragleave','drop']) $('dropzone').addEventListener(name, event => { event.preventDefault(); $('dropzone').classList.remove('drag'); if (name === 'drop') selectFile(event.dataTransfer.files[0]); });
controls.demo.addEventListener('click', selectDemo); controls.run.addEventListener('click', run); $('clear').addEventListener('click', clearSession);
function settingsChanged() { if (selection) { invalidate(); status('Settings changed. Run again to refresh the comparison.'); } }
for (const el of [controls.orientation, controls.mode]) el.addEventListener('change', settingsChanged);
controls.reference.addEventListener('input', settingsChanged);
$('copyraw').addEventListener('click', () => copy('rawtext').then(() => status('Original text copied.')).catch(() => status('Copy failed; select the text manually.', true)));
$('copyenhanced').addEventListener('click', () => copy('enhancedtext').then(() => status('Enhanced text copied.')).catch(() => status('Copy failed; select the text manually.', true)));
$('saveimage').addEventListener('click', () => { if (!lastResult) return; const decoded = Uint8Array.from(atob(lastResult.enhanced_image), value => value.charCodeAt(0)); save('enhanced.png', new Blob([decoded], {type:'image/png'})); });
$('export').addEventListener('click', () => { if (!lastResult) return; const {raw_image,enhanced_image,...rest} = lastResult; save('ocr-analysis.json',new Blob([JSON.stringify(rest,null,2)],{type:'application/json'})); });
setActions(false);
