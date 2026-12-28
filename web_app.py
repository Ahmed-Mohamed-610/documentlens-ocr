"""Local responsive interface for the original enhancement/OCR pipeline.
The server never uploads a document to a third party and binds only to loopback.
"""
from __future__ import annotations
import argparse
import base64
import binascii
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import time
import threading
from urllib.parse import urlsplit
import webbrowser
import cv2
import numpy as np
from document import run_document, scores, read_image, normalize, validate_dimensions, OCRTimeoutError

ROOT = Path(__file__).resolve().parent
ORIENTATIONS = {'Auto', 'Upright', '90 CW', '180', '90 CCW'}
OUTPUT_MODES = {'Grayscale', 'Otsu', 'Adaptive'}
MAX_IMAGE_BYTES = 18_000_000
MAX_JSON_BYTES = 25_000_000
IMAGE_FORMATS = {"PNG", "JPEG", "TIFF", "BMP", "WEBP"}
MAX_CONCURRENT_JOBS = 2
_slots = threading.BoundedSemaphore(MAX_CONCURRENT_JOBS)
_demo_lock = threading.Lock()


def encode_png(image) -> str:
    ok, encoded = cv2.imencode('.png', image)
    if not ok:
        raise ValueError('Unable to encode the image.')
    return base64.b64encode(encoded).decode('ascii')


def decode_image(encoded: str):
    if not isinstance(encoded, str) or len(encoded) > MAX_JSON_BYTES:
        raise ValueError('Select a supported image, no larger than 18 MB.')
    try:
        data = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError('The uploaded image could not be decoded.') from exc
    if not data or len(data) > MAX_IMAGE_BYTES:
        raise ValueError('Select a supported image, no larger than 18 MB.')
    # Read dimensions before OpenCV allocates a large decoded image.
    from io import BytesIO
    from PIL import Image, UnidentifiedImageError
    try:
        with Image.open(BytesIO(data)) as probe:
            if probe.format not in IMAGE_FORMATS:
                raise ValueError('Choose a PNG, JPEG, TIFF, BMP or WebP image.')
            validate_dimensions(probe.width, probe.height)
            if getattr(probe, 'n_frames', 1) != 1:
                raise ValueError('Use a single-page image. Export one frame or TIFF page first.')
            probe.verify()
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError, EOFError) as exc:
        raise ValueError('This image format or resolution could not be decoded.') from exc
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError('The image is damaged or not supported.')
    validate_dimensions(image.shape[1], image.shape[0])
    return image


def process(payload: dict) -> dict:
    if not isinstance(payload, dict):
        raise ValueError('The request must be a JSON object.')
    orientation = payload.get('orientation', 'Auto')
    mode = payload.get('mode', 'Grayscale')
    if not isinstance(orientation, str) or orientation not in ORIENTATIONS or not isinstance(mode, str) or mode not in OUTPUT_MODES:
        raise ValueError('Select a valid orientation and output mode.')
    is_demo = payload.get('demo') is True
    if is_demo:
        path = ROOT / 'demo_data' / 'challenge.png'
        # First-use generation is shared by concurrent requests. Publish no
        # intermediate image to another processing job in this server.
        with _demo_lock:
            if not path.exists():
                from generate_demo import main as generate_sample
                generate_sample()
            image = read_image(path)
            reference = (ROOT / 'demo_data' / 'challenge.txt').read_text(encoding='utf-8')
        filename = 'challenge.png (bundled synthetic demo)'
    else:
        image = decode_image(payload.get('image', ''))
        reference = payload.get('reference', '')
        if not isinstance(reference, str) or len(reference) > 100_000:
            raise ValueError('Reference text must be under 100,000 characters.')
        filename = str(payload.get('name', 'document'))[:200]
    start = time.perf_counter()
    result = run_document(image, orientation, output_mode=mode)
    elapsed = round(time.perf_counter() - start, 2)
    metrics = None
    if normalize(reference):
        before = scores(reference, result['raw_text'])
        after = scores(reference, result['enhanced_text'])
        metrics = {'cer_before': before[0], 'cer_after': after[0],
                   'wer_before': before[1], 'wer_after': after[1]}
    return {
        'filename': filename, 'demo': is_demo, 'orientation': result['rotation'],
        'mode': mode, 'steps': result['steps'], 'seconds': elapsed,
        'size': {'width': int(image.shape[1]), 'height': int(image.shape[0])},
        'prepared_size': {'width': int(result['prepared'].shape[1]), 'height': int(result['prepared'].shape[0])},
        'enhanced_size': {'width': int(result['enhanced'].shape[1]), 'height': int(result['enhanced'].shape[0])},
        'raw_image': encode_png(result['prepared']),
        'enhanced_image': encode_png(result['enhanced']),
        'raw_text': result['raw_text'], 'enhanced_text': result['enhanced_text'],
        'reference': reference if is_demo else '', 'metrics': metrics,
    }


class Handler(BaseHTTPRequestHandler):
    routes = {'/': ('index.html', 'text/html; charset=utf-8'),
              '/styles.css': ('styles.css', 'text/css; charset=utf-8'),
              '/app.js': ('app.js', 'text/javascript; charset=utf-8')}

    def setup(self):
        super().setup()
        self.connection.settimeout(20)

    def send_content(self, content: bytes, content_type: str, status=200):
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(content)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Content-Security-Policy', "default-src 'self'; img-src 'self' data: blob:; script-src 'self'; style-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'")
        try:
            self.end_headers()
            self.wfile.write(content)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True

    def send_json(self, payload, status=200):
        self.send_content(json.dumps(payload, ensure_ascii=False).encode(), 'application/json; charset=utf-8', status)

    def validate_local_host(self):
        # Do not trust arbitrary Host headers, including DNS-rebinding requests.
        port = self.server.server_port
        if self.headers.get('Host') not in {f'127.0.0.1:{port}', f'localhost:{port}'}:
            self.send_json({'error': 'Use the local DocumentLens address.'}, 403)
            return False
        return True

    def do_GET(self):
        if not self.validate_local_host():
            return
        path = urlsplit(self.path).path
        if path == '/api/health':
            self.send_json({'status': 'ok', 'engine': 'Original OpenCV + Tesseract pipeline'})
        elif path in self.routes:
            name, content_type = self.routes[path]
            self.send_content((ROOT / 'web' / name).read_bytes(), content_type)
        else:
            self.send_json({'error': 'Not found'}, 404)

    def do_POST(self):
        if not self.validate_local_host():
            return
        if urlsplit(self.path).path != '/api/process':
            self.send_json({'error': 'Not found'}, 404)
            return
        origin = self.headers.get('Origin')
        if origin and origin not in {f'http://{self.headers.get("Host")}', f'https://{self.headers.get("Host")}'}:
            self.send_json({'error': 'Cross-origin processing requests are not accepted.'}, 403)
            return
        if self.headers.get_content_type() != 'application/json':
            self.send_json({'error': 'Expected a JSON request.'}, 415)
            return
        if self.headers.get('Transfer-Encoding') or len(self.headers.get_all('Content-Length', [])) != 1:
            self.send_json({'error': 'Expected one Content-Length header and no transfer encoding.'}, 400)
            return
        try:
            length = int(self.headers.get('Content-Length', '-1'))
        except ValueError:
            length = -1
        if not 0 < length <= MAX_JSON_BYTES:
            self.send_json({'error': 'Request too large or invalid.'}, 413)
            return
        if not _slots.acquire(blocking=False):
            self.send_json({'error': 'Processing capacity reached. Try again shortly.'}, 503)
            return
        try:
            self.connection.settimeout(20)
            raw = self.rfile.read(length)
            if len(raw) != length:
                raise ValueError('Incomplete request body.')
            payload = json.loads(raw)
            self.send_json(process(payload))
        except (ValueError, json.JSONDecodeError, UnicodeDecodeError) as exc:
            self.send_json({'error': str(exc)}, 400)
        except OCRTimeoutError as exc:
            self.send_json({'error': str(exc)}, 504)
        except TimeoutError:
            self.send_json({'error': 'Request timed out.'}, 408)
        except Exception as exc:
            self.log_error('Processing failed: %s', type(exc).__name__)
            self.send_json({'error': 'The OCR engine could not process this page. Check that Tesseract and English language data are installed.'}, 500)
        finally:
            _slots.release()

    def log_message(self, format, *args):
        # Do not log OCR text, uploaded filenames, or image bytes.
        super().log_message(format, *args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--no-browser', action='store_true')
    args = parser.parse_args()
    server = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
    url = f'http://127.0.0.1:{server.server_port}/'
    print(f'DocumentLens is ready: {url}\nPress Ctrl+C to stop.', flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
