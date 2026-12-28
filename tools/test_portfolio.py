"""Integration test: genuine HTTP calls to the packaged local interface."""
import base64
from io import BytesIO
import json
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from http.server import ThreadingHTTPServer
import cv2
import numpy as np
from PIL import Image
from document import read_image, run_document, ROOT
from web_app import Handler


class PortfolioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(1)
        from generate_demo import main as generate_sample
        if not (ROOT / "demo_data" / "challenge.png").exists():
            generate_sample()
        cls.server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        cls.worker = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.worker.start()
        cls.url = f'http://127.0.0.1:{cls.server.server_port}'

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.worker.join(5)

    def get(self, route):
        with urlopen(self.url + route, timeout=10) as response:
            return response.read(), response.headers

    def post(self, payload, *, expected=200, headers=None):
        request = Request(self.url+'/api/process', data=json.dumps(payload).encode(), headers={'Content-Type':'application/json', **(headers or {})})
        if expected == 200:
            with urlopen(request, timeout=60) as response:
                return json.load(response)
        with self.assertRaises(HTTPError) as caught:
            urlopen(request, timeout=10)
        self.assertEqual(caught.exception.code, expected)
        return json.load(caught.exception)

    def test_01_ui_shell_and_assets(self):
        html, headers = self.get('/')
        self.assertIn(b'DocumentLens', html)
        self.assertIn(b'/app.js', html)
        self.assertIn(b'Try included sample',html)
        self.assertIn(b'document.createElement', self.get('/app.js')[0])
        self.assertIn(b'@media', self.get('/styles.css')[0])
        self.assertIn("default-src 'self'", headers['Content-Security-Policy'])
        self.assertEqual(json.loads(self.get('/api/health')[0])['status'],'ok')

    def test_02_demo_matches_original_pipeline_pixels_and_text(self):
        result = self.post({'demo':True,'orientation':'Upright','mode':'Grayscale'})
        direct = run_document(read_image(ROOT/'demo_data/challenge.png'), 'Upright', output_mode='Grayscale')
        self.assertTrue(result['metrics'])
        self.assertEqual(result['raw_text'], direct['raw_text'])
        self.assertEqual(result['enhanced_text'], direct['enhanced_text'])
        for name, source in [('raw_image','prepared'),('enhanced_image','enhanced')]:
            decoded = cv2.imdecode(np.frombuffer(base64.b64decode(result[name]),dtype=np.uint8),cv2.IMREAD_UNCHANGED)
            self.assertTrue(np.array_equal(decoded,direct[source]))
        self.assertTrue(result['steps'])
        print('Actual synthetic CER:', result['metrics']['cer_before'], '->', result['metrics']['cer_after'])

    def test_03_upload_without_reference_and_binary(self):
        encoded=base64.b64encode((ROOT/'demo_data/challenge.png').read_bytes()).decode()
        result=self.post({'image':encoded,'name':'my-page.png','orientation':'Upright','mode':'Adaptive'})
        self.assertIsNone(result['metrics'])
        self.assertEqual(result['filename'],'my-page.png')
        image = Image.open(BytesIO(base64.b64decode(result['enhanced_image'])))
        self.assertTrue(set(np.unique(np.array(image))).issubset({0,255}))
        self.assertGreater(len(result['enhanced_text'].strip()), 20)

    def test_05_block_rebinding_and_limit_concurrency(self):
        from web_app import _slots, MAX_CONCURRENT_JOBS
        self.assertIn('local', self.post({'demo': True}, expected=403,
            headers={'Host':'attacker.invalid', 'Origin':'http://attacker.invalid'})['error'])
        request = Request(self.url+'/api/health', headers={'Host': 'attacker.invalid'})
        with self.assertRaises(HTTPError) as caught:
            urlopen(request, timeout=10)
        self.assertEqual(caught.exception.code, 403)
        for _ in range(MAX_CONCURRENT_JOBS):
            self.assertTrue(_slots.acquire(blocking=False))
        try:
            self.assertIn('capacity', self.post({'demo': True}, expected=503)['error'])
        finally:
            for _ in range(MAX_CONCURRENT_JOBS):
                _slots.release()
        self.assertEqual(self.post({'image':'not!base64'}, expected=400)['error'],
                         'The uploaded image could not be decoded.')

    def test_04_validation_and_cross_origin(self):
        self.assertIn('valid', self.post({'demo':True,'mode':'unknown'},expected=400)['error'])
        self.assertIn('decoded', self.post({'image':'not!base64'},expected=400)['error'])
        self.assertIn('Cross-origin',self.post({'demo':True}, expected=403, headers={'Origin':'http://not-local.invalid'})['error'])
        with self.assertRaises(HTTPError) as caught:
            urlopen(self.url+'/../README.md')
        self.assertEqual(caught.exception.code,404)


if __name__ == '__main__':
    unittest.main(verbosity=2)
