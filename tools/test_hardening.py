"""Synthetic, data-free regressions for the local document processing boundary."""
import base64
import json
import socket
import threading
import unittest
from io import BytesIO
from http.server import ThreadingHTTPServer
from unittest.mock import patch
from urllib.request import Request, urlopen
from urllib.error import HTTPError

import cv2
import numpy as np
from PIL import Image
import document
from pipeline import CFG, skew_angle, warp_page
from web_app import Handler, decode_image, process

def image_bytes(size=(80, 80), kind="PNG", pages=1):
    buf = BytesIO()
    imgs = [Image.new("RGB", size, color=(200+i,200+i,200+i)) for i in range(pages)]
    options = dict(save_all=True, append_images=imgs[1:]) if pages > 1 else {}
    imgs[0].save(buf, format=kind, **options)
    return buf.getvalue()

def encode(raw):
    return base64.b64encode(raw).decode("ascii")

class PipelineHardening(unittest.TestCase):
    def test_blank_and_uniform_pages_have_zero_skew(self):
        for value in (0, 127, 255):
            self.assertEqual(skew_angle(np.full((100,100),value,np.uint8)),0)

    def test_skew_search_stays_in_configured_range(self):
        image=np.full((300,240),255,np.uint8)
        for y in range(40,260,20):
            cv2.line(image,(25,y),(210,y),0,2)
        matrix=cv2.getRotationMatrix2D((120,150),15,1)
        rotated=cv2.warpAffine(image,matrix,(240,300),borderMode=cv2.BORDER_REPLICATE)
        self.assertLessEqual(abs(skew_angle(rotated)),CFG["skew_limit"])

    def test_diamond_quad_does_not_duplicate_corners(self):
        image=np.full((300,300),220,np.uint8)
        quad=np.float32([[150,20],[280,150],[150,280],[20,150]])
        # Draw physical quadrants and compare normalized corner interiors.
        cv2.circle(image,(150,30),10,20,-1)
        cv2.circle(image,(270,150),10,60,-1)
        cv2.circle(image,(150,270),10,100,-1)
        cv2.circle(image,(30,150),10,140,-1)
        out=warp_page(image,quad)
        h,w=out.shape
        self.assertGreater(min(h,w),170)
        vals=[out[y,x] for y,x in [(6,6),(6,w-7),(h-7,w-7),(h-7,6)]]
        self.assertEqual(len(set(vals)),4,vals)

    def test_pre_normalized_page_rejects_extreme_aspect_ratio(self):
        with self.assertRaisesRegex(ValueError,"too narrow"):
            document.prepare(np.zeros((40,6400,3),np.uint8),"Upright")
        with self.assertRaisesRegex(ValueError,"too narrow"):
            decode_image(encode(image_bytes((6400,40))))

    def test_resize_before_auto_orientation(self):
        with patch("document.upright",side_effect=lambda image:(image,0)) as auto:
            out,_=document.prepare(np.zeros((1800,1200,3),np.uint8))
        self.assertEqual(max(auto.call_args.args[0].shape[:2]),CFG["max_side"])
        self.assertEqual(out.shape[:2],auto.call_args.args[0].shape[:2])

    def test_format_and_multi_page_restrictions(self):
        self.assertEqual(decode_image(encode(image_bytes())).shape,(80,80,3))
        with self.assertRaisesRegex(ValueError,"Choose a PNG"):
            decode_image(encode(image_bytes(kind="GIF")))
        with self.assertRaisesRegex(ValueError,"single-page"):
            decode_image(encode(image_bytes(kind="TIFF",pages=2)))
        with self.assertRaises(ValueError):
            decode_image(encode(image_bytes()[:35]))

    def test_timeout_translation(self):
        with patch("document.pytesseract.image_to_string",side_effect=RuntimeError("Tesseract process timeout")):
            with self.assertRaises(document.OCRTimeoutError):
                document.ocr(np.zeros((80,80),np.uint8))
        with patch("document.pytesseract.image_to_string",side_effect=RuntimeError("different failure")):
            with self.assertRaisesRegex(RuntimeError,"different failure"):
                document.ocr(np.zeros((80,80),np.uint8))

    def test_bom_only_is_not_independent_reference(self):
        raw=encode(image_bytes())
        # Use a deterministic mock OCR result here; real OCR is covered in test_portfolio.
        result={"prepared":np.full((80,80,3),255,np.uint8),"enhanced":np.full((80,80),255,np.uint8),
                "raw_text":"sample","enhanced_text":"sample","rotation":0,"steps":[]}
        with patch("web_app.run_document",return_value=result):
            data=process({"image":raw,"reference":"\ufeff  \n"})
            self.assertIsNone(data["metrics"])
            self.assertEqual(data["prepared_size"],{"width":80,"height":80})

class HttpHardening(unittest.TestCase):
    def setUp(self):
        self.server=ThreadingHTTPServer(("127.0.0.1",0),Handler)
        self.thread=threading.Thread(target=self.server.serve_forever,daemon=True)
        self.thread.start()
        self.url=f"http://127.0.0.1:{self.server.server_port}"
    def tearDown(self):
        self.server.shutdown();self.server.server_close();self.thread.join(5)

    def test_timeout_is_a_retryable_http_gateway_timeout(self):
        request=Request(self.url+"/api/process",data=b'{"demo":true}',headers={"Content-Type":"application/json"})
        with patch("web_app.process",side_effect=document.OCRTimeoutError("OCR timed out.")):
            with self.assertRaises(HTTPError) as caught:
                urlopen(request,timeout=5)
        self.assertEqual(caught.exception.code,504)
        self.assertIn("timed out",json.load(caught.exception)["error"])

    def test_duplicate_content_length_is_rejected(self):
        body=b'{"demo":true}'
        port=self.server.server_port
        with socket.create_connection(("127.0.0.1",port),timeout=5) as sock:
            req=(f"POST /api/process HTTP/1.0\r\nHost: localhost:{port}\r\nContent-Type: application/json\r\nContent-Length: {len(body)}\r\nContent-Length: 1\r\n\r\n").encode()+body
            sock.sendall(req)
            response=sock.recv(4096)
        self.assertIn(b"400",response.split(b"\r\n",1)[0])

if __name__=="__main__":
    unittest.main(verbosity=2)
