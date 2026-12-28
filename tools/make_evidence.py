"""Create a labeled comparison report from the actual bundled OCR run.
The figure is a result report, not an imitation of the application's GUI.
"""
import base64
from io import BytesIO
from pathlib import Path
import json
from PIL import Image, ImageFont, ImageDraw
from web_app import process
from document import ROOT


def main():
    data = process({'demo': True, 'orientation': 'Upright', 'mode': 'Grayscale'})
    folder = ROOT / 'evidence'
    folder.mkdir(exist_ok=True)
    report = {key: val for key,val in data.items() if key not in ('raw_image','enhanced_image')}
    (folder/'demo-results.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    before = Image.open(BytesIO(base64.b64decode(data['raw_image']))).convert('RGB')
    after = Image.open(BytesIO(base64.b64decode(data['enhanced_image']))).convert('RGB')
    before.save(folder/'input.png'); after.save(folder/'enhanced.png')
    bg='#09141e'; panel='#12232e'; ink='#e4f2f7'; muted='#a7bcc8'; accent='#64e6c9'; border='#2b4654'
    canvas=Image.new('RGB',(1600,1100),bg); draw=ImageDraw.Draw(canvas)
    def font(size,bold=False):
        candidates=[f'/usr/share/fonts/truetype/artifacts/dm-sans/DMSans_{"700Bold" if bold else "400Regular"}.ttf',f'/usr/share/fonts/truetype/dejavu/DejaVuSans{"-Bold" if bold else ""}.ttf', 'DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf']
        for file in candidates:
            try:return ImageFont.truetype(file,size)
            except OSError:pass
        return ImageFont.load_default(size=size)
    def t(x,y,text,size=24,bold=False,fill=ink):draw.text((x,y),text,fill=fill,font=font(size,bold))
    def card(x,y,w,h):draw.rounded_rectangle((x,y,x+w,y+h),14,fill=panel,outline=border,width=2)
    t(42,28,'DOCUMENTLENS  /  EXECUTED DEMO',19,True,accent)
    t(40,58,'Image enhancement and OCR',54,True)
    t(43,124,'Actual output from the preserved OpenCV + Tesseract pipeline · synthetic test page',23,False,muted)
    metric=data['metrics']
    for x,label,value,sub in [(40,'BEFORE OCR',f"{metric['cer_before']:.2%}",'Character error rate'),(548,'AFTER OCR',f"{metric['cer_after']:.2%}",'Character error rate'),(1056,'PIPELINE',f"{data['seconds']:.2f}s",'Processing + OCR in this run')]:
        card(x,177,504,105);t(x+17,188,label,17,True,muted);t(x+17,211,value,39,True,accent if x==548 else ink);t(x+225,230,sub,15,False,muted)
    for x,label,im in [(40,'A  ORIGINAL / PREPARED INPUT',before),(815,'B  ENHANCED OUTPUT',after)]:
        card(x,300,745,610);t(x+16,318,label,21,True,accent if x==815 else ink)
        im.thumbnail((691,535),Image.Resampling.LANCZOS)
        xx=x+int((745-im.width)/2);yy=357+int((535-im.height)/2);canvas.paste(im,(xx,yy))
    card(40,930,1520,118)
    t(58,942,'APPLIED STEPS',17,True,muted)
    t(58,969,'  •  '.join(data['steps']),24,True)
    t(58,1008,'This measures one generated page using its known written reference; not general OCR accuracy.',21,False,muted)
    t(41,1067,'Team Computer Vision project · Portfolio workbench revision · Actual processed pixels, not a generated mock-up.',17,False,muted)
    canvas.save(folder/'DocumentLens_Actual_Output.png',optimize=True)
    print('CER {:.2%} → {:.2%}'.format(metric['cer_before'],metric['cer_after']))

if __name__=='__main__':main()
