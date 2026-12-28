"""Desktop Tkinter interface for the same document pipeline as evaluate.py."""
from dataclasses import dataclass
from pathlib import Path
import sys
import threading
import queue
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import cv2
from PIL import Image, ImageTk
from document import read_image, write_image, run_document, reference_path, scores, aligned_receipt_cer

BG="#eef4f7"; INK="#12293a"; MUTED="#587383"; ACCENT="#13856e"

@dataclass
class AppState:
    path: Path|None=None
    image: object=None
    result: dict|None=None
    generation: int=0

    def load(self,path):
        new=read_image(path)  # if reading fails, keep the prior document intact
        self.path=Path(path)
        self.image=new
        self.result=None
        self.generation+=1

    def accept(self,generation,result):
        if generation!=self.generation:
            return False
        self.result=result
        return True

class App:
    def __init__(self,root):
        self.root=root; self.state=AppState(); self.pending=queue.Queue(); self.busy=False
        root.title("DocumentLens | Book Page Enhancement & OCR")
        root.geometry("1200x880");root.minsize(1080,710);root.configure(bg=BG)
        style=ttk.Style(); style.theme_use("clam")
        style.configure("TFrame",background=BG);style.configure("TLabel",background=BG,foreground=INK)
        style.configure("Heading.TLabel",font=("Segoe UI",20,"bold"))
        style.configure("Sub.TLabel",foreground=MUTED,font=("Segoe UI",10))
        style.configure("TButton",padding=(10,7),font=("Segoe UI",10))
        style.configure("Run.TButton",background=ACCENT,foreground="white",font=("Segoe UI",10,"bold"))
        style.map("Run.TButton",background=[("active","#12546c"),("disabled","#91a6b3")])
        ttk.Label(root,text="DocumentLens | Book Page Enhancement & OCR",style="Heading.TLabel").pack(anchor="w",padx=18,pady=(14,2))
        ttk.Label(root,text="Compare the original page, enhanced page and both extracted texts.",style="Sub.TLabel").pack(anchor="w",padx=18,pady=(0,10))
        bar=ttk.Frame(root);bar.pack(fill="x",padx=18,pady=(0,8))
        self.open_btn=ttk.Button(bar,text="Open image",command=self.open_image);self.open_btn.pack(side="left",padx=(0,8))
        self.demo_btn=ttk.Button(bar,text="Try sample",command=self.open_demo); self.demo_btn.pack(side="left",padx=(0,8))
        ttk.Label(bar,text="Orientation").pack(side="left",padx=(2,6))
        self.orientation=tk.StringVar(value="Auto")
        ttk.Combobox(bar,textvariable=self.orientation,values=("Auto","Upright","90 CW","180","90 CCW"),state="readonly",width=10).pack(side="left",padx=(0,10))
        ttk.Label(bar,text="Output").pack(side="left",padx=(0,6))
        self.output_mode=tk.StringVar(value="Grayscale")
        ttk.Combobox(bar,textvariable=self.output_mode,values=("Grayscale","Otsu","Adaptive"),state="readonly",width=10).pack(side="left",padx=(0,10))
        self.run_btn=ttk.Button(bar,text="Run pipeline",style="Run.TButton",command=self.run_pipeline);self.run_btn.pack(side="left",padx=(0,8))
        self.copy_btn=ttk.Button(bar,text="Copy OCR",command=lambda:self.copy_text("enhanced"));self.copy_btn.pack(side="left",padx=(0,8))
        self.save_btn=ttk.Button(bar,text="Save PNG",command=self.save_processed);self.save_btn.pack(side="left")
        self.filename=ttk.Label(root,text="Open a scanned or photographed English document.",style="Sub.TLabel")
        self.filename.pack(fill="x",padx=18,pady=(0,8))

        panes=ttk.PanedWindow(root,orient="horizontal");panes.pack(fill="both",expand=True,padx=18)
        self.image_labels=[]
        for title,hint in (("Original input","Upload a page"),("Enhanced output","Run pipeline to view result")):
            frame=ttk.Frame(panes);panes.add(frame,weight=1)
            ttk.Label(frame,text=title,font=("Segoe UI",12,"bold")).pack(anchor="w",pady=(0,4))
            label=tk.Canvas(frame,bg="white",highlightthickness=1,highlightbackground="#b5c5d4",width=1,height=1,bd=0)
            label.pack(fill="both",expand=True,padx=(0,6));self.image_labels.append(label)
            label.source_image=None;label.resize_job=None;label.image=None;label.hint=hint
            label.bind("<Configure>",lambda event,lbl=label:self.schedule_preview(lbl))
        self.info=ttk.Label(root,text="Ready",wraplength=1140,style="Sub.TLabel")
        self.info.pack(fill="x",padx=18,pady=6)
        texts=ttk.PanedWindow(root,orient="horizontal");texts.pack(fill="both",padx=18,pady=(0,12))
        self.text_boxes={};self.text_copy_buttons=[]
        for key,title in (("raw","Original OCR"),("enhanced","Enhanced OCR")):
            f=ttk.Frame(texts);texts.add(f,weight=1)
            heading=ttk.Frame(f);heading.pack(fill="x")
            ttk.Label(heading,text=title,font=("Segoe UI",12,"bold")).pack(side="left")
            copy=ttk.Button(heading,text="Copy",command=lambda k=key:self.copy_text(k))
            copy.pack(side="right",padx=(0,6));self.text_copy_buttons.append(copy)
            wrap=ttk.Frame(f);wrap.pack(fill="both",expand=True,padx=(0,6))
            scroll=ttk.Scrollbar(wrap);scroll.pack(side="right",fill="y")
            box=tk.Text(wrap,height=10,wrap="word",bg="white",fg=INK,font=("Consolas",10),relief="solid",bd=1,yscrollcommand=scroll.set)
            box.pack(side="left",fill="both",expand=True);scroll.configure(command=box.yview);box.configure(state="disabled");self.text_boxes[key]=box
        self.root.bind("<Control-o>",lambda _:self.open_image())
        self.set_actions(); self.root.after(75,self.poll)

    def set_actions(self):
        self.run_btn.configure(state="normal" if self.state.image is not None and not self.busy else "disabled")
        state="normal" if self.state.result else "disabled"
        self.copy_btn.configure(state=state);self.save_btn.configure(state=state)
        for btn in self.text_copy_buttons:btn.configure(state=state)

    def schedule_preview(self,label):
        if label.resize_job is not None:self.root.after_cancel(label.resize_job)
        label.resize_job=self.root.after(40,lambda:self.draw_preview(label))

    def draw_preview(self,label):
        label.resize_job=None
        image=label.source_image
        label.delete("all")
        cx=label.winfo_width()/2;cy=label.winfo_height()/2
        if image is None:
            label.create_text(cx,cy,text=label.hint,fill=MUTED,font=("Segoe UI",10))
            return
        rgb=cv2.cvtColor(image,cv2.COLOR_BGR2RGB) if image.ndim==3 else cv2.cvtColor(image,cv2.COLOR_GRAY2RGB)
        h,w=rgb.shape[:2]
        maxw=max(1,label.winfo_width()-12);maxh=max(1,label.winfo_height()-12)
        scale=min(maxw/w,maxh/h,1.5)
        size=(max(1,round(w*scale)),max(1,round(h*scale)))
        if label.image is None or (label.image.width(),label.image.height())!=size or getattr(label,"drawn_source",None) is not image:
            label.image=ImageTk.PhotoImage(Image.fromarray(cv2.resize(rgb,size,interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_LINEAR)))
            label.drawn_source=image
        label.create_image(cx,cy,image=label.image,anchor="center")

    def show(self,label,image):
        label.source_image=image
        self.root.update_idletasks()
        if label.resize_job is not None:self.root.after_cancel(label.resize_job);label.resize_job=None
        self.draw_preview(label)

    def clear_preview(self,label,text):
        if label.resize_job is not None:self.root.after_cancel(label.resize_job);label.resize_job=None
        label.source_image=None;label.drawn_source=None;label.hint=text
        label.image=None
        self.draw_preview(label)

    def set_text(self,box,text=""):
        box.configure(state="normal");box.delete("1.0","end");box.insert("1.0",text);box.configure(state="disabled")

    def load(self,path):
        try:self.state.load(path)
        except Exception as exc:
            messagebox.showerror("Cannot open image",str(exc));return False
        self.busy=False
        self.show(self.image_labels[0],self.state.image)
        self.clear_preview(self.image_labels[1],"Run pipeline to view result")
        for box in self.text_boxes.values():self.set_text(box)
        h,w=self.state.image.shape[:2]
        self.filename.configure(text=f"{self.state.path.name}  |  {w} x {h} px")
        self.info.configure(text="Ready to process")
        self.set_actions();return True

    def open_image(self):
        path=filedialog.askopenfilename(filetypes=[("Images","*.jpg *.jpeg *.png *.bmp *.tif *.tiff *.webp"),("All files","*.*")])
        if path:self.load(path)

    def open_demo(self):
        demo=Path(__file__).resolve().parent/"demo_data"/"challenge.png"
        if not demo.exists():
            from generate_demo import main as generate_sample
            generate_sample()
        if self.load(demo):self.run_pipeline()

    def run_pipeline(self):
        if self.state.image is None or self.busy:return
        generation=self.state.generation; image=self.state.image.copy();mode=self.orientation.get();output_mode=self.output_mode.get()
        self.busy=True;self.state.result=None;self.set_actions()
        self.info.configure(text="Processing and reading text... You can open another image.")
        for box in self.text_boxes.values():self.set_text(box)
        self.clear_preview(self.image_labels[1],"Processing...")
        def work():
            try:self.pending.put((generation,run_document(image,mode,output_mode=output_mode),None))
            except Exception as exc:self.pending.put((generation,None,str(exc)))
        threading.Thread(target=work,daemon=True).start()

    def poll(self):
        try:
            while True:
                generation,result,error=self.pending.get_nowait()
                if generation!=self.state.generation: continue
                self.busy=False
                if error:
                    self.info.configure(text="Processing failed");self.set_actions()
                    messagebox.showerror("Processing failed",error+"\nCheck that Tesseract OCR and the English language data are installed.")
                    continue
                self.state.accept(generation,result)
                self.show(self.image_labels[0],result["prepared"])
                self.show(self.image_labels[1],result["enhanced"])
                for key,box in self.text_boxes.items():
                    self.set_text(box,result[key+"_text"])
                status=f"Rotation: {result['rotation']} deg | Output: {result.get('output_mode', 'Grayscale')} | Filters: "+", ".join(result["steps"])
                ref=reference_path(self.state.path)
                if ref:
                    try:gt=ref.read_text(encoding="utf-8")
                    except (OSError,UnicodeError):
                        self.info.configure(text=status+" | Reference unreadable; CER unavailable")
                        self.set_actions();continue
                    if "phone" in self.state.path.parts:
                        a=aligned_receipt_cer(gt,result["raw_text"]);b=aligned_receipt_cer(gt,result["enhanced_text"]);metric="Aligned CER"
                    else:
                        a=scores(gt,result["raw_text"])[0];b=scores(gt,result["enhanced_text"])[0];metric="CER"
                    status+=f" | {metric}: {100*a:.2f}% to {100*b:.2f}%"
                if not ref:status+=" | No reference text; CER unavailable"
                self.info.configure(text=status);self.set_actions()
        except queue.Empty:pass
        self.root.after(75,self.poll)

    def copy_text(self,key):
        if not self.state.result:return
        text=self.text_boxes[key].get("1.0","end-1c")
        self.root.clipboard_clear();self.root.clipboard_append(text)
        self.info.configure(text=f"{key.title()} text copied")

    def save_processed(self):
        if not self.state.result:return
        path=filedialog.asksaveasfilename(defaultextension=".png",filetypes=[("PNG image","*.png"),("JPEG image","*.jpg")])
        if path:
            try:write_image(path,self.state.result["enhanced"]);self.info.configure(text=f"Saved {Path(path).name}")
            except Exception as exc:messagebox.showerror("Save failed",str(exc))

def main():
    root=tk.Tk();app=App(root)
    args=sys.argv[1:];paths=[p for p in args if p!="--auto"]
    if paths and app.load(paths[0]) and "--auto" in args:root.after(150,app.run_pipeline)
    root.mainloop()

if __name__=="__main__":main()
