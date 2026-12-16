import tkinter as tk
from tkinter import simpledialog
from pathlib import Path
import cv2
import numpy as np
from analyzer import Analyzer
from unittest.mock import patch
from tempfile import TemporaryDirectory
from types import SimpleNamespace
w=tk.Tk()
w.withdraw()
a=Analyzer(w)
a.canvas.winfo_width=lambda:800
a.canvas.winfo_height=lambda:600
a.draw()
print(a.status.cget('text'))
a.image=np.full((600,800,3),255,np.uint8)
cv2.rectangle(a.image,(200,200),(400,300),(0,0,0),-1)
a.reset()
for x,y in [(10,10),(155,10),(200,200),(400,200)]:
    a.click(SimpleNamespace(x=x,y=y))
assert '200.00 mm' in a.status.cget('text')
a.outlines()
a.click(SimpleNamespace(x=300,y=250))
with TemporaryDirectory() as d, patch.object(simpledialog,'askstring',return_value='synthetic'), patch.object(simpledialog,'askfloat',side_effect=[201,102]):
    a.folder=Path(d)
    a.validate()
    print(a.summary.cget('text'))
    assert '1.50 mm' in a.summary.cget('text')
with patch.object(cv2, 'VideoCapture') as capture:
    device = capture.return_value
    device.read.return_value = True, a.image.copy()
    a.camera_toggle()
    assert not a.points
    for x in (10,155):
        a.click(SimpleNamespace(x=x,y=10))
    a.outlines()
    a.click(SimpleNamespace(x=300,y=250))
    assert a.selected == 0 and a.camera is None
    device.release.assert_called_once()
    print('Camera simulation passed')
from lab import Lab
w.geometry("1x1+0+0")
w.deiconify()
lab = Lab(w)
lab.top.geometry("1120x620+0+0")
w.update()
print("Dashboard",lab.top.winfo_width(),lab.top.winfo_height(),lab.canvas.winfo_width(),lab.canvas.winfo_height())
assert lab.canvas.winfo_height()>200 and lab.original.winfo_width()>350
assert len(lab.tree.get_children())==2
lab.tree.selection_set("1")
w.update()
assert lab.selected == 1
s = next(s for s in lab.shapes if s.uid==2)
lab.hit(SimpleNamespace(x=lab.x+s.centre[0]*lab.zoom,y=lab.y+s.centre[1]*lab.zoom))
w.update()
assert lab.selected==2
view=lab.canvas
lab.wheel(SimpleNamespace(widget=view,delta=120,x=200,y=100))
assert view.factor>1
view.origin=(200,100)
before=view.pan
lab.drag(SimpleNamespace(widget=view,x=200,y=70))
assert before!=view.pan
lab.fit_views()
assert view.factor==1 and view.pan==(0,0)
lab.fullscreen()
w.update()
assert lab.top.attributes("-fullscreen")
lab.fullscreen()
w.update()
assert not lab.top.attributes("-fullscreen")
with TemporaryDirectory() as tmp, patch("lab.RESULTS",Path(tmp)):
    lab.log=Path(tmp)/"events.jsonl"
    lab.save()
    html=next(Path(tmp).glob("*/report.html")).read_text(encoding="utf-8")
    assert "2 accepted" in html and html.count("data:image/png")==3
lab.wizard()
w.update()
guide=lab.top.grab_current()
assert guide!=lab.top
for caption in ("Next","Next","Use markers"):
    buttons=[b for row in guide.winfo_children() for b in row.winfo_children()]
    next(b for b in buttons if b.cget("text")==caption).invoke()
    w.update()
assert lab.valid and lab.top.grab_current()==lab.top
lab.canvas.winfo_width = lambda: 800
lab.canvas.winfo_height = lambda: 560
lab.display()
assert lab.valid and len([s for s in lab.shapes if not s.reason]) == 2
lab.kind.set("Particles")
lab.reset()
assert len([s for s in lab.shapes if not s.reason]) == 5
with patch.object(cv2, "VideoCapture") as capture:
    device = capture.return_value
    device.read.return_value = True, lab.raw.copy()
    lab.camera()
    assert lab.valid
    lab.stop()
    device.release.assert_called_once()
lab.mark()
from vision import corners
for x, y in corners(lab.raw):
    lab.click(SimpleNamespace(x=x*lab.zoom+lab.x, y=y*lab.zoom+lab.y))
assert lab.valid
lab.raw[:] = 255
lab.automatic()
w.update()
assert not lab.valid and not lab.tree.get_children() and lab.selected is None
lab.close()
a.close()
print("Advanced lab simulation passed")
