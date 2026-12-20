"""Presentation and interaction for the measurement lab."""
import webbrowser
import tkinter as tk
from tkinter import ttk
import cv2 as cv
import numpy as np

BG, PANEL, LINE = "#0b121c", "#142131", "#29394c"
TEXT, MUTED, TEAL, GOLD = "#eff6fc", "#adc0d5", "#55e2c3", "#ffc579"
FONT = "Segoe UI"


def label(parent, text="", color=TEXT, size=9, **kw):
    return tk.Label(parent, text=text, background=parent["bg"], foreground=color,
                    font=(FONT, size, "bold"), anchor="w", **kw)


def button(parent, title, action, primary=False):
    return tk.Button(parent, text=title, command=action, relief="flat", borderwidth=0,
                     font=(FONT, 9, "bold"), padx=10, pady=5, cursor="hand2",
                     fg=BG if primary else TEXT, bg=TEAL if primary else LINE,
                     activebackground="#8ed6ff", activeforeground=BG)


def menu(parent, title, actions):
    control = tk.Menubutton(parent, text=title+"  ▾", font=(FONT, 9, "bold"), padx=9,
                            pady=5, fg=TEXT, bg=LINE, activebackground=PANEL,
                            activeforeground=TEAL, cursor="hand2")
    choices = tk.Menu(control, tearoff=False, bg=PANEL, fg=TEXT, font=(FONT, 10))
    for name, command in actions:
        choices.add_command(label=name, command=command)
    control.config(menu=choices)
    control.pack(side="left", padx=3)
    return control


class Dashboard:
    def build(self):
        t = self.top
        t.configure(bg=BG)
        t.title("VisionMetrix")
        t.geometry(f"{min(1300,t.winfo_screenwidth()-42)}x{min(850,t.winfo_screenheight()-104)}+16+14")
        t.minsize(880, 560)
        self.selected = None
        self.quality = tk.StringVar()
        self.source_title = tk.StringVar()
        header = tk.Frame(t, bg=BG)
        header.pack(fill="x", padx=14, pady=(10,6))
        label(header, "VisionMetrix", size=15).pack(side="left", padx=(0,14))
        button(header, "Export report", self.save, True).pack(side="right")
        for title, action in [("Example", self.example), ("Open", self.open),
                              ("Camera", self.camera), ("Freeze", self.stop)]:
            button(header, title, action).pack(side="left", padx=3)
        menu(header, "Calibrate", [("Guided setup", self.wizard), ("4 corners", self.mark),
                                    ("Detect markers", self.automatic), ("Lens fit", self.fit),
                                    ("Load lens", self.load_lens), ("Clear lens", self.clear_lens)])
        menu(header, "Tests", [("Synthetic test", lambda: self.benchmark(None)),
                               ("Stress test", lambda: self.benchmark(None, True)),
                               ("Test CSV", self.physical)])
        options = tk.Frame(t, bg=BG)
        options.pack(fill="x", padx=12, pady=3)
        for var, vals in [(self.kind, ["Rectangles","Particles"]),
                          (self.mode, ["Balanced","Otsu","Adaptive","Canny"])]:
            ctrl = menu(options, var.get(), [(v, lambda val=v, target=var: self.change(target,val))
                                              for v in vals])
            var.trace_add("write", lambda *_, c=ctrl, value=var: c.config(text=value.get()+"  ▾"))
        for text, var in [("Light on dark",self.light), ("Show mask",self.mask)]:
            tk.Checkbutton(options, text=text, variable=var, command=self.reset, font=(FONT,9),
                           bg=BG, fg=TEXT, activeforeground=TEAL, activebackground=BG,
                           selectcolor=LINE).pack(side="left", padx=4)
        button(options, "Fit both", self.fit_views).pack(side="right")
        button(options, "Fullscreen  F11", self.fullscreen).pack(side="right", padx=4)
        t.bind("<F11>", self.fullscreen)
        t.bind("<Escape>", lambda _: t.attributes("-fullscreen", False))
        strip = tk.Frame(t, bg=BG)
        strip.pack(fill="x", padx=11, pady=4)
        self.stats = []
        for name in ("Objects", "Processing", "Live FPS", "Calibration"):
            card = tk.Frame(strip,bg=PANEL)
            card.pack(side="left", fill="x",expand=True,padx=3)
            label(card,name,MUTED).pack(side="left",padx=7,pady=5)
            value = label(card,color=TEAL,size=10)
            value.pack(side="left",padx=(0,6))
            self.stats.append(value)
        self.badge = self.stats[-1]
        self.warning = label(t, textvariable=self.status, color=GOLD)
        foot = tk.Frame(t,bg=BG)
        foot.pack(side="bottom",fill="x",padx=14,pady=4)
        self.report_link = button(foot,"Open last report",lambda: webbrowser.open(self.last_report.as_uri()))
        label(foot,textvariable=self.info,color=MUTED).pack(side="left",fill="x",expand=True)
        self.body = tk.PanedWindow(t,orient="vertical",bg=BG,sashwidth=7,bd=0)
        self.body.pack(fill="both",expand=True,padx=14)
        upper = tk.PanedWindow(self.body,orient="horizontal",bg=BG,sashwidth=8,bd=0)
        lower = tk.PanedWindow(self.body,orient="horizontal",bg=BG,sashwidth=8,bd=0)
        self.body.add(upper,minsize=155,stretch="always")
        self.body.add(lower,minsize=136,height=158,stretch="never")
        for i in range(2):
            panel = tk.Frame(upper, bg=PANEL,width=400)
            upper.add(panel,minsize=200,stretch="always",width=400)
            if i:
                label(panel, "02    MEASUREMENT    /    mm", TEAL).pack(anchor="w", padx=10, pady=5)
            else:
                label(panel, textvariable=self.source_title, color=MUTED).pack(anchor="w",padx=10,pady=5)
            view = tk.Canvas(panel, bg="#101b28", width=1, height=1, highlightthickness=0)
            view.pack(fill="both",expand=True)
            view.bind("<Configure>", lambda _: self.display())
            view.factor = 1.
            view.pan = (0.,0.)
            view.bind("<MouseWheel>",self.wheel)
            view.bind("<ButtonPress-3>",lambda e: setattr(e.widget,"origin",(e.x,e.y)))
            view.bind("<B3-Motion>",self.drag)
            if i:
                self.canvas = view
                view.bind("<Button-1>", self.click)
            else:
                self.original = view
        table = tk.Frame(lower, bg=PANEL)
        lower.add(table,minsize=315,width=400,stretch="always")
        label(table,"OBJECTS    /    Select a row or outline",MUTED).pack(anchor="w",padx=10,pady=4)
        style = ttk.Style(t)
        self.old_theme = style.theme_use()
        style.theme_use("clam")
        style.configure("Lab.Treeview.Heading",background=LINE,foreground=TEXT,
                        bordercolor=LINE,lightcolor=LINE,darkcolor=LINE)
        style.map("Lab.Treeview.Heading",background=[("active","#35506b")])
        style.configure("Lab.Vertical.TScrollbar",background=LINE,troughcolor=PANEL,
                        bordercolor=PANEL,arrowcolor=TEXT,lightcolor=LINE,darkcolor=LINE)
        style.configure("Lab.Treeview", background=PANEL, fieldbackground=PANEL,
                        foreground=TEXT, rowheight=22, font=(FONT,9), borderwidth=0)
        style.map("Lab.Treeview",background=[("selected","#126155")],foreground=[("selected","white")])
        cols = ["ID","L mm","W mm","Area mm²","Ø eq mm","Circ."]
        self.tree = ttk.Treeview(table,columns=cols,show="headings",height=3,
                                 selectmode="browse",style="Lab.Treeview")
        scroll = ttk.Scrollbar(table,style="Lab.Vertical.TScrollbar",command=self.tree.yview)
        scroll.pack(side="right",fill="y")
        self.tree.configure(yscrollcommand=scroll.set)
        for c in cols:
            self.tree.heading(c,text=c)
            self.tree.column(c,width=55,minwidth=32,anchor="center")
        self.tree.pack(fill="both",expand=True)
        self.tree.bind("<<TreeviewSelect>>",self.pick)
        self.chart = tk.Canvas(lower,bg=PANEL,width=1,height=1,highlightthickness=0)
        lower.add(self.chart,minsize=315,width=400,stretch="always")
        self.chart.bind("<Motion>",self.tooltip)
        self.chart.bind("<Leave>",lambda _: self.chart.delete("tip"))
        self.chart.bind("<Configure>",lambda _: self.graphs())

    def change(self, var, value):
        var.set(value)
        self.reset()

    def automatic(self):
        self.manual = None
        self.reset()

    def wizard(self):
        self.stop()
        pop = tk.Toplevel(self.top, bg=PANEL)
        pop.title("Guided calibration")
        pop.transient(self.top)
        pop.grab_set()
        pop.geometry(f"+{self.top.winfo_rootx()+65}+{self.top.winfo_rooty()+60}")
        steps = [
            ("Prepare the plane", "Print board.svg at actual size. Verify the inner gaps measure 200 mm across and 140 mm down. Keep the sheet flat and all four markers clear."),
            ("Choose the source", "Use Open or Camera before starting this guide. Check the left image. Keep objects separated and clear of the edges. For lens distortion, use Lens fit first with eight or more chessboard views."),
            ("Choose a calibration method", "Use markers for the printed board. For a known 200 × 140 mm rectangle, choose 4 corners and click clockwise from the top left in the right pane. Check a separate known length before trusting results.")
        ]
        def finish(action=None):
            pop.destroy()
            self.top.grab_set()
            if action:
                action()
        pop.protocol("WM_DELETE_WINDOW",finish)
        def show(i):
            for widget in pop.winfo_children():
                widget.destroy()
            label(pop,f"STEP {i+1} OF 3",TEAL).pack(anchor="w",padx=22,pady=(20,5))
            label(pop,steps[i][0],size=14).pack(anchor="w",padx=22)
            label(pop,steps[i][1],MUTED,10,wraplength=420,justify="left").pack(padx=22,pady=16)
            row = tk.Frame(pop,bg=PANEL)
            row.pack(pady=(0,18))
            if i:
                button(row,"Back",lambda:show(i-1)).pack(side="left",padx=4)
            if i<2:
                button(row,"Next",lambda:show(i+1),True).pack(side="left")
            else:
                button(row,"4 corners",lambda:finish(self.mark)).pack(side="left",padx=4)
                button(row,"Use markers",lambda:finish(self.automatic),True).pack(side="left")
        show(0)

    def pick(self, event=None):
        selection = self.tree.selection()
        self.selected = int(selection[0]) if selection else None
        self.display()

    def hit(self, event):
        if not self.valid:
            return
        point = ((event.x-self.x)/self.zoom,(event.y-self.y)/self.zoom)
        for s in self.shapes:
            if not s.reason and cv.pointPolygonTest(s.contour,point,False)>=0:
                self.tree.selection_set(str(s.uid))
                self.tree.see(str(s.uid))
                return
        self.tree.selection_remove(*self.tree.selection())

    def update_panel(self):
        if not self.valid and self.manual is not None:
            self.info.set("Mark the known rectangle on the right. Choose Calibrate > 4 corners to restart.")
        elif self.valid and self.manual is not None:
            self.info.set("Manual plane fitted. Verify against a separate known length.")
        self.source_title.set("01    ORIGINAL    /    "+self.source[:40])
        if self.valid:
            quality = ("Manual plane • verify scale" if self.manual is not None else
                       f"4 markers   •   max residual {self.residual:.2f} px")
        else:
            quality = "Calibration pending"
        self.quality.set(quality)
        if self.valid:
            self.warning.pack_forget()
        elif not self.warning.winfo_manager():
            self.warning.pack(before=self.body,fill="x",padx=15)
        values = ["N/A", "N/A", "N/A", quality]
        if self.valid:
            count = sum(not item.reason for item in self.shapes)
            values[0] = f"{count}  /  {len(self.shapes)-count} rejected"
            values[1] = f"{self.times[-1]:.1f} ms"
            if self.capture is not None and len(self.frames)>1:
                values[2] = f"{(len(self.frames)-1)/(self.frames[-1]-self.frames[0]):.1f}"
        for field, value in zip(self.stats, values):
            field.config(text=value)
        self.badge.config(fg=TEAL if self.valid and self.manual is None else GOLD)
        rows = [s for s in self.shapes if not s.reason] if self.valid else []
        ids = {str(s.uid) for s in rows}
        for key in self.tree.get_children():
            if key not in ids:
                self.tree.delete(key)
        if str(self.selected) not in ids:
            self.selected = None
        for s in rows:
            key = str(s.uid)
            values = [key]+[f"{v:.2f}" for v in (*s.sides,s.area,s.diameter,s.circularity)]
            if self.tree.exists(key):
                self.tree.item(key,values=values)
            else:
                self.tree.insert("", "end", iid=key,values=values)
        self.graphs()
        self.display()

    def graphs(self):
        c = self.chart
        c.delete("all")
        w, h = c.winfo_width()//2, c.winfo_height()
        if w<80 or h<70:
            return
        def text(x,y,s,color=MUTED):
            c.create_text(x,y,text=s,anchor="w",fill=color,font=(FONT,8,"bold"))
        text(12,15,"PROCESSING  /  ms")
        text(w+10,15,"EQUIV. DIAMETER  /  mm")
        c.create_line(w,8,w,h-8,fill=LINE)
        if not self.valid:
            return
        times = list(self.times)
        bottom = h-27
        for x in [12,w+10]:
            c.create_line(x,bottom,x+w-23,bottom,fill=LINE)
        peak = max(times)
        self.tips = []
        for j in range(1,4):
            y = bottom-(bottom-36)*j/3
            for left in (12,w+10):
                c.create_line(left,y,left+w-23,y,fill=LINE,dash=(3,4))
        coords = [(13+i*(w-28)/max(1,len(times)-1),bottom-v*(bottom-36)/peak)
                  for i,v in enumerate(times)]
        if len(coords)>1:
            c.create_line(*coords,fill=TEAL,width=2)
        self.tips.extend((x, f"Frame {i+1}   {times[i]:.2f} ms") for i,(x,y) in enumerate(coords))
        x,y = coords[-1]
        c.create_oval(x-3,y-3,x+3,y+3,fill=TEAL,outline="")
        text(12,h-13,f"n={len(times)}   |   p95 {np.percentile(times,95):.1f} ms",TEAL)
        values = [s.diameter for s in self.shapes if not s.reason]
        if values:
            counts, bins = np.histogram(values,bins=6)
            for i,n in enumerate(counts):
                if n:
                    x = w+11+i*(w-25)/6
                    y = bottom-n*(bottom-44)/max(counts)
                    c.create_rectangle(x,y,x+(w-25)/6-3,bottom,fill="#79baff",outline="")
                    self.tips.append((x+(w-25)/12,f"{bins[i]:.2f}-{bins[i+1]:.2f} mm   n={n}"))
                    text(x,y-9,str(n))
            text(w+10,h-13,f"{bins[0]:.1f} – {bins[-1]:.1f}   •   n={len(values)}")

    def tooltip(self,event):
        c = self.chart
        c.delete("tip")
        if not self.valid or not hasattr(self,"tips"):
            return
        mid = c.winfo_width()/2
        options = [(abs(x-event.x),msg) for x,msg in self.tips if (x<mid)==(event.x<mid)]
        if options:
            left = min(event.x+8,c.winfo_width()-174)
            c.create_rectangle(left,25,left+170,50,fill=BG,outline=TEAL,tags="tip")
            c.create_text(left+6,37,text=min(options)[1],anchor="w",fill=TEXT,tags="tip")

    def fullscreen(self,event=None):
        self.top.attributes("-fullscreen",not self.top.attributes("-fullscreen"))

    def fit_views(self):
        for view in (self.canvas,self.original):
            view.factor,view.pan = 1.,(0.,0.)
        self.display()

    def wheel(self,event):
        view = event.widget
        factor = min(8,max(1,view.factor*(1.25 if event.delta>0 else .8)))
        ratio = factor/view.factor
        view.pan = tuple(d*ratio+(p-mid)*(1-ratio) for d,p,mid in zip(
            view.pan,(event.x,event.y),(view.winfo_width()/2,view.winfo_height()/2)))
        view.factor = factor
        self.display()

    def drag(self,event):
        view = event.widget
        view.pan = (view.pan[0]+event.x-view.origin[0],view.pan[1]+event.y-view.origin[1])
        view.origin = event.x,event.y
        self.display()

    def display(self):
        if not hasattr(self,"preview"):
            return
        processed = self.clean if self.valid else self.preview
        for canvas,image in [(self.original,self.raw),(self.canvas,processed)]:
            cw,ch = canvas.winfo_width(),canvas.winfo_height()
            if min(cw,ch)<5:
                continue
            h,w = image.shape[:2]
            zoom = min(cw/w,ch/h)*canvas.factor
            dx,dy = max(0,(w*zoom-cw)/2),max(0,(h*zoom-ch)/2)
            canvas.pan = (min(dx,max(-dx,canvas.pan[0])),min(dy,max(-dy,canvas.pan[1])))
            x,y = (cw-w*zoom)/2+canvas.pan[0],(ch-h*zoom)/2+canvas.pan[1]
            view = cv.warpAffine(image,np.float32([[zoom,0,x],[0,zoom,y]]),(cw,ch),
                                 borderValue=(40,27,16))
            canvas.photo = tk.PhotoImage(data=cv.imencode(".ppm",view)[1].tobytes(),format="PPM")
            canvas.delete("all")
            canvas.create_image(0,0,anchor="nw",image=canvas.photo)
            if canvas is not self.canvas:
                continue
            self.zoom,self.x,self.y = zoom,x,y
            if not self.valid:
                continue
            for s in self.shapes:
                chosen = self.selected==s.uid
                color = GOLD if chosen else "#ff696e" if s.reason else TEAL
                contour = s.contour.reshape(-1,2)*zoom+[x,y]
                canvas.create_polygon(*contour.flatten(),fill="",outline=color,width=4 if chosen else 2)
                left,top = contour.min(axis=0)
                right,base = contour.max(axis=0)
                if right<0 or base<0 or left>cw or top>ch:
                    continue
                value = (f"\u00d8 {s.diameter:.1f}" if self.kind.get()=="Particles"
                         else f"{s.sides[0]:.1f} \u00d7 {s.sides[1]:.1f}")
                title = s.reason or f"#{s.uid}  {value} mm"
                text = canvas.create_text(max(6,min(cw-148,left)),max(13,top-13),
                                          anchor="w",text=title,font=(FONT,9,"bold"),fill=color)
                a,b,d,e = canvas.bbox(text)
                box = canvas.create_rectangle(a-3,b-2,d+3,e+2,fill=BG,outline="")
                canvas.tag_lower(box,text)
