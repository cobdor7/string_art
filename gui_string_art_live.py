#!/usr/bin/env python3
import sys, os, subprocess, threading, queue, math
import tkinter as tk
from tkinter import ttk, filedialog
import numpy as np

# Matplotlib in Tk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

# ---- same nail layout as your planner (margin=0.06) ----
def nails_xy(n, size, margin=0.06):
    cx = cy = size/2
    r = (size/2)*(1 - margin)
    ang = 2*math.pi*np.arange(n)/n
    x = cx + r*np.cos(ang)
    y = cy + r*np.sin(ang)
    return np.c_[x, y]

class LiveGUI(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("String Art – Live Viewer")
        self.geometry("1100x760")
        self.proc = None
        self.q = queue.Queue()
        self.refresh_every = 10  # draw every N lines for speed
        self.lines_seen = 0
        self.pts = None

        top = ttk.Frame(self); top.pack(fill="x", padx=8, pady=8)
        # script picker
        ttk.Label(top, text="Script:").pack(side="left")
        self.script_var = tk.StringVar(value="gpu_greedy_planner_v6.py")  # or v6_plus.py
        ttk.Combobox(top, textvariable=self.script_var, width=36,
                     values=["gpu_greedy_planner_v6.py",
                             "gpu_greedy_planner_v6_plus.py",
                             "gpu_greedy_planner_v6_fast.py"]).pack(side="left", padx=6)

        # image file
        ttk.Label(top, text="Image:").pack(side="left", padx=(12,2))
        self.image_var = tk.StringVar(value="")
        ttk.Entry(top, textvariable=self.image_var, width=50).pack(side="left")
        ttk.Button(top, text="Browse…", command=self.pick_image).pack(side="left", padx=6)

        # minimal params used for geometry (must match the planner)
        pfrm = ttk.Frame(self); pfrm.pack(fill="x", padx=8, pady=(0,8))
        self.nails_var = tk.StringVar(value="240")
        self.size_var  = tk.StringVar(value="768")
        self.color_var = tk.StringVar(value="red")
        self.ctx_var   = tk.StringVar(value="0")  # PYOPENCL_CTX to skip prompt

        for lab, var, w in [("nails", self.nails_var, 8),
                            ("size", self.size_var, 8),
                            ("line_color", self.color_var, 10),
                            ("PYOPENCL_CTX", self.ctx_var, 6)]:
            ttk.Label(pfrm, text=lab).pack(side="left", padx=(0,4))
            ttk.Entry(pfrm, textvariable=var, width=w).pack(side="left", padx=(0,12))

        # extra args (free form)
        ttk.Label(pfrm, text="extra args").pack(side="left", padx=(12,4))
        self.extra_var = tk.StringVar(value="--lines 2000 --min_hop 16 --thread_px 1 --samples 600 --ink 0.012 --decay 0.996 --gamma 0.9 --penalty_hits 0.8 --recent_k 72 --penalty_recent 0.9 --perim_lambda 1.0 --edge_w 0.55 --dark_w 0.45 --continuous --start 0 --reuse_scale 0.25 --no_preview")
        ttk.Entry(pfrm, textvariable=self.extra_var, width=80).pack(side="left", fill="x", expand=True)

        # buttons
        bfrm = ttk.Frame(self); bfrm.pack(fill="x", padx=8, pady=(0,8))
        ttk.Button(bfrm, text="Run", command=self.run).pack(side="left")
        ttk.Button(bfrm, text="Stop", command=self.stop).pack(side="left", padx=6)
        ttk.Button(bfrm, text="Clear Plot", command=self.clear_plot).pack(side="left", padx=6)

        # figure
        fig = Figure(figsize=(6.5, 6.5), dpi=100)
        self.ax = fig.add_subplot(111)
        self.ax.set_aspect('equal')
        self.ax.set_facecolor("white")
        self.ax.invert_yaxis()   # match image coords
        self.ax.axis("off")
        self.canvas = FigureCanvasTkAgg(fig, master=self)
        self.canvas.get_tk_widget().pack(side="left", fill="both", expand=True, padx=(8,4), pady=(0,8))

        # console (monospace + both scrollbars)
        right = ttk.Frame(self); right.pack(side="left", fill="both", expand=False, padx=(0,8), pady=(0,8))
        ttk.Label(right, text="Console").pack(anchor="w")
        self.out = tk.Text(right, width=64, height=36, wrap="none", font=("Consolas", 10))
        yscroll = ttk.Scrollbar(right, orient="vertical", command=self.out.yview)
        xscroll = ttk.Scrollbar(right, orient="horizontal", command=self.out.xview)
        self.out.configure(yscrollcommand=yscroll.set, xscrollcommand=xscroll.set)
        self.out.pack(fill="both", expand=True)
        yscroll.pack(side="right", fill="y")
        xscroll.pack(side="bottom", fill="x")

        self.after(50, self._drain_queue)

    def pick_image(self):
        path = filedialog.askopenfilename(filetypes=[("Images","*.png;*.jpg;*.jpeg;*.bmp;*.tif;*.tiff"), ("All files","*.*")])
        if path: self.image_var.set(path)

    def clear_plot(self):
        self.ax.clear()
        self.ax.set_aspect('equal'); self.ax.set_facecolor("white")
        self.ax.invert_yaxis(); self.ax.axis("off")
        self.canvas.draw_idle()
        self.lines_seen = 0

    def build_cmd(self):
        py = sys.executable
        script = self.script_var.get().strip()
        args = [py, "-u", script, "--stream",  # -u for unbuffered, --stream for LINE i j
                "--image", self.image_var.get(),
                "--nails", self.nails_var.get(),
                "--size",  self.size_var.get()]
        # append extra args as raw text split
        extra = self.extra_var.get().strip()
        if extra:
            args += extra.split()
        # ensure a line color is passed (preview color only)
        if "--line_color" not in extra:
            args += ["--line_color", self.color_var.get()]
        return args

    def run(self):
        if self.proc and self.proc.poll() is None:
            self._log("Already running.\n"); return

        # precompute nail positions for drawing
        try:
            n = int(self.nails_var.get())
            size = int(self.size_var.get())
        except Exception:
            self._log("Invalid nails/size.\n"); return
        self.pts = nails_xy(n, size)  # (N,2)

        # clear plot
        self.clear_plot()

        cmd = self.build_cmd()
        env = os.environ.copy()
        ctx = self.ctx_var.get().strip()
        if ctx:
            env["PYOPENCL_CTX"] = ctx
        env["PYTHONUNBUFFERED"] = "1"

        self._log("$ " + " ".join(cmd) + "\n")
        try:
            self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=1, text=True, env=env)
        except Exception as e:
            self._log(f"ERROR: {e}\n"); return
        threading.Thread(target=self._pump, daemon=True).start()

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            self._log("[terminated]\n")

    def _pump(self):
        for line in self.proc.stdout:
            self.q.put(line)
        rc = self.proc.wait()
        self.q.put(f"\n[process exited {rc}]\n")

    def _drain_queue(self):
        try:
            redraw = False
            while True:
                line = self.q.get_nowait()
                self._log(line, echo=False)
                if line.startswith("LINE "):
                    # format: LINE i j
                    parts = line.strip().split()
                    if len(parts) == 3 and self.pts is not None:
                        try:
                            i = int(parts[1]); j = int(parts[2])
                            p0 = self.pts[i]; p1 = self.pts[j]
                            self.ax.plot([p0[0], p1[0]], [p0[1], p1[1]],
                                         color=self.color_var.get(), linewidth=0.6, alpha=0.7)
                            self.lines_seen += 1
                            if (self.lines_seen % self.refresh_every) == 0:
                                redraw = True
                        except Exception:
                            pass
                else:
                    # non-line output: show in console; no drawing
                    pass
            # never reached
        except queue.Empty:
            if redraw:
                self.canvas.draw_idle()
        self.after(50, self._drain_queue)

    def _log(self, s, echo=True):
        if echo:
            self.out.insert("end", s)
            self.out.see("end")
        else:
            # echo everything except the high-frequency LINEs
            if not s.startswith("LINE "):
                self.out.insert("end", s)
                self.out.see("end")

if __name__ == "__main__":
    LiveGUI().mainloop()
