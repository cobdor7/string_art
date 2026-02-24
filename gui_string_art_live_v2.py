#!/usr/bin/env python3
# gui_string_art_live_v2.py
# Live viewer + full slider controls for gpu_greedy_planner_* (v6 / v6_plus / v6_fast)
import sys, os, subprocess, threading, queue, math
import tkinter as tk
from tkinter import ttk, filedialog
import numpy as np

# Matplotlib in Tk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

# ---------------- helpers ----------------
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
        self.title("String Art – Live Viewer (v2)")
        self.geometry("1250x780")
        self.defaults = {
            "script": "gpu_greedy_planner_v6.py",
            #"image": "",
            "pyopencl_ctx": "0",
            "line_color": "red",
            "draw_every": 10,

            # sliders
            "nails": 240, "lines": 2000, "size": 768,
            "min_hop": 16, "samples": 600, "thread_px": 1,
            "ink": 0.012, "decay": 0.99601, "gamma": 0.9,
            "perim_lambda": 1.0, "penalty_hits": 0.8,
            "recent_k": 72, "penalty_recent": 0.9,
            "reuse_scale": 0.25,
            "edge_w": 0.55, "dark_w": 0.45, "taper_frac": 0.05,
            "start": 0, "line_width": 0.5, "decay_stride": 1,

            # checkboxes
            "continuous": True, "stream": True, "no_preview": True,
        }
        self.proc = None
        self.q = queue.Queue()
        self.pts = None

        # ---------- top bar ----------
        top = ttk.Frame(self); top.pack(fill="x", padx=8, pady=8)
        ttk.Label(top, text="Script:").pack(side="left")
        self.script_var = tk.StringVar(value="gpu_greedy_planner_v6.py")
        ttk.Combobox(top, textvariable=self.script_var, width=38,
                     values=["gpu_greedy_planner_v6.py",
                             "gpu_greedy_planner_v6_plus.py",
                             "gpu_greedy_planner_v6_fast.py"]).pack(side="left", padx=6)

        ttk.Label(top, text="Image:").pack(side="left", padx=(12,2))
        self.image_var = tk.StringVar(value = "")
        ttk.Entry(top, textvariable=self.image_var, width=64).pack(side="left")
        ttk.Button(top, text="Browse…", command=self.pick_image).pack(side="left", padx=6)

        ttk.Label(top, text="PYOPENCL_CTX=").pack(side="left", padx=(12,2))
        self.ctx_var = tk.StringVar(value = "0")
        ttk.Entry(top, textvariable=self.ctx_var, width=6).pack(side="left")

        # ---------- live + flags ----------
        flags = ttk.Frame(self); flags.pack(fill="x", padx=8, pady=(0,8))
        self.color_var = tk.StringVar(value = "red")
        ttk.Label(flags, text="line_color").pack(side="left")
        ttk.Combobox(flags, textvariable=self.color_var, width=10,
                     values=["red","black","white","blue","green","orange","purple","gray"]).pack(side="left", padx=(4,18))
        self.cont_var = tk.BooleanVar(value = True)
        ttk.Checkbutton(flags, text="--continuous", variable=self.cont_var).pack(side="left")
        self.stream_var = tk.BooleanVar(value = True)
        ttk.Checkbutton(flags, text="--stream (live draw)", variable=self.stream_var).pack(side="left", padx=(12,0))
        self.no_preview_var = tk.BooleanVar(value = True)
        ttk.Checkbutton(flags, text="--no_preview", variable=self.no_preview_var).pack(side="left", padx=(12,0))

        ttk.Label(flags, text="draw_every").pack(side="left", padx=(18,2))
        self.draw_every = tk.IntVar(value=10)
        ttk.Spinbox(flags, from_=1, to=200, textvariable=self.draw_every, width=5).pack(side="left")

        # ---------- sliders ----------
        pane = ttk.PanedWindow(self, orient="horizontal"); pane.pack(fill="both", expand=True, padx=8, pady=(0,8))

        left = ttk.Frame(pane); mid = ttk.Frame(pane); right = ttk.Frame(pane)
        pane.add(left, weight=1); pane.add(mid, weight=1); pane.add(right, weight=1)

        # replace your existing add_slider() with this:
        def add_slider(parent, label, var, frm, to, res, width=220):
            row = ttk.Frame(parent); row.pack(fill="x", pady=4)
            ttk.Label(row, text=label, width=16).pack(side="left")

            is_int = isinstance(var, tk.IntVar)

            scale = ttk.Scale(row, from_=frm, to=to, orient="horizontal", variable=var, length=width)
            scale.pack(side="left", padx=6)

            entry = ttk.Entry(row, width=10)   # user-typed value lives here
            entry.pack(side="left")

            def fmt(v):
                if is_int or res >= 1.0:   return f"{int(round(v))}"
                if res >= 0.1:             return f"{v:.1f}"
                if res >= 0.01:           return f"{v:.2f}"
                if res >= 0.001:           return f"{v:.3f}"
                return f"{v:.4f}"

            def clamp_snap(v):
                # clamp to [frm, to] and snap to resolution
                v = max(frm, min(to, v))
                v = round(v / res) * res
                return int(round(v)) if is_int else float(v)

            # keep entry in sync with slider/var
            def var_changed(*_):
                try:
                    v = var.get()
                except tk.TclError:
                    return
                entry.delete(0, "end"); entry.insert(0, fmt(v))
            var.trace_add("write", var_changed)

            # apply typed value on Enter/FocusOut
            def apply_entry(_=None):
                txt = entry.get().strip()
                try:
                    v = int(txt) if is_int else float(txt)
                except ValueError:
                    # restore current var if invalid
                    var_changed(); return
                var.set(clamp_snap(v))  # triggers var_changed

            entry.bind("<Return>", apply_entry)
            entry.bind("<FocusOut>", apply_entry)

            # snap slider to resolution on mouse release
            def snap(_):
                v = var.get()
                var.set(clamp_snap(v))
            scale.bind("<ButtonRelease-1>", snap)

            # init entry text
            entry.insert(0, fmt(var.get()))
            return scale


        # left: core complexity / speed
        self.nails  = tk.IntVar(value=240)
        self.lines  = tk.IntVar(value=2000)
        self.size   = tk.IntVar(value=768)
        self.minhop = tk.IntVar(value=16)
        self.samples= tk.IntVar(value=600)
        self.thread = tk.IntVar(value=1)
        ttk.Label(left, text="Complexity / Speed", font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(0,6))
        add_slider(left, "nails", self.nails, 60, 400, 1)
        add_slider(left, "lines", self.lines, 100, 6000, 50)
        add_slider(left, "size", self.size, 256, 1536, 64)
        add_slider(left, "min_hop", self.minhop, 0, 200, 1)
        add_slider(left, "samples", self.samples, 50, 2000, 25)
        add_slider(left, "thread_px", self.thread, 1, 6, 1)

        # mid: scoring & ink model
        self.ink     = tk.DoubleVar(value=0.012)
        self.decay   = tk.DoubleVar(value=0.9960)
        self.gamma   = tk.DoubleVar(value=0.9)
        self.perim   = tk.DoubleVar(value=1.0)
        self.phits   = tk.DoubleVar(value=0.8)
        self.recentk = tk.IntVar(value=72)
        self.precent = tk.DoubleVar(value=0.9)
        self.reuse   = tk.DoubleVar(value=0.25)
        ttk.Label(mid, text="Scoring / Ink", font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(0,6))
        add_slider(mid, "ink", self.ink, 0.001, 1.0, 0.001)
        add_slider(mid, "decay", self.decay, 0.9890, 1.0000, 0.0001)
        add_slider(mid, "gamma", self.gamma, -1.5, 1.5, 0.05)
        add_slider(mid, "perim_lambda", self.perim, 0.0, 3.0, 0.05)
        add_slider(mid, "penalty_hits", self.phits, 0.0, 2.0, 0.05)
        add_slider(mid, "recent_k", self.recentk, 0, 200, 2)
        add_slider(mid, "penalty_recent", self.precent, 0.0, 2.0, 0.05)
        add_slider(mid, "reuse_scale", self.reuse, 0.0, 1.0, 0.05)

        # right: target mix + misc
        self.edgew  = tk.DoubleVar(value=0.55)
        self.darkw  = tk.DoubleVar(value=0.45)
        self.taper  = tk.DoubleVar(value=0.05)
        self.start  = tk.IntVar(value=0)
        self.lw     = tk.DoubleVar(value=0.5)
        self.decay_stride = tk.IntVar(value=1)  # only used by v6_plus
        ttk.Label(right, text="Target / Misc", font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(0,6))
        add_slider(right, "edge_w", self.edgew, 0.0, 1.0, 0.05)
        add_slider(right, "dark_w", self.darkw, 0.0, 1.0, 0.05)
        add_slider(right, "taper_frac", self.taper, 0.0, 0.20, 0.01)
        add_slider(right, "start", self.start, 0, 399, 1)
        add_slider(right, "line_width", self.lw, 0.1, 2.0, 0.1)
        add_slider(right, "decay_stride", self.decay_stride, 1, 8, 1)

        # keep start <= nails-1
        def on_nails_change(*_):
            self.start.set(min(self.start.get(), self.nails.get()-1))
        self.nails.trace_add("write", on_nails_change)

        # ---------- buttons ----------
        btns = ttk.Frame(self); btns.pack(fill="x", padx=8, pady=(6,8))
        ttk.Button(btns, text="Run", command=self.run).pack(side="left")
        ttk.Button(btns, text="Stop", command=self.stop).pack(side="left", padx=6)
        ttk.Button(btns, text="Clear Plot", command=self.clear_plot).pack(side="left", padx=6)
        ttk.Button(btns, text="Copy Command", command=self.copy_cmd).pack(side="left", padx=6)
        ttk.Button(btns, text="Reset", command=self.reset_to_defaults).pack(side="left", padx=6)


        # ---------- plot ----------
        fig = Figure(figsize=(6.8, 6.8), dpi=100)
        self.ax = fig.add_subplot(111)
        self.ax.set_aspect('equal'); self.ax.set_facecolor("white"); self.ax.invert_yaxis(); self.ax.axis("off")
        self.canvas = FigureCanvasTkAgg(fig, master=self)
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=(8,4), pady=(0,8), side="left")

        # ---------- console ----------
        rightpane = ttk.Frame(self); rightpane.pack(side="left", fill="both", expand=False, padx=(0,8), pady=(0,8))
        ttk.Label(rightpane, text="Console").pack(anchor="w")
        self.out = tk.Text(rightpane, width=54, height=36, wrap="none", font=("Consolas", 10))
        yscroll = ttk.Scrollbar(rightpane, orient="vertical", command=self.out.yview)
        xscroll = ttk.Scrollbar(rightpane, orient="horizontal", command=self.out.xview)
        self.out.configure(yscrollcommand=yscroll.set, xscrollcommand=xscroll.set)
        self.out.pack(fill="both", expand=True)
        yscroll.pack(side="right", fill="y")
        xscroll.pack(side="bottom", fill="x")

        self.lines_drawn = 0
        self.after(50, self._drain_queue)

    # --------- UI actions ----------
    def pick_image(self):
        path = filedialog.askopenfilename(filetypes=[("Images","*.png;*.jpg;*.jpeg;*.bmp;*.tif;*.tiff"), ("All files","*.*")])
        if path: self.image_var.set(path)

    def clear_plot(self):
        self.ax.clear()
        self.ax.set_aspect('equal'); self.ax.set_facecolor("white"); self.ax.invert_yaxis(); self.ax.axis("off")
        self.canvas.draw_idle()
        self.lines_drawn = 0

    def build_cmd(self):
        py = sys.executable
        script = self.script_var.get().strip()
        args = [py, "-u", script,
                "--image", self.image_var.get(),
                "--nails", str(self.nails.get()),
                "--lines", str(self.lines.get()),
                "--size",  str(self.size.get()),
                "--min_hop", str(self.minhop.get()),
                "--thread_px", str(self.thread.get()),
                "--samples", str(self.samples.get()),
                "--ink", str(self.ink.get()),
                "--decay", str(self.decay.get()),
                "--gamma", str(self.gamma.get()),
                "--perim_lambda", str(self.perim.get()),
                "--penalty_hits", str(self.phits.get()),
                "--recent_k", str(self.recentk.get()),
                "--penalty_recent", str(self.precent.get()),
                "--edge_w", str(self.edgew.get()),
                "--dark_w", str(self.darkw.get()),
                "--taper_frac", str(self.taper.get()),
                "--start", str(self.start.get()),
                "--reuse_scale", str(self.reuse.get()),
                "--line_color", self.color_var.get(),
                "--line_width", str(self.lw.get())]
        if "v6_plus" in script:
            args += ["--decay_stride", str(self.decay_stride.get())]
        if self.cont_var.get():
            args.append("--continuous")
        if self.stream_var.get():
            args.append("--stream")
        if self.no_preview_var.get():
            args.append("--no_preview")
        return args

    def run(self):
        if self.proc and self.proc.poll() is None:
            self._log("Already running.\n"); return

        # precompute nail positions for drawing
        try:
            n = int(self.nails.get()); size = int(self.size.get())
        except Exception:
            self._log("Invalid nails/size.\n"); return
        self.pts = nails_xy(n, size)

        self.clear_plot()
        cmd = self.build_cmd()
        env = os.environ.copy()
        if self.ctx_var.get().strip():
            env["PYOPENCL_CTX"] = self.ctx_var.get().strip()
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

    # --------- process I/O ----------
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
                if line.startswith("LINE "):
                    parts = line.strip().split()
                    if len(parts) == 3 and self.pts is not None:
                        try:
                            i, j = int(parts[1]), int(parts[2])
                            p0, p1 = self.pts[i], self.pts[j]
                            self.ax.plot([p0[0], p1[0]], [p0[1], p1[1]],
                                         color=self.color_var.get(), linewidth=self.lw.get(), alpha=0.7)
                            self.lines_drawn += 1
                            if (self.lines_drawn % max(1, self.draw_every.get())) == 0:
                                redraw = True
                        except Exception:
                            pass
                else:
                    self._log(line, echo=True)
            # never reached
        except queue.Empty:
            if redraw:
                self.canvas.draw_idle()
        self.after(50, self._drain_queue)

    # --------- console helpers ----------
    def _log(self, s, echo=True):
        self.out.insert("end", s)
        self.out.see("end")

    def copy_cmd(self):
        cmd = " ".join(self.build_cmd())
        self.clipboard_clear(); self.clipboard_append(cmd)
        self._log("[command copied]\n")
    
    def reset_to_defaults(self):
        d = self.defaults

        # top-bar + flags
        self.script_var.set(d["script"])
        #self.image_var.set(d["image"])
        self.ctx_var.set(d["pyopencl_ctx"])
        self.color_var.set(d["line_color"])
        self.cont_var.set(d["continuous"])
        self.stream_var.set(d["stream"])
        self.no_preview_var.set(d["no_preview"])
        self.draw_every.set(d["draw_every"])

        # sliders (Ints)
        self.nails.set(d["nails"])
        self.lines.set(d["lines"])
        self.size.set(d["size"])
        self.minhop.set(d["min_hop"])
        self.samples.set(d["samples"])
        self.thread.set(d["thread_px"])
        self.recentk.set(d["recent_k"])
        self.start.set(min(d["start"], self.nails.get()-1))  # clamp to nails-1
        self.decay_stride.set(d["decay_stride"])

        # sliders (Floats)
        self.ink.set(d["ink"])
        self.decay.set(d["decay"])
        self.gamma.set(d["gamma"])
        self.perim.set(d["perim_lambda"])
        self.phits.set(d["penalty_hits"])
        self.precent.set(d["penalty_recent"])
        self.reuse.set(d["reuse_scale"])
        self.edgew.set(d["edge_w"])
        self.darkw.set(d["dark_w"])
        self.taper.set(d["taper_frac"])
        self.lw.set(d["line_width"])

        # visuals
        self.clear_plot()
        self.out.delete("1.0", "end")
        self.out.insert("end", "[reset to defaults]\n")

if __name__ == "__main__":
    LiveGUI().mainloop()
