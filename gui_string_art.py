#!/usr/bin/env python3
import sys, os, subprocess, threading, queue
import tkinter as tk
from tkinter import ttk, filedialog

DEFAULTS = {
    "script": "gpu_greedy_planner_v6.py",   # or v6_plus.py / v6_fast.py
    "image": "",
    "nails": "240",
    "lines": "2000",
    "size": "768",
    "min_hop": "16",
    "thread_px": "1",
    "samples": "600",
    "ink": "0.012",
    "decay": "0.996",
    "gamma": "0.9",
    "penalty_hits": "0.8",
    "recent_k": "72",
    "penalty_recent": "0.9",
    "perim_lambda": "1.0",
    "edge_w": "0.55",
    "dark_w": "0.45",
    "continuous": True,
    "start": "0",
    "reuse_scale": "0.25",
    "line_color": "red",
    "decay_stride": "1",  # only used by v6_plus
    "pyopencl_ctx": "0",  # set env to skip prompt (optional)
}

class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("String Art Planner GUI")
        self.geometry("920x680")
        self.proc = None
        self.q = queue.Queue()

        frm = ttk.Frame(self); frm.pack(fill="both", expand=True, padx=8, pady=8)

        # top: script selector + image chooser
        top = ttk.Frame(frm); top.pack(fill="x", pady=(0,8))
        ttk.Label(top, text="Script:").pack(side="left")
        self.script_var = tk.StringVar(value=DEFAULTS["script"])
        ttk.Combobox(top, textvariable=self.script_var, width=32,
                     values=["gpu_greedy_planner_v6.py",
                             "gpu_greedy_planner_v6_plus.py",
                             "gpu_greedy_planner_v6_fast.py"]).pack(side="left", padx=6)

        self.ctx_var = tk.StringVar(value=DEFAULTS["pyopencl_ctx"])
        ttk.Label(top, text="PYOPENCL_CTX=").pack(side="left", padx=(12,2))
        ttk.Entry(top, textvariable=self.ctx_var, width=6).pack(side="left")

        imgrow = ttk.Frame(frm); imgrow.pack(fill="x", pady=4)
        ttk.Label(imgrow, text="Image:").pack(side="left")
        self.image_var = tk.StringVar(value=DEFAULTS["image"])
        ttk.Entry(imgrow, textvariable=self.image_var, width=70).pack(side="left", padx=6)
        ttk.Button(imgrow, text="Browse…", command=self.pick_image).pack(side="left")

        # grid of params
        grid = ttk.Frame(frm); grid.pack(fill="x", pady=6)
        def add_row(r, label, var, w=8):
            ttk.Label(grid, text=label).grid(row=r, column=0, sticky="w")
            e = ttk.Entry(grid, textvariable=var, width=w)
            e.grid(row=r, column=1, sticky="w", padx=(6,18))
            return e

        # left column params
        self.nails_var = tk.StringVar(value=DEFAULTS["nails"])
        self.lines_var = tk.StringVar(value=DEFAULTS["lines"])
        self.size_var = tk.StringVar(value=DEFAULTS["size"])
        self.minhop_var = tk.StringVar(value=DEFAULTS["min_hop"])
        self.samples_var = tk.StringVar(value=DEFAULTS["samples"])
        self.threadpx_var = tk.StringVar(value=DEFAULTS["thread_px"])
        self.ink_var = tk.StringVar(value=DEFAULTS["ink"])
        self.decay_var = tk.StringVar(value=DEFAULTS["decay"])
        self.gamma_var = tk.StringVar(value=DEFAULTS["gamma"])
        self.phits_var = tk.StringVar(value=DEFAULTS["penalty_hits"])
        self.recentk_var = tk.StringVar(value=DEFAULTS["recent_k"])
        self.precent_var = tk.StringVar(value=DEFAULTS["penalty_recent"])
        self.perim_var = tk.StringVar(value=DEFAULTS["perim_lambda"])
        self.edgew_var = tk.StringVar(value=DEFAULTS["edge_w"])
        self.darkw_var = tk.StringVar(value=DEFAULTS["dark_w"])
        self.start_var = tk.StringVar(value=DEFAULTS["start"])
        self.reuse_var = tk.StringVar(value=DEFAULTS["reuse_scale"])
        self.color_var = tk.StringVar(value=DEFAULTS["line_color"])
        self.decay_stride_var = tk.StringVar(value=DEFAULTS["decay_stride"])

        rows = [
            ("nails", self.nails_var), ("lines", self.lines_var), ("size", self.size_var),
            ("min_hop", self.minhop_var), ("samples", self.samples_var), ("thread_px", self.threadpx_var),
            ("ink", self.ink_var), ("decay", self.decay_var), ("gamma", self.gamma_var),
            ("penalty_hits", self.phits_var), ("recent_k", self.recentk_var), ("penalty_recent", self.precent_var),
            ("perim_lambda", self.perim_var), ("edge_w", self.edgew_var), ("dark_w", self.darkw_var),
            ("start", self.start_var), ("reuse_scale", self.reuse_var), ("line_color", self.color_var),
            ("decay_stride (v6_plus)", self.decay_stride_var),
        ]
        for r, (lab, var) in enumerate(rows):
            add_row(r, lab, var)

        # continuous checkbox
        self.cont_var = tk.BooleanVar(value=DEFAULTS["continuous"])
        ttk.Checkbutton(frm, text="--continuous", variable=self.cont_var).pack(anchor="w", pady=(4,0))

        # run / stop buttons
        btns = ttk.Frame(frm); btns.pack(fill="x", pady=6)
        ttk.Button(btns, text="Run", command=self.run).pack(side="left")
        ttk.Button(btns, text="Stop", command=self.stop).pack(side="left", padx=6)
        ttk.Button(btns, text="Copy Command", command=self.copy_cmd).pack(side="left", padx=6)

        # console
        self.out = tk.Text(frm, height=18, wrap="none")
        self.out.pack(fill="both", expand=True, pady=(6,0))
        yscroll = ttk.Scrollbar(self.out, orient="vertical", command=self.out.yview)
        self.out.configure(yscrollcommand=yscroll.set)
        yscroll.pack(side="right", fill="y")

        self.after(100, self.drain_queue)

    def pick_image(self):
        path = filedialog.askopenfilename(filetypes=[("Images","*.png;*.jpg;*.jpeg;*.bmp;*.tif;*.tiff"),("All files","*.*")])
        if path: self.image_var.set(path)

    def build_cmd(self):
        py = sys.executable
        script = self.script_var.get().strip()
        args = [
            py, script,
            "--image", self.image_var.get(),
            "--nails", self.nails_var.get(),
            "--lines", self.lines_var.get(),
            "--size", self.size_var.get(),
            "--min_hop", self.minhop_var.get(),
            "--thread_px", self.threadpx_var.get(),
            "--samples", self.samples_var.get(),
            "--ink", self.ink_var.get(),
            "--decay", self.decay_var.get(),
            "--gamma", self.gamma_var.get(),
            "--penalty_hits", self.phits_var.get(),
            "--recent_k", self.recentk_var.get(),
            "--penalty_recent", self.precent_var.get(),
            "--perim_lambda", self.perim_var.get(),
            "--edge_w", self.edgew_var.get(),
            "--dark_w", self.darkw_var.get(),
            "--start", self.start_var.get(),
            "--reuse_scale", self.reuse_var.get(),
            "--line_color", self.color_var.get(),
        ]
        if "v6_plus" in script:
            args += ["--decay_stride", self.decay_stride_var.get()]
        if self.cont_var.get():
            args.append("--continuous")
        return args

    def run(self):
        if self.proc and self.proc.poll() is None:
            self.log("Already running.\n"); return
        cmd = self.build_cmd()
        env = os.environ.copy()
        ctx = self.ctx_var.get().strip()
        if ctx:
            env["PYOPENCL_CTX"] = ctx
        self.log("$ " + " ".join(cmd) + "\n")
        try:
            self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=1, text=True, env=env)
        except Exception as e:
            self.log(f"ERROR: {e}\n"); return
        threading.Thread(target=self._pump, daemon=True).start()

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            self.log("[terminated]\n")

    def _pump(self):
        for line in self.proc.stdout:
            self.q.put(line)
        rc = self.proc.wait()
        self.q.put(f"\n[process exited {rc}]\n")

    def drain_queue(self):
        try:
            while True:
                line = self.q.get_nowait()
                self.out.insert("end", line)
                self.out.see("end")
        except queue.Empty:
            pass
        self.after(100, self.drain_queue)

    def copy_cmd(self):
        cmd = " ".join(self.build_cmd())
        self.clipboard_clear()
        self.clipboard_append(cmd)
        self.log("[command copied to clipboard]\n")

    def log(self, s): self.out.insert("end", s); self.out.see("end")

if __name__ == "__main__":
    App().mainloop()
