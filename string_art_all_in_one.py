#!/usr/bin/env python3
# string_art_all_in_one.py
import argparse, json, math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import matplotlib.pyplot as plt

# ---------- Geometry / image helpers ----------
def nails_xy(n, size, margin=0.06):
    cx = cy = size/2
    r = (size/2)*(1 - margin)
    ang = 2*math.pi*np.arange(n)/n
    return np.c_[cx + r*np.cos(ang), cy + r*np.sin(ang)], (cx, cy, r)

def load_dark_image(path, size):
    img = Image.open(path).convert("L").resize((size, size), Image.LANCZOS)
    a = np.asarray(img, dtype=np.float32)/255.0
    return 1.0 - a  # darkness

def apply_circular_mask(arr, cx, cy, r):
    y,x = np.ogrid[:arr.shape[0], :arr.shape[1]]
    mask = (x-cx)**2 + (y-cy)**2 <= r*r
    out = np.zeros_like(arr); out[mask] = arr[mask]
    return out

def draw_line_mask(size, x0,y0,x1,y1, width_px):
    m = Image.new("L", (size,size), 0)
    d = ImageDraw.Draw(m)
    d.line([(x0,y0),(x1,y1)], fill=255, width=width_px, joint="curve")
    return np.asarray(m, dtype=np.float32)/255.0

def line_score(residual, x0,y0,x1,y1):
    L = int(max(2, math.hypot(x1-x0, y1-y0)))
    xs = np.linspace(x0, x1, L, dtype=np.float32)
    ys = np.linspace(y0, y1, L, dtype=np.float32)
    x0i = np.clip(np.floor(xs).astype(int), 0, residual.shape[1]-2)
    y0i = np.clip(np.floor(ys).astype(int), 0, residual.shape[0]-2)
    dx = xs - x0i; dy = ys - y0i
    v = ((1-dx)*(1-dy)*residual[y0i,   x0i  ] +
         dx   *(1-dy)*residual[y0i,   x0i+1] +
         (1-dx)*dy   *residual[y0i+1, x0i  ] +
         dx   *dy    *residual[y0i+1, x0i+1])
    return float(v.sum())

# ---------- Planner ----------
def greedy_plan(img_dark, nails_xy_pts, lines, thread_px=3, min_hop=3,
                per_nail_max=None, decay=0.90, start_idx=0,
                recent_penalty=0.15, recent_k=12):
    size = img_dark.shape[0]
    residual_img = Image.fromarray((np.clip(img_dark,0,1)*255).astype(np.uint8))
    residual = np.asarray(residual_img.filter(ImageFilter.GaussianBlur(radius=1.2)),
                          dtype=np.float32)/255.0

    N = len(nails_xy_pts); seq = [start_idx]; hits = np.zeros(N, dtype=int)
    recent = []; cur = start_idx
    for _ in range(lines):
        best_t, best_score = None, -1e30
        x0,y0 = nails_xy_pts[cur]
        for t in range(N):
            if t == cur: continue
            hop = min((t-cur) % N, (cur-t) % N)
            if hop < min_hop: continue
            if per_nail_max is not None and hits[t] >= per_nail_max: continue
            x1,y1 = nails_xy_pts[t]
            s = line_score(residual, x0,y0,x1,y1)
            if t in recent: s -= recent_penalty * recent.count(t) * s
            if s > best_score: best_score, best_t = s, t
        if best_t is None: break
        x1,y1 = nails_xy_pts[best_t]
        m = draw_line_mask(size, x0,y0,x1,y1, thread_px)
        residual = np.clip(residual - m, 0.0, 1.0); residual *= decay
        seq.append(best_t); hits[best_t] += 1
        recent.append(best_t);  recent = recent[-recent_k:]
        cur = best_t
    return seq

# ---------- G-code emitter ----------
def sgn(x): return -1 if x < 0 else (1 if x > 0 else 0)

def shortest_delta_deg(a_deg, b_deg):
    d = (b_deg - a_deg + 180) % 360 - 180
    return d if d != -180 else 180

def write_gcode(out_path, nails, seq, mm_per_rev_Y, radius_mm,
                lead_in_mm=3.0, lead_out_mm=5.0, delta_wrap_deg=3.0,
                z_clear=8.0, y_feed=3600, x_feed=1800, wrap_feed=1200,
                home_first=True, start_index=0):
    mm_per_deg = mm_per_rev_Y / 360.0
    R = radius_mm; travel_x = R - lead_out_mm
    def nail_deg(i): return 360.0 * (i % nails) / nails
    with open(out_path, "w") as g:
        w = lambda s: g.write(s+"\n")
        w("; String-art G-code"); w(f"; N={nails}, mm/deg={mm_per_deg:.6f}, R={R}mm")
        w("G90");  w("M211 S0 ; disable soft endstops")
        if home_first: w("G28 Y")
        w(f"G1 Z{z_clear:.3f} F600")
        w(f"G1 X{travel_x:.3f} F{x_feed}")
        w("; (Optional) after indexing nail 0 manually: G92 Y0")
        w("G91")
        cur = start_index
        first = seq[0]
        ddeg = shortest_delta_deg(nail_deg(cur), nail_deg(first))
        if abs(ddeg) > 1e-9: w(f"G1 Y{ddeg*mm_per_deg:.4f} F{y_feed}")
        cur = first
        for nxt in seq[1:]:
            ddeg = shortest_delta_deg(nail_deg(cur), nail_deg(nxt))
            dy = ddeg * mm_per_deg
            if abs(dy) > 0: w(f"G1 Y{dy:.4f} F{y_feed}")
            w(f"G1 X{lead_in_mm+lead_out_mm:.3f} F{wrap_feed}")
            w(f"G1 Y{sgn(dy)*mm_per_deg*delta_wrap_deg:.4f} F{y_feed}")
            w(f"G1 X{- (lead_in_mm+lead_out_mm):.3f} F{wrap_feed}")
            cur = nxt
        w("G90"); w(f"G1 Z{z_clear:.3f} F600"); w("M84")

# ---------- Preview renderer ----------
def preview(seq, nails, R=1.0, img_size=1024, line_alpha=0.05, save_path=None):
    ang = 2*np.pi*np.arange(nails)/nails
    xy = np.c_[R*np.cos(ang), R*np.sin(ang)]
    fig = plt.figure(figsize=(6,6), dpi=img_size//6)
    ax = plt.gca(); ax.set_aspect('equal'); ax.axis('off')
    # circle
    th = np.linspace(0, 2*np.pi, 800); ax.plot(R*np.cos(th), R*np.sin(th))
    # lines
    for a,b in zip(seq[:-1], seq[1:]):
        x = [xy[a,0], xy[b,0]]; y = [xy[a,1], xy[b,1]]
        ax.plot(x, y, alpha=line_alpha, linewidth=0.6)
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', pad_inches=0)
    else:
        plt.show()
    plt.close(fig)

# ---------- Main ----------
def main():
    ap = argparse.ArgumentParser(description="Plan + preview + G-code for string art")
    ap.add_argument("--image", required=True)
    ap.add_argument("--out_json", default="plan.json")
    ap.add_argument("--out_png",  default="preview.png")
    ap.add_argument("--out_gcode", default="string_art.gcode")
    # planning
    ap.add_argument("--nails", type=int, required=True)
    ap.add_argument("--lines", type=int, required=True)
    ap.add_argument("--size", type=int, default=768)
    ap.add_argument("--thread_px", type=int, default=3)
    ap.add_argument("--min_hop", type=int, default=3)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--decay", type=float, default=0.90)
    # machine
    ap.add_argument("--mm_per_rev_Y", type=float, required=True)
    ap.add_argument("--radius_mm", type=float, required=True)
    ap.add_argument("--lead_in_mm", type=float, default=3.0)
    ap.add_argument("--lead_out_mm", type=float, default=5.0)
    ap.add_argument("--delta_wrap_deg", type=float, default=3.0)
    ap.add_argument("--z_clear", type=float, default=8.0)
    ap.add_argument("--y_feed", type=int, default=3600)
    ap.add_argument("--x_feed", type=int, default=1800)
    ap.add_argument("--wrap_feed", type=int, default=1200)
    args = ap.parse_args()

    dark = load_dark_image(args.image, args.size)
    pts, (cx,cy,r) = nails_xy(args.nails, args.size, margin=0.06)
    dark = apply_circular_mask(dark, cx, cy, r)

    seq = greedy_plan(
        dark, pts, lines=args.lines, thread_px=args.thread_px, min_hop=args.min_hop,
        per_nail_max=None, decay=args.decay, start_idx=args.start
    )

    # save plan + preview
    json.dump({"nails": args.nails, "sequence": seq}, open(args.out_json, "w"))
    preview(seq, args.nails, R=1.0, img_size=1024, line_alpha=0.05, save_path=args.out_png)

    # emit gcode
    write_gcode(
        args.out_gcode, args.nails, seq,
        mm_per_rev_Y=args.mm_per_rev_Y, radius_mm=args.radius_mm,
        lead_in_mm=args.lead_in_mm, lead_out_mm=args.lead_out_mm,
        delta_wrap_deg=args.delta_wrap_deg, z_clear=args.z_clear,
        y_feed=args.y_feed, x_feed=args.x_feed, wrap_feed=args.wrap_feed,
        home_first=True, start_index=args.start
    )
    print(f"Wrote {args.out_json}, {args.out_png}, {args.out_gcode}, lines={len(seq)-1}")

if __name__ == "__main__":
    main()
