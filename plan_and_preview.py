#!/usr/bin/env python3
import argparse, json, math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import matplotlib.pyplot as plt

# ---------- helpers ----------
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
    ImageDraw.Draw(m).line([(x0,y0),(x1,y1)], fill=255, width=width_px, joint="curve")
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

# ---------- planner ----------
def greedy_plan(img_dark, nails_xy_pts, lines, thread_px=3, min_hop=3,
                per_nail_max=None, decay=0.90, start_idx=0,
                recent_penalty=0.15, recent_k=12):
    residual = np.asarray(
        Image.fromarray((np.clip(img_dark,0,1)*255).astype(np.uint8))
        .filter(ImageFilter.GaussianBlur(radius=1.2))
    , dtype=np.float32)/255.0

    N = len(nails_xy_pts); seq = [start_idx]; hits = np.zeros(N, dtype=int)
    recent = []; cur = start_idx
    for _ in range(lines):
        best_t, best_s = None, -1e30
        x0,y0 = nails_xy_pts[cur]
        for t in range(N):
            if t == cur: continue
            hop = min((t-cur)%N, (cur-t)%N)
            if hop < min_hop: continue
            if per_nail_max is not None and hits[t] >= per_nail_max: continue
            x1,y1 = nails_xy_pts[t]
            s = line_score(residual, x0,y0,x1,y1)
            if t in recent: s -= recent_penalty * recent.count(t) * s
            if s > best_s: best_s, best_t = s, t
        if best_t is None: break
        x1,y1 = nails_xy_pts[best_t]
        residual = np.clip(residual - draw_line_mask(residual.shape[0], x0,y0,x1,y1, thread_px), 0, 1)
        residual *= decay
        seq.append(best_t); hits[best_t] += 1
        recent.append(best_t); recent = recent[-recent_k:]
        cur = best_t
    return seq

# ---------- density renderer ----------
def density_render(seq, nails, size=1024, thread_px=3, decay=0.90, ink=0.12):
    ang = 2*np.pi*np.arange(nails)/nails
    xy = np.c_[ (size//2)*(1-0.06)*np.cos(ang) + size/2,
                (size//2)*(1-0.06)*np.sin(ang) + size/2 ]
    canvas = np.full((size, size), 1.0, dtype=np.float32)
    def line_mask(x0,y0,x1,y1,w):
        m = Image.new("L", (size,size), 0)
        ImageDraw.Draw(m).line([(x0,y0),(x1,y1)], fill=255, width=w, joint="curve")
        return np.asarray(m, dtype=np.float32)/255.0
    for a,b in zip(seq[:-1], seq[1:]):
        x0,y0 = xy[a]; x1,y1 = xy[b]
        m = line_mask(x0,y0,x1,y1, thread_px)
        canvas = np.clip(canvas - ink*m, 0.0, 1.0)
        canvas *= decay
    return canvas

# ---------- main ----------
def main():
    ap = argparse.ArgumentParser(description="Image -> nail plan + live density preview")
    ap.add_argument("--image", required=True)
    ap.add_argument("--out_json", default="plan.json")
    ap.add_argument("--out_masked", default="masked_input.png")
    ap.add_argument("--nails", type=int, required=True)
    ap.add_argument("--lines", type=int, required=True)
    ap.add_argument("--size", type=int, default=768)
    ap.add_argument("--thread_px", type=int, default=3)
    ap.add_argument("--min_hop", type=int, default=3)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--decay", type=float, default=0.90)
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()

    dark = load_dark_image(args.image, args.size)
    pts, (cx,cy,r) = nails_xy(args.nails, args.size, margin=0.06)
    dark = apply_circular_mask(dark, cx, cy, r)

    # save masked grayscale input
    Image.fromarray((np.clip(1.0-dark,0,1)*255).astype(np.uint8)).save(args.out_masked)

    seq = greedy_plan(dark, pts, lines=args.lines,
                      thread_px=args.thread_px,
                      min_hop=args.min_hop,
                      decay=args.decay,
                      start_idx=args.start)

    json.dump({"nails": args.nails, "sequence": seq}, open(args.out_json, "w"))
    print(f"Outputs: {args.out_json}, {args.out_masked}")
    print(f"nails={args.nails}, lines={len(seq)-1}")
    print("sequence:", seq[:50], ("..." if len(seq)>50 else ""))

    # show density preview interactively
    if args.show:
        sim = density_render(seq, args.nails, size=args.size,
                             thread_px=args.thread_px, decay=args.decay)
        plt.figure(figsize=(6,6))
        plt.imshow(sim, cmap="gray", vmin=0, vmax=1)
        plt.axis("off")
        plt.title(f"Simulated Preview  (thread_px={args.thread_px})")
        plt.show()

if __name__ == "__main__":
    main()
