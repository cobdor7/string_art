#!/usr/bin/env python3
import argparse, math, json
import numpy as np
from collections import defaultdict
from PIL import Image, ImageDraw, ImageFilter, ImageOps
import pyopencl as cl
import matplotlib.pyplot as plt

# ---------- helpers ----------
def nails_xy(n, size, margin=0.06):
    cx = cy = size/2
    r = (size/2)*(1 - margin)
    ang = 2*math.pi*np.arange(n)/n
    return np.c_[cx + r*np.cos(ang), cy + r*np.sin(ang)], (cx, cy, r)

def draw_line_mask(size, x0,y0,x1,y1, width_px):
    m = Image.new("L", (size,size), 0)
    ImageDraw.Draw(m).line([(float(x0),float(y0)),(float(x1),float(y1))],
                           fill=255, width=width_px, joint="curve")
    return np.asarray(m, dtype=np.float32)/255.0

def load_target(path, size, edge_w=0.2, dark_w=0.8, taper_frac=0.05, margin=0.06):
    img = Image.open(path).convert("L").resize((size, size), Image.LANCZOS)
    img = ImageOps.autocontrast(img)
    blurred = img.filter(ImageFilter.GaussianBlur(radius=1.2))
    dark = 1.0 - (np.asarray(blurred, dtype=np.float32)/255.0)
    edges = np.asarray(img.filter(ImageFilter.FIND_EDGES), dtype=np.float32)/255.0
    target = edge_w*edges + dark_w*dark
    # soft radial window to avoid rim hugging
    yy,xx = np.ogrid[:size,:size]
    cx = cy = size/2
    r = (size/2)*(1 - margin)
    rho = np.hypot(xx-cx, yy-cy)
    tau = max(1.0, taper_frac*r)
    t = np.clip((rho - (r - tau))/tau, 0, 1)
    window = 0.5*(1 + np.cos(np.pi*t))  # 1 inside → 0 at boundary
    target *= window
    mask = rho <= r
    out = np.zeros_like(target); out[mask] = target[mask]
    return np.clip(out,0,1)

KERNEL = r"""
__kernel void score_lines(
    __global const float *image,
    __global const float2 *lines,
    const int img_w,
    const int img_h,
    const int samples,
    __global float *scores)
{
    int idx = get_global_id(0);
    float2 p0 = lines[2*idx];
    float2 p1 = lines[2*idx+1];
    float s = 0.0f;
    for (int k = 0; k < samples; k++) {
        float t = (float)k / (samples - 1);
        float x = p0.x + t * (p1.x - p0.x);
        float y = p0.y + t * (p1.y - p0.y);
        int xi = clamp((int)floor(x), 0, img_w-2);
        int yi = clamp((int)floor(y), 0, img_h-2);
        float dx = x - xi;
        float dy = y - yi;
        int base = yi * img_w + xi;
        float v00 = image[base];
        float v10 = image[base + 1];
        float v01 = image[base + img_w];
        float v11 = image[base + img_w + 1];
        float v0 = v00*(1-dx) + v10*dx;
        float v1 = v01*(1-dx) + v11*dx;
        s += v0*(1-dy) + v1*dy;
    }
    scores[idx] = s;
}
"""

# ---------- main ----------
def main():
    ap = argparse.ArgumentParser(description="GPU greedy string-art planner (continuous path + low-ink reuse)")
    ap.add_argument("--image", required=True)
    ap.add_argument("--out_json", default="plan.json")
    ap.add_argument("--size", type=int, default=768)
    ap.add_argument("--nails", type=int, required=True)
    ap.add_argument("--lines", type=int, required=True)
    ap.add_argument("--min_hop", type=int, default=12)
    ap.add_argument("--samples", type=int, default=700)
    ap.add_argument("--thread_px", type=int, default=2)
    ap.add_argument("--ink", type=float, default=0.03)
    ap.add_argument("--decay", type=float, default=0.99)
    ap.add_argument("--gamma", type=float, default=0.6, help="length boost exponent: scores *= L^gamma")
    ap.add_argument("--penalty_hits", type=float, default=0.5)
    ap.add_argument("--recent_k", type=int, default=48)
    ap.add_argument("--penalty_recent", type=float, default=0.6)
    ap.add_argument("--perim_lambda", type=float, default=0.45)
    ap.add_argument("--edge_w", type=float, default=0.2)
    ap.add_argument("--dark_w", type=float, default=0.8)
    ap.add_argument("--taper_frac", type=float, default=0.05)
    ap.add_argument("--line_color", default="red")
    ap.add_argument("--line_width", type=float, default=0.5)

    # Continuous-path options (Option A)
    ap.add_argument("--continuous", action="store_true", help="force a continuous thread path")
    ap.add_argument("--start", type=int, default=0, help="starting nail index when --continuous")
    ap.add_argument("--reuse_scale", type=float, default=0.25, help="ink multiplier when reusing an already-used chord")

    args = ap.parse_args()

    # target & nails
    target = load_target(args.image, args.size, args.edge_w, args.dark_w, args.taper_frac)
    pts, (cx,cy,r) = nails_xy(args.nails, args.size)

    # chord pairs (i<j) and endpoints
    pairs = []
    for i in range(args.nails):
        for j in range(i+args.min_hop, args.nails):
            pairs.append((i,j))
    pairs = np.array(pairs, dtype=np.int32)
    lines = np.stack([pts[pairs[:,0]], pts[pairs[:,1]]], axis=1).astype(np.float32)  # (M,2,2)
    M = lines.shape[0]
    print(f"Candidate chords: {M}")

    # precompute_length, perimeter weight
    lengths = np.linalg.norm(lines[:,1]-lines[:,0], axis=1) + 1e-6
    mids = 0.5*(lines[:,0] + lines[:,1])
    mid_r = np.hypot(mids[:,0]-cx, mids[:,1]-cy)
    perim_w = (mid_r / r) ** 2.0

    # OpenCL
    ctx = cl.create_some_context()
    queue = cl.CommandQueue(ctx)
    mf = cl.mem_flags
    img_buf   = cl.Buffer(ctx, mf.READ_ONLY, args.size*args.size*4)
    lines_buf = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=lines.reshape(-1,2).ravel())
    scores_buf= cl.Buffer(ctx, mf.WRITE_ONLY, M*4)
    prg = cl.Program(ctx, KERNEL).build()

    residual = target.copy()
    hits = np.zeros(args.nails, dtype=np.int32)
    recent = []
    seq_pairs = []       # (i,j) sequence (for preview)
    seq_nails = []       # continuous nail sequence
    used = defaultdict(int)
    cur = int(args.start) % args.nails
    if args.continuous:
        seq_nails.append(cur)

    for step in range(args.lines):
        # upload residual
        cl.enqueue_copy(queue, img_buf, residual.ravel()).wait()
        # GPU scoring
        prg.score_lines(queue, (M,), None,
                        img_buf, lines_buf,
                        np.int32(args.size), np.int32(args.size),
                        np.int32(args.samples),
                        scores_buf)
        scores = np.empty(M, dtype=np.float32)
        cl.enqueue_copy(queue, scores, scores_buf).wait()

        # length boost + perimeter penalty
        scores *= (lengths ** args.gamma)
        scores -= args.perim_lambda * perim_w
        # per-nail hit penalty
        scores -= args.penalty_hits * (hits[pairs[:,0]] + hits[pairs[:,1]])
        # recent penalty
        if recent:
            touch_recent = np.isin(pairs[:,0], recent) | np.isin(pairs[:,1], recent)
            scores[touch_recent] -= args.penalty_recent

        # continuous-path masking
        if args.continuous:
            mask_from_cur = (pairs[:,0] == cur) | (pairs[:,1] == cur)
            scores[~mask_from_cur] = -1e30

        # pick best
        best_idx = int(np.argmax(scores))
        i, j = int(pairs[best_idx,0]), int(pairs[best_idx,1])

        # update usage & path
        a,b = (i,j) if i < j else (j,i)
        reuse = used[(a,b)] > 0
        used[(a,b)] += 1
        seq_pairs.append((i,j))
        if args.continuous:
            nxt = j if i == cur else i
            seq_nails.append(nxt)
            cur = nxt

        # residual update (low-ink if reuse)
        p0, p1 = lines[best_idx,0], lines[best_idx,1]
        mask = draw_line_mask(args.size, p0[0], p0[1], p1[0], p1[1], args.thread_px)
        ink_scale = (args.reuse_scale if reuse else 1.0)
        residual = np.clip(residual - args.ink*ink_scale*mask, 0.0, 1.0)
        residual *= args.decay

        # book-keeping
        hits[i] += 1; hits[j] += 1
        recent.extend([i,j])
        if len(recent) > args.recent_k:
            recent = recent[-args.recent_k:]

        if (step+1) % 100 == 0 or step == 0 or step == args.lines-1:
            print(f"{step+1}/{args.lines}  nails({i},{j})  reuse={reuse}")

    # save plan
    if args.continuous:
        out = {"nails": args.nails, "sequence_nails": [int(x) for x in seq_nails],
               "continuous": True, "start": int(args.start)}
    else:
        out = {"nails": args.nails, "sequence_pairs": [int(x) for ij in seq_pairs for x in ij],
               "continuous": False}
    json.dump(out, open(args.out_json, "w"))
    print(f"Saved {args.out_json}")

    # preview
    fig, ax = plt.subplots(figsize=(7,7))
    ax.imshow(1.0 - residual, cmap="gray")
    for (i,j) in seq_pairs:
        p0, p1 = pts[i], pts[j]
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]],
                color=args.line_color, linewidth=args.line_width, alpha=0.6)
    ax.set_title(f"Plan: {len(seq_pairs)} lines, nails={args.nails}")
    ax.axis("off")
    plt.show()

if __name__ == "__main__":
    main()
