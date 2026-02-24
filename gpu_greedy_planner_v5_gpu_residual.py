#!/usr/bin/env python3
import argparse, math, json
import numpy as np
from collections import defaultdict
from PIL import Image, ImageFilter, ImageOps
import pyopencl as cl
import matplotlib.pyplot as plt

# ---------- helpers ----------
def nails_xy(n, size, margin=0.06):
    cx = cy = size/2
    r = (size/2)*(1 - margin)
    ang = 2*math.pi*np.arange(n)/n
    return np.c_[cx + r*np.cos(ang), cy + r*np.sin(ang)], (cx, cy, r)

def load_target(path, size, edge_w=0.2, dark_w=0.8, taper_frac=0.05, margin=0.06):
    img = Image.open(path).convert("L").resize((size, size), Image.LANCZOS)
    img = ImageOps.autocontrast(img)
    blurred = img.filter(ImageFilter.GaussianBlur(radius=1.2))
    dark = 1.0 - (np.asarray(blurred, dtype=np.float32)/255.0)
    edges = np.asarray(img.filter(ImageFilter.FIND_EDGES), dtype=np.float32)/255.0
    target = edge_w*edges + dark_w*dark
    yy,xx = np.ogrid[:size,:size]
    cx = cy = size/2
    r = (size/2)*(1 - margin)
    rho = np.hypot(xx-cx, yy-cy)
    tau = max(1.0, taper_frac*r)
    t = np.clip((rho - (r - tau))/tau, 0, 1)
    window = 0.5*(1 + np.cos(np.pi*t))
    target *= window
    mask = rho <= r
    out = np.zeros_like(target); out[mask] = target[mask]
    return np.clip(out,0,1)

KERNEL = r"""
#pragma OPENCL EXTENSION cl_khr_fp64 : enable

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
        float v0 = mad(v10 - v00, dx, v00);
        float v1 = mad(v11 - v01, dx, v01);
        s += mad(v1 - v0, dy, v0);
    }
    scores[idx] = s;
}

// Stamp a soft circular brush (radius ~ width_px/2) along a DDA line and subtract ink.
__kernel void apply_line(
    __global float *residual, const int W, const int H,
    const float2 p0, const float2 p1, const int width_px, const float ink_scale)
{
    float dx = p1.x - p0.x;
    float dy = p1.y - p0.y;
    int steps = (int)fmax(fabs(dx), fabs(dy));
    steps = steps < 1 ? 1 : steps;

    float rx = dx / (float)steps;
    float ry = dy / (float)steps;

    int rad = max(1, width_px / 2);
    float rad2 = (float)(rad * rad);

    float x = p0.x, y = p0.y;
    for (int t = 0; t <= steps; ++t) {
        int cx = (int)floor(x);
        int cy = (int)floor(y);
        for (int oy = -rad; oy <= rad; ++oy) {
            int yy = cy + oy;
            if ((unsigned)yy >= (unsigned)H) continue;
            for (int ox = -rad; ox <= rad; ++ox) {
                int xx = cx + ox;
                if ((unsigned)xx >= (unsigned)W) continue;
                float d2 = (float)(ox*ox + oy*oy);
                if (d2 <= rad2) {
                    // soft edge: linear falloff
                    float w = 1.0f - sqrt(d2 / (rad2 + 1e-6f));
                    int idx = yy * W + xx;
                    float v = residual[idx] - ink_scale * w;
                    residual[idx] = v < 0.0f ? 0.0f : v;
                }
            }
        }
        x += rx; y += ry;
    }
}

__kernel void decay_all(__global float* residual, const int N, const float decay) {
    int i = get_global_id(0);
    if (i < N) residual[i] *= decay;
}
"""

# ---------- main ----------
def main():
    ap = argparse.ArgumentParser(description="GPU greedy string-art planner (continuous path + adjacency + GPU residual)")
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
    ap.add_argument("--gamma", type=float, default=0.6)
    ap.add_argument("--penalty_hits", type=float, default=0.5)
    ap.add_argument("--recent_k", type=int, default=48)
    ap.add_argument("--penalty_recent", type=float, default=0.6)
    ap.add_argument("--perim_lambda", type=float, default=0.45)
    ap.add_argument("--edge_w", type=float, default=0.2)
    ap.add_argument("--dark_w", type=float, default=0.8)
    ap.add_argument("--taper_frac", type=float, default=0.05)
    ap.add_argument("--line_color", default="red")
    ap.add_argument("--line_width", type=float, default=0.5)
    ap.add_argument("--continuous", action="store_true")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--reuse_scale", type=float, default=0.25)
    args = ap.parse_args()

    target = load_target(args.image, args.size, args.edge_w, args.dark_w, args.taper_frac)
    pts, (cx,cy,r) = nails_xy(args.nails, args.size)

    # chord pairs (i<j)
    pairs = []
    for i in range(args.nails):
        j0 = i + args.min_hop
        if j0 < args.nails:
            for j in range(j0, args.nails):
                pairs.append((i,j))
    pairs = np.array(pairs, dtype=np.int32)
    lines = np.stack([pts[pairs[:,0]], pts[pairs[:,1]]], axis=1).astype(np.float32)
    M = lines.shape[0]
    print(f"Candidate chords: {M}")

    lengths = np.linalg.norm(lines[:,1]-lines[:,0], axis=1) + 1e-6
    mids = 0.5*(lines[:,0] + lines[:,1])
    mid_r = np.hypot(mids[:,0]-cx, mids[:,1]-cy)
    perim_w = (mid_r / r) ** 2.0

    # adjacency
    adj = defaultdict(list)
    for k,(i,j) in enumerate(pairs):
        adj[i].append(k); adj[j].append(k)
    for k in adj: adj[k] = np.asarray(adj[k], dtype=np.int32)

    # OpenCL
    ctx = cl.create_some_context()
    queue = cl.CommandQueue(ctx)
    mf = cl.mem_flags
    prg = cl.Program(ctx, KERNEL).build(options=["-cl-fast-relaxed-math","-cl-mad-enable"])

    # GPU buffers
    residual_buf = cl.Buffer(ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=target.astype(np.float32).ravel())
    Npix = np.int32(args.size * args.size)

    hits = np.zeros(args.nails, dtype=np.int32)
    recent = []
    seq_pairs = []
    seq_nails = []
    used = defaultdict(int)
    cur = int(args.start) % args.nails
    if args.continuous: seq_nails.append(cur)

    # reusable OpenCL objects
    scores_host = None

    for step in range(args.lines):
        # candidate set (adjacency)
        cand_idx = adj[cur] if args.continuous else np.arange(M, dtype=np.int32)
        if cand_idx.size == 0: cand_idx = np.arange(M, dtype=np.int32)

        cand_lines = lines[cand_idx]                    # (K,2,2)
        Kc = cand_lines.shape[0]
        lines_buf = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR,
                              hostbuf=cand_lines.reshape(-1,2).ravel())
        scores_buf= cl.Buffer(ctx, mf.WRITE_ONLY, Kc*4)

        # score on current GPU residual (no host copy)
        prg.score_lines(queue, (Kc,), None,
                        residual_buf, lines_buf,
                        np.int32(args.size), np.int32(args.size),
                        np.int32(args.samples), scores_buf)
        cand_scores = np.empty(Kc, dtype=np.float32)
        cl.enqueue_copy(queue, cand_scores, scores_buf).wait()

        # penalties (host-side)
        L = lengths[cand_idx]
        PW = perim_w[cand_idx]
        cand_pairs = pairs[cand_idx]
        cand_scores *= (L ** args.gamma)
        cand_scores -= args.perim_lambda * PW
        cand_scores -= args.penalty_hits * (hits[cand_pairs[:,0]] + hits[cand_pairs[:,1]])
        if recent:
            touch_recent = np.isin(cand_pairs[:,0], recent) | np.isin(cand_pairs[:,1], recent)
            cand_scores[touch_recent] -= args.penalty_recent

        best_local = int(np.argmax(cand_scores))
        best_idx = int(cand_idx[best_local])
        i, j = int(pairs[best_idx,0]), int(pairs[best_idx,1])
        a,b = (i,j) if i < j else (j,i)
        reuse = used[(a,b)] > 0
        used[(a,b)] += 1
        seq_pairs.append((i,j))

        # advance nail (continuous)
        if args.continuous:
            nxt = j if i == cur else i
            seq_nails.append(nxt)
            cur = nxt

        # ---- GPU residual update ----
        p0 = lines[best_idx,0]; p1 = lines[best_idx,1]
        ink_scale = np.float32(args.ink * (args.reuse_scale if reuse else 1.0))
        prg.apply_line(queue, (1,), None,
                       residual_buf, np.int32(args.size), np.int32(args.size),
                       np.array((p0[0], p0[1]), dtype=np.float32),
                       np.array((p1[0], p1[1]), dtype=np.float32),
                       np.int32(args.thread_px), ink_scale)
        # decay whole image
        prg.decay_all(queue, (int(Npix),), None, residual_buf, Npix, np.float32(args.decay))

        # bookkeeping
        hits[i] += 1; hits[j] += 1
        recent.extend([i,j])
        if len(recent) > args.recent_k:
            recent = recent[-args.recent_k:]

        if (step+1) % 100 == 0 or step == 0 or step == args.lines-1:
            print(f"{step+1}/{args.lines} nails({i},{j}) reuse={reuse} cand={Kc}")

    # save plan
    if args.continuous:
        out = {"nails": args.nails, "sequence_nails": [int(x) for x in seq_nails],
               "continuous": True, "start": int(args.start)}
    else:
        out = {"nails": args.nails, "sequence_pairs": [int(x) for ij in seq_pairs for x in ij],
               "continuous": False}
    json.dump(out, open(args.out_json, "w"))
    print(f"Saved {args.out_json}")

    # download once for preview
    residual = np.empty(args.size*args.size, dtype=np.float32)
    cl.enqueue_copy(queue, residual, residual_buf).wait()
    residual = residual.reshape(args.size, args.size)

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
