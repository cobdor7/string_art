#!/usr/bin/env python3
# gpu_greedy_planner_v7.py
# Continuous path + adjacency scoring
# GPU residual kept in a BUFFER (updates), mirrored each step to a READ-ONLY IMAGE for scoring (hardware bilinear)
# v7 adds: (1) last_seen recent-penalty (no np.isin), (2) two-stage scoring, (3) speed reporting

import argparse, math, json, time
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
    # soft radial window to avoid rim hugging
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
const sampler_t smp_lin = CLK_NORMALIZED_COORDS_FALSE |
                          CLK_ADDRESS_CLAMP | CLK_FILTER_LINEAR;

// read-only image scoring (hardware bilinear)
__kernel void score_lines_img(
    read_only image2d_t residual,
    __global const float4 *lines,   // x0,y0,x1,y1
    const int img_w,
    const int img_h,
    const int samples,
    __global float *scores)
{
    int idx = get_global_id(0);
    float4 L = lines[idx];
    float2 p0 = (float2)(L.x, L.y);
    float2 p1 = (float2)(L.z, L.w);
    float s = 0.0f;
    for (int k = 0; k < samples; ++k) {
        float t = (float)k / (float)(samples - 1);
        float2 p = p0 + t * (p1 - p0);
        float4 v = read_imagef(residual, smp_lin, (int2)(p.x, p.y));
        s += v.x;
    }
    scores[idx] = s;
}

// buffer updates (write-friendly)
__kernel void apply_line(
    __global float *residual, const int W, const int H,
    const float2 p0, const float2 p1,
    const int width_px, const float ink_scale)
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
            int yy = cy + oy; if ((unsigned)yy >= (unsigned)H) continue;
            for (int ox = -rad; ox <= rad; ++ox) {
                int xx = cx + ox; if ((unsigned)xx >= (unsigned)W) continue;
                float d2 = (float)(ox*ox + oy*oy);
                if (d2 <= rad2) {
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

def main():
    ap = argparse.ArgumentParser(description="GPU greedy string-art planner (continuous + adjacency + image scoring + buffer updates)")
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
    lines_xy = np.stack([pts[pairs[:,0]], pts[pairs[:,1]]], axis=1).astype(np.float32)  # (M,2,2)
    M = lines_xy.shape[0]
    print(f"Candidate chords: {M}")

    lengths = np.linalg.norm(lines_xy[:,1]-lines_xy[:,0], axis=1) + 1e-6
    mids = 0.5*(lines_xy[:,0] + lines_xy[:,1])
    mid_r = np.hypot(mids[:,0]-cx, mids[:,1]-cy)
    perim_w = (mid_r / r) ** 2.0

    # adjacency lists
    adj = defaultdict(list)
    for k,(i,j) in enumerate(pairs):
        adj[i].append(k); adj[j].append(k)
    for k in adj: adj[k] = np.asarray(adj[k], dtype=np.int32)

    # OpenCL
    ctx = cl.create_some_context()
    queue = cl.CommandQueue(ctx)
    mf = cl.mem_flags
    prg = cl.Program(ctx, KERNEL).build(options=["-cl-fast-relaxed-math","-cl-mad-enable"])

    # residual: buffer for updates, image for scoring (use old constructor for broad compat)
    residual_buf = cl.Buffer(ctx, mf.READ_WRITE | mf.COPY_HOST_PTR,
                             hostbuf=target.astype(np.float32).ravel())
    fmt = cl.ImageFormat(cl.channel_order.R, cl.channel_type.FLOAT)
    residual_img = cl.Image(ctx, mf.READ_ONLY, fmt, shape=(args.size, args.size))
    cl.enqueue_copy(queue, dest=residual_img, src=residual_buf,
                    offset=0, origin=(0,0,0), region=(args.size, args.size, 1)).wait()

    # prealloc device buffers
    max_K = max(len(v) for v in adj.values()) if args.continuous else lines_xy.shape[0]
    lines_dev = cl.Buffer(ctx, mf.READ_ONLY, max_K * 4 * 4)  # float4 per candidate
    scores_dev = cl.Buffer(ctx, mf.WRITE_ONLY, max_K * 4)    # float per candidate

    # bookkeeping
    hits = np.zeros(args.nails, dtype=np.int32)
    last_seen = -np.ones(args.nails, dtype=np.int32)  # for recent penalty
    seq_pairs, seq_nails = [], []
    used = defaultdict(int)
    cur = int(args.start) % args.nails
    if args.continuous: seq_nails.append(cur)

    Npix = np.int32(args.size * args.size)

    # speed timer
    t0 = time.perf_counter()

    for step in range(args.lines):
        # candidate subset
        cand_idx = adj[cur] if args.continuous else np.arange(M, dtype=np.int32)
        if cand_idx.size == 0:
            cand_idx = np.arange(M, dtype=np.int32)

        # pack candidates [x0,y0,x1,y1]
        cand_xy = lines_xy[cand_idx]
        Kc = cand_xy.shape[0]
        cand_f4 = cand_xy.reshape(Kc, 4).astype(np.float32, copy=False)
        cl.enqueue_copy(queue, lines_dev, cand_f4, is_blocking=False)

        # mirror buffer -> image (device-to-device) before scoring
        cl.enqueue_copy(queue, dest=residual_img, src=residual_buf,
                        offset=0, origin=(0,0,0), region=(args.size, args.size, 1))

        # ---- Stage 1: coarse score (fewer samples) ----
        s1 = max(50, args.samples // 3)
        prg.score_lines_img(queue, (Kc,), None,
                            residual_img, lines_dev,
                            np.int32(args.size), np.int32(args.size),
                            np.int32(s1),
                            scores_dev)
        cand_scores = np.empty(Kc, dtype=np.float32)
        cl.enqueue_copy(queue, cand_scores, scores_dev).wait()

        # pick small top-K for refinement
        K1 = max(16, min(64, Kc // 8))
        topk_idx_local = np.argpartition(cand_scores, -K1)[-K1:]
        topk_idx_local.sort()
        topk_global = cand_idx[topk_idx_local]

        # ---- Stage 2: refine only top-K with full samples ----
        top_xy = lines_xy[topk_global]
        K2 = top_xy.shape[0]
        top_f4 = top_xy.reshape(K2, 4).astype(np.float32, copy=False)
        cl.enqueue_copy(queue, lines_dev, top_f4, is_blocking=False)
        prg.score_lines_img(queue, (K2,), None,
                            residual_img, lines_dev,
                            np.int32(args.size), np.int32(args.size),
                            np.int32(args.samples),
                            scores_dev)
        scores2 = np.empty(K2, dtype=np.float32)
        cl.enqueue_copy(queue, scores2, scores_dev).wait()

        # penalties on refined set (no np.isin)
        L = lengths[topk_global]
        PW = perim_w[topk_global]
        pairs_top = pairs[topk_global]
        recent_touch = (np.minimum(last_seen[pairs_top[:,0]],
                                   last_seen[pairs_top[:,1]]) >= (step - args.recent_k))
        scores2 *= (L ** args.gamma)
        scores2 -= args.perim_lambda * PW
        scores2 -= args.penalty_hits * (hits[pairs_top[:,0]] + hits[pairs_top[:,1]])
        scores2[recent_touch] -= args.penalty_recent

        best_local2 = int(np.argmax(scores2))
        best_idx = int(topk_global[best_local2])
        i, j = int(pairs[best_idx,0]), int(pairs[best_idx,1])

        # reuse & path
        a,b = (i,j) if i < j else (j,i)
        reuse = used[(a,b)] > 0
        used[(a,b)] += 1
        seq_pairs.append((i,j))
        if args.continuous:
            nxt = j if i == cur else i
            seq_nails.append(nxt)
            cur = nxt

        # ---- GPU residual update on BUFFER ----
        p0 = lines_xy[best_idx,0]; p1 = lines_xy[best_idx,1]
        ink_scale = np.float32(args.ink * (args.reuse_scale if reuse else 1.0))
        prg.apply_line(queue, (1,), None,
                       residual_buf, np.int32(args.size), np.int32(args.size),
                       np.array((p0[0], p0[1]), dtype=np.float32),
                       np.array((p1[0], p1[1]), dtype=np.float32),
                       np.int32(args.thread_px), ink_scale)
        prg.decay_all(queue, (int(Npix),), None, residual_buf, Npix, np.float32(args.decay))

        # bookkeeping
        hits[i] += 1; hits[j] += 1
        last_seen[i] = last_seen[j] = step

        # progress (every 100 lines)
        if (step+1) % 100 == 0 or step == 0 or step == args.lines-1:
            elapsed = time.perf_counter() - t0
            lps = (step + 1) / elapsed if elapsed > 0 else 0.0
            print(f"{step+1}/{args.lines}  nails({i},{j})  reuse={reuse}  cand={Kc}  {lps:.1f} lines/s")

    # save plan
    if args.continuous:
        out = {"nails": args.nails, "sequence_nails": [int(x) for x in seq_nails],
               "continuous": True, "start": int(args.start)}
    else:
        out = {"nails": args.nails, "sequence_pairs": [int(x) for ij in seq_pairs for x in ij],
               "continuous": False}
    json.dump(out, open(args.out_json, "w"))
    total_s = time.perf_counter() - t0
    print(f"Total time: {total_s:.2f}s  |  Avg speed: {args.lines/total_s:.1f} lines/s")
    print(f"Saved {args.out_json}")

    # (Optional) preview: only strings (no background), correct orientation
    fig, ax = plt.subplots(figsize=(7,7))
    ax.set_facecolor("white")
    ax.set_aspect('equal')
    ax.invert_yaxis()
    for (i,j) in seq_pairs:
        p0, p1 = pts[i], pts[j]
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]],
                color=args.line_color, linewidth=args.line_width, alpha=0.6)
    ax.set_title(f"Plan: {len(seq_pairs)} lines, nails={args.nails}")
    ax.axis("off")
    plt.show()

if __name__ == "__main__":
    main()
