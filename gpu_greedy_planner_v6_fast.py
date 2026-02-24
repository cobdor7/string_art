#!/usr/bin/env python3
# gpu_greedy_planner_v6_fast.py
# v6 but faster: (1) score directly from residual BUFFER (no image/sampler),
# (2) upload ALL lines once and pass only indices per step.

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
    # soft radial window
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
// ---- Score directly from BUFFER; all lines uploaded once; we pass indices. ----
__kernel void score_lines_idx(
    __global const float *residual,   // R32F buffer (W*H)
    const int W, const int H,
    __global const float4 *all_lines, // [x0,y0,x1,y1] for ALL lines
    __global const int *cand_idx,     // indices into all_lines
    const int samples,
    __global float *scores)
{
    int lid = get_global_id(0);
    int Lidx = cand_idx[lid];
    float4 L = all_lines[Lidx];
    float2 p0 = (float2)(L.x, L.y);
    float2 p1 = (float2)(L.z, L.w);

    float s = 0.0f;
    for (int k = 0; k < samples; ++k) {
        float t = (float)k / (float)(samples - 1);
        float x = p0.x + t * (p1.x - p0.x);
        float y = p0.y + t * (p1.y - p0.y);

        int x0 = clamp((int)floor(x), 0, W-2);
        int y0 = clamp((int)floor(y), 0, H-2);
        float fx = x - x0;
        float fy = y - y0;

        int i00 = y0 * W + x0;
        int i10 = i00 + 1;
        int i01 = i00 + W;
        int i11 = i01 + 1;

        float v0 = fma(residual[i10] - residual[i00], fx, residual[i00]); // lerp x
        float v1 = fma(residual[i11] - residual[i01], fx, residual[i01]);
        s += fma(v1 - v0, fy, v0); // lerp y
    }
    scores[lid] = s;
}

// ---- Buffer updates (same as v6) ----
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
    ap = argparse.ArgumentParser(description="GPU greedy string-art (continuous + adjacency, buffer scoring, indexed lines)")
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
    ap.add_argument("--stream", action="store_true", help="stream 'LINE i j' to stdout")
    ap.add_argument("--no_preview", action="store_true",
                help="disable the Matplotlib preview window")

    args = ap.parse_args()

    t0 = time.perf_counter()

    # target & nails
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

    # precompute stats
    lengths = np.linalg.norm(lines_xy[:,1]-lines_xy[:,0], axis=1) + 1e-6
    mids = 0.5*(lines_xy[:,0] + lines_xy[:,1])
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

    # residual buffer on device
    residual_buf = cl.Buffer(ctx, mf.READ_WRITE | mf.COPY_HOST_PTR,
                             hostbuf=target.astype(np.float32).ravel())
    Npix = np.int32(args.size * args.size)

    # upload ALL lines once as float4
    lines_all_f4 = lines_xy.reshape(-1, 4).astype(np.float32, copy=False)
    lines_all_dev = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=lines_all_f4)

    # reusable candidate index buffer + scores buffer
    max_K = max(len(v) for v in adj.values()) if args.continuous else M
    cand_idx_dev = cl.Buffer(ctx, mf.READ_ONLY, max_K * 4)   # int32 indices
    scores_dev   = cl.Buffer(ctx, mf.WRITE_ONLY, max_K * 4)  # float scores

    # bookkeeping
    hits = np.zeros(args.nails, dtype=np.int32)
    recent = []
    seq_pairs, seq_nails = [], []
    used = defaultdict(int)
    cur = int(args.start) % args.nails
    if args.continuous: seq_nails.append(cur)

    for step in range(args.lines):
        # candidates = adjacency of current nail OR all
        cand_idx = adj[cur] if args.continuous else np.arange(M, dtype=np.int32)
        if cand_idx.size == 0:
            cand_idx = np.arange(M, dtype=np.int32)

        # copy indices only
        cl.enqueue_copy(queue, cand_idx_dev, cand_idx.astype(np.int32), is_blocking=False)

        # score directly from residual buffer using indices
        Kc = int(cand_idx.size)
        prg.score_lines_idx(queue, (Kc,), None,
                            residual_buf, np.int32(args.size), np.int32(args.size),
                            lines_all_dev, cand_idx_dev,
                            np.int32(args.samples),
                            scores_dev)

        cand_scores = np.empty(Kc, dtype=np.float32)
        cl.enqueue_copy(queue, cand_scores, scores_dev).wait()

        # host-side penalties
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

        # reuse & path
        a,b = (i,j) if i < j else (j,i)
        reuse = used[(a,b)] > 0
        used[(a,b)] += 1
        seq_pairs.append((i,j))
        if args.stream:
            print(f"LINE {i} {j}", flush=True)
        if args.continuous:
            nxt = j if i == cur else i
            seq_nails.append(nxt)
            cur = nxt

        # update residual buffer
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
        recent.extend([i,j])
        if len(recent) > args.recent_k:
            recent = recent[-args.recent_k:]

        # progress with speed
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

    # preview: strings only, correct orientation
    if not args.no_preview:    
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
