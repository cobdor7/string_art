#!/usr/bin/env python3
import argparse, math
import numpy as np
from PIL import Image
import pyopencl as cl
import matplotlib.pyplot as plt

def main():
    ap = argparse.ArgumentParser(description="GPU chord scorer + preview using OpenCL")
    ap.add_argument("--image", required=True, help="Input grayscale image")
    ap.add_argument("--nails", type=int, default=240, help="Number of nails around the circle")
    ap.add_argument("--min_hop", type=int, default=3, help="Minimum nail separation")
    ap.add_argument("--samples", type=int, default=300, help="Samples along each chord")
    ap.add_argument("--size", type=int, default=512, help="Resize image to this square size")
    args = ap.parse_args()

    # ---------- load and prepare image ----------
    img = Image.open(args.image).convert("L").resize((args.size, args.size))
    img_np = np.asarray(img, dtype=np.float32) / 255.0
    h, w = img_np.shape

    # ---------- nail coordinates ----------
    ang = np.linspace(0, 2*math.pi, args.nails, endpoint=False)
    radius = min(w, h) * 0.47
    pts = np.c_[radius*np.cos(ang) + w/2,
                radius*np.sin(ang) + h/2]

    # ---------- candidate chords ----------
    chords = []
    for i in range(args.nails):
        for j in range(i + args.min_hop, args.nails):
            chords.append([pts[i], pts[j]])
    lines = np.asarray(chords, dtype=np.float32)        # shape (num_lines, 2, 2)
    num_lines = lines.shape[0]
    print(f"Candidate chords: {num_lines}")

    # Flatten pairs for GPU buffer (p0,p1,p0,p1,...)
    lines_flat = lines.reshape(-1, 2)                   # shape (num_lines*2, 2)

    # ---------- OpenCL setup ----------
    ctx   = cl.create_some_context()
    queue = cl.CommandQueue(ctx)
    mf    = cl.mem_flags

    img_flat  = img_np.ravel().astype(np.float32)
    img_buf   = cl.Buffer(ctx, mf.READ_ONLY  | mf.COPY_HOST_PTR, hostbuf=img_flat)
    lines_buf = cl.Buffer(ctx, mf.READ_ONLY  | mf.COPY_HOST_PTR, hostbuf=lines_flat.ravel())
    scores_buf= cl.Buffer(ctx, mf.WRITE_ONLY, num_lines * 4)  # float32 per chord

    kernel_code = """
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
    prg = cl.Program(ctx, kernel_code).build()

    # ---------- run kernel ----------
    prg.score_lines(queue, (num_lines,), None,
                    img_buf, lines_buf,
                    np.int32(w), np.int32(h),
                    np.int32(args.samples),
                    scores_buf)

    scores = np.empty(num_lines, dtype=np.float32)
    cl.enqueue_copy(queue, scores, scores_buf).wait()

    # ---------- best chord ----------
    best_idx = np.argmax(scores)
    p0, p1 = lines[best_idx, 0], lines[best_idx, 1]
    print(f"Best chord index {best_idx}, score {scores[best_idx]:.2f}")
    print("Start:", p0, "End:", p1)

    # ---------- preview ----------
    fig, ax = plt.subplots(figsize=(6,6))
    ax.imshow(img_np, cmap="gray", origin="upper")
    ax.plot([p0[0], p1[0]], [p0[1], p1[1]], 'r-', linewidth=1.5, label="Best chord")
    ax.set_title("Input image with best-scoring chord")
    ax.axis("off")
    ax.legend()
    plt.show()

if __name__ == "__main__":
    main()
