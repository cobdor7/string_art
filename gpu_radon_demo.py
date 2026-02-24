import argparse
import numpy as np
import pyopencl as cl
import matplotlib.pyplot as plt
from skimage.io import imread
from skimage.color import rgb2gray
from skimage.transform import resize

RADON_KERNEL_SRC = r"""
__kernel void radon_kernel(
    __global const float *img,
    const int width,
    const int height,
    __global const float *theta,
    const int n_angles,
    const float rho_min,
    const float drho,
    const int n_rho,
    const int n_samples,
    const float t_min,
    const float dt,
    const float cx,
    const float cy,
    __global float *out
)
{
    int rho_idx = get_global_id(0);
    int ang_idx = get_global_id(1);

    if (rho_idx >= n_rho || ang_idx >= n_angles)
        return;

    float th = theta[ang_idx];
    float c = cos(th);
    float s = sin(th);

    float rho = rho_min + (float)rho_idx * drho;

    float nx = c;
    float ny = s;
    float tx = -s;
    float ty =  c;

    float sum = 0.0f;

    for (int k = 0; k < n_samples; ++k) {
        float t = t_min + (float)k * dt;

        float x = nx * rho + tx * t;
        float y = ny * rho + ty * t;

        float xf = x + cx;
        float yf = y + cy;

        int x0 = (int)floor(xf);
        int y0 = (int)floor(yf);

        if (x0 >= 0 && x0 + 1 < width &&
            y0 >= 0 && y0 + 1 < height) {

            float fx = xf - (float)x0;
            float fy = yf - (float)y0;

            int idx00 = y0 * width + x0;
            int idx10 = y0 * width + (x0 + 1);
            int idx01 = (y0 + 1) * width + x0;
            int idx11 = (y0 + 1) * width + (x0 + 1);

            float v00 = img[idx00];
            float v10 = img[idx10];
            float v01 = img[idx01];
            float v11 = img[idx11];

            float v0 = v00 + fx * (v10 - v00);
            float v1 = v01 + fx * (v11 - v01);
            float v  = v0  + fy * (v1  - v0);

            sum += v;
        }
    }

    sum *= dt;

    // FIX: row-major layout: [rho_idx, ang_idx]
    int out_idx = rho_idx * n_angles + ang_idx;
    out[out_idx] = sum;
}
""";


def gpu_radon(img, theta_deg, n_rho=None, n_samples=None,
              ctx=None, queue=None, program=None):
    img = np.asarray(img, dtype=np.float32)
    assert img.ndim == 2
    h, w = img.shape

    theta_deg = np.asarray(theta_deg, dtype=np.float32)
    n_angles = theta_deg.size

    if n_rho is None:
        n_rho = min(h, w)
    if n_samples is None:
        n_samples = min(h, w)

    size = float(min(h, w))
    R = 0.5 * size
    cx = 0.5 * (w - 1)
    cy = 0.5 * (h - 1)

    rho_min = -R
    rho_max =  R
    drho = (rho_max - rho_min) / (float(n_rho) - 1.0) if n_rho > 1 else 1.0

    t_min = -R
    t_max =  R
    dt = (t_max - t_min) / (float(n_samples) - 1.0) if n_samples > 1 else 1.0

    theta_rad = np.deg2rad(theta_deg).astype(np.float32)

    if ctx is None:
        ctx = cl.create_some_context()
    if queue is None:
        queue = cl.CommandQueue(ctx)
    if program is None:
        program = cl.Program(ctx, RADON_KERNEL_SRC).build()

    mf = cl.mem_flags
    img_buf = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=img)
    theta_buf = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=theta_rad)
    out = np.empty((n_rho * n_angles,), dtype=np.float32)
    out_buf = cl.Buffer(ctx, mf.WRITE_ONLY, out.nbytes)

    kernel = program.radon_kernel
    global_size = (np.int32(n_rho), np.int32(n_angles))

    kernel(
        queue, global_size, None,
        img_buf,
        np.int32(w),
        np.int32(h),
        theta_buf,
        np.int32(n_angles),
        np.float32(rho_min),
        np.float32(drho),
        np.int32(n_rho),
        np.int32(n_samples),
        np.float32(t_min),
        np.float32(dt),
        np.float32(cx),
        np.float32(cy),
        out_buf
    )

    cl.enqueue_copy(queue, out, out_buf).wait()
    sino = out.reshape((n_rho, n_angles))
    rho_vals = np.linspace(rho_min, rho_max, n_rho).astype(np.float32)
    return sino, rho_vals, R, cx, cy


def line_endpoints_from_rho_theta(rho, theta_deg, R, cx, cy):
    th = np.deg2rad(theta_deg)
    n = np.array([np.cos(th), np.sin(th)])
    t = np.array([-np.sin(th), np.cos(th)])

    if abs(rho) > R:
        return None

    L = np.sqrt(R**2 - rho**2)
    p0 = n * rho
    p1 = p0 + L * t
    p2 = p0 - L * t

    x0, y0 = p1[0] + cx, p1[1] + cy
    x1, y1 = p2[0] + cx, p2[1] + cy
    return x0, y0, x1, y1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-i", "--input", required=True)
    parser.add_argument("-s", "--size", type=int, default=256)
    parser.add_argument("-a", "--angles", type=int, default=180)
    parser.add_argument("-n", "--num-lines", type=int, default=100)
    args = parser.parse_args()

    # load + grayscale + resize
    img = imread(args.input)
    if img.ndim == 3:
        img = rgb2gray(img)
    img = resize(img, (args.size, args.size), anti_aliasing=True).astype(np.float32)

    h, w = img.shape
    size = min(h, w)
    cx = cy = size / 2.0
    R = size * 0.5

    # circular mask + invert so ink is bright
    yy, xx = np.ogrid[:h, :w]
    mask = (xx - cx)**2 + (yy - cy)**2 <= R**2
    img_masked = np.zeros_like(img)
    img_masked[mask] = 1.0 - img[mask]

    theta = np.linspace(0.0, 180.0, args.angles, endpoint=False)

    ctx = cl.create_some_context()
    queue = cl.CommandQueue(ctx)
    program = cl.Program(ctx, RADON_KERNEL_SRC).build()

    sino, rho_vals, R_used, cx_used, cy_used = gpu_radon(
        img_masked, theta, ctx=ctx, queue=queue, program=program
    )

    # chord lengths for avg density
    L = np.sqrt(np.maximum(R_used**2 - rho_vals**2, 0.0))
    chord_len = 2 * L
    chord_len[chord_len == 0] = 1e-9

    avg_density = sino / chord_len[:, None]
    flat_idx = np.argsort(avg_density.ravel())[::-1]
    N = min(args.num_lines, flat_idx.size)
    top = flat_idx[:N]

    lines = []
    for idx in top:
        i_rho, j_ang = np.unravel_index(idx, avg_density.shape)
        lines.append((float(rho_vals[i_rho]), float(theta[j_ang])))

    # plots
    fig1, ax1 = plt.subplots(1, 2, figsize=(10, 4))
    ax1[0].imshow(img, cmap="gray")
    ax1[0].set_title("Image")
    ax1[0].axis("off")

    ax1[1].imshow(sino, cmap="gray", aspect="auto")
    ax1[1].set_title("GPU Radon sinogram")
    ax1[1].set_xlabel("Angle index")
    ax1[1].set_ylabel("Rho index")
    plt.tight_layout()

    fig2, ax2 = plt.subplots(figsize=(5, 5))
    ax2.set_aspect("equal")
    ax2.set_xlim(0, w)
    ax2.set_ylim(0, h)

    circle = plt.Circle((cx_used, cy_used), R_used, fill=False)
    ax2.add_patch(circle)

    for rho, th in lines:
        endpoints = line_endpoints_from_rho_theta(rho, th, R_used, cx_used, cy_used)
        if endpoints is None:
            continue
        x0, y0, x1, y1 = endpoints
        ax2.plot([x0, x1], [y0, y1], linewidth=0.5)

    ax2.set_xticks([])
    ax2.set_yticks([])
    ax2.set_title(f"Top {N} lines")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
