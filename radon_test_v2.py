import argparse
import numpy as np
import matplotlib.pyplot as plt
import math
from skimage.io import imread
from skimage.color import rgb2gray
from skimage.transform import radon, resize


def line_endpoints_from_rho_theta(rho, theta_deg, R, cx, cy):
    theta = np.deg2rad(theta_deg)
    n = np.array([np.cos(theta), np.sin(theta)])
    t = np.array([-np.sin(theta), np.cos(theta)])

    p0 = n * rho
    if abs(rho) > R:
        return None

    L = np.sqrt(R**2 - rho**2)  # half-chord
    p1 = p0 + L * t
    p2 = p0 - L * t

    x0, y0 = p1[0] + cx, p1[1] + cy
    x1, y1 = p2[0] + cx, p2[1] + cy
    return x0, y0, x1, y1


def draw_line_on_image(img, x0, y0, x1, y1, amount):
    h, w = img.shape
    num_steps = int(max(abs(x1 - x0), abs(y1 - y0))) + 1
    xs = np.linspace(x0, x1, num_steps)
    ys = np.linspace(y0, y1, num_steps)
    xs_i = np.clip(xs.round().astype(int), 0, w - 1)
    ys_i = np.clip(ys.round().astype(int), 0, h - 1)
    img[ys_i, xs_i] = np.clip(img[ys_i, xs_i] - amount, 0.0, 1.0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-i", "--input", required=True, help="Path to input image")
    parser.add_argument("-s", "--size", type=int, default=512, help="Resize to NxN")
    parser.add_argument("-a", "--angles", type=int, default=360, help="Number of projection angles")
    parser.add_argument("-n", "--num-lines", type=int, default=50, help="Number of greedy lines")
    parser.add_argument("--step", type=float, default=0.05,
                        help="How much to subtract along each chosen line")
    args = parser.parse_args()

    # --- load + grayscale + resize ---
    img0 = imread(args.input)
    if img0.ndim == 3:
        img0 = rgb2gray(img0)
    img0 = resize(img0, (args.size, args.size), anti_aliasing=True).astype(np.float32)

    # invert so "ink" is bright
    residual = 1.0 - img0

    size = residual.shape[0]
    cx = cy = size / 2.0
    R = size * 0.48

    # circular mask (once)
    yy, xx = np.ogrid[:size, :size]
    mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= R ** 2
    residual[~mask] = 0.0

    # angles fixed
    theta = np.linspace(0.0, 180.0, args.angles, endpoint=False)

    chosen_lines = []
    rho_vals = None
    chord_len = None
    print("Starting greedy line selection...")
    for k in range(args.num_lines):
        # Radon transform of current residual
        sinogram = radon(residual, theta=theta, circle=True)

    print(f"Computing chord lengths...")
    
    print(f"Picked {len(chosen_lines)} lines")

    # --- plot final lines on circle ---
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.set_aspect("equal")
    ax.set_xlim(0, size)
    ax.set_ylim(0, size)

    circle = plt.Circle((cx, cy), R, fill=False)
    ax.add_patch(circle)

    for line in chosen_lines:
        endpoints = line_endpoints_from_rho_theta(line["rho"], line["theta"], R, cx, cy)
        if endpoints is None:
            continue
        x0, y0, x1, y1 = endpoints
        ax.plot([x0, x1], [y0, y1], linewidth=0.5)

    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(f"Top {len(chosen_lines)} greedy lines")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
