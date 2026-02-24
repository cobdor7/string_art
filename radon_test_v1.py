import argparse
import numpy as np
import matplotlib.pyplot as plt
import math
from skimage.io import imread
from skimage.color import rgb2gray
from skimage.transform import radon, resize


def line_endpoints_from_rho_theta(rho, theta_deg, R, cx, cy):
    """
    Given a line in normal form n·p = rho with n = (cosθ, sinθ)
    in coords centered at (cx, cy), return intersection with
    circle of radius R centered at (cx, cy).
    """
    theta = np.deg2rad(theta_deg)

    # normal and tangent (centered coords)
    n = np.array([np.cos(theta), np.sin(theta)])
    t = np.array([-np.sin(theta), np.cos(theta)])

    # closest point to origin
    p0 = n * rho

    # no intersection
    if abs(rho) > R:
        return None

    # half-chord length along tangent
    L = np.sqrt(R**2 - rho**2)
    p1 = p0 + L * t
    p2 = p0 - L * t

    # shift back to image coords
    x0, y0 = p1[0] + cx, p1[1] + cy
    x1, y1 = p2[0] + cx, p2[1] + cy
    return x0, y0, x1, y1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-i", "--input", required=True, help="Path to input image")
    parser.add_argument("-s", "--size", type=int, default=512, help="Resize to NxN")
    parser.add_argument("-a", "--angles", type=int, default=360, help="Number of projection angles")
    parser.add_argument("-n", "--num-lines", type=int, default=50, help="Top-N densest lines to draw")
    args = parser.parse_args()

    # --- load + grayscale + resize ---
    img = imread(args.input)
    if img.ndim == 3:
        img = rgb2gray(img)
    img = resize(img, (args.size, args.size), anti_aliasing=True).astype(np.float32)
    img = 1.0 - img  # invert: lines are brightS
    # --- sinogram ---
    theta = np.linspace(0.0, 180.0, args.angles, endpoint=False)
    sinogram = radon(img, theta=theta, circle=True)  # shape: (N_rho, N_theta)
    N_rho, N_theta = sinogram.shape

    # --- build rho axis tied to our circle radius ---
    size = img.shape[0]
    cx = cy = size / 2.0
    R = size * 0.48  # circle radius used for drawing
    rho_vals = np.linspace(-R, R, N_rho)

    lines = []


    for j in range(N_theta):
        for i in range(N_rho):
            L = math.sqrt(max(R*R - rho_vals[i]**2, 0.0))   # half-chord length
            chord_length = 2 * L if L > 0 else 1e-9         # avoid divide-by-zero
            val = float(sinogram[i, j])
            lines.append({
                "theta": float(theta[j]),
                "rho": float(rho_vals[i]),
                "density": val,
                "avg_density": val / chord_length
            })

    # --- sort by density high -> low ---
    lines_sorted = sorted(lines, key=lambda x: x["avg_density"], reverse=True)
    print(f"Total lines: {len(lines_sorted)}")
    
    # --- plot image + sinogram for reference ---
    fig1, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].imshow(img, cmap="gray")
    axes[0].set_title("Input image")
    axes[0].axis("off")

    axes[1].imshow(sinogram, cmap="gray", aspect="auto")
    axes[1].set_title("Sinogram")
    axes[1].set_xlabel("Angle index")
    axes[1].set_ylabel("Detector index")
    plt.tight_layout()

    # --- draw top-N lines on circular canvas ---
    fig2, ax2 = plt.subplots(figsize=(5, 5))
    ax2.set_aspect("equal")
    ax2.set_xlim(0, size)
    ax2.set_ylim(0, size)

    circle = plt.Circle((cx, cy), R, fill=False)
    ax2.add_patch(circle)

    N = min(args.num_lines, len(lines_sorted))
    for line in lines_sorted[:N]:
        rho = line["rho"]
        theta_deg = line["theta"]
        endpoints = line_endpoints_from_rho_theta(rho, theta_deg, R, cx, cy)
        if endpoints is None:
            continue
        x0, y0, x1, y1 = endpoints
        ax2.plot([x0, x1], [y0, y1], linewidth=0.5)

    ax2.set_xticks([])
    ax2.set_yticks([])
    ax2.set_title(f"Top {N} densest lines")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
