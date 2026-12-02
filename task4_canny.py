"""
Assignment 2 - Task 4: Canny edge detection.

The gradient is our own Gaussian-derivative estimate from Task 2 (Lx, Ly at scale sigma).
Non-maximum suppression and hysteresis thresholding are done by OpenCV, through the
cv2.Canny(dx, dy, threshold1, threshold2, L2gradient=True) overload that takes the
gradient instead of an image (so no Sobel operator is involved).

Thresholds are given as a step contrast in gray levels (0-255) instead of a raw
gradient value. For an ideal step of contrast C the gradient peak is C / (sqrt(2 pi) sigma)
(see Task 2), so a contrast threshold C becomes the gradient threshold C / (sqrt(2 pi) sigma).
This keeps the meaning of the thresholds the same for every sigma: an edge is kept when it
is at least as strong as a step of that contrast.

Parameters and figures:
- sigma: scale of the Gaussian derivatives        -> task4_canny_sigma.png
- high / low hysteresis thresholds                -> task4_canny_thresholds.png
- the chosen parameter set on the image           -> task4_canny_final.png
"""
import cv2
import numpy as np

from common import SIGMAS, save_grid
from task2_gradient import gradient
from test_images import make_square

# Chosen parameters (see the report for the motivation).
CANNY_SIGMA = 2
CANNY_LOW = 10    # gray levels of step contrast
CANNY_HIGH = 25

THRESHOLD_SIGMA = CANNY_SIGMA
HIGH_VALUES = [10, 25, 50, 100]                     # with low = high * LOW_RATIO
LOW_RATIO = CANNY_LOW / CANNY_HIGH
LOW_VALUES = [CANNY_HIGH, 15, CANNY_LOW, 5]         # with high fixed at CANNY_HIGH

STEP_PEAK = 1 / np.sqrt(2 * np.pi)   # sigma * peak |grad L| for a unit step
# cv2.Canny needs 16-bit integer gradients; this factor keeps enough precision.
INT_SCALE = 64


def canny(image, sigma, low, high):
    """Canny edges (bool) of a [0, 1] image at scale sigma with thresholds as step contrast in gray levels."""
    lx, ly = gradient(image * 255.0, sigma)
    # Gradient threshold that corresponds to a step of the given contrast at this sigma.
    to_gradient = STEP_PEAK / sigma * INT_SCALE
    dx = np.round(lx * INT_SCALE).astype(np.int16)
    dy = np.round(ly * INT_SCALE).astype(np.int16)
    edges = cv2.Canny(dx, dy, low * to_gradient, high * to_gradient, L2gradient=True)
    return edges > 0


def run(image):
    """Check Canny on the test square, then save the parameter study and the final result."""
    print("Task 4 - Canny edge detection")
    check_square()
    print(f"  {save_sigma_figure(image)}")
    print(f"  {save_threshold_figure(image)}")
    print(f"  {save_final_figure(image)}")


def check_square():
    """On the clean test square the edges of the straight sides must touch the true boundary.

    The boundary lies between two pixels, so Canny must mark one of the two neighbours.
    Away from the sides (at the corners) larger sigma rounds the contour off.
    """
    square = make_square()
    centre = square.shape[0] // 2
    black = np.nonzero(square[centre] == 0)[0]
    allowed = {black[0] - 1, black[0], black[-1], black[-1] + 1}
    for sigma in SIGMAS:
        edges = canny(square, sigma, CANNY_LOW, CANNY_HIGH)
        found = set(np.nonzero(edges[centre])[0]) | set(np.nonzero(edges[:, centre])[0])
        status = "ok" if found and found <= allowed else "FAIL"
        print(f"  [{status}] square, sigma={sigma}: edges on the sides at {sorted(int(c) for c in found)} "
              f"(boundary between {black[0] - 1}|{black[0]} and {black[-1]}|{black[-1] + 1}), "
              f"{edges.sum()} edge pixels in total")


def edge_fraction(edges):
    return 100 * edges.mean()


def save_sigma_figure(image):
    """Effect of sigma with the chosen thresholds."""
    results = [canny(image, sigma, CANNY_LOW, CANNY_HIGH) for sigma in SIGMAS]
    for sigma, edges in zip(SIGMAS, results):
        print(f"  sigma={sigma}, low={CANNY_LOW}, high={CANNY_HIGH}: {edge_fraction(edges):.1f}% edge pixels")
    titles = [f"σ = {s}, low {CANNY_LOW}, high {CANNY_HIGH}" for s in SIGMAS]
    return save_grid([e.astype(np.float64) for e in results], titles, "task4_canny_sigma.png")


def save_threshold_figure(image):
    """Top row: vary the high threshold (low/high fixed). Bottom row: vary the low threshold."""
    images, titles = [], []
    for high in HIGH_VALUES:
        low = high * LOW_RATIO
        edges = canny(image, THRESHOLD_SIGMA, low, high)
        print(f"  sigma={THRESHOLD_SIGMA}, low={low:g}, high={high}: {edge_fraction(edges):.1f}% edge pixels")
        images.append(edges.astype(np.float64))
        titles.append(f"high {high}, low {low:g}")
    for low in LOW_VALUES:
        edges = canny(image, THRESHOLD_SIGMA, low, CANNY_HIGH)
        print(f"  sigma={THRESHOLD_SIGMA}, low={low}, high={CANNY_HIGH}: {edge_fraction(edges):.1f}% edge pixels")
        images.append(edges.astype(np.float64))
        note = " (no hysteresis)" if low == CANNY_HIGH else ""
        titles.append(f"high {CANNY_HIGH}, low {low}{note}")
    return save_grid(images, titles, "task4_canny_thresholds.png", ncols=len(HIGH_VALUES),
                     suptitle=f"Canny thresholds (step contrast in gray levels), σ = {THRESHOLD_SIGMA}")


def save_final_figure(image):
    """The original image next to the edges for the chosen parameters."""
    edges = canny(image, CANNY_SIGMA, CANNY_LOW, CANNY_HIGH)
    titles = ["original",
              f"Canny, σ = {CANNY_SIGMA}, low {CANNY_LOW}, high {CANNY_HIGH}"]
    return save_grid([image, edges.astype(np.float64)], titles, "task4_canny_final.png")


if __name__ == "__main__":
    from common import DEFAULT_IMAGE, load_grayscale
    run(load_grayscale(DEFAULT_IMAGE))
