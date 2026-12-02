"""
Assignment 2 - Task 1: Gaussian filtering with sigma = 1, 2, 4, 8.

The blur uses our own sampled Gaussian (kernels.gaussian_1d, truncated at 3 sigma),
applied separably along x and y; sanity_checks.py shows it equals cv2.GaussianBlur.
Besides the blurred images, the edge of a synthetic black square is measured to
show quantitatively how much a step edge is spread out by each sigma.
"""
import matplotlib.pyplot as plt
import numpy as np

import kernels
from common import SIGMAS, save_figure, save_grid
from test_images import make_square

# For a blurred ideal step the 10%-90% rise distance is 2 * 1.2816 * sigma.
RISE_WIDTH_PER_SIGMA = 2.563
PROFILE_HALF_WIDTH = 32


def gaussian_blur(image, sigma):
    """Blur an image with a separable Gaussian of standard deviation sigma (pixels)."""
    g = kernels.gaussian_1d(sigma)
    return kernels.convolve_separable(image, g, g)


def run(image):
    """Save the blurred images and the edge-profile figure, and print the measured edge widths."""
    print("Task 1 - Gaussian filtering")
    blurred = [gaussian_blur(image, sigma) for sigma in SIGMAS]
    titles = ["original", *[f"σ = {sigma}" for sigma in SIGMAS]]
    print(f"  {save_grid([image, *blurred], titles, 'task1_gaussian.png')}")
    print(f"  {save_edge_profiles()}")


def save_edge_profiles():
    """Plot a horizontal cut through the left edge of the blurred square for every sigma."""
    square = make_square()
    row = square.shape[0] // 2
    edge = (square.shape[1] - np.count_nonzero(square[row] == 0)) // 2
    columns = np.arange(edge - PROFILE_HALF_WIDTH, edge + PROFILE_HALF_WIDTH)
    positions = columns - (edge - 0.5)

    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.step(positions, square[row, columns], where="mid", color="black", linewidth=1, label="original")
    for sigma in SIGMAS:
        profile = gaussian_blur(square, sigma)[row, columns]
        width = rise_width(positions, profile)
        print(f"  sigma={sigma}: 10-90% edge width = {width:.2f} px "
              f"(continuous theory {RISE_WIDTH_PER_SIGMA * sigma:.2f} px)")
        ax.plot(positions, profile, label=f"σ = {sigma}, 10–90% width {width:.1f} px")
    ax.set_xlabel("distance from the edge [px]")
    ax.set_ylabel("intensity")
    ax.set_title("Cut through the edge of the blurred black square")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return save_figure(fig, "task1_edge_profiles.png")


def rise_width(positions, profile):
    """Distance between the points where a falling 1 -> 0 edge profile crosses 0.9 and 0.1."""
    rising = 1.0 - profile
    return np.interp(0.9, rising, positions) - np.interp(0.1, rising, positions)
