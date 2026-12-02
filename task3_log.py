"""
Assignment 2 - Task 3: Laplacian-of-Gaussian filtering, sigma = 1, 2, 4, 8.

The LoG is computed exactly as Lxx + Lyy, where Lxx is the image convolved with G''
along x and G along y and Lyy the other way round (kernels.gaussian_d2_1d is
truncated at 3.8 sigma). For comparison it is also approximated by a difference
of Gaussians. Because dG/d sigma = sigma * LoG, a difference of two blurs at
sigma / sqrt(k) and sigma * sqrt(k) is close to ln(k) * sigma^2 * LoG at sigma.

Four figures are produced:
- the LoG and the DoG of the image for every sigma (signed, 0 shown as mid-gray)
- the zero crossings of the LoG, which mark the edges
- the LoG of the test square, with a cut through its left edge
- the scale-normalised response sigma^2 * LoG at the centre of black disks,
  which peaks at sigma = r / sqrt(2) and so selects the blob size
"""
import matplotlib.pyplot as plt
import numpy as np

import kernels
from common import SIGMAS, save_figure, save_grid, to_display_signed
from task1_gaussian import gaussian_blur
from test_images import make_disk, make_square

DOG_RATIO = 1.6
ZERO_CROSSING_FRACTION = 0.05
PROFILE_HALF_WIDTH = 32
BLOB_RADII = [4, 8, 16]
BLOB_SIGMAS = np.arange(1.0, 16.25, 0.25)
# For an ideal step edge sigma^2 * LoG has its extremes at x = +-sigma with height 1 / sqrt(2 pi e).
EDGE_PEAK = 1 / np.sqrt(2 * np.pi * np.e)


def laplacian_of_gaussian(image, sigma):
    """Return the LoG = Lxx + Lyy at scale sigma."""
    d2, g = kernels.gaussian_d2_1d(sigma), kernels.gaussian_1d(sigma)
    return kernels.convolve_separable(image, d2, g) + kernels.convolve_separable(image, g, d2)


def difference_of_gaussians(image, sigma, ratio=DOG_RATIO):
    """Approximate the LoG at scale sigma by a difference of Gaussians.

    The two blurs lie a factor sqrt(k) below and above sigma, so the DoG is centred
    on sigma (their geometric mean); dividing by ln(k) * sigma^2 puts it on the LoG's scale.
    """
    step = np.sqrt(ratio)
    dog = gaussian_blur(image, sigma * step) - gaussian_blur(image, sigma / step)
    return dog / (np.log(ratio) * sigma**2)


def zero_crossings(response, fraction=ZERO_CROSSING_FRACTION):
    """Mark pixels where the response changes sign towards the right or lower neighbour.

    Only crossings whose jump exceeds fraction * max|response| are kept; otherwise
    the many weak sign changes caused by noise in flat regions would dominate.
    """
    threshold = fraction * np.abs(response).max()
    crossings = np.zeros(response.shape, dtype=bool)
    for first, second, target in [
        (response[:, :-1], response[:, 1:], crossings[:, :-1]),
        (response[:-1, :], response[1:, :], crossings[:-1, :]),
    ]:
        target |= (first * second < 0) & (np.abs(first - second) > threshold)
    return crossings


def run(image):
    """Save the LoG, zero-crossing, square and blob figures and print the measurements."""
    print("Task 3 - Laplacian of Gaussian")
    responses = [laplacian_of_gaussian(image, sigma) for sigma in SIGMAS]
    print(f"  {save_image_grid(image, responses)}")
    print(f"  {save_zero_crossings(responses)}")
    print(f"  {save_square_figure()}")
    print(f"  {save_blob_figure()}")


def save_image_grid(image, responses):
    """LoG (top row) and DoG (bottom row), each on its own symmetric scale around 0."""
    dogs = [difference_of_gaussians(image, sigma) for sigma in SIGMAS]
    for sigma, log, dog in zip(SIGMAS, responses, dogs):
        # Relative difference between the exact LoG and its DoG approximation.
        difference = np.linalg.norm(dog - log) / np.linalg.norm(log)
        print(f"  sigma={sigma}: |DoG - LoG| / |LoG| = {difference:.3f}")
    images = [to_display_signed(r) for r in responses] + [to_display_signed(d) for d in dogs]
    titles = ([f"LoG, σ = {s}" for s in SIGMAS]
              + [f"DoG, σ = {s}, k = {DOG_RATIO}" for s in SIGMAS])
    return save_grid(images, titles, "task3_log.png", ncols=len(SIGMAS))


def save_zero_crossings(responses):
    images = [zero_crossings(r).astype(np.float64) for r in responses]
    titles = [f"zero crossings of LoG, σ = {s}" for s in SIGMAS]
    return save_grid(images, titles, "task3_zero_crossings.png")


def save_square_figure():
    """LoG of the test square, with a cut through its left edge for every sigma."""
    square = make_square()
    row = square.shape[0] // 2
    edge = (square.shape[1] - np.count_nonzero(square[row] == 0)) // 2
    columns = np.arange(edge - PROFILE_HALF_WIDTH, edge + PROFILE_HALF_WIDTH)
    positions = columns - (edge - 0.5)

    fig, axes = plt.subplots(1, len(SIGMAS) + 1, figsize=(4 * (len(SIGMAS) + 1), 4),
                             gridspec_kw={"width_ratios": [1] * len(SIGMAS) + [1.6]})
    for ax, sigma in zip(axes, SIGMAS):
        response = laplacian_of_gaussian(square, sigma)
        ax.imshow(to_display_signed(response), cmap="gray", vmin=0.0, vmax=1.0)
        ax.set_title(f"σ = {sigma}")
        ax.axis("off")
        plot_profile(axes[-1], positions, response[row, columns], sigma)
    axes[-1].axhline(0, color="gray", linewidth=0.5)
    axes[-1].set_xlabel("distance from the edge [px]")
    axes[-1].set_ylabel("σ²·LoG")
    axes[-1].set_title("Cut through the left edge")
    axes[-1].legend(fontsize=8)
    fig.tight_layout()
    return save_figure(fig, "task3_square.png")


def plot_profile(ax, positions, profile, sigma):
    # The profile runs from white to black, so the LoG goes from negative to positive
    # and the zero crossing should lie exactly on the edge (position 0).
    normalised = sigma**2 * profile
    centre = np.argmin(np.abs(positions))
    window = slice(centre - 1, centre + 2)
    crossing = np.interp(0.0, normalised[window], positions[window])
    print(f"  sigma={sigma}: zero crossing at {crossing:+.3f} px from the edge, "
          f"sigma^2*LoG extremes {normalised.min():.4f} / {normalised.max():.4f} "
          f"(continuous theory -/+{EDGE_PEAK:.4f})")
    ax.plot(positions, normalised, label=f"σ = {sigma}")


def save_blob_figure():
    """Plot sigma^2 * LoG at the centre of a black disk against sigma, for several radii."""
    fig, ax = plt.subplots(figsize=(6, 3.5))
    for radius in BLOB_RADII:
        disk = make_disk(radius=radius)
        centre = disk.shape[0] // 2
        response = [sigma**2 * laplacian_of_gaussian(disk, sigma)[centre, centre] for sigma in BLOB_SIGMAS]
        best = BLOB_SIGMAS[np.argmax(response)]
        print(f"  disk radius {radius}: strongest sigma^2*LoG at sigma = {best:.2f} "
              f"(continuous theory r/sqrt(2) = {radius / np.sqrt(2):.2f}), peak {max(response):.3f} "
              f"(theory {2 / np.e:.3f})")
        line, = ax.plot(BLOB_SIGMAS, response, label=f"radius {radius} px")
        ax.axvline(radius / np.sqrt(2), color=line.get_color(), linestyle="--", linewidth=1)
    ax.set_xlabel("σ [px]")
    ax.set_ylabel("σ²·LoG at the disk centre")
    ax.set_title("Scale selection: black disks on a white background")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return save_figure(fig, "task3_blobs.png")


if __name__ == "__main__":
    from common import DEFAULT_IMAGE, load_grayscale
    run(load_grayscale(DEFAULT_IMAGE))
