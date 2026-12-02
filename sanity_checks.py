"""
Assignment 2 - numerical checks that the kernels and the convolution are correct.

Uses images with a known answer: a linear ramp f = x has f' = 1 and a parabola
f = x^2 / 2 has f'' = 1. Only the interior is checked, away from border effects.
"""
import cv2
import numpy as np

import kernels
from common import BORDER_MODE, SIGMAS
from test_images import make_ramp, make_square

TOLERANCE = 0.02


def run():
    """Run all checks, print their results and raise AssertionError on failure."""
    print("Sanity checks")
    for sigma in SIGMAS:
        check_kernel_sums(sigma)
        check_against_opencv(sigma)
        check_first_derivative(sigma)
        check_second_derivative(sigma)
    print("  all checks passed")


def check_kernel_sums(sigma):
    g, d1, d2 = kernels.gaussian_1d(sigma), kernels.gaussian_d1_1d(sigma), kernels.gaussian_d2_1d(sigma)
    report(f"sigma={sigma}: sum G = {g.sum():.4f}, sum G' = {d1.sum():.1e}, sum G'' = {d2.sum():.1e}",
           np.isclose(g.sum(), 1.0) and abs(d1.sum()) < 1e-9 and abs(d2.sum()) < 1e-9)


def check_against_opencv(sigma):
    image = make_square()
    g = kernels.gaussian_1d(sigma)
    ours = kernels.convolve_separable(image, g, g)
    reference = cv2.GaussianBlur(image, (g.size, g.size), sigma, borderType=BORDER_MODE)
    difference = np.abs(ours - reference).max()
    report(f"sigma={sigma}: max |ours - cv2.GaussianBlur| = {difference:.1e}", difference < 1e-6)


def check_first_derivative(sigma):
    d1, g = kernels.gaussian_d1_1d(sigma), kernels.gaussian_1d(sigma)
    ramp_x = make_ramp(axis=1)
    lx = interior(kernels.convolve_separable(ramp_x, d1, g), d1.size)
    ly = interior(kernels.convolve_separable(ramp_x, g, d1), d1.size)
    report(f"sigma={sigma}: ramp f=x gives Lx = {lx.mean():.4f} (expect 1), |Ly| = {np.abs(ly).max():.1e}",
           abs(lx.mean() - 1.0) < TOLERANCE and np.abs(ly).max() < 1e-6)


def check_second_derivative(sigma):
    d2, g = kernels.gaussian_d2_1d(sigma), kernels.gaussian_1d(sigma)
    parabola = make_ramp(axis=1) ** 2 / 2
    lxx = interior(kernels.convolve_separable(parabola, d2, g), d2.size)
    report(f"sigma={sigma}: parabola f=x^2/2 gives Lxx = {lxx.mean():.4f} (expect 1)",
           abs(lxx.mean() - 1.0) < TOLERANCE)


def interior(image, kernel_size):
    margin = kernel_size // 2 + 1
    return image[margin:-margin, margin:-margin]


def report(message, passed):
    print(f"  [{'ok' if passed else 'FAIL'}] {message}")
    assert passed, message


if __name__ == "__main__":
    run()
