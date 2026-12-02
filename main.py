"""
Assignment 2: Filtering and edge detection - reproduces every figure in the report.

Usage:  python main.py [image]      (default: peppers.jpg)
All figures are written to the output/ folder.
"""
import sys

import common
import kernel_plots
import sanity_checks
import task1_gaussian
import task2_gradient
import task3_log
import task4_canny


def main():
    image_path = sys.argv[1] if len(sys.argv) > 1 else common.DEFAULT_IMAGE
    image = common.load_grayscale(image_path)
    print(f"Image: {image_path} ({image.shape[1]}x{image.shape[0]})")

    sanity_checks.run()
    kernel_plots.run()
    task1_gaussian.run(image)
    task2_gradient.run(image)
    task3_log.run(image)
    task4_canny.run(image)


if __name__ == "__main__":
    main()
