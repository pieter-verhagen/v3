Assignment 2 - Filtering and edge detection
Vision and Image Processing

Requirements
  Python 3.11 or newer
  pip install -r requirements.txt     (numpy, opencv-python, matplotlib)

How to run
  python main.py                 runs everything on peppers.jpg
  python main.py mandrill.jpg    runs everything on another image

All figures from the report are written to the output/ folder.

Files
  main.py           entry point, reproduces all results in the report
  common.py         image loading, display scaling, figure helpers, shared constants
  kernels.py        Gaussian, G' and G'' kernels, separable convolution
  sanity_checks.py  numerical checks of the kernels on images with a known answer
  kernel_plots.py   1D plots of G, G', G'' with the truncation limits
  test_images.py    synthetic test images (black square, ramp, black disk)
  task1_gaussian.py Task 1, Gaussian filtering        -> output/task1_gaussian.png, task1_edge_profiles.png
  task2_gradient.py Task 2, gradient magnitude        -> output/task2_gradient.png, task2_square.png
  task3_log.py      Task 3, Laplacian of Gaussian     -> output/task3_log.png, task3_zero_crossings.png,
                                                         task3_square.png, task3_blobs.png
  task4_canny.py    Task 4, Canny edge detection      -> output/task4_canny_sigma.png, task4_canny_thresholds.png,
                                                         task4_canny_final.png

Library routines used
  cv2.imread (IMREAD_GRAYSCALE)  loading images
  cv2.sepFilter2D (CV_64F, BORDER_REFLECT)  separable convolution with our own sampled kernels
  cv2.GaussianBlur  only as a reference in sanity_checks.py
  cv2.Canny(dx, dy, low, high, L2gradient=True)  non-maximum suppression and hysteresis on our own
                    Gaussian-derivative gradient (int16, scaled by 64); thresholds are given as step
                    contrast C in gray levels and converted to C / (sqrt(2 pi) sigma)
