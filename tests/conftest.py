"""Settings shared by all tests."""

import os

import cv2

# pytest-xdist starts one test process per CPU core ("-n auto" in
# pyproject.toml). OpenCV would also start one thread per core inside each of
# those processes, so a machine with N cores would run N x N threads and spend
# its time switching between them. One OpenCV thread per test process keeps
# every core busy with one test. A run with "-n 0" keeps OpenCV's default.
if os.environ.get("PYTEST_XDIST_WORKER"):
    cv2.setNumThreads(1)
