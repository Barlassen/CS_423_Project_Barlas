# CPU time per frame

Apple M2, 8 logical CPUs, macOS-26.6.2-arm64-arm-64bit-Mach-O; Python 3.14.7, torch 2.15.0, OpenCV 5.1.0. 500 SmartDoc test frames, measured on 2026-12-06. Time of predict(), including the preprocessing inside it.

| Method | Threads | Median (ms) | Mean (ms) | Std (ms) | Params | Weights (MB) |
|---|---|---:|---:|---:|---:|---:|
| M1 contour | single (torch 1, OpenCV 1) | 4.3 | 5.1 | 2.7 | - | - |
| M2 Hough | single (torch 1, OpenCV 1) | 14.0 | 16.1 | 12.4 | - | - |
| M3 segmentation | single (torch 1, OpenCV 1) | 156.9 | 168.4 | 37.4 | 6.69M | 27.0 |
| M4 corner heatmaps | single (torch 1, OpenCV 1) | 64.3 | 65.4 | 6.6 | 3.12M | 12.7 |
| M1 contour | default (torch 4, OpenCV 8) | 1.2 | 1.3 | 0.2 | - | - |
| M2 Hough | default (torch 4, OpenCV 8) | 7.4 | 8.4 | 3.2 | - | - |
| M3 segmentation | default (torch 4, OpenCV 8) | 146.9 | 150.8 | 13.4 | 6.69M | 27.0 |
| M4 corner heatmaps | default (torch 4, OpenCV 8) | 78.9 | 93.1 | 144.2 | 3.12M | 12.7 |
