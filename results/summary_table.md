# Results on the test sets

JI is measured in the document frame on SmartDoc and in image coordinates elsewhere. Corner error is the mean corner distance divided by the page diagonal, over frames with a detection. Learned methods: mean ± std over seeds. No detection: frames without a prediction.

## SmartDoc test (5055 frames)

| Method | Runs | JI | JI >= 0.9 (%) | Corner err. (% diag.) | No detection |
|---|---:|---:|---:|---:|---:|
| M1 contour | 1 | 0.782 | 75.0 | 24.98 | 0 |
| M2 Hough | 1 | 0.767 | 67.3 | 10.49 | 496 |
| M3 segmentation | 3 | 0.984 ± 0.001 | 97.9 ± 0.5 | 0.51 ± 0.03 | 0.0 ± 0.0 |
| M4 corner heatmaps | 3 | 0.952 ± 0.004 | 94.5 ± 0.2 | 1.72 ± 0.22 | 0.0 ± 0.0 |

## MIDV-500 (3000 frames)

| Method | Runs | JI | JI >= 0.9 (%) | Corner err. (% diag.) | No detection |
|---|---:|---:|---:|---:|---:|
| M1 contour | 1 | 0.242 | 0.1 | 45.25 | 834 |
| M2 Hough | 1 | 0.690 | 53.6 | 14.35 | 210 |
| M3 segmentation | 3 | 0.414 ± 0.092 | 9.7 ± 2.0 | 24.54 ± 3.03 | 161.0 ± 210.8 |
| M4 corner heatmaps | 3 | 0.275 ± 0.059 | 3.1 ± 3.2 | 30.81 ± 2.61 | 0.0 ± 0.0 |
