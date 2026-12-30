## Benchmark Comparison Summary

| Run | Mode | Dataset | Imgsz | Preload | Range | Images | Failed | Throughput (img/min) | Drain Throughput (img/min) | Thpt/Worker (img/min) | E2E Latency p50 | E2E Latency p95 | Proc Time p50 | Proc Time p95 | Peak CPU | Avg CPU/Worker | CPU (counters) | Peak RAM | Cold Start | Time back to min |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `yolo26s-1280-e5-dashcam-clean/20261230-153527-fixed-3w-maxprivacy` | Fixed | max | 1280px | no | 3 | 3726 | 0 | **897.16** | **903.97** | 299.05 | 81.65s | 145.37s | 143ms | 309ms | 939m | 840m | 847m | 994MiB | - | - |
| `yolo26s-1280-e5-dashcam-clean/20261230-154032-autoscale-0-3-maxprivacy` | Autoscale | max | 1280px | no | 0→3 | 3726 | 0 | **825.77** | **866.83** | 275.26 | 99.86s | 163.59s | 142ms | 313ms | 941m | 637m | 637m (sampled) | 1048MiB | 10.8s | 116.1s |
| `yolo26s-1280-e5-dashcam-clean/20261230-160634-fixed-3w-preload-maxprivacy-web4cpu` | Fixed | max | 1280px | yes | 3 | 3726 | 0 | **739.57** | **930.63** | 246.52 | 158.08s | 240.89s | 144ms | 300ms | 948m | 901m | 885m | 1014MiB | - | - |
| `yolo26s-1280-e5-dashcam-clean/20261230-161229-fixed-3w-preload-maxprivacy-wlface-web4cpu` | Fixed | max | 1280px | yes | 3 | 3726 | 0 | **320.75** | **353.07** | 106.92 | 455.66s | 631.61s | 255ms | 1244ms | 999m | 968m | 965m | 1161MiB | - | - |
| `yolo26s-1280-e5-dashcam-clean/20261230-162448-fixed-3w-preload-maxprivacy-wlplate-web4cpu` | Fixed | max | 1280px | yes | 3 | 3726 | 0 | **697.37** | **853.42** | 232.46 | 165.60s | 258.22s | 150ms | 350ms | 963m | 916m | 914m | 1190MiB | - | - |
| `yolo26s-1280-e5-dashcam-clean/20261230-163631-fixed-3w-maxprivacy-web500m` | Fixed | max | 1280px | no | 3 | 3726 | 0 | **755.99** | **765.68** | 252.00 | 124.11s | 133.78s | 148ms | 314ms | 956m | 758m | 744m | 977MiB | - | - |
| `yolo26s-1280-e5-dashcam-clean/20261230-164637-fixed-3w-maxprivacy-web2cpu` | Fixed | max | 1280px | no | 3 | 3726 | 0 | **897.31** | **909.54** | 299.10 | 83.97s | 151.43s | 143ms | 311ms | 955m | 854m | 864m | 1009MiB | - | - |

### Processing time by subset

| Run | Dataset | WIDER (faces) images | WIDER p50 | WIDER p95 | VN plates images | VN p50 | VN p95 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `yolo26s-1280-e5-dashcam-clean/20261230-153527-fixed-3w-maxprivacy` | max | 70 | 146ms | 346ms | 30 | 126ms | 186ms |
| `yolo26s-1280-e5-dashcam-clean/20261230-154032-autoscale-0-3-maxprivacy` | max | 70 | 133ms | 404ms | 30 | 132ms | 193ms |
| `yolo26s-1280-e5-dashcam-clean/20261230-160634-fixed-3w-preload-maxprivacy-web4cpu` | max | 70 | 138ms | 404ms | 30 | 134ms | 198ms |
| `yolo26s-1280-e5-dashcam-clean/20261230-161229-fixed-3w-preload-maxprivacy-wlface-web4cpu` | max | 70 | 279ms | 1397ms | 30 | 174ms | 308ms |
| `yolo26s-1280-e5-dashcam-clean/20261230-162448-fixed-3w-preload-maxprivacy-wlplate-web4cpu` | max | 70 | 153ms | 354ms | 30 | 197ms | 353ms |
| `yolo26s-1280-e5-dashcam-clean/20261230-163631-fixed-3w-maxprivacy-web500m` | max | 70 | 146ms | 370ms | 30 | 154ms | 210ms |
| `yolo26s-1280-e5-dashcam-clean/20261230-164637-fixed-3w-maxprivacy-web2cpu` | max | 70 | 150ms | 440ms | 30 | 142ms | 187ms |

> **Note (CPU)**: `CPU (counters)` = Δ`container_cpu_usage_seconds_total` / window per worker (workers present at the start and the end of the run); `(sampled)` = `kubectl top` average.
