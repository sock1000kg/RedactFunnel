## Benchmark Comparison Summary

| Run | Mode | Dataset | Imgsz | Preload | Range | Images | Failed | Throughput (img/min) | Drain Throughput (img/min) | Thpt/Worker (img/min) | E2E Latency p50 | E2E Latency p95 | Proc Time p50 | Proc Time p95 | Peak CPU | Avg CPU/Worker | CPU (counters) | Peak RAM | Cold Start | Time back to min |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `yolo26n-1280-e5-dashcam-clean/20261230-151903-fixed-3w` | Fixed | max | 1280px | no | 3 | 3726 | 0 | **1236.16** | **1246.63** | 412.05 | 64.25s | 76.96s | 80ms | 251ms | 923m | 791m | 790m | 979MiB | - | - |
| `yolo26n-1280-e5-dashcam-clean/20261230-152634-autoscale-0-3` | Autoscale | max | 1280px | no | 0→3 | 3726 | 0 | **1139.53** | **1222.26** | 379.84 | 77.82s | 99.80s | 78ms | 255ms | 913m | 546m | 546m (sampled) | 970MiB | 11.1s | 122.9s |
| `yolo26n-1280-e5-dashcam-clean/20261230-154752-fixed-3w-preload-web4cpu` | Fixed | max | 1280px | yes | 3 | 3726 | 0 | **981.56** | **1339.16** | 327.19 | 120.30s | 171.42s | 74ms | 238ms | 928m | 850m | 855m | 1035MiB | - | - |
| `yolo26n-1280-e5-dashcam-clean/20261230-155213-fixed-3w-preload-wlface-web4cpu` | Fixed | max | 1280px | yes | 3 | 3726 | 0 | **433.92** | **489.87** | 144.64 | 337.47s | 458.46s | 180ms | 922ms | 993m | 957m | 952m | 1146MiB | - | - |
| `yolo26n-1280-e5-dashcam-clean/20261230-160130-fixed-3w-preload-wlplate-web4cpu` | Fixed | max | 1280px | yes | 3 | 3726 | 0 | **865.62** | **1112.24** | 288.54 | 136.03s | 200.98s | 91ms | 292ms | 948m | 890m | 895m | 1184MiB | - | - |
| `yolo26n-1280-e5-dashcam-clean/20261230-163116-fixed-3w-web500m` | Fixed | max | 1280px | no | 3 | 3726 | 0 | **819.13** | **835.06** | 273.04 | 101.13s | 118.71s | 77ms | 240ms | 929m | 554m | 528m | 979MiB | - | - |
| `yolo26n-1280-e5-dashcam-clean/20261230-164243-fixed-3w-web2cpu` | Fixed | max | 1280px | no | 3 | 3726 | 0 | **1192.03** | **1207.21** | 397.34 | 66.43s | 84.87s | 80ms | 249ms | 908m | 767m | 800m | 1035MiB | - | - |

### Processing time by subset

| Run | Dataset | WIDER (faces) images | WIDER p50 | WIDER p95 | VN plates images | VN p50 | VN p95 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `yolo26n-1280-e5-dashcam-clean/20261230-151903-fixed-3w` | max | 70 | 85ms | 362ms | 30 | 60ms | 108ms |
| `yolo26n-1280-e5-dashcam-clean/20261230-152634-autoscale-0-3` | max | 70 | 75ms | 203ms | 30 | 75ms | 120ms |
| `yolo26n-1280-e5-dashcam-clean/20261230-154752-fixed-3w-preload-web4cpu` | max | 70 | 70ms | 249ms | 30 | 80ms | 120ms |
| `yolo26n-1280-e5-dashcam-clean/20261230-155213-fixed-3w-preload-wlface-web4cpu` | max | 70 | 202ms | 1173ms | 30 | 104ms | 208ms |
| `yolo26n-1280-e5-dashcam-clean/20261230-160130-fixed-3w-preload-wlplate-web4cpu` | max | 70 | 86ms | 334ms | 30 | 144ms | 269ms |
| `yolo26n-1280-e5-dashcam-clean/20261230-163116-fixed-3w-web500m` | max | 70 | 84ms | 204ms | 30 | 70ms | 108ms |
| `yolo26n-1280-e5-dashcam-clean/20261230-164243-fixed-3w-web2cpu` | max | 70 | 82ms | 239ms | 30 | 64ms | 115ms |

> **Note (CPU)**: `CPU (counters)` = Δ`container_cpu_usage_seconds_total` / window per worker (workers present at the start and the end of the run); `(sampled)` = `kubectl top` average.
