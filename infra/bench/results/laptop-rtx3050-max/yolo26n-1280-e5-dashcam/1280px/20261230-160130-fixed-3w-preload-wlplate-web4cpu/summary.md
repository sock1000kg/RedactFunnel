# Benchmark Summary: yolo26n-1280-e5-dashcam-clean/20261230-160130-fixed-3w-preload-wlplate-web4cpu

## Run Context
| Parameter | Value |
| --- | --- |
| **Mode** | fixed 3 |
| **Dataset** | max |
| **YOLO Input Size** | 1280px |
| **Parallel Uploads** | 4 |
| **Preload** | yes (workers released at 2026-12-30T16:02:44Z) |
| **Container Image** | `socknot1000kg/imgproc-engine:perf-gpu-v2` |
| **CPU Limit** | 1 |
| **Memory Limit** | 1536Mi |
| **Node** | laptop-9uqcccr9 |
| **Node CPU Count** | 16 |
| **GPU** | NVIDIA GeForce RTX 3050 Laptop GPU |
| **Dataset Hash** | `38b7224751152660aa274ffad0ccb365037aa72a78208e1146f71876770114f2` |
| **Start Time** | 2026-12-30T16:01:33Z |
| **End Time** | 2026-12-30T16:06:16Z |

## Performance & Throughput
| Metric | Value |
| --- | --- |
| **Total Images** | 3726 |
| **Failed Jobs** | 0 |
| **Total Processing Duration** | 258.27 s |
| **Throughput (end-to-end)** | **865.62 images/min** |
| **Drain Throughput** | **1112.24 images/min** |
| **Throughput per Worker** | **288.54 images/min/worker** |

## Latency
| Phase | p50 | p95 | Max |
| --- | --- | --- | --- |
| **Processing Time (`processingTimeMs`)** | 91.0 ms | 292.0 ms | 9553.0 ms |
| **End-to-End Latency (`updated_at − created_at`)** | 136.03 s (136028 ms) | 200.98 s (200976 ms) | 209.16 s (209165 ms) |

## Worker Resources (per worker)
| Resource | Peak | Average |
| --- | --- | --- |
| **CPU** | 948 mCPU | 890 mCPU |
| **Memory (RAM)** | 1184.0 MiB | 1075.2 MiB |

**CPU (counters)**: 895 mCPU per worker (Δ`container_cpu_usage_seconds_total` / window, workers present at start and end; `(sampled)` = `kubectl top` average).

## Processing Time by Subset
| Subset | Images | p50 | p95 |
| --- | --- | --- | --- |
| **WIDER (faces)** | 70 | 86.0 ms | 334.1 ms |
| **VN plates** | 30 | 144.5 ms | 269.3 ms |
