# Benchmark Summary: yolo26n-1280-e5-dashcam-clean/20261230-154752-fixed-3w-preload-web4cpu

## Run Context
| Parameter | Value |
| --- | --- |
| **Mode** | fixed 3 |
| **Dataset** | max |
| **YOLO Input Size** | 1280px |
| **Parallel Uploads** | 4 |
| **Preload** | yes (workers released at 2026-12-30T15:48:53Z) |
| **Container Image** | `socknot1000kg/imgproc-engine:perf-gpu-v2` |
| **CPU Limit** | 1 |
| **Memory Limit** | 1536Mi |
| **Node** | laptop-9uqcccr9 |
| **Node CPU Count** | 16 |
| **GPU** | NVIDIA GeForce RTX 3050 Laptop GPU |
| **Dataset Hash** | `38b7224751152660aa274ffad0ccb365037aa72a78208e1146f71876770114f2` |
| **Start Time** | 2026-12-30T15:47:56Z |
| **End Time** | 2026-12-30T15:51:54Z |

## Performance & Throughput
| Metric | Value |
| --- | --- |
| **Total Images** | 3726 |
| **Failed Jobs** | 0 |
| **Total Processing Duration** | 227.76 s |
| **Throughput (end-to-end)** | **981.56 images/min** |
| **Drain Throughput** | **1339.16 images/min** |
| **Throughput per Worker** | **327.19 images/min/worker** |

## Latency
| Phase | p50 | p95 | Max |
| --- | --- | --- | --- |
| **Processing Time (`processingTimeMs`)** | 74.0 ms | 238.5 ms | 5246.0 ms |
| **End-to-End Latency (`updated_at − created_at`)** | 120.30 s (120298 ms) | 171.42 s (171418 ms) | 175.18 s (175177 ms) |

## Worker Resources (per worker)
| Resource | Peak | Average |
| --- | --- | --- |
| **CPU** | 928 mCPU | 850 mCPU |
| **Memory (RAM)** | 1035.0 MiB | 944.1 MiB |

**CPU (counters)**: 855 mCPU per worker (Δ`container_cpu_usage_seconds_total` / window, workers present at start and end; `(sampled)` = `kubectl top` average).

## Processing Time by Subset
| Subset | Images | p50 | p95 |
| --- | --- | --- | --- |
| **WIDER (faces)** | 70 | 70.0 ms | 248.6 ms |
| **VN plates** | 30 | 80.0 ms | 120.2 ms |
