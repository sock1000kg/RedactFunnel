# Benchmark Summary: yolo26s-1280-e5-dashcam-clean/20261230-160634-fixed-3w-preload-maxprivacy-web4cpu

## Run Context
| Parameter | Value |
| --- | --- |
| **Mode** | fixed 3 |
| **Dataset** | max |
| **YOLO Input Size** | 1280px |
| **Parallel Uploads** | 4 |
| **Preload** | yes (workers released at 2026-12-30T16:07:48Z) |
| **Container Image** | `socknot1000kg/imgproc-engine:perf-gpu-v2` |
| **CPU Limit** | 1 |
| **Memory Limit** | 1536Mi |
| **Node** | laptop-9uqcccr9 |
| **Node CPU Count** | 16 |
| **GPU** | NVIDIA GeForce RTX 3050 Laptop GPU |
| **Dataset Hash** | `38b7224751152660aa274ffad0ccb365037aa72a78208e1146f71876770114f2` |
| **Start Time** | 2026-12-30T16:06:37Z |
| **End Time** | 2026-12-30T16:12:10Z |

## Performance & Throughput
| Metric | Value |
| --- | --- |
| **Total Images** | 3726 |
| **Failed Jobs** | 0 |
| **Total Processing Duration** | 302.28 s |
| **Throughput (end-to-end)** | **739.57 images/min** |
| **Drain Throughput** | **930.63 images/min** |
| **Throughput per Worker** | **246.52 images/min/worker** |

## Latency
| Phase | p50 | p95 | Max |
| --- | --- | --- | --- |
| **Processing Time (`processingTimeMs`)** | 144.5 ms | 300.0 ms | 4801.0 ms |
| **End-to-End Latency (`updated_at − created_at`)** | 158.08 s (158084 ms) | 240.89 s (240893 ms) | 248.82 s (248823 ms) |

## Worker Resources (per worker)
| Resource | Peak | Average |
| --- | --- | --- |
| **CPU** | 948 mCPU | 901 mCPU |
| **Memory (RAM)** | 1014.0 MiB | 974.5 MiB |

**CPU (counters)**: 885 mCPU per worker (Δ`container_cpu_usage_seconds_total` / window, workers present at start and end; `(sampled)` = `kubectl top` average).

## Processing Time by Subset
| Subset | Images | p50 | p95 |
| --- | --- | --- | --- |
| **WIDER (faces)** | 70 | 137.5 ms | 404.1 ms |
| **VN plates** | 30 | 134.5 ms | 197.8 ms |
