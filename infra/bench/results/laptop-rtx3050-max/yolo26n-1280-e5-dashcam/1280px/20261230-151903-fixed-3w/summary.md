# Benchmark Summary: yolo26n-1280-e5-dashcam-clean/20261230-151903-fixed-3w

## Run Context
| Parameter | Value |
| --- | --- |
| **Mode** | fixed 3 |
| **Dataset** | max |
| **YOLO Input Size** | 1280px |
| **Parallel Uploads** | 4 |
| **Preload** | no |
| **Container Image** | `socknot1000kg/imgproc-engine:perf-gpu-v2` |
| **CPU Limit** | 1 |
| **Memory Limit** | 1536Mi |
| **Node** | laptop-9uqcccr9 |
| **Node CPU Count** | 16 |
| **GPU** | NVIDIA GeForce RTX 3050 Laptop GPU |
| **Dataset Hash** | `38b7224751152660aa274ffad0ccb365037aa72a78208e1146f71876770114f2` |
| **Start Time** | 2026-12-30T15:19:06Z |
| **End Time** | 2026-12-30T15:22:38Z |

## Performance & Throughput
| Metric | Value |
| --- | --- |
| **Total Images** | 3726 |
| **Failed Jobs** | 0 |
| **Total Processing Duration** | 180.85 s |
| **Throughput (end-to-end)** | **1236.16 images/min** |
| **Drain Throughput** | **1246.63 images/min** |
| **Throughput per Worker** | **412.05 images/min/worker** |

## Latency
| Phase | p50 | p95 | Max |
| --- | --- | --- | --- |
| **Processing Time (`processingTimeMs`)** | 80.0 ms | 250.8 ms | 4410.0 ms |
| **End-to-End Latency (`updated_at − created_at`)** | 64.25 s (64254 ms) | 76.96 s (76963 ms) | 79.35 s (79348 ms) |

## Worker Resources (per worker)
| Resource | Peak | Average |
| --- | --- | --- |
| **CPU** | 923 mCPU | 791 mCPU |
| **Memory (RAM)** | 979.0 MiB | 956.2 MiB |

**CPU (counters)**: 790 mCPU per worker (Δ`container_cpu_usage_seconds_total` / window, workers present at start and end; `(sampled)` = `kubectl top` average).

## Processing Time by Subset
| Subset | Images | p50 | p95 |
| --- | --- | --- | --- |
| **WIDER (faces)** | 70 | 85.0 ms | 362.0 ms |
| **VN plates** | 30 | 60.5 ms | 107.7 ms |
