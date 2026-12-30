# Benchmark Summary: yolo26s-1280-e5-dashcam-clean/20261230-164637-fixed-3w-maxprivacy-web2cpu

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
| **Start Time** | 2026-12-30T16:46:41Z |
| **End Time** | 2026-12-30T16:51:26Z |

## Performance & Throughput
| Metric | Value |
| --- | --- |
| **Total Images** | 3726 |
| **Failed Jobs** | 0 |
| **Total Processing Duration** | 249.14 s |
| **Throughput (end-to-end)** | **897.31 images/min** |
| **Drain Throughput** | **909.54 images/min** |
| **Throughput per Worker** | **299.10 images/min/worker** |

## Latency
| Phase | p50 | p95 | Max |
| --- | --- | --- | --- |
| **Processing Time (`processingTimeMs`)** | 143.0 ms | 311.0 ms | 5453.0 ms |
| **End-to-End Latency (`updated_at − created_at`)** | 83.97 s (83970 ms) | 151.43 s (151432 ms) | 157.59 s (157590 ms) |

## Worker Resources (per worker)
| Resource | Peak | Average |
| --- | --- | --- |
| **CPU** | 955 mCPU | 854 mCPU |
| **Memory (RAM)** | 1009.0 MiB | 968.5 MiB |

**CPU (counters)**: 864 mCPU per worker (Δ`container_cpu_usage_seconds_total` / window, workers present at start and end; `(sampled)` = `kubectl top` average).

## Processing Time by Subset
| Subset | Images | p50 | p95 |
| --- | --- | --- | --- |
| **WIDER (faces)** | 70 | 150.0 ms | 440.2 ms |
| **VN plates** | 30 | 142.0 ms | 187.3 ms |
