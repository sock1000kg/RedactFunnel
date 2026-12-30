# Benchmark Summary: yolo26s-1280-e5-dashcam-clean/20261230-163631-fixed-3w-maxprivacy-web500m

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
| **Start Time** | 2026-12-30T16:36:34Z |
| **End Time** | 2026-12-30T16:42:12Z |

## Performance & Throughput
| Metric | Value |
| --- | --- |
| **Total Images** | 3726 |
| **Failed Jobs** | 0 |
| **Total Processing Duration** | 295.72 s |
| **Throughput (end-to-end)** | **755.99 images/min** |
| **Drain Throughput** | **765.68 images/min** |
| **Throughput per Worker** | **252.00 images/min/worker** |

## Latency
| Phase | p50 | p95 | Max |
| --- | --- | --- | --- |
| **Processing Time (`processingTimeMs`)** | 148.0 ms | 313.5 ms | 4904.0 ms |
| **End-to-End Latency (`updated_at − created_at`)** | 124.11 s (124114 ms) | 133.78 s (133781 ms) | 135.54 s (135541 ms) |

## Worker Resources (per worker)
| Resource | Peak | Average |
| --- | --- | --- |
| **CPU** | 956 mCPU | 758 mCPU |
| **Memory (RAM)** | 977.0 MiB | 945.8 MiB |

**CPU (counters)**: 744 mCPU per worker (Δ`container_cpu_usage_seconds_total` / window, workers present at start and end; `(sampled)` = `kubectl top` average).

## Processing Time by Subset
| Subset | Images | p50 | p95 |
| --- | --- | --- | --- |
| **WIDER (faces)** | 70 | 146.0 ms | 370.0 ms |
| **VN plates** | 30 | 153.5 ms | 210.0 ms |
