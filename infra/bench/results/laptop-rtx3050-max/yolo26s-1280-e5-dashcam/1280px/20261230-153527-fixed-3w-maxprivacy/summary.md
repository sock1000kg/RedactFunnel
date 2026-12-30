# Benchmark Summary: yolo26s-1280-e5-dashcam-clean/20261230-153527-fixed-3w-maxprivacy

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
| **Start Time** | 2026-12-30T15:35:32Z |
| **End Time** | 2026-12-30T15:40:14Z |

## Performance & Throughput
| Metric | Value |
| --- | --- |
| **Total Images** | 3726 |
| **Failed Jobs** | 0 |
| **Total Processing Duration** | 249.19 s |
| **Throughput (end-to-end)** | **897.16 images/min** |
| **Drain Throughput** | **903.97 images/min** |
| **Throughput per Worker** | **299.05 images/min/worker** |

## Latency
| Phase | p50 | p95 | Max |
| --- | --- | --- | --- |
| **Processing Time (`processingTimeMs`)** | 143.0 ms | 308.8 ms | 4586.0 ms |
| **End-to-End Latency (`updated_at − created_at`)** | 81.65 s (81650 ms) | 145.37 s (145371 ms) | 151.51 s (151511 ms) |

## Worker Resources (per worker)
| Resource | Peak | Average |
| --- | --- | --- |
| **CPU** | 939 mCPU | 840 mCPU |
| **Memory (RAM)** | 994.0 MiB | 953.0 MiB |

**CPU (counters)**: 847 mCPU per worker (Δ`container_cpu_usage_seconds_total` / window, workers present at start and end; `(sampled)` = `kubectl top` average).

## Processing Time by Subset
| Subset | Images | p50 | p95 |
| --- | --- | --- | --- |
| **WIDER (faces)** | 70 | 145.5 ms | 345.6 ms |
| **VN plates** | 30 | 126.0 ms | 186.4 ms |
