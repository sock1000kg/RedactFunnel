# Benchmark Summary: yolo26n-1280-e5-dashcam-clean/20261230-163116-fixed-3w-web500m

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
| **Start Time** | 2026-12-30T16:31:20Z |
| **End Time** | 2026-12-30T16:36:11Z |

## Performance & Throughput
| Metric | Value |
| --- | --- |
| **Total Images** | 3726 |
| **Failed Jobs** | 0 |
| **Total Processing Duration** | 272.92 s |
| **Throughput (end-to-end)** | **819.13 images/min** |
| **Drain Throughput** | **835.06 images/min** |
| **Throughput per Worker** | **273.04 images/min/worker** |

## Latency
| Phase | p50 | p95 | Max |
| --- | --- | --- | --- |
| **Processing Time (`processingTimeMs`)** | 77.0 ms | 240.0 ms | 4494.0 ms |
| **End-to-End Latency (`updated_at − created_at`)** | 101.13 s (101128 ms) | 118.71 s (118713 ms) | 121.53 s (121531 ms) |

## Worker Resources (per worker)
| Resource | Peak | Average |
| --- | --- | --- |
| **CPU** | 929 mCPU | 554 mCPU |
| **Memory (RAM)** | 979.0 MiB | 960.6 MiB |

**CPU (counters)**: 528 mCPU per worker (Δ`container_cpu_usage_seconds_total` / window, workers present at start and end; `(sampled)` = `kubectl top` average).

## Processing Time by Subset
| Subset | Images | p50 | p95 |
| --- | --- | --- | --- |
| **WIDER (faces)** | 70 | 84.0 ms | 204.2 ms |
| **VN plates** | 30 | 69.5 ms | 108.0 ms |
