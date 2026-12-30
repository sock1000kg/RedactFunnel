# Benchmark Summary: yolo26n-1280-e5-dashcam-clean/20261230-164243-fixed-3w-web2cpu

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
| **Start Time** | 2026-12-30T16:42:46Z |
| **End Time** | 2026-12-30T16:46:18Z |

## Performance & Throughput
| Metric | Value |
| --- | --- |
| **Total Images** | 3726 |
| **Failed Jobs** | 0 |
| **Total Processing Duration** | 187.55 s |
| **Throughput (end-to-end)** | **1192.03 images/min** |
| **Drain Throughput** | **1207.21 images/min** |
| **Throughput per Worker** | **397.34 images/min/worker** |

## Latency
| Phase | p50 | p95 | Max |
| --- | --- | --- | --- |
| **Processing Time (`processingTimeMs`)** | 80.0 ms | 249.0 ms | 3930.0 ms |
| **End-to-End Latency (`updated_at − created_at`)** | 66.43 s (66426 ms) | 84.87 s (84870 ms) | 87.30 s (87296 ms) |

## Worker Resources (per worker)
| Resource | Peak | Average |
| --- | --- | --- |
| **CPU** | 908 mCPU | 767 mCPU |
| **Memory (RAM)** | 1035.0 MiB | 970.3 MiB |

**CPU (counters)**: 800 mCPU per worker (Δ`container_cpu_usage_seconds_total` / window, workers present at start and end; `(sampled)` = `kubectl top` average).

## Processing Time by Subset
| Subset | Images | p50 | p95 |
| --- | --- | --- | --- |
| **WIDER (faces)** | 70 | 82.0 ms | 238.9 ms |
| **VN plates** | 30 | 63.5 ms | 115.2 ms |
