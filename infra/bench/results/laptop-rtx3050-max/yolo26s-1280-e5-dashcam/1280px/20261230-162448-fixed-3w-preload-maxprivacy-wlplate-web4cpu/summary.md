# Benchmark Summary: yolo26s-1280-e5-dashcam-clean/20261230-162448-fixed-3w-preload-maxprivacy-wlplate-web4cpu

## Run Context
| Parameter | Value |
| --- | --- |
| **Mode** | fixed 3 |
| **Dataset** | max |
| **YOLO Input Size** | 1280px |
| **Parallel Uploads** | 4 |
| **Preload** | yes (workers released at 2026-12-30T16:26:00Z) |
| **Container Image** | `socknot1000kg/imgproc-engine:perf-gpu-v2` |
| **CPU Limit** | 1 |
| **Memory Limit** | 1536Mi |
| **Node** | laptop-9uqcccr9 |
| **Node CPU Count** | 16 |
| **GPU** | NVIDIA GeForce RTX 3050 Laptop GPU |
| **Dataset Hash** | `38b7224751152660aa274ffad0ccb365037aa72a78208e1146f71876770114f2` |
| **Start Time** | 2026-12-30T16:24:52Z |
| **End Time** | 2026-12-30T16:30:40Z |

## Performance & Throughput
| Metric | Value |
| --- | --- |
| **Total Images** | 3726 |
| **Failed Jobs** | 0 |
| **Total Processing Duration** | 320.58 s |
| **Throughput (end-to-end)** | **697.37 images/min** |
| **Drain Throughput** | **853.42 images/min** |
| **Throughput per Worker** | **232.46 images/min/worker** |

## Latency
| Phase | p50 | p95 | Max |
| --- | --- | --- | --- |
| **Processing Time (`processingTimeMs`)** | 150.0 ms | 349.8 ms | 10455.0 ms |
| **End-to-End Latency (`updated_at − created_at`)** | 165.60 s (165605 ms) | 258.22 s (258217 ms) | 271.05 s (271051 ms) |

## Worker Resources (per worker)
| Resource | Peak | Average |
| --- | --- | --- |
| **CPU** | 963 mCPU | 916 mCPU |
| **Memory (RAM)** | 1190.0 MiB | 1093.4 MiB |

**CPU (counters)**: 914 mCPU per worker (Δ`container_cpu_usage_seconds_total` / window, workers present at start and end; `(sampled)` = `kubectl top` average).

## Processing Time by Subset
| Subset | Images | p50 | p95 |
| --- | --- | --- | --- |
| **WIDER (faces)** | 70 | 153.0 ms | 354.2 ms |
| **VN plates** | 30 | 197.0 ms | 353.3 ms |
