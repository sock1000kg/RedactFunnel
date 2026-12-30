# Benchmark Summary: yolo26s-1280-e5-dashcam-clean/20261230-161229-fixed-3w-preload-maxprivacy-wlface-web4cpu

## Run Context
| Parameter | Value |
| --- | --- |
| **Mode** | fixed 3 |
| **Dataset** | max |
| **YOLO Input Size** | 1280px |
| **Parallel Uploads** | 4 |
| **Preload** | yes (workers released at 2026-12-30T16:13:45Z) |
| **Container Image** | `socknot1000kg/imgproc-engine:perf-gpu-v2` |
| **CPU Limit** | 1 |
| **Memory Limit** | 1536Mi |
| **Node** | laptop-9uqcccr9 |
| **Node CPU Count** | 16 |
| **GPU** | NVIDIA GeForce RTX 3050 Laptop GPU |
| **Dataset Hash** | `38b7224751152660aa274ffad0ccb365037aa72a78208e1146f71876770114f2` |
| **Start Time** | 2026-12-30T16:12:32Z |
| **End Time** | 2026-12-30T16:24:29Z |

## Performance & Throughput
| Metric | Value |
| --- | --- |
| **Total Images** | 3726 |
| **Failed Jobs** | 0 |
| **Total Processing Duration** | 696.99 s |
| **Throughput (end-to-end)** | **320.75 images/min** |
| **Drain Throughput** | **353.07 images/min** |
| **Throughput per Worker** | **106.92 images/min/worker** |

## Latency
| Phase | p50 | p95 | Max |
| --- | --- | --- | --- |
| **Processing Time (`processingTimeMs`)** | 255.0 ms | 1243.8 ms | 21101.0 ms |
| **End-to-End Latency (`updated_at − created_at`)** | 455.66 s (455664 ms) | 631.61 s (631608 ms) | 640.97 s (640969 ms) |

## Worker Resources (per worker)
| Resource | Peak | Average |
| --- | --- | --- |
| **CPU** | 999 mCPU | 968 mCPU |
| **Memory (RAM)** | 1161.0 MiB | 1120.8 MiB |

**CPU (counters)**: 965 mCPU per worker (Δ`container_cpu_usage_seconds_total` / window, workers present at start and end; `(sampled)` = `kubectl top` average).

## Processing Time by Subset
| Subset | Images | p50 | p95 |
| --- | --- | --- | --- |
| **WIDER (faces)** | 70 | 279.0 ms | 1397.2 ms |
| **VN plates** | 30 | 173.5 ms | 308.3 ms |
