# Benchmark Summary: yolo26n-1280-e5-dashcam-clean/20261230-155213-fixed-3w-preload-wlface-web4cpu

## Run Context
| Parameter | Value |
| --- | --- |
| **Mode** | fixed 3 |
| **Dataset** | max |
| **YOLO Input Size** | 1280px |
| **Parallel Uploads** | 4 |
| **Preload** | yes (workers released at 2026-12-30T15:53:25Z) |
| **Container Image** | `socknot1000kg/imgproc-engine:perf-gpu-v2` |
| **CPU Limit** | 1 |
| **Memory Limit** | 1536Mi |
| **Node** | laptop-9uqcccr9 |
| **Node CPU Count** | 16 |
| **GPU** | NVIDIA GeForce RTX 3050 Laptop GPU |
| **Dataset Hash** | `38b7224751152660aa274ffad0ccb365037aa72a78208e1146f71876770114f2` |
| **Start Time** | 2026-12-30T15:52:16Z |
| **End Time** | 2026-12-30T16:01:12Z |

## Performance & Throughput
| Metric | Value |
| --- | --- |
| **Total Images** | 3726 |
| **Failed Jobs** | 0 |
| **Total Processing Duration** | 515.21 s |
| **Throughput (end-to-end)** | **433.92 images/min** |
| **Drain Throughput** | **489.87 images/min** |
| **Throughput per Worker** | **144.64 images/min/worker** |

## Latency
| Phase | p50 | p95 | Max |
| --- | --- | --- | --- |
| **Processing Time (`processingTimeMs`)** | 180.0 ms | 922.0 ms | 14208.0 ms |
| **End-to-End Latency (`updated_at − created_at`)** | 337.47 s (337471 ms) | 458.46 s (458464 ms) | 464.19 s (464185 ms) |

## Worker Resources (per worker)
| Resource | Peak | Average |
| --- | --- | --- |
| **CPU** | 993 mCPU | 957 mCPU |
| **Memory (RAM)** | 1146.0 MiB | 1110.2 MiB |

**CPU (counters)**: 952 mCPU per worker (Δ`container_cpu_usage_seconds_total` / window, workers present at start and end; `(sampled)` = `kubectl top` average).

## Processing Time by Subset
| Subset | Images | p50 | p95 |
| --- | --- | --- | --- |
| **WIDER (faces)** | 70 | 201.5 ms | 1172.5 ms |
| **VN plates** | 30 | 104.5 ms | 207.9 ms |
