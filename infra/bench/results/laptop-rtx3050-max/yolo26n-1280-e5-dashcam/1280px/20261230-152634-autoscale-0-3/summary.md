# Benchmark Summary: yolo26n-1280-e5-dashcam-clean/20261230-152634-autoscale-0-3

## Run Context
| Parameter | Value |
| --- | --- |
| **Mode** | autoscale 0→3 |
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
| **Start Time** | 2026-12-30T15:26:37Z |
| **End Time** | 2026-12-30T15:33:08Z |

## Performance & Throughput
| Metric | Value |
| --- | --- |
| **Total Images** | 3726 |
| **Failed Jobs** | 0 |
| **Total Processing Duration** | 196.19 s |
| **Throughput (end-to-end)** | **1139.53 images/min** |
| **Drain Throughput** | **1222.26 images/min** |
| **Throughput per Worker** | **379.84 images/min/worker** |

## Latency
| Phase | p50 | p95 | Max |
| --- | --- | --- | --- |
| **Processing Time (`processingTimeMs`)** | 78.0 ms | 255.0 ms | 4563.0 ms |
| **End-to-End Latency (`updated_at − created_at`)** | 77.82 s (77822 ms) | 99.80 s (99805 ms) | 102.18 s (102180 ms) |

## Worker Resources (per worker)
| Resource | Peak | Average |
| --- | --- | --- |
| **CPU** | 913 mCPU | 546 mCPU |
| **Memory (RAM)** | 970.0 MiB | 948.3 MiB |

**CPU (counters)**: 546 mCPU (sampled) per worker (Δ`container_cpu_usage_seconds_total` / window, workers present at start and end; `(sampled)` = `kubectl top` average).

## Processing Time by Subset
| Subset | Images | p50 | p95 |
| --- | --- | --- | --- |
| **WIDER (faces)** | 70 | 75.0 ms | 203.3 ms |
| **VN plates** | 30 | 75.0 ms | 120.5 ms |

## Autoscale Dynamics
| Metric | Value |
| --- | --- |
| **Time to first worker Ready (cold start)** | 11.05 s |
| **Max Replicas Reached** | 3 |
| **Time to scale back to min (cooldown)** | 122.87 s |
