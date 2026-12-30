# Benchmark Summary: yolo26s-1280-e5-dashcam-clean/20261230-154032-autoscale-0-3-maxprivacy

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
| **Start Time** | 2026-12-30T15:40:36Z |
| **End Time** | 2026-12-30T15:45:33Z |

## Performance & Throughput
| Metric | Value |
| --- | --- |
| **Total Images** | 3726 |
| **Failed Jobs** | 0 |
| **Total Processing Duration** | 270.73 s |
| **Throughput (end-to-end)** | **825.77 images/min** |
| **Drain Throughput** | **866.83 images/min** |
| **Throughput per Worker** | **275.26 images/min/worker** |

## Latency
| Phase | p50 | p95 | Max |
| --- | --- | --- | --- |
| **Processing Time (`processingTimeMs`)** | 142.5 ms | 312.8 ms | 9332.0 ms |
| **End-to-End Latency (`updated_at − created_at`)** | 99.86 s (99862 ms) | 163.59 s (163590 ms) | 168.63 s (168632 ms) |

## Worker Resources (per worker)
| Resource | Peak | Average |
| --- | --- | --- |
| **CPU** | 941 mCPU | 637 mCPU |
| **Memory (RAM)** | 1048.0 MiB | 984.4 MiB |

**CPU (counters)**: 637 mCPU (sampled) per worker (Δ`container_cpu_usage_seconds_total` / window, workers present at start and end; `(sampled)` = `kubectl top` average).

## Processing Time by Subset
| Subset | Images | p50 | p95 |
| --- | --- | --- | --- |
| **WIDER (faces)** | 70 | 133.0 ms | 404.3 ms |
| **VN plates** | 30 | 132.5 ms | 193.1 ms |

## Autoscale Dynamics
| Metric | Value |
| --- | --- |
| **Time to first worker Ready (cold start)** | 10.81 s |
| **Max Replicas Reached** | 3 |
| **Time to scale back to min (cooldown)** | 116.08 s |
