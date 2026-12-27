# Báo cáo Đo lường & Đánh giá Hiệu năng Hệ thống Video Redaction (YOLO on GPU NVIDIA GeForce RTX 3050 Laptop GPU)

**Dự án:** Cloud-Native Smart Media Privacy Service (UET - VNU)
**Thời gian đo:** 2026-12-24 18:38:08
**Phân hệ:** AI Engine Worker (`VideoRedactProcessor`)

## 1. Thông số Phần cứng & Môi trường Thực nghiệm
| Thông số | Giá trị |
|---|---|
| **Hệ điều hành** | Linux 6.6.87.2-microsoft-standard-WSL2 (64bit) |
| **Bộ vi xử lý (CPU)** | x86_64 Compatible |
| **Số nhân / Số luồng** | 8 Cores / 16 Threads |
| **Bộ nhớ RAM vật lý** | 9.71 GB |
| **Python Runtime** | 3.11.18 |
| **ONNX Runtime** | 1.32.0 (CUDAExecutionProvider, CPUExecutionProvider) |
| **OpenCV / FFmpeg** | 5.1.0 / ffmpeg version 7.1.6-0+deb13u1 Copyright (c) 2000-2026 the FFmpeg developers |

## 2. Đo lường Chi tiết Từng Công đoạn (Pipeline Breakdown)
| Công đoạn Pipeline | Độ trễ (Latency) | Thông lượng (Throughput) | Ghi chú kỹ thuật |
|---|---|---|---|
| **1. Video Frame Decode** | 2.96 ms/frame | 337.5 FPS | OpenCV VideoCapture, 720p cut of test1.mp4 |
| **2. yolo26n-1280-e5-dashcam-clean Object Detection** | 19.27 ms/frame | 51.9 FPS | ONNX Runtime (GPU NVIDIA GeForce RTX 3050 Laptop GPU), imgsz=1280 |
| **3. ByteTrack + Interpolation** | 0.893 ms/frame | ~1120 FPS | Đo trong lần chạy thật 720p (Phase C) |
| **4. ArcFace Face Embedding** | 9.79 ms/mặt | 102.1 faces/s | MobileFaceNet 512-d ONNX Runtime (GPU NVIDIA GeForce RTX 3050 Laptop GPU), 7 crop mặt thật |
| **5. License Plate OCR** | 19.07 ms/biển | ~52 plates/s | RapidOCR (recognition), ONNX Runtime (GPU NVIDIA GeForce RTX 3050 Laptop GPU), 60 crop biển thật |
| **6. Plate String Normalization** | 1.08 µs/biển | > 500,000 ops/s | Regex alphanumeric matching |
| **7. Gaussian Blur Render** | 51.025 ms/ROI | ~20 ROIs/s | 200x200 px, strength=25 |
| **8. Pixelate Render** | 0.054 ms/ROI | ~18519 ROIs/s | 200x200 px, strength=12 |
| **9. Blackout Render** | 0.004 ms/ROI | ~250000 ROIs/s | 200x200 px, pure zero fill |

## 3. Đánh giá Hiệu quả Chiến lược Track-Level Whitelisting
> So sánh chi phí tính toán trên video tiêu chuẩn thời lượng **60 giây** (30 FPS, 1800 frames) có **3 đối tượng khuôn mặt**:

| Chiến lược Whitelist | Số lần trích xuất Embedding | Thời gian CPU chiếm dụng | Tỷ lệ tối ưu |
|---|---|---|---|
| **Per-Frame Embedding** (Tiếp cận ngây thơ) | 5400 lần | 52.87 s | Baseline (100% chi phí) |
| **Track-Level Embedding** (Giải pháp đề tài) | 9 lần | 0.0881 s | **Giảm 99.83%** |

* **Kết luận định lượng:** Chiến lược so tối đa vài vùng cắt cho mỗi track tiết kiệm tới **52.78 giây** thời gian CPU cho mỗi phút video, triệt tiêu hoàn toàn hiện tượng nghẽn cổ chai tính toán trên CPU.

## 4. Hiệu năng Toàn trình (End-to-End) theo Độ phân giải
> Cùng một đoạn 10 giây cắt từ video thật `test1.mp4` (từ giây 0), hạ xuống từng độ phân giải ở 30 fps; chế độ Fast. Mỗi độ phân giải chạy hai lần: không whitelist, và có whitelist (1 mặt, 1 biển số không có trong clip) nên mọi track mặt được embed và mọi track biển số được OCR. Một lần chạy làm nóng không tính giờ trước khi đo.
| Độ phân giải | Whitelist | Kích thước | Số frame | Số track | Thời gian xử lý | Throughput | Real-Time Factor (RTF) | Baseline RAM | Peak RAM | Delta RAM |
|---|---|---|---|---|---|---|---|---|---|---|
| **480p (SD)** | không | 854x480 | 300 | 232 | 9.19 s | **32.66 FPS** | 0.92x | 1483.6 MB | **1508.1 MB** | +24.5 MB |
| **480p (SD)** | có | 854x480 | 300 | 232 | 14.2 s | **21.13 FPS** | 1.42x | 1508.3 MB | **1516.7 MB** | +8.5 MB |
| **720p (HD)** | không | 1280x720 | 300 | 266 | 12.41 s | **24.18 FPS** | 1.24x | 1516.5 MB | **1567.4 MB** | +50.9 MB |
| **720p (HD)** | có | 1280x720 | 300 | 266 | 21.7 s | **13.82 FPS** | 2.17x | 1567.1 MB | **1579.4 MB** | +12.2 MB |
| **1080p (Full HD)** | không | 1920x1080 | 300 | 279 | 20.73 s | **14.47 FPS** | 2.07x | 1587.7 MB | **1693.5 MB** | +105.8 MB |
| **1080p (Full HD)** | có | 1920x1080 | 300 | 279 | 29.96 s | **10.01 FPS** | 3.0x | 1693.5 MB | **1704.8 MB** | +11.3 MB |

### Thời gian từng công đoạn trong lần chạy thật (giây, số lần gọi)
| Công đoạn | 480p (SD) | 480p (SD), whitelist | 720p (HD) | 720p (HD), whitelist | 1080p (Full HD) | 1080p (Full HD), whitelist |
|---|---|---|---|---|---|---|
| Pass 1: decode + YOLO + ByteTrack | 6.334 s (1) | 6.298 s (1) | 6.48 s (1) | 6.448 s (1) | 7.047 s (1) | 7.003 s (1) |
|   trong đó YOLO | 5.78 s (300) | 5.749 s (300) | 5.811 s (300) | 5.798 s (300) | 6.12 s (300) | 6.095 s (300) |
|   trong đó ByteTrack | 0.259 s (300) | 0.251 s (300) | 0.268 s (300) | 0.261 s (300) | 0.277 s (300) | 0.268 s (300) |
| Whitelist mặt (ArcFace mỗi track) | 0.0 s (0) | 0.765 s (1) | 0.0 s (0) | 0.802 s (1) | 0.0 s (0) | 0.791 s (1) |
| Whitelist biển số (OCR mỗi track) | 0.0 s (0) | 4.436 s (1) | 0.0 s (0) | 7.697 s (1) | 0.0 s (0) | 7.853 s (1) |
| Pass 2: decode + làm mờ + encode | 2.697 s (1) | 2.54 s (1) | 5.741 s (1) | 6.585 s (1) | 13.463 s (1) | 14.094 s (1) |
|   trong đó làm mờ | 1.456 s (3796) | 1.26 s (3796) | 3.466 s (4303) | 3.856 s (4303) | 8.689 s (4502) | 9.109 s (4502) |

## 5. Đánh giá Khả năng Đáp ứng Tài nguyên Kubernetes (Pod Limits)
* **Ngưỡng giới hạn Pod cấu hình bởi Infra:** `resources.limits.memory: 3072Mi`, node k3s 2C/4T/12GB.
* **Mức RAM đỉnh thực tế lớn nhất ghi nhận (1080p):** `1704.8 MB`.
* **Biên an toàn (Safety Margin):** `1367.2 MB` (Tiêu thụ chỉ ~55.5% giới hạn cho phép).
* **Lưu ý:** RAM đỉnh ở trên chỉ tính tiến trình Python. Encoder FFmpeg (libx264) là tiến trình con riêng và tăng theo độ phân giải: khoảng 0,74 GB ở 2560x1440 với `rc-lookahead=10`, nên video độ phân giải cao cần thêm khoảng trống này trong giới hạn Pod.
