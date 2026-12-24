# Báo cáo Đo lường & Đánh giá Hiệu năng Hệ thống Video Redaction (YOLO on CPU)

**Dự án:** Cloud-Native Smart Media Privacy Service (UET - VNU)
**Thời gian đo:** 2026-12-24 18:34:59
**Phân hệ:** AI Engine Worker (`VideoRedactProcessor`)

## 1. Thông số Phần cứng & Môi trường Thực nghiệm
| Thông số | Giá trị |
|---|---|
| **Hệ điều hành** | Linux 6.6.87.2-microsoft-standard-WSL2 (64bit) |
| **Bộ vi xử lý (CPU)** | x86_64 |
| **Số nhân / Số luồng** | 8 Cores / 16 Threads |
| **Bộ nhớ RAM vật lý** | 9.71 GB |
| **Python Runtime** | 3.12.3 |
| **ONNX Runtime** | 1.32.0 (CPUExecutionProvider) |
| **OpenCV / FFmpeg** | 5.1.0 / ffmpeg version 6.1.1-3ubuntu5 Copyright (c) 2000-2023 the FFmpeg developers |

## 2. Đo lường Chi tiết Từng Công đoạn (Pipeline Breakdown)
| Công đoạn Pipeline | Độ trễ (Latency) | Thông lượng (Throughput) | Ghi chú kỹ thuật |
|---|---|---|---|
| **1. Video Frame Decode** | 2.06 ms/frame | 485.4 FPS | OpenCV VideoCapture, 720p cut of test1.mp4 |
| **2. yolo26n-1280-e5-dashcam-clean Object Detection** | 120.06 ms/frame | 8.3 FPS | ONNX Runtime (CPU), imgsz=1280 |
| **3. ByteTrack + Interpolation** | 0.877 ms/frame | ~1140 FPS | Đo trong lần chạy thật 720p (Phase C) |
| **4. ArcFace Face Embedding** | 20.79 ms/mặt | 48.1 faces/s | MobileFaceNet 512-d ONNX Runtime (CPU), 7 crop mặt thật |
| **5. License Plate OCR** | 66.21 ms/biển | ~15 plates/s | RapidOCR (recognition), ONNX Runtime (CPU), 60 crop biển thật |
| **6. Plate String Normalization** | 1.82 µs/biển | > 500,000 ops/s | Regex alphanumeric matching |
| **7. Gaussian Blur Render** | 51.625 ms/ROI | ~19 ROIs/s | 200x200 px, strength=25 |
| **8. Pixelate Render** | 0.039 ms/ROI | ~25641 ROIs/s | 200x200 px, strength=12 |
| **9. Blackout Render** | 0.004 ms/ROI | ~250000 ROIs/s | 200x200 px, pure zero fill |

## 3. Đánh giá Hiệu quả Chiến lược Track-Level Whitelisting
> So sánh chi phí tính toán trên video tiêu chuẩn thời lượng **60 giây** (30 FPS, 1800 frames) có **3 đối tượng khuôn mặt**:

| Chiến lược Whitelist | Số lần trích xuất Embedding | Thời gian CPU chiếm dụng | Tỷ lệ tối ưu |
|---|---|---|---|
| **Per-Frame Embedding** (Tiếp cận ngây thơ) | 5400 lần | 112.27 s | Baseline (100% chi phí) |
| **Track-Level Embedding** (Giải pháp đề tài) | 9 lần | 0.1871 s | **Giảm 99.83%** |

* **Kết luận định lượng:** Chiến lược so tối đa vài vùng cắt cho mỗi track tiết kiệm tới **112.08 giây** thời gian CPU cho mỗi phút video, triệt tiêu hoàn toàn hiện tượng nghẽn cổ chai tính toán trên CPU.

## 4. Hiệu năng Toàn trình (End-to-End) theo Độ phân giải
> Cùng một đoạn 10 giây cắt từ video thật `test1.mp4` (từ giây 0), hạ xuống từng độ phân giải ở 30 fps; chế độ Fast. Mỗi độ phân giải chạy hai lần: không whitelist, và có whitelist (1 mặt, 1 biển số không có trong clip) nên mọi track mặt được embed và mọi track biển số được OCR. Một lần chạy làm nóng không tính giờ trước khi đo.
| Độ phân giải | Whitelist | Kích thước | Số frame | Số track | Thời gian xử lý | Throughput | Real-Time Factor (RTF) | Baseline RAM | Peak RAM | Delta RAM |
|---|---|---|---|---|---|---|---|---|---|---|
| **480p (SD)** | không | 854x480 | 300 | 232 | 35.6 s | **8.43 FPS** | 3.56x | 424.2 MB | **462.3 MB** | +38.0 MB |
| **480p (SD)** | có | 854x480 | 300 | 232 | 58.67 s | **5.11 FPS** | 5.87x | 462.4 MB | **468.4 MB** | +6.1 MB |
| **720p (HD)** | không | 1280x720 | 300 | 266 | 39.36 s | **7.62 FPS** | 3.94x | 468.3 MB | **508.2 MB** | +40.0 MB |
| **720p (HD)** | có | 1280x720 | 300 | 266 | 71.37 s | **4.2 FPS** | 7.14x | 508.2 MB | **517.6 MB** | +9.4 MB |
| **1080p (Full HD)** | không | 1920x1080 | 300 | 279 | 46.05 s | **6.51 FPS** | 4.61x | 517.7 MB | **609.3 MB** | +91.6 MB |
| **1080p (Full HD)** | có | 1920x1080 | 300 | 279 | 86.02 s | **3.49 FPS** | 8.6x | 627.2 MB | **628.1 MB** | +0.9 MB |

### Thời gian từng công đoạn trong lần chạy thật (giây, số lần gọi)
| Công đoạn | 480p (SD) | 480p (SD), whitelist | 720p (HD) | 720p (HD), whitelist | 1080p (Full HD) | 1080p (Full HD), whitelist |
|---|---|---|---|---|---|---|
| Pass 1: decode + YOLO + ByteTrack | 32.91 s (1) | 33.177 s (1) | 33.835 s (1) | 33.231 s (1) | 33.495 s (1) | 35.82 s (1) |
|   trong đó YOLO | 32.302 s (300) | 32.583 s (300) | 33.114 s (300) | 32.532 s (300) | 32.54 s (300) | 34.852 s (300) |
|   trong đó ByteTrack | 0.244 s (300) | 0.245 s (300) | 0.263 s (300) | 0.256 s (300) | 0.26 s (300) | 0.269 s (300) |
| Whitelist mặt (ArcFace mỗi track) | 0.0 s (0) | 1.553 s (1) | 0.0 s (0) | 1.674 s (1) | 0.0 s (0) | 1.822 s (1) |
| Whitelist biển số (OCR mỗi track) | 0.0 s (0) | 21.074 s (1) | 0.0 s (0) | 31.005 s (1) | 0.0 s (0) | 35.758 s (1) |
| Pass 2: decode + làm mờ + encode | 2.512 s (1) | 2.68 s (1) | 5.304 s (1) | 5.249 s (1) | 12.275 s (1) | 12.312 s (1) |
|   trong đó làm mờ | 1.381 s (3796) | 1.432 s (3796) | 3.134 s (4303) | 3.186 s (4303) | 8.308 s (4502) | 8.364 s (4502) |

## 5. Đánh giá Khả năng Đáp ứng Tài nguyên Kubernetes (Pod Limits)
* **Ngưỡng giới hạn Pod cấu hình bởi Infra:** `resources.limits.memory: 3072Mi`, node k3s 2C/4T/12GB.
* **Mức RAM đỉnh thực tế lớn nhất ghi nhận (1080p):** `628.1 MB`.
* **Biên an toàn (Safety Margin):** `2443.9 MB` (Tiêu thụ chỉ ~20.4% giới hạn cho phép).
* **Lưu ý:** RAM đỉnh ở trên chỉ tính tiến trình Python. Encoder FFmpeg (libx264) là tiến trình con riêng và tăng theo độ phân giải: khoảng 0,74 GB ở 2560x1440 với `rc-lookahead=10`, nên video độ phân giải cao cần thêm khoảng trống này trong giới hạn Pod.
