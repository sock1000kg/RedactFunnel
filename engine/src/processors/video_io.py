"""Video I/O, probing, FFmpeg encoding, sidecar serialization, and proxy generation.

Shared by VideoRedactProcessor and VideoRenderProcessor so both decode, probe,
render redactions, preserve original audio, and export sidecars identically.
"""
import gzip
import json
import logging
import os
import posixpath
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .base import (
    DEFAULT_REDACTION_STRENGTHS,
    apply_redaction_style,
    redaction_shape_for_label,
)
from .image_redact import InvalidInputFileError

logger = logging.getLogger(__name__)

# Typed redaction target passed from track managers / renderers into render_pass: (box [x1,y1,x2,y2], label).
RedactionTarget = Tuple[List[int], Optional[str]]


def resolve_ffmpeg_bin(custom_path: Optional[str] = None) -> str:
    """Resolve usable ffmpeg binary.

    Resolution order:
    1. Explicit custom_path if existing on disk or executable in PATH.
    2. 'ffmpeg' executable found in system PATH.
    3. Bundled binary via `imageio_ffmpeg.get_ffmpeg_exe()`.
    4. Fallback string 'ffmpeg'.
    """
    if custom_path and custom_path != "ffmpeg":
        if os.path.exists(custom_path) or shutil.which(custom_path):
            return custom_path

    found = shutil.which("ffmpeg")
    if found:
        return found

    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and os.path.exists(exe):
            return exe
    except Exception:
        pass

    return custom_path or "ffmpeg"


def resolve_ffprobe_bin(custom_path: Optional[str] = None) -> str:
    """Resolve usable ffprobe binary."""
    if custom_path and custom_path != "ffprobe":
        if os.path.exists(custom_path) or shutil.which(custom_path):
            return custom_path

    found = shutil.which("ffprobe")
    if found:
        return found

    return custom_path or "ffprobe"


# Contract §2 CRF mapping for H.264 video encoding
CRF_MAP: Dict[str, int] = {
    "standard": 28,
    "high": 23,  # default
    "max": 18,
}

# File name for the per-frame track boxes sidecar stored next to the video result (Contract §5).
# Why: keeps the sidecar co-located with result.mp4 so video-render can re-render without re-running models.
TRACK_BOXES_FILENAME = "tracks.json.gz"

# File name of the constant-frame-rate copy stored next to result.mp4 for variable-frame-rate uploads.
# Why: the editor maps ms to frames with round(ms * fps / 1000), which is only exact on a CFR stream.
SOURCE_VIDEO_FILENAME = "source.mp4"

# File names for seek-optimized 720p edit proxies stored next to result.mp4.
RESULT_PROXY_FILENAME = "proxy.mp4"
ORIGINAL_PROXY_FILENAME = "original-proxy.mp4"

# Tolerance, in frames, for a frame's timestamp against its index at the nominal rate.
# Why: within half a frame the editor's round(ms * fps / 1000) and the Engine's frame numbering agree;
# container timestamp rounding stays far below it.
MAX_FRAME_DRIFT_FRAMES = 0.5

# H.264 CRF for the CFR copy.
# Why: near visually lossless, because the copy feeds detection and every later edit render.
SOURCE_VIDEO_CRF = 18

# Characters of ffmpeg stderr kept in a CFR conversion error.
# Why: enough to identify the cause without copying a long encoder log into the failure message.
FFMPEG_ERROR_TAIL_CHARS = 1000

# Format version embedded in tracks.json.gz (Contract §2B).
# Why: allows video-render to detect incompatible schema changes instead of misreading coordinates.
TRACK_BOXES_VERSION = 1

# MinIO bucket where video results and tracks.json.gz are stored (Contract §5).
# Why: process() only receives output_key (not the bucket), so the bucket name must be known for sidecar upload/download.
RESULTS_BUCKET = "results"

# Frames x264 buffers ahead to place B-frames and share bitrate (preset "fast" uses 30).
# Why: each buffered frame costs several MB at 1440p; 10 frames cut the encoder's peak RAM from about 1.1 GB to
# 0.74 GB on a 2560x1440 clip, at the cost of slightly less efficient compression. It saves memory on any machine
# without capping threads, which stay sized by x264 to the host.
X264_RC_LOOKAHEAD = 10


def _sibling_key(output_key: str, filename: str) -> str:
    """Return the key of ``filename`` in the same directory as ``output_key``."""
    return posixpath.join(posixpath.dirname(output_key), filename)


def track_boxes_key(output_key: str) -> str:
    """Build the object key for tracks.json.gz in the same directory as output_key."""
    return _sibling_key(output_key, TRACK_BOXES_FILENAME)


def source_video_key(output_key: str) -> str:
    """Build the object key for the CFR source.mp4 copy in the same directory as output_key."""
    return _sibling_key(output_key, SOURCE_VIDEO_FILENAME)


def result_proxy_key(output_key: str) -> str:
    """Build the object key for the redacted edit proxy (proxy.mp4) in the same directory as output_key."""
    return _sibling_key(output_key, RESULT_PROXY_FILENAME)


def original_proxy_key(output_key: str) -> str:
    """Build the object key for the original edit proxy (original-proxy.mp4) in the same directory as output_key."""
    return _sibling_key(output_key, ORIGINAL_PROXY_FILENAME)


def generate_edit_proxy(input_path: str, output_path: str, ffmpeg_bin: str, fps: float) -> bool:
    """Encode a seek-optimized 720p H.264 edit proxy (short GOP, zero B-frames, faststart).

    Returns True if FFmpeg exits 0 and writes a non-empty file; otherwise logs a warning
    and returns False so proxy generation never fails the main job.
    """
    gop = max(10, min(15, int(round(fps / 2.0)) or 15))
    cmd = [
        resolve_ffmpeg_bin(ffmpeg_bin),
        "-nostats",
        "-loglevel", "error",
        "-y",
        "-i", input_path,
        "-vf", "scale=-2:'min(720,trunc(ih/2)*2)'",
        "-g", str(gop),
        "-keyint_min", str(gop),
        "-sc_threshold", "0",
        "-c:v", "libx264",
        "-preset", "ultrafast",
        "-tune", "fastdecode",
        "-bf", "0",
        "-crf", "28",
        "-pix_fmt", "yuv420p",
        "-c:a", "copy",
        "-map_metadata", "-1",
        "-movflags", "+faststart",
        output_path,
    ]
    try:
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=600)
    except Exception as exc:
        logger.warning(f"Edit proxy generation failed for {input_path}: {exc}")
        return False

    if res.returncode != 0:
        stderr_tail = (res.stderr or "")[-FFMPEG_ERROR_TAIL_CHARS:].strip()
        logger.warning(f"Edit proxy generation exited with code {res.returncode}: {stderr_tail}")
        return False

    if not os.path.exists(output_path) or os.path.getsize(output_path) == 0:
        logger.warning(f"Edit proxy generation produced empty or missing output: {output_path}")
        return False

    return True


def generate_and_upload_proxy(
    input_path: str,
    output_path: str,
    storage_client: Any,
    key: str,
    ffmpeg_bin: str,
    fps: float,
) -> Optional[str]:
    """Generate an edit proxy and upload it to RESULTS_BUCKET; log and return None on any failure."""
    if not generate_edit_proxy(input_path, output_path, ffmpeg_bin, fps):
        return None
    try:
        with open(output_path, "rb") as f:
            proxy_bytes = f.read()
        storage_client.upload_file(RESULTS_BUCKET, key, proxy_bytes, "video/mp4")
        return key
    except Exception as exc:
        logger.warning(f"Edit proxy upload failed for {key}: {exc}")
        return None


def encode_track_boxes(data: Dict[str, Any]) -> bytes:
    """Serialize per-frame track boxes to compact gzip-compressed JSON for storage."""
    return gzip.compress(json.dumps(data, separators=(",", ":")).encode("utf-8"))


def decode_track_boxes(raw: bytes) -> Dict[str, Any]:
    """Decompress and validate a tracks.json.gz payload, rejecting unsupported versions.

    Raises InvalidInputFileError if the payload cannot be decoded, is not a dict,
    or has a version other than TRACK_BOXES_VERSION so corrupt or future formats fail fast.
    """
    try:
        data = json.loads(gzip.decompress(raw))
    except Exception as exc:
        raise InvalidInputFileError(f"Cannot decode tracks file: {exc}") from exc

    if not isinstance(data, dict):
        raise InvalidInputFileError("Tracks file must decode to a JSON object.")

    if data.get("version") != TRACK_BOXES_VERSION:
        raise InvalidInputFileError(
            f"Unsupported tracks file version: {data.get('version')} (expected {TRACK_BOXES_VERSION})"
        )

    return data


@dataclass
class VideoMetadata:
    """Metadata extracted from the input video."""
    width: int
    height: int
    fps: float
    duration_ms: int
    frames: int
    has_audio: bool
    codec: str = "h264"


def video_summary(metadata: VideoMetadata) -> Dict[str, Any]:
    """Build the Contract §3 B2/B4 'video' summary dict from probed video metadata."""
    return {
        "width": metadata.width,
        "height": metadata.height,
        "fps": round(metadata.fps, 2),
        "durationMs": metadata.duration_ms,
        "frames": metadata.frames,
        "hasAudio": metadata.has_audio,
    }


def parse_redaction(params: Dict[str, Any]) -> Tuple[str, int, float]:
    """Parse redaction style, strength, and clamped padding from job params.

    Normalizes unknown styles to 'blur', falls back to the style's default
    strength, and clamps padding to [0.0, 0.5] so video-redact and video-render
    interpret params identically.
    """
    redaction_cfg = params.get("redaction", {})
    style = str(redaction_cfg.get("style", "blur")).lower()
    if style not in ("blur", "pixelate", "blackout"):
        style = "blur"

    default_strength = DEFAULT_REDACTION_STRENGTHS.get(style, 15)
    strength = int(redaction_cfg.get("strength", default_strength))
    padding = max(0.0, min(0.5, float(redaction_cfg.get("padding", 0.1))))
    return style, strength, padding


class VideoProbe:
    """Utility to probe video metadata using ffprobe with OpenCV fallback."""

    @staticmethod
    def probe(video_path: str, ffprobe_bin: str = "ffprobe", ffmpeg_bin: str = "ffmpeg") -> VideoMetadata:
        """Extract metadata from video file."""
        if not os.path.exists(video_path) or os.path.getsize(video_path) == 0:
            raise InvalidInputFileError("Video file is empty or missing")

        resolved_ffprobe = resolve_ffprobe_bin(ffprobe_bin)
        metadata = VideoProbe._probe_with_ffprobe(video_path, resolved_ffprobe)
        if metadata is not None:
            return metadata

        resolved_ffmpeg = resolve_ffmpeg_bin(ffmpeg_bin)
        return VideoProbe._probe_with_opencv(video_path, resolved_ffmpeg)

    @staticmethod
    def frame_times_s(video_path: str, ffprobe_bin: str = "ffprobe") -> List[float]:
        """Read presentation timestamps of the video packets, sorted, without decoding any frame."""
        cmd = [
            resolve_ffprobe_bin(ffprobe_bin),
            "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "packet=pts_time",
            "-of", "csv=p=0",
            video_path,
        ]
        try:
            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=60)
            if res.returncode != 0:
                logger.warning(f"ffprobe could not read frame times; treating the video as constant frame rate: {res.stderr[-200:]}")
                return []
        except Exception as e:
            logger.warning(f"ffprobe could not read frame times; treating the video as constant frame rate: {e}")
            return []

        times: List[float] = []
        for line in res.stdout.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                times.append(float(line))
            except ValueError:
                continue
        return sorted(times)

    @staticmethod
    def needs_constant_frame_rate(frame_times_s: List[float], fps: float) -> bool:
        """True when any frame drifts more than MAX_FRAME_DRIFT_FRAMES from i / fps.

        This catches dropped or variable frames and a wrong nominal rate, since the
        editor's round(ms * fps / 1000) only lands on frame i when timestamps follow i / fps.
        """
        # Without a positive time span there is no rate to measure, and the conversion would divide by zero.
        if len(frame_times_s) < 2 or fps <= 0 or frame_times_s[-1] <= frame_times_s[0]:
            return False
        times = np.asarray(frame_times_s, dtype=float)
        expected = times[0] + np.arange(len(times)) / fps
        return bool(np.abs(times - expected).max() > MAX_FRAME_DRIFT_FRAMES / fps)

    @staticmethod
    def _probe_with_ffprobe(video_path: str, ffprobe_bin: str) -> Optional[VideoMetadata]:
        cmd = [
            ffprobe_bin,
            "-v", "error",
            "-print_format", "json",
            "-show_format",
            "-show_streams",
            video_path,
        ]
        try:
            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=15)
            if res.returncode != 0 or not res.stdout.strip():
                return None
            data = json.loads(res.stdout)
            streams = data.get("streams", [])
            format_info = data.get("format", {})

            video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
            if not video_stream:
                return None

            width = int(video_stream.get("width", 0))
            height = int(video_stream.get("height", 0))
            if width <= 0 or height <= 0:
                return None

            fps_str = video_stream.get("r_frame_rate") or video_stream.get("avg_frame_rate") or "30/1"
            if "/" in fps_str:
                num, den = fps_str.split("/")
                fps = float(num) / float(den) if float(den) > 0 else 30.0
            else:
                fps = float(fps_str)
            if fps <= 0 or np.isnan(fps):
                fps = 30.0

            nb_frames = video_stream.get("nb_frames")
            if nb_frames and nb_frames.isdigit() and int(nb_frames) > 0:
                frames = int(nb_frames)
            else:
                dur_sec = float(video_stream.get("duration") or format_info.get("duration", 0))
                frames = max(1, int(dur_sec * fps))

            dur_val = video_stream.get("duration") or format_info.get("duration")
            duration_ms = int(float(dur_val) * 1000) if dur_val else int((frames / fps) * 1000)

            has_audio = any(s.get("codec_type") == "audio" for s in streams)
            codec = str(video_stream.get("codec_name", "h264"))

            return VideoMetadata(
                width=width,
                height=height,
                fps=fps,
                duration_ms=duration_ms,
                frames=frames,
                has_audio=has_audio,
                codec=codec,
            )
        except Exception as e:
            logger.debug(f"ffprobe probe failed: {e}. Falling back to OpenCV.")
            return None

    @staticmethod
    def _probe_with_opencv(video_path: str, ffmpeg_bin: str) -> VideoMetadata:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise InvalidInputFileError("Cannot identify or decode video file: not a readable MP4 video")

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if fps <= 0 or np.isnan(fps):
            fps = 30.0
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()

        if width <= 0 or height <= 0 or frames <= 0:
            raise InvalidInputFileError(
                f"Invalid video stream dimensions or frame count: {width}x{height}, frames={frames}"
            )

        duration_ms = int((frames / fps) * 1000)

        has_audio = False
        try:
            resolved_bin = resolve_ffmpeg_bin(ffmpeg_bin)
            cmd = [resolved_bin, "-i", video_path]
            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=10)
            has_audio = "Audio:" in res.stderr
        except Exception:
            has_audio = False

        return VideoMetadata(
            width=width,
            height=height,
            fps=fps,
            duration_ms=duration_ms,
            frames=frames,
            has_audio=has_audio,
            codec="h264",
        )


class AudioHandler:
    """Manages audio demuxing and remuxing without re-encoding (-c:a copy)."""

    @staticmethod
    def extract_audio(input_video_path: str, output_audio_path: str, ffmpeg_bin: str = "ffmpeg") -> bool:
        """Extract original audio stream without re-encoding."""
        resolved_bin = resolve_ffmpeg_bin(ffmpeg_bin)
        cmd = [
            resolved_bin,
            "-y",
            "-i", input_video_path,
            "-vn",
            "-c:a", "copy",
            output_audio_path,
        ]
        try:
            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60)
            if res.returncode == 0 and os.path.exists(output_audio_path) and os.path.getsize(output_audio_path) > 0:
                logger.info(f"Extracted audio stream successfully to {output_audio_path}")
                return True
            logger.debug(f"Audio extraction returned {res.returncode}: {res.stderr.decode('utf-8', errors='ignore')}")
            return False
        except Exception as e:
            logger.warning(f"Could not extract audio via ffmpeg: {e}")
            return False


class ProgressThrottler:
    """Throttles progress events to maximum 1 event per 2 seconds (contract §2B)."""

    def __init__(
        self,
        callback: Optional[Callable[[int, str], None]] = None,
        min_interval_sec: float = 2.0,
    ):
        self.callback = callback
        self.min_interval_sec = min_interval_sec
        self.last_emitted_time = 0.0
        self.last_emitted_progress = -1

    def update_range(
        self,
        current_step: int,
        total_steps: int,
        start_pct: int,
        end_pct: int,
        stage: str = "PROCESSING",
        force: bool = False,
    ):
        """Update progress scaled within a specific percentage window [start_pct, end_pct]."""
        if not self.callback or total_steps <= 0:
            return

        ratio = min(1.0, max(0.0, current_step / float(total_steps)))
        pct = int(start_pct + ratio * (end_pct - start_pct))
        now = time.monotonic()
        if force or (now - self.last_emitted_time >= self.min_interval_sec and pct != self.last_emitted_progress):
            self.last_emitted_time = now
            self.last_emitted_progress = pct
            try:
                self.callback(pct, stage)
            except Exception as e:
                logger.warning(f"Error executing progress callback: {e}")


class VideoRenderer:
    """Standalone video I/O and rendering collaborator shared by redact and render processors."""

    def __init__(
        self,
        ffmpeg_bin: str = "ffmpeg",
        ffprobe_bin: str = "ffprobe",
        storage_client: Optional[Any] = None,
    ):
        self.ffmpeg_bin = resolve_ffmpeg_bin(ffmpeg_bin)
        self.ffprobe_bin = resolve_ffprobe_bin(ffprobe_bin)
        self.storage_client = storage_client
        self.video_encoder = self._probe_video_encoder()

    def _probe_video_encoder(self) -> str:
        """Detect supported H.264 encoder in the current FFmpeg installation at startup."""
        encoder = "libx264"
        try:
            res = subprocess.run(
                [self.ffmpeg_bin, "-encoders"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=5,
                check=False,
            )
            output = res.stdout + res.stderr
            if "libx264" in output:
                encoder = "libx264"
            elif "h264_mf" in output:
                encoder = "h264_mf"
            elif "libopenh264" in output:
                encoder = "libopenh264"
            else:
                encoder = "mpeg4"
        except Exception:
            encoder = "libx264"
        return encoder

    def prepare_input(
        self,
        work_dir: str,
        input_bytes: bytes,
        normalize_frame_rate: bool = False,
    ) -> Tuple[str, VideoMetadata, Optional[str], bool]:
        """Write input video bytes to work_dir, probe metadata, and extract audio if present.

        When ``normalize_frame_rate`` is True, a variable-frame-rate upload is converted
        once to a constant-frame-rate ``source.mp4``; the returned path is then the copy.
        The fourth value says whether a copy was made, so the caller can upload it.
        """
        input_video_path = os.path.join(work_dir, "input.mp4")
        raw_audio_path = os.path.join(work_dir, "audio.m4a")

        with open(input_video_path, "wb") as f:
            f.write(input_bytes)

        metadata = VideoProbe.probe(input_video_path, ffprobe_bin=self.ffprobe_bin)
        logger.info(
            f"Probed video: {metadata.width}x{metadata.height} @ {metadata.fps:.2f}fps, "
            f"frames={metadata.frames}, duration={metadata.duration_ms}ms, hasAudio={metadata.has_audio}"
        )

        converted = False
        if normalize_frame_rate:
            times = VideoProbe.frame_times_s(input_video_path, self.ffprobe_bin)
            if VideoProbe.needs_constant_frame_rate(times, metadata.fps):
                measured_fps = (len(times) - 1) / (times[-1] - times[0])
                dst = os.path.join(work_dir, SOURCE_VIDEO_FILENAME)
                self.convert_to_cfr(input_video_path, dst, measured_fps)
                old_fps, old_frames = metadata.fps, metadata.frames
                input_video_path = dst
                metadata = VideoProbe.probe(input_video_path, ffprobe_bin=self.ffprobe_bin)
                converted = True
                logger.info(
                    f"Converted variable frame rate video: {old_fps:.2f}fps/{old_frames} frames "
                    f"-> {metadata.fps:.2f}fps/{metadata.frames} frames"
                )

        audio_extracted = False
        if metadata.has_audio:
            audio_extracted = AudioHandler.extract_audio(
                input_video_path, raw_audio_path, ffmpeg_bin=self.ffmpeg_bin
            )

        return input_video_path, metadata, raw_audio_path if audio_extracted else None, converted

    def convert_to_cfr(self, src: str, dst: str, fps: float) -> None:
        """Re-encode ``src`` to a constant-frame-rate H.264 copy at ``dst``.

        Why: the editor maps time to frames assuming frame i sits at i / fps, which
        only holds on a CFR stream; this copy is the input of both passes and later edits.
        """
        cmd = [
            resolve_ffmpeg_bin(self.ffmpeg_bin),
            "-y",
            "-v", "error",
            "-i", src,
            "-map", "0:v:0",
            "-map", "0:a:0?",
            "-c:v", "libx264",
            "-preset", "veryfast",
            "-crf", str(SOURCE_VIDEO_CRF),
            "-pix_fmt", "yuv420p",
            "-r", f"{fps:.6f}",
            "-fps_mode", "cfr",
            "-c:a", "copy",
            "-movflags", "+faststart",
            dst,
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=600)
        if res.returncode != 0:
            stderr_tail = (res.stderr or "")[-FFMPEG_ERROR_TAIL_CHARS:].strip()
            raise InvalidInputFileError(
                f"Cannot convert the video to a constant frame rate: {stderr_tail}"
            )

    def render_pass(
        self,
        input_video_path: str,
        output_video_path: str,
        audio_path: Optional[str],
        metadata: VideoMetadata,
        boxes_for_frame: Callable[[int], List[RedactionTarget]],
        crf: int,
        style: str,
        strength: int,
        padding: float,
        throttler: ProgressThrottler,
    ) -> None:
        """Pass 2: Apply padding, mask targets, and encode output video via FFmpeg pipe."""
        cap = cv2.VideoCapture(input_video_path)
        if not cap.isOpened():
            raise InvalidInputFileError("Cannot reopen the video for rendering")

        ffmpeg_writer = self.create_ffmpeg_writer(
            output_video_path=output_video_path,
            audio_path=audio_path,
            metadata=metadata,
            crf=crf,
        )

        cv_writer = None
        if ffmpeg_writer is None:
            logger.warning("FFmpeg binary not available; falling back to OpenCV VideoWriter (audio will be omitted)")
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            cv_writer = cv2.VideoWriter(
                output_video_path, fourcc, metadata.fps, (metadata.width, metadata.height)
            )

        frame_idx = 0
        total_frames = max(1, metadata.frames)

        try:
            while True:
                ret, frame = cap.read()
                if not ret or frame is None:
                    break

                for box, label in boxes_for_frame(frame_idx):
                    x1, y1, x2, y2 = box
                    pad_x = int((x2 - x1) * padding)
                    pad_y = int((y2 - y1) * padding)

                    px1 = max(0, x1 - pad_x)
                    py1 = max(0, y1 - pad_y)
                    px2 = min(metadata.width, x2 + pad_x)
                    py2 = min(metadata.height, y2 + pad_y)

                    if px2 > px1 and py2 > py1:
                        roi = frame[py1:py2, px1:px2]
                        frame[py1:py2, px1:px2] = apply_redaction_style(
                            roi, style, strength, shape=redaction_shape_for_label(label)
                        )

                if ffmpeg_writer is not None:
                    try:
                        ffmpeg_writer.stdin.write(frame.tobytes())
                    except Exception as pipe_err:
                        logger.error(f"Error piping frame to FFmpeg: {pipe_err}")
                        break
                elif cv_writer is not None:
                    cv_writer.write(frame)

                frame_idx += 1
                throttler.update_range(
                    current_step=frame_idx,
                    total_steps=total_frames,
                    start_pct=50,
                    end_pct=90,
                    stage="RENDERING",
                )

        finally:
            cap.release()
            if ffmpeg_writer is not None:
                # communicate() closes stdin itself. Closing it first raises ValueError on POSIX, where it flushes stdin.
                _, stderr_data = ffmpeg_writer.communicate(timeout=60)
                if ffmpeg_writer.returncode != 0:
                    err_msg = stderr_data.decode("utf-8", errors="ignore") if stderr_data else "Unknown error"
                    logger.error(f"FFmpeg encoding exited with code {ffmpeg_writer.returncode}: {err_msg}")
                    raise RuntimeError(f"FFmpeg encoding failed with code {ffmpeg_writer.returncode}: {err_msg}")
            if cv_writer is not None:
                cv_writer.release()

        throttler.update_range(
            current_step=total_frames,
            total_steps=total_frames,
            start_pct=50,
            end_pct=90,
            stage="RENDERING",
            force=True,
        )

    def create_ffmpeg_writer(
        self,
        output_video_path: str,
        audio_path: Optional[str],
        metadata: VideoMetadata,
        crf: int,
    ) -> Optional[subprocess.Popen]:
        """Create an FFmpeg subprocess that accepts raw BGR frames on stdin and remuxes audio."""
        # Why: stderr is a pipe nobody reads until the end, so it must stay small enough
        # not to block ffmpeg. Error output is kept.
        cmd = [
            self.ffmpeg_bin,
            "-nostats",
            "-loglevel", "error",
            "-y",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-s", f"{metadata.width}x{metadata.height}",
            "-pix_fmt", "bgr24",
            "-r", f"{metadata.fps}",
            "-i", "-",  # Read raw BGR24 frames from stdin pipe
        ]

        if audio_path and os.path.exists(audio_path) and os.path.getsize(audio_path) > 0:
            cmd.extend([
                "-i", audio_path,
                "-map", "0:v:0",
                "-map", "1:a:0?",
                "-c:a", "copy",
            ])
        else:
            cmd.extend([
                "-map", "0:v:0",
            ])

        encoder = getattr(self, "video_encoder", "libx264")
        if encoder == "libx264":
            gop = max(15, int(round(metadata.fps)))
            cmd.extend([
                "-c:v", "libx264",
                "-crf", str(crf),
                "-preset", "fast",
                "-g", str(gop),
                "-x264-params", f"rc-lookahead={X264_RC_LOOKAHEAD}",
                "-pix_fmt", "yuv420p",
            ])
        elif encoder == "h264_mf":
            quality_val = max(40, min(95, int(100 - (crf - 18) * 4.5)))
            cmd.extend([
                "-c:v", "h264_mf",
                "-rate_control", "quality",
                "-quality", str(quality_val),
                "-pix_fmt", "yuv420p",
            ])
        elif encoder == "libopenh264":
            cmd.extend([
                "-c:v", "libopenh264",
                "-crf", str(crf),
                "-b:v", "2M",
                "-pix_fmt", "yuv420p",
            ])
        else:
            cmd.extend([
                "-c:v", "mpeg4",
                "-crf", str(crf),
                "-q:v", "3",
                "-pix_fmt", "yuv420p",
            ])

        cmd.extend([
            "-shortest",
            "-map_metadata", "-1",  # Strip GPS/location and device metadata per Contract §2B
            "-movflags", "+faststart",
            output_video_path,
        ])

        try:
            return subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        except Exception as e:
            logger.warning(f"Could not spawn FFmpeg subprocess: {e}")
            return None

    def export_sidecars(
        self,
        work_dir: str,
        input_video_path: str,
        output_video_path: str,
        output_key: str,
        metadata: VideoMetadata,
        tracks_data: Dict[str, Any],
        converted_cfr: bool,
        storage_client: Optional[Any] = None,
    ) -> Dict[str, str]:
        """Upload required sidecars first, then transcode and upload both 720p edit proxies concurrently.

        Reads ``source.mp4`` directly from ``input_video_path`` on disk when ``converted_cfr`` is True
        so the source bytes are never retained in RAM across Pass 1/2.
        """
        active_storage = storage_client or self.storage_client
        if active_storage is None or not output_key:
            return {}

        uploaded_keys: Dict[str, str] = {}

        # 1. Required sidecars first (tracks.json.gz, and CFR source.mp4 if converted).
        tracks_key = track_boxes_key(output_key)
        active_storage.upload_file(
            RESULTS_BUCKET, tracks_key, encode_track_boxes(tracks_data), "application/gzip"
        )
        uploaded_keys["tracksKey"] = tracks_key

        if converted_cfr:
            source_key = source_video_key(output_key)
            with open(input_video_path, "rb") as f:
                source_bytes = f.read()
            active_storage.upload_file(RESULTS_BUCKET, source_key, source_bytes, "video/mp4")
            uploaded_keys["sourceKey"] = source_key

        # 2. Best-effort 720p edit proxies encoded and uploaded concurrently.
        with ThreadPoolExecutor(max_workers=2) as pool:
            result_future = pool.submit(
                generate_and_upload_proxy,
                output_video_path,
                os.path.join(work_dir, RESULT_PROXY_FILENAME),
                active_storage,
                result_proxy_key(output_key),
                self.ffmpeg_bin,
                metadata.fps,
            )
            orig_future = pool.submit(
                generate_and_upload_proxy,
                input_video_path,
                os.path.join(work_dir, ORIGINAL_PROXY_FILENAME),
                active_storage,
                original_proxy_key(output_key),
                self.ffmpeg_bin,
                metadata.fps,
            )
            proxy_key = result_future.result()
            orig_proxy_key = orig_future.result()

        if proxy_key is not None:
            uploaded_keys["proxyKey"] = proxy_key
        if orig_proxy_key is not None:
            uploaded_keys["originalProxyKey"] = orig_proxy_key

        return uploaded_keys
