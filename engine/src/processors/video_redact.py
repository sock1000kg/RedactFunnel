"""Video Redaction Processor for 'video-redact' job type (Contract §2B, §3 B2, §4).

Two-pass architecture: YOLOv8 + ByteTrack detection/tracking, linear gap
interpolation (<= 400 ms), track-level face/plate whitelist matching with
spatial-temporal inheritance, and H.264 redaction rendering with original audio
remux (-c:a copy) and throttled progress events.
"""
import logging
import os
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.config import settings
from .base import (
    BaseProcessor, DEFAULT_FACE_SIMILARITY, DEFAULT_REVIEW_THRESHOLD,
    apply_redaction_style, get_detection_mode_config,
    parse_confidence_thresholds, resolve_model_path,
)
from .face_embedding import FaceEmbedder
from .image_redact import InvalidInputFileError
from .plate_ocr import PlateWhitelistManager
from .video_io import (  # noqa: F401  (re-exported for backwards compatibility)
    AudioHandler, CRF_MAP, FFMPEG_ERROR_TAIL_CHARS, MAX_FRAME_DRIFT_FRAMES,
    ORIGINAL_PROXY_FILENAME, ProgressThrottler, RESULTS_BUCKET, RESULT_PROXY_FILENAME,
    RedactionTarget, SOURCE_VIDEO_CRF, SOURCE_VIDEO_FILENAME, TRACK_BOXES_FILENAME,
    TRACK_BOXES_VERSION, VideoMetadata, VideoProbe, VideoRenderer, X264_RC_LOOKAHEAD,
    decode_track_boxes, encode_track_boxes, generate_and_upload_proxy, generate_edit_proxy,
    original_proxy_key, parse_redaction, resolve_ffmpeg_bin, resolve_ffprobe_bin,
    result_proxy_key, source_video_key, track_boxes_key, video_summary,
)
from .video_tracks import (  # noqa: F401  (re-exported for backwards compatibility)
    CANDIDATE_WINDOW_MS, CandidatePool, CropCandidate, FACE_ARCFACE_CANDIDATES,
    FACE_INHERIT_BLOCK_SIMILARITY, FACE_INHERIT_MIN_DIST_PX, INHERIT_CENTER_DIST_FACTOR,
    INHERIT_MAX_GAP_MS, INHERIT_MIN_IOU, INHERIT_NEAR_GAP_MS, INHERIT_OVERLAP_MIN_IOU,
    INHERIT_OVERLAP_MS, MAX_INTERPOLATION_GAP_MS, MAX_POOL_WINDOWS, PLATE_INHERIT_MIN_DIST_PX,
    PLATE_INHERIT_MIN_SHARED_CHARS, PLATE_OCR_CANDIDATES, TRACK_HOLD_MS, Track,
    TrackDetection, TrackManager, _box_center_dist, _box_iou, _crop_sharpness,
    frames_for_ms, hold_frames_for_fps, inherit_whitelist, is_sequential_continuation,
    max_gap_frames_for_fps, piece_continues_seed, shares_plate_run,
)
from .whitelist import WhitelistManager
from .yolo_onnx import YoloModelSlot

logger = logging.getLogger(__name__)


class VideoRedactProcessor(BaseProcessor):
    """Processor for 'video-redact' job type.

    Performs video redaction pipeline:
    1. Demuxes metadata and audio stream via VideoRenderer.
    2. Pass 1: Runs YOLOv8 + ByteTrack object tracking on all frames.
    3. Bridges tracking dropouts (<= 400 ms) via linear interpolation.
    4. Evaluates Face/Plate Whitelisting across candidate frames with spatial-temporal inheritance.
    5. Pass 2: Renders target masking with padding and streams into FFmpeg H.264 writer.
    6. Remuxes original audio stream (-c:a copy) and exports sidecars/proxies via VideoRenderer.
    """

    DEFAULT_CLASS_MAPPING = {
        "Human face": "face",
        "Vehicle registration plate": "plate",
        "face": "face",
        "plate": "plate",
    }

    def __init__(
        self,
        model_name: str = "yolo26n-1280-e5-dashcam-clean.onnx",
        face_embedding_model: str = "w600k_mbf.onnx",
        class_mapping: Optional[Dict[str, str]] = None,
        imgsz: int = 1280,
        ffmpeg_bin: str = "ffmpeg",
        ffprobe_bin: str = "ffprobe",
        face_embedder: Optional[FaceEmbedder] = None,
        whitelist_manager: Optional[WhitelistManager] = None,
        plate_whitelist_manager: Optional[PlateWhitelistManager] = None,
        storage_client: Optional[Any] = None,
    ):
        self.class_mapping = class_mapping or self.DEFAULT_CLASS_MAPPING
        self.imgsz = imgsz
        self.face_embedding_model = face_embedding_model
        self.face_embedder = face_embedder
        self.whitelist_manager = whitelist_manager
        self.plate_whitelist_manager = plate_whitelist_manager
        self.storage_client = storage_client
        self.renderer = VideoRenderer(
            ffmpeg_bin=ffmpeg_bin,
            ffprobe_bin=ffprobe_bin,
            storage_client=storage_client,
        )
        self.ffmpeg_bin = self.renderer.ffmpeg_bin
        self.ffprobe_bin = self.renderer.ffprobe_bin
        self.video_encoder = self.renderer.video_encoder
        self.model_name = model_name

        chosen_model = self._resolve_model_path(model_name)
        self.default_model_path = chosen_model  # used by jobs that do not name a detection mode
        self._model_slot = YoloModelSlot(initial_model_name=chosen_model)
        self._model_slot.select_path(chosen_model, lazy=True)
        logger.info(
            f"Initialized VideoRedactProcessor (model_tag={self.model_tag}, encoder={self.video_encoder})"
        )

    @property
    def _model(self):
        return self._model_slot.model

    @_model.setter
    def _model(self, value) -> None:
        self._model_slot.model = value

    @property
    def chosen_model_path(self) -> Optional[str]:
        return self._model_slot.current_model_path

    @chosen_model_path.setter
    def chosen_model_path(self, value: Optional[str]) -> None:
        self._model_slot.current_model_path = value

    @property
    def model_tag(self) -> str:
        return self._model_slot.model_tag

    @model_tag.setter
    def model_tag(self, value: str) -> None:
        self._model_slot.model_tag = value

    @staticmethod
    def _resolve_model_path(model_name: str) -> str:
        """Local path of a model weight file; same lookup as the image processor."""
        return resolve_model_path(model_name)

    def _use_model(self, target_path: str) -> None:
        """Make ``target_path`` the model the next job runs, dropping the loaded one if it differs."""
        self._model_slot.select_path(target_path, lazy=True)

    def _get_model(self):
        """Lazy load ONNX YOLO model."""
        return self._model_slot.get()

    def _get_whitelist_manager(self) -> WhitelistManager:
        """Lazily initialize WhitelistManager and FaceEmbedder."""
        if self.whitelist_manager is None:
            if self.face_embedder is None:
                self.face_embedder = FaceEmbedder(model_name=self.face_embedding_model)
            self.whitelist_manager = WhitelistManager(
                embedder=self.face_embedder,
                max_cache_size=settings.whitelist_max_cache_size,
                ttl_seconds=settings.whitelist_cache_ttl_seconds,
            )
        return self.whitelist_manager

    def _get_plate_whitelist_manager(self) -> PlateWhitelistManager:
        """Lazily initialize PlateWhitelistManager."""
        if self.plate_whitelist_manager is None:
            self.plate_whitelist_manager = PlateWhitelistManager()
        return self.plate_whitelist_manager

    @staticmethod
    def _apply_redaction_style(
        roi: np.ndarray,
        style: str,
        strength: Optional[int] = None,
        shape: str = "rect",
    ) -> np.ndarray:
        """Apply blur, pixelate, or blackout to a single region of interest."""
        return apply_redaction_style(roi, style, strength, shape=shape)

    def _match_face_directly(
        self,
        track: Track,
        ref_embeddings: List[np.ndarray],
        similarity_threshold: float,
        whitelist_mgr: WhitelistManager,
    ) -> None:
        """Embed the track's FACE_ARCFACE_CANDIDATES pool picks and whitelist if similar enough to a reference."""
        embedder = whitelist_mgr.embedder

        best_sim: Optional[float] = None
        best_ref: Optional[int] = None
        has_embedding = False

        for candidate in track.face_pool.pick():
            try:
                det_emb = embedder.extract_embedding(candidate.crop)
                has_embedding = True
                for ref_idx, ref_emb in enumerate(ref_embeddings):
                    sim = float(embedder.compute_similarity(det_emb, ref_emb))
                    if best_sim is None or sim > best_sim:
                        best_sim = sim
                        best_ref = ref_idx
            except Exception as e:
                logger.warning(f"Error computing embedding for track {track.track_id}: {e}")

        track.has_embedding = has_embedding
        if has_embedding and best_sim is not None:
            track.similarity = round(best_sim, 4)
            if best_sim >= similarity_threshold:
                track.whitelisted = True
                track.redacted = False
                track.whitelist_ref = best_ref
                logger.info(
                    f"Track {track.track_id} (face) WHITELISTED: similarity={best_sim:.4f} >= {similarity_threshold} "
                    f"(ref index={best_ref})"
                )
            else:
                track.whitelisted = False
                track.redacted = True
                track.whitelist_ref = None
                logger.info(
                    f"Track {track.track_id} (face) REDACTED: similarity={best_sim:.4f} < {similarity_threshold}"
                )
        else:
            track.whitelisted = False
            track.redacted = True
            track.similarity = 0.0
            track.whitelist_ref = None

        # Free face candidate memory immediately
        track.face_pool.clear()

    def _evaluate_face_whitelist(
        self,
        track_mgr: TrackManager,
        ref_embeddings: List[np.ndarray],
        similarity_threshold: float,
        whitelist_mgr: WhitelistManager,
    ) -> None:
        """Evaluate Face Whitelist matching per track using ArcFace embeddings, then inherit across broken tracks."""
        for track in track_mgr.tracks.values():
            if track.label == "face":
                self._match_face_directly(track, ref_embeddings, similarity_threshold, whitelist_mgr)

        def is_face_blocked(t: Track) -> bool:
            """Block inheritance when best similarity is below FACE_INHERIT_BLOCK_SIMILARITY."""
            return t.has_embedding and t.similarity is not None and t.similarity < FACE_INHERIT_BLOCK_SIMILARITY

        inherit_whitelist(
            track_mgr=track_mgr,
            label="face",
            min_dist_px=FACE_INHERIT_MIN_DIST_PX,
            is_blocked=is_face_blocked,
        )

    def _match_plate_directly(
        self,
        track: Track,
        plate_mgr: PlateWhitelistManager,
        whitelist_plates: List[str],
    ) -> None:
        """OCR the track's PLATE_OCR_CANDIDATES pool picks and whitelist at the first whitelisted match."""
        crops_to_eval = [
            c.crop
            for c in track.plate_pool.pick()
            if c is not None and c.crop is not None and c.crop.size > 0
        ]

        matched = bool(track.whitelisted)
        best_text = track.plate_text
        best_conf = 0.0

        for crop in crops_to_eval:
            is_white, norm_text, conf = plate_mgr.evaluate_plate(
                plate_bgr=crop,
                whitelist_plates=whitelist_plates,
            )
            if conf > best_conf or best_text is None:
                best_conf = conf
                best_text = norm_text
            if is_white:
                matched = True
                best_text = norm_text
                break

        track.plate_text = best_text if best_text else None
        if matched:
            track.whitelisted = True
            track.redacted = False
            logger.info(f"Track {track.track_id} (plate '{best_text}') WHITELISTED (conf={best_conf:.2f})")
        else:
            track.whitelisted = False
            track.redacted = True
            logger.info(f"Track {track.track_id} (plate '{best_text}') REDACTED")

        # Free plate crop memory
        track.plate_pool.clear()

    def _evaluate_plate_whitelist(
        self,
        track_mgr: TrackManager,
        whitelist_plates: List[str],
    ) -> None:
        """Evaluate license plate OCR whitelist matching per track, then inherit across broken tracks."""
        plate_mgr = self._get_plate_whitelist_manager()
        for track in track_mgr.tracks.values():
            if track.label == "plate":
                self._match_plate_directly(track, plate_mgr, whitelist_plates)

        norm_whitelist = plate_mgr.normalize_whitelist(whitelist_plates)

        def is_plate_blocked(t: Track) -> bool:
            """Block inheritance unless the plate read PLATE_INHERIT_MIN_SHARED_CHARS chars of a whitelisted plate."""
            return not shares_plate_run(t.plate_text, norm_whitelist, PLATE_INHERIT_MIN_SHARED_CHARS)

        inherit_whitelist(
            track_mgr=track_mgr,
            label="plate",
            min_dist_px=PLATE_INHERIT_MIN_DIST_PX,
            is_blocked=is_plate_blocked,
        )

    # Backwards-compatible static helpers delegating to video_tracks.
    _box_iou = staticmethod(_box_iou)
    _box_center_dist = staticmethod(_box_center_dist)
    _is_sequential_continuation = staticmethod(is_sequential_continuation)
    _piece_continues_seed = staticmethod(piece_continues_seed)

    @staticmethod
    def _recover_untracked_id(
        track_mgr: TrackManager,
        norm_label: str,
        frame_idx: int,
        box: List[int],
        min_iou: float = 0.40,
    ) -> Optional[int]:
        """Match an untracked detection to an existing track from the previous 2 frames via IoU."""
        matched_tid: Optional[int] = None
        best_iou = min_iou
        for tid, trk in track_mgr.tracks.items():
            if trk.label != norm_label:
                continue
            for check_f in (frame_idx - 1, frame_idx - 2):
                pdet = trk.detections.get(check_f)
                if pdet is None:
                    continue
                iou = _box_iou(box, pdet.box)
                if iou > best_iou:
                    best_iou = iou
                    matched_tid = tid
        return matched_tid

    def _create_ffmpeg_writer(self, output_video_path, audio_path, metadata, crf):
        """Delegate FFmpeg writer creation to VideoRenderer (kept for direct test callers)."""
        return self.renderer.create_ffmpeg_writer(output_video_path, audio_path, metadata, crf)

    def _render_pass(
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
        """Delegate Pass 2 rendering to VideoRenderer (kept for benchmark/patch callers)."""
        self.renderer.render_pass(
            input_video_path=input_video_path,
            output_video_path=output_video_path,
            audio_path=audio_path,
            metadata=metadata,
            boxes_for_frame=boxes_for_frame,
            crf=crf,
            style=style,
            strength=strength,
            padding=padding,
            throttler=throttler,
        )

    def process(
        self,
        input_bytes: bytes,
        params: Dict[str, Any],
        output_key: str = "",
        storage_client: Optional[Any] = None,
        progress_callback: Optional[Callable[[int, str], None]] = None,
    ) -> Tuple[bytes, Dict[str, Any], str]:
        """Execute video-redact processing pipeline."""
        start_time = time.monotonic()

        if not input_bytes or len(input_bytes) == 0:
            raise InvalidInputFileError("Input video file is empty (0 bytes).")

        params = params or {}
        redaction_cfg = params.get("redaction", {})
        targets_param = redaction_cfg.get("targets", ["face", "plate"])
        if isinstance(targets_param, str):
            targets_param = [targets_param]
        targets_set = set(t.lower() for t in targets_param)

        style, strength, padding = parse_redaction(params)

        detection_cfg = params.get("detection") if isinstance(params.get("detection"), dict) else {}
        mode_param = detection_cfg.get("mode")
        if mode_param:
            mode_cfg = get_detection_mode_config(str(mode_param))
            self._use_model(self._resolve_model_path(mode_cfg.model_name))
            active_imgsz = mode_cfg.imgsz
            mode_name = mode_cfg.mode
            base_thresholds = mode_cfg.confidence_thresholds
        else:
            self._use_model(self.default_model_path)
            active_imgsz = self.imgsz
            mode_name = None
            base_thresholds = None
        thresholds = parse_confidence_thresholds(params, base_thresholds=base_thresholds)
        review_threshold = float(params.get("reviewThreshold", DEFAULT_REVIEW_THRESHOLD))

        whitelist_cfg = params.get("whitelist", {}) if isinstance(params.get("whitelist"), dict) else {}
        face_specs = whitelist_cfg.get("faces", []) if isinstance(whitelist_cfg, dict) else []
        similarity_threshold = (
            float(whitelist_cfg.get("similarityThreshold", DEFAULT_FACE_SIMILARITY))
            if isinstance(whitelist_cfg, dict)
            else DEFAULT_FACE_SIMILARITY
        )
        has_face_whitelist = bool(face_specs)

        plate_specs = whitelist_cfg.get("plates", []) if isinstance(whitelist_cfg, dict) else []
        has_plate_whitelist = bool(plate_specs)

        quality_level = str(params.get("output", {}).get("quality", "high")).lower()
        crf_value = CRF_MAP.get(quality_level, 23)

        throttler = ProgressThrottler(callback=progress_callback, min_interval_sec=2.0)

        # Load reference faces up front so bad references fail before Pass 1 tracking.
        active_storage = storage_client or self.storage_client
        ref_embeddings = []
        whitelist_mgr = None
        if has_face_whitelist:
            whitelist_mgr = self._get_whitelist_manager()
            ref_embeddings = whitelist_mgr.load_reference_embeddings(
                faces_specs=face_specs,
                yolo_model=self._get_model(),
                class_mapping=self.class_mapping,
                storage_client=active_storage,
            )

        uploaded_keys: Dict[str, str] = {}

        with tempfile.TemporaryDirectory(dir=tempfile.gettempdir(), prefix="vid_redact_") as work_dir:
            input_video_path, metadata, audio_path, converted = self.renderer.prepare_input(
                work_dir, input_bytes, normalize_frame_rate=True
            )
            output_video_path = os.path.join(work_dir, "output.mp4")

            # Pass 1: Tracking & Trajectory Analysis (10% -> 45%)
            track_mgr = self._track_pass(
                input_video_path=input_video_path,
                metadata=metadata,
                targets_set=targets_set,
                thresholds=thresholds,
                review_threshold=review_threshold,
                throttler=throttler,
                imgsz=active_imgsz,
            )

            # Evaluate Whitelists per Track (45% -> 50%)
            if has_face_whitelist:
                if progress_callback:
                    progress_callback(45, "MATCHING_WHITELIST")
                self._evaluate_face_whitelist(
                    track_mgr=track_mgr,
                    ref_embeddings=ref_embeddings,
                    similarity_threshold=similarity_threshold,
                    whitelist_mgr=whitelist_mgr,
                )

            if has_plate_whitelist:
                if progress_callback:
                    progress_callback(48, "MATCHING_PLATE_WHITELIST")
                self._evaluate_plate_whitelist(
                    track_mgr=track_mgr,
                    whitelist_plates=plate_specs,
                )

            # Pass 2: Target Redaction & Rendering (50% -> 90%)
            self.renderer.render_pass(
                input_video_path=input_video_path,
                output_video_path=output_video_path,
                audio_path=audio_path,
                metadata=metadata,
                boxes_for_frame=track_mgr.get_active_redaction_targets,
                crf=crf_value,
                style=style,
                strength=strength,
                padding=padding,
                throttler=throttler,
            )

            tracks_summary, counts = track_mgr.to_contract_summary(review_threshold=review_threshold)

            if progress_callback:
                progress_callback(95, "EXPORTING")

            if not os.path.exists(output_video_path) or os.path.getsize(output_video_path) == 0:
                raise RuntimeError("Failed to encode or export redacted video file.")

            if active_storage is not None and output_key:
                uploaded_keys = self.renderer.export_sidecars(
                    work_dir=work_dir,
                    input_video_path=input_video_path,
                    output_video_path=output_video_path,
                    output_key=output_key,
                    metadata=metadata,
                    tracks_data=track_mgr.to_track_boxes(tracks_summary),
                    converted_cfr=converted,
                    storage_client=active_storage,
                )

            with open(output_video_path, "rb") as f:
                output_bytes = f.read()

        processing_time_ms = int((time.monotonic() - start_time) * 1000)

        result_summary: Dict[str, Any] = {
            "video": video_summary(metadata),
            "counts": counts,
            "redaction": {
                "style": style,
                "strength": strength,
                "padding": padding,
            },
            "model": (
                f"{self.model_tag}@{active_imgsz}[{mode_name}:face={thresholds['face']:.2f},plate={thresholds['plate']:.2f}]"
                if mode_name
                else self.model_tag
            ),
            "tracker": "bytetrack",
            "processingTimeMs": processing_time_ms,
        }

        if active_storage is not None and output_key:
            result_summary.update(uploaded_keys)
        else:
            # Offline callers (tools and tests) have nowhere to upload and read the summary directly.
            result_summary["tracks"] = tracks_summary
            logger.warning(
                "Skipping tracks.json.gz upload (storage_client or output_key missing); video will not be editable."
            )

        return output_bytes, result_summary, "video/mp4"

    def _make_tracker(self, fps: float, floor: float, track_low_thresh: float):
        """A fresh standalone ByteTrack instance for one video (no IDs carried over from the previous job)."""
        from .bytetrack import ByteTrack

        return ByteTrack(
            track_high_thresh=floor,
            track_low_thresh=track_low_thresh,
            new_track_thresh=floor,
            track_buffer=max(60, round(fps * 2)),
            match_thresh=0.75,
            fuse_score=False,
        )

    @staticmethod
    def _tracked_and_untracked(tracker, det, frame) -> List[Tuple[List[float], Optional[int], float, int]]:
        """Run the tracker on one frame's detections; return every detection, with its track ID when it has one."""
        try:
            tracks = tracker.update(det, frame, include_new_unconfirmed=True)
        except TypeError:
            tracks = tracker.update(det, frame)
        rows = []
        used = set()
        for t in tracks:
            rows.append(([float(v) for v in t[:4]], int(t[4]), float(t[5]), int(t[6])))
            used.add(int(t[7]))
        for i in range(len(det)):
            if i not in used:
                rows.append((det.xyxy[i].tolist(), None, float(det.conf[i]), int(det.cls[i])))
        return rows

    def _track_pass(
        self,
        input_video_path: str,
        metadata: VideoMetadata,
        targets_set: set,
        thresholds: Dict[str, float],
        review_threshold: float,
        throttler: ProgressThrottler,
        imgsz: Optional[int] = None,
    ) -> TrackManager:
        """Pass 1: Detect and track faces/plates across all frames using ByteTrack."""
        cap = cv2.VideoCapture(input_video_path)
        if not cap.isOpened():
            raise InvalidInputFileError("Cannot read the video stream: not a readable MP4 video")

        track_mgr = TrackManager(fps=metadata.fps, orig_w=metadata.width, orig_h=metadata.height)
        model = self._get_model()

        frame_idx = 0
        total_frames = max(1, metadata.frames)
        untracked_counter = 500000

        target_thresholds = [thresholds[t] for t in targets_set if t in thresholds]
        floor = min(target_thresholds) if target_thresholds else min(thresholds.values())
        track_low_thresh = min(0.05, floor)

        tracker = self._make_tracker(metadata.fps, floor, track_low_thresh)

        try:
            while True:
                ret, frame = cap.read()
                if not ret or frame is None:
                    break

                frame_ms = int((frame_idx / metadata.fps) * 1000)

                try:
                    results = model.predict(
                        source=frame,
                        conf=track_low_thresh,
                        imgsz=imgsz or self.imgsz,
                        verbose=False,
                    )
                    if not results or len(results) == 0 or results[0] is None:
                        raise RuntimeError("the detector returned no result")

                    boxes = self._tracked_and_untracked(tracker, results[0].boxes, frame)
                    for xyxy, box_id, conf, cls_id in boxes:
                        raw_label = model.names.get(cls_id, str(cls_id))
                        norm_label = self.class_mapping.get(raw_label)
                        if not norm_label or norm_label not in targets_set:
                            continue

                        class_threshold = thresholds.get(norm_label, floor)
                        x1 = max(0, min(metadata.width, int(round(xyxy[0]))))
                        y1 = max(0, min(metadata.height, int(round(xyxy[1]))))
                        x2 = max(0, min(metadata.width, int(round(xyxy[2]))))
                        y2 = max(0, min(metadata.height, int(round(xyxy[3]))))
                        if x2 <= x1 or y2 <= y1:
                            continue

                        box = [x1, y1, x2, y2]
                        if box_id is not None:
                            track_id = box_id
                            if conf < class_threshold and not track_mgr.has_track(track_id):
                                continue
                        else:
                            if conf < class_threshold:
                                continue
                            matched_tid = self._recover_untracked_id(track_mgr, norm_label, frame_idx, box)
                            if matched_tid is not None:
                                track_id = matched_tid
                            else:
                                track_id = untracked_counter
                                untracked_counter += 1

                        roi = frame[y1:y2, x1:x2]
                        sharpness = _crop_sharpness(roi)
                        face_roi = roi if norm_label == "face" else None
                        plate_roi = roi if norm_label == "plate" else None

                        track_mgr.add_detection(
                            track_id=track_id,
                            label=norm_label,
                            frame_idx=frame_idx,
                            frame_ms=frame_ms,
                            box=box,
                            confidence=conf,
                            face_roi=face_roi,
                            plate_roi=plate_roi,
                            sharpness=sharpness,
                        )
                except Exception as track_err:
                    # Fail the job: a frame without detections would be rendered unredacted in a COMPLETED video.
                    raise RuntimeError(f"Detection failed on frame {frame_idx}: {track_err}") from track_err

                frame_idx += 1
                throttler.update_range(
                    current_step=frame_idx,
                    total_steps=total_frames,
                    start_pct=10,
                    end_pct=45,
                    stage="DETECTING",
                )

        finally:
            cap.release()

        track_mgr.interpolate_gaps()
        track_mgr.apply_holds()
        track_mgr.compute_ranges(review_threshold=review_threshold)

        return track_mgr
