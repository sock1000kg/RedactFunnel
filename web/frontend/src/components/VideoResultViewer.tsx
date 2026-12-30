import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { ArrowSquareOutIcon, DownloadSimpleIcon } from "@phosphor-icons/react";
import { downloadJobResult, openJobOriginal } from "../api";
import { Detection, Job, TrackBoxesFile } from "../types";
import { useVideoPlayerSync } from "../hooks/useVideoPlayerSync";
import { useVideoTrackEdit } from "../hooks/useVideoTrackEdit";
import { formatJobErrorMessage } from "../utils/format";
import { frameAtTime, SEEK_INTO_FRAME, trackDetectionNearFrame } from "../video-tracks";
import { ReviewedCheckbox } from "./ui/ReviewedCheckbox";
import { type ReviewChange, useJobReview } from "../hooks/useReview";
import { scrollIntoViewGently } from "../utils/scroll";
import { RedactionPaddingSlider, RedactionStyleControls } from "./RedactionStyleControls";
import { VideoEditToolbar, VideoPlayerBar } from "./VideoPlayerBar";
import { VideoStageOverlay } from "./VideoStageOverlay";
import { VideoTrackListPane } from "./VideoTrackListPane";

/**
 * Props for `VideoResultViewer`.
 */
export interface VideoResultViewerProps {
  job: Job;
  detections?: Detection[];
  onRetry: (job: Job) => void;
  /** Batch configuration used to initialize Edit mode style, strength, and padding defaults. */
  batchConfig?: Record<string, unknown> | null;
  /** Callback invoked with the new job ID after an edited video re-render is enqueued. */
  onSelectJob?: (id: string) => void;
  /** Callback invoked after an edited video is submitted to refresh the batch state. */
  onRefresh?: () => Promise<void>;
  /** Callback invoked when the user toggles a review mark or track flag. */
  onReview?: (jobId: string, change: ReviewChange) => void;
  /** False while the report's detections are still loading, preventing editing with empty detections. */
  detectionsReady?: boolean;
  /**
   * True while an edit of this job is still rendering.
   * Why: a second edit would be refused by the backend, so the button waits for the first to finish.
   */
  editRunning?: boolean;
  /** Optional one-shot jump request (e.g. clicking a whitelist match in BatchReport). */
  jumpRequest?: { trackId: number; seq: number } | null;
  /** Callback invoked when loading track boxes or submitting an edit fails. */
  onError?: (message: string) => void;
}

/**
 * Shows one video job: the redacted video once it finishes, otherwise its processing state,
 * plus an interactive Edit mode to inspect every track frame-by-frame, toggle its redaction,
 * and draw custom keyframe boxes directly on the video.
 *
 * Top to bottom: the player (or a status box), a meta row (stage, Open original, Download, video details), the
 * "Needs review" list (or the full track list while editing), and a few counts.
 *
 * Why the shared viewer classes: `.result-viewer` / `.viewer-empty` give the pane the same height as the image
 * viewer, which keeps the file list column beside it from collapsing while the video is still processing.
 */
export function VideoResultViewer({
  job,
  detections = [],
  onRetry,
  batchConfig,
  onSelectJob,
  onRefresh,
  onReview,
  detectionsReady = true,
  editRunning = false,
  jumpRequest = null,
  onError,
}: VideoResultViewerProps) {
  const jumpSeqRef = useRef(0);
  const lastHandledJumpSeqRef = useRef<number | null>(null);
  const viewerRef = useRef<HTMLDivElement | null>(null);
  const deselectCustomTrackRef = useRef<() => void>(() => undefined);
  const nextFlaggedRef = useRef<() => void>(() => undefined);

  const [isEditing, setIsEditing] = useState(false);
  const [fps, setFps] = useState(30);
  // The track box a jump landed on (see jumpToTrack), drawn over the video on that frame until playback resumes.
  const [focused, setFocused] = useState<{ box: [number, number, number, number]; frame: number } | null>(null);
  // The track row whose extra buttons (Start, Flagged part, Where it sticks out) are shown in Edit mode.
  const [selectedTrackIndex, setSelectedTrackIndex] = useState<number | null>(null);
  // Which tracks the Edit list shows: those on this frame, or every flagged track (the review to-do list).
  const [listView, setListView] = useState<"frame" | "review">("frame");
  const [hoveredIndex, setHoveredIndex] = useState<number | null>(null);

  const review = useJobReview(job, onReview);
  const completed = job.status === "COMPLETED";
  const canEdit = completed && typeof job.resultSummary?.tracksKey === "string";
  const summary = readSummary(job);

  const player = useVideoPlayerSync({
    jobId: job.id,
    completed,
    isEditing,
    fps,
    onDeselect: () => deselectCustomTrackRef.current(),
    onNextFlagged: () => nextFlaggedRef.current(),
  });

  const edit = useVideoTrackEdit({
    job,
    detections,
    batchConfig,
    canEdit,
    detectionsReady,
    editRunning,
    isEditing,
    setIsEditing,
    fps,
    setFps,
    currentFrame: player.currentFrame,
    videoRef: player.videoRef,
    switchSource: player.switchSource,
    setCurrentFrame: player.setCurrentFrame,
    onBeforeStartEdit: () => {
      setFocused(null);
      setSelectedTrackIndex(null);
    },
    onSelectJob,
    onRefresh,
    onError,
  });

  const { customTracksApi } = edit;
  const {
    tracks: customTracks,
    selectedIndex: selectedCustomIndex,
    drawBox,
    setBoxAt,
    select: selectCustomTrack,
    remove: removeCustomTrack,
    endAt: endCustomTrackAt,
    removeKeyframe: removeCustomKeyframe,
  } = customTracksApi;
  deselectCustomTrackRef.current = () => selectCustomTrack(null);

  useEffect(() => {
    setHoveredIndex(null);
    setFocused(null);
    setSelectedTrackIndex(null);
    jumpSeqRef.current += 1;
  }, [job.id]);

  // Tracks the backend flagged for review (low confidence, or a gap where the redaction may have been lost), earliest
  // first. `detections` for a video are its tracks; trackId is only set for those, so images' detections are skipped.
  const reviewTracks = useMemo(
    () =>
      detections
        .filter((track) => track.reviewReasons.length > 0 && track.trackId !== undefined)
        .sort((a, b) => (a.startMs ?? 0) - (b.startMs ?? 0)),
    [detections],
  );

  /** Where a track's flagged stretch starts, or its start when nothing is flagged. */
  const flaggedMs = (track: Detection) => track.flaggedStartMs ?? track.startMs ?? 0;

  /**
   * Brings the video on screen, selects the track's row in the Edit list, and pauses on the frame nearest `ms` where the
   * model saw the track, with its box outlined (see trackDetectionNearFrame: a gap lands on its last sighting).
   */
  const jumpToTrack = async (track: Detection, ms: number) => {
    const video = player.videoRef.current;
    if (!video) return;
    const seq = ++jumpSeqRef.current;
    video.pause?.();
    setFocused(null);
    scrollIntoViewGently(viewerRef.current, "nearest");
    const index =
      typeof track.trackId === "number" ? (edit.trackIndexById.get(track.trackId) ?? -1) : detections.indexOf(track);
    if (index >= 0) setSelectedTrackIndex(index);
    let file: TrackBoxesFile | null = null;
    if (typeof track.trackId === "number" && canEdit) {
      try {
        file = await edit.loadTrackFile();
      } catch {
        // No boxes: the jump still happens, just without a box drawn.
      }
    }
    if (seq !== jumpSeqRef.current || player.videoRef.current !== video) return;
    if (!file || !(file.fps > 0) || typeof track.trackId !== "number") {
      player.seekPaused(video, ms / 1000);
      return;
    }
    const hit = trackDetectionNearFrame(file, track.trackId, frameAtTime(ms / 1000, file.fps));
    const frame = hit?.frame ?? frameAtTime(ms / 1000, file.fps);
    player.seekPaused(video, (frame + SEEK_INTO_FRAME) / file.fps);
    if (hit) setFocused({ box: hit.box, frame });
  };

  useEffect(() => {
    if (!jumpRequest || jumpRequest.seq === lastHandledJumpSeqRef.current) return;
    if (!completed || !player.videoSrc || !player.videoRef.current) return;
    const index = edit.trackIndexById.get(jumpRequest.trackId);
    if (index === undefined) return;
    const track = detections[index];
    lastHandledJumpSeqRef.current = jumpRequest.seq;
    void jumpToTrack(track, track.bestFrameMs ?? track.startMs ?? 0);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [jumpRequest, completed, player.videoSrc, edit.trackIndexById, detections]);

  // Every flagged track, unflagged ones included: the list's Needs review view.
  const reviewIndices = useMemo(
    () => new Set(reviewTracks.map((track) => detections.indexOf(track))),
    [reviewTracks, detections],
  );

  /**
   * Next flagged (button and N key): jumps to the next flagged track after the selected one that the user has not
   * unflagged, in time order, wrapping round, and shows the Needs review list.
   */
  const nextFlagged = () => {
    const position = reviewTracks.findIndex((track) => detections.indexOf(track) === selectedTrackIndex);
    for (let step = 1; step <= reviewTracks.length; step++) {
      const track = reviewTracks[(position + step) % reviewTracks.length];
      if (typeof track.trackId === "number" && !review.reviewedTrackIds.has(track.trackId)) {
        setListView("review");
        void jumpToTrack(track, flaggedMs(track));
        return;
      }
    }
    edit.setBulkMessage(reviewTracks.length > 0 ? "Every flagged track is unflagged." : "No tracks are flagged.");
  };
  nextFlaggedRef.current = nextFlagged;

  // Outside Edit mode the list only ever shows Needs review.
  const showingReview = !isEditing || listView === "review";

  // Flagged tracks the user has not unflagged yet.
  const unreviewedCount = reviewTracks.filter(
    (track) => typeof track.trackId === "number" && !review.reviewedTrackIds.has(track.trackId),
  ).length;
  // A track the user unflagged loses its warning; its notes stay, greyed, and Flagged part still goes there.
  const listDetections = useMemo(
    () =>
      detections.map((track) =>
        typeof track.trackId === "number" && review.reviewedTrackIds.has(track.trackId)
          ? { ...track, reviewReasons: [], needsReview: false, lowConfidence: false }
          : track,
      ),
    [detections, review.reviewedTrackIds],
  );

  // Edit mode lists the tracks on this frame, plus the selected one so its buttons stay reachable after a jump.
  const listedTrackIndices = useMemo(() => {
    if (selectedTrackIndex === null) return edit.visibleTrackIndices;
    return new Set([...edit.visibleTrackIndices, selectedTrackIndex]);
  }, [edit.visibleTrackIndices, selectedTrackIndex]);

  /** Selects a drawn box and moves the paused player to one of its keyframes (the row's ‹ › buttons). */
  const jumpToKeyframe = (index: number, ms: number) => {
    selectCustomTrack(index);
    const video = player.videoRef.current;
    if (!video) return;
    video.pause?.();
    video.currentTime = ms / 1000;
  };

  /**
   * Selects a drawn box from the stage and pauses playback.
   * Why: a playing video would make the box drift under the pointer, so editing always happens on a still frame.
   */
  const selectDrawnBox = (index: number) => {
    player.videoRef.current?.pause?.();
    selectCustomTrack(index);
  };

  /**
   * Deselects when the pointer goes down on empty video space.
   * Why: clicking outside a box is the CVAT-style way to leave editing, while a box or track box handles its own click.
   */
  const handleFramePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if ((e.target as HTMLElement).closest(".detection-box")) return;
    selectCustomTrack(null);
  };

  // The big area: the player, or why there is no player yet (processing, failed, or still loading the signed URL).
  let stage: ReactNode;
  if (completed && player.videoSrc) {
    stage = (
      <div className="comparison">
        {/* The frame is sized to the video's own aspect ratio so the overlay below lines up with the picture. */}
        <div
          className="video-frame"
          style={summary.size ? { aspectRatio: `${summary.size.width} / ${summary.size.height}` } : undefined}
          onPointerDown={isEditing ? handleFramePointerDown : undefined}
        >
          <video
            ref={player.attachVideo}
            onPlay={() => {
              setFocused(null);
              player.setIsPlaying(true);
            }}
            onPause={() => player.setIsPlaying(false)}
            onLoadedMetadata={player.restorePosition}
            onError={player.handleVideoError}
            // Edit mode has its own player bar under the video, so the picture is free to draw on edge to edge.
            controls={!isEditing}
            preload="metadata"
            src={player.videoSrc}
            aria-label={`${player.showOriginal ? "Original" : "Redacted"} ${job.originalFilename}`}
          >
            Your browser does not support video playback.
          </video>
          <VideoStageOverlay
            jobId={job.id}
            isEditing={isEditing}
            isSubmitting={edit.isSubmitting}
            videoSize={summary.size}
            currentFrame={player.currentFrame}
            currentMs={edit.currentMs}
            durationMs={summary.durationMs}
            activeFrameBoxes={edit.activeFrameBoxes}
            trackIndexById={edit.trackIndexById}
            effectiveRedactIds={edit.effectiveRedactIds}
            hoveredIndex={hoveredIndex}
            unredactMisses={edit.unredactMisses}
            customTracks={customTracks}
            selectedCustomIndex={selectedCustomIndex}
            drawKind={edit.drawKind}
            focused={focused}
            onToggleTrack={edit.toggleUnlessUnredacted}
            onHoverIndex={setHoveredIndex}
            onSelectDrawnBox={selectDrawnBox}
            onChangeCustomBox={setBoxAt}
            onRemoveCustomTrack={removeCustomTrack}
            onPauseVideo={() => player.videoRef.current?.pause?.()}
            onDrawBox={drawBox}
          />
        </div>
      </div>
    );
  } else if (job.status === "FAILED") {
    stage = (
      <div className="viewer-empty">
        <strong>This video failed processing.</strong>
        {job.error && (
          <p className="failure-detail">
            {job.error.code && <span className="failure-code">{job.error.code}</span>}
            {job.error.code && formatJobErrorMessage(job.error) ? ": " : ""}
            {formatJobErrorMessage(job.error)}
          </p>
        )}
      </div>
    );
  } else if (completed) {
    stage = (
      <div className="viewer-empty">
        {player.loading && !player.error
          ? `Loading ${player.showOriginal ? "original video" : "video result"}…`
          : `${player.showOriginal ? "Original video" : "Video result"} is unavailable.`}
      </div>
    );
  } else {
    stage = <div className="viewer-empty">Result will appear here when processing completes.</div>;
  }

  return (
    <div className="result-viewer" ref={viewerRef}>
      <div className="viewer-head">
        <div>
          <span className="section-kicker">VIDEO RESULT</span>
          <h3>{job.originalFilename}</h3>
        </div>
        <div className="result-actions">
          {job.status === "FAILED" && (
            <button type="button" className="secondary-button" onClick={() => onRetry(job)}>
              Retry job
            </button>
          )}
          {completed && reviewTracks.length > 0 && !isEditing && (
            <ReviewedCheckbox checked={review.reviewed} onChange={review.setReviewed} />
          )}
          {canEdit && !isEditing && (
            <button
              type="button"
              className="primary-button"
              onClick={() => void edit.handleStartEdit()}
              disabled={edit.isLoadingTracks || editRunning || !detectionsReady}
            >
              {editRunning ? "Rendering your last edit…" : edit.isLoadingTracks ? "Loading tracks…" : "Edit redaction"}
            </button>
          )}
          {isEditing && (
            <>
              <button
                type="button"
                className="secondary-button"
                onClick={() => {
                  setHoveredIndex(null);
                  edit.handleCancel();
                }}
                disabled={edit.isSubmitting}
              >
                Cancel
              </button>
              <button
                type="button"
                className="primary-button"
                onClick={() => void edit.handleApply()}
                disabled={!edit.hasChanges || edit.isSubmitting}
              >
                {edit.isSubmitting ? "Applying..." : "Apply"}
              </button>
            </>
          )}
        </div>
      </div>

      {isEditing && (
        <div className="field-group edit-controls">
          <RedactionStyleControls
            style={edit.editStyle}
            strength={edit.editStrength}
            disabled={edit.isSubmitting}
            onChange={(style, strength) => {
              edit.setEditStyle(style);
              edit.setEditStrength(strength);
            }}
          />
          <RedactionPaddingSlider
            padding={edit.editPadding}
            disabled={edit.isSubmitting}
            onChange={(padding) => edit.setEditPadding(padding)}
          />
        </div>
      )}

      {stage}
      {isEditing && completed && player.videoSrc && (
        <VideoPlayerBar
          isPlaying={player.isPlaying}
          currentFrame={player.currentFrame}
          currentMs={edit.currentMs}
          durationMs={summary.durationMs ?? 0}
          fps={fps}
          onAction={player.runPlayerAction}
          onSeekFrame={(_frame, seconds) => {
            const video = player.videoRef.current;
            if (!video) return;
            video.pause?.();
            video.currentTime = seconds;
          }}
        />
      )}
      {isEditing && (
        <VideoEditToolbar
          drawKind={edit.drawKind}
          isSubmitting={edit.isSubmitting}
          hasReviewTracks={reviewTracks.length > 0}
          shortFrames={edit.shortFrames}
          shortTrackCount={edit.shortTrackIds.size}
          shortOffIds={edit.shortOffIds}
          bulkMessage={edit.bulkMessage}
          onToggleDrawKind={() => {
            selectCustomTrack(null);
            edit.setDrawKind((kind) => (kind === "redact" ? "unredact" : "redact"));
          }}
          onNextFlagged={nextFlagged}
          onChangeShortFrames={edit.setShortFrames}
          onToggleShortTracks={() => edit.toggleBulk(edit.shortTrackIds, edit.shortOffIds, edit.setShortOffIds)}
        />
      )}

      <div className="viewer-meta">
        <span>
          {job.stage ?? "Waiting"} · {job.progress}%
        </span>
        {completed && (
          <>
            {!isEditing && (
              <button
                type="button"
                className="ghost-button"
                aria-pressed={player.showOriginal}
                onClick={player.toggleOriginal}
              >
                {player.showOriginal ? "Show redacted" : "Show original"}
              </button>
            )}
            <a
              href="#"
              className="ghost-button"
              onClick={(event) => {
                event.preventDefault();
                void openJobOriginal(job.id);
              }}
            >
              <ArrowSquareOutIcon aria-hidden="true" />
              Open original
            </a>
            <button type="button" className="ghost-button" onClick={() => void downloadJobResult(job.id)}>
              <DownloadSimpleIcon aria-hidden="true" />
              Download result
            </button>
          </>
        )}
        {summary.details && <span>{summary.details}</span>}
        {completed && !canEdit && <small>Processed before video editing existed. Rerun it to edit.</small>}
      </div>

      {/* The right-hand list. In Edit mode it shows the tracks on this frame or, as Needs review, every flagged track;
          outside Edit mode only Needs review. Both are the same list, so rows look and work the same. */}
      {(isEditing || (completed && reviewTracks.length > 0)) && (
        <VideoTrackListPane
          isEditing={isEditing}
          listView={listView}
          onChangeListView={setListView}
          unreviewedCount={unreviewedCount}
          detections={detections}
          listDetections={listDetections}
          redactIndices={edit.redactIndices}
          onToggleRedact={edit.handleToggleRedactIndex}
          showingReview={showingReview}
          reviewIndices={reviewIndices}
          listedTrackIndices={listedTrackIndices}
          hoveredIndex={hoveredIndex}
          onHoverDetection={setHoveredIndex}
          selectedTrackIndex={selectedTrackIndex}
          onSelectDetection={(index) => setSelectedTrackIndex((current) => (current === index ? null : index))}
          missNotes={edit.missNotes}
          unredactMisses={edit.unredactMisses}
          reviewedTrackIds={review.reviewedTrackIds}
          fps={fps}
          currentMs={edit.currentMs}
          customTracks={customTracks}
          unredactByBox={edit.unredactByBox}
          redactTrackIds={edit.redactTrackIds}
          forcedOnIds={edit.forcedOnIds}
          selectedCustomIndex={selectedCustomIndex}
          onToggleReviewTrack={review.toggleTrack}
          onJumpToTrack={(track, ms) => void jumpToTrack(track, ms)}
          onJumpToKeyframe={jumpToKeyframe}
          onSelectAddedBox={selectCustomTrack}
          onRemoveAddedBox={removeCustomTrack}
          onEndCustomTrackAt={endCustomTrackAt}
          onRemoveCustomKeyframe={removeCustomKeyframe}
        />
      )}

      {/* Totals from the Engine's summary, plus how many flagged tracks are still flagged. */}
      {summary.counts.length > 0 && (
        <div className="report-metrics">
          {[...summary.counts, ...(completed ? [["Needs review", unreviewedCount] as [string, number]] : [])].map(
            ([label, value]) => (
              <div key={label}>
                <span>{label}</span>
                <strong>{value}</strong>
              </div>
            ),
          )}
        </div>
      )}
    </div>
  );
}

const COUNT_LABELS: Array<[string, string]> = [
  ["faceTracks", "Face tracks"],
  ["plateTracks", "Plate tracks"],
  ["redactedTracks", "Redacted"],
  ["whitelistedFaceTracks", "Allow-listed faces"],
  ["whitelistedPlateTracks", "Allow-listed plates"],
];

/**
 * Turns the Engine's video summary into one line of video details and a few labelled counts. The per-track list
 * stays out of the page: a street video easily has hundreds of tracks and it is not readable as raw data.
 */
function readSummary(job: Job): {
  details: string;
  size: { width: number; height: number } | null;
  durationMs: number | null;
  counts: Array<[string, number]>;
} {
  const summary = job.resultSummary ?? {};
  const video = (summary.video ?? {}) as Record<string, unknown>;
  const counts = (summary.counts ?? {}) as Record<string, unknown>;

  const parts: string[] = [];
  if (typeof video.width === "number" && typeof video.height === "number") parts.push(`${video.width}×${video.height}`);
  if (typeof video.fps === "number") parts.push(`${Math.round(video.fps * 100) / 100} fps`);
  if (typeof video.durationMs === "number") parts.push(`${(video.durationMs / 1000).toFixed(1)} s`);

  const size =
    typeof video.width === "number" && typeof video.height === "number"
      ? { width: video.width, height: video.height }
      : null;

  const durationMs = typeof video.durationMs === "number" ? video.durationMs : null;

  return {
    size,
    durationMs,
    details: parts.join(" · "),
    counts: COUNT_LABELS.flatMap(([key, label]): Array<[string, number]> =>
      typeof counts[key] === "number" ? [[label, counts[key] as number]] : [],
    ),
  };
}
