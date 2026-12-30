/**
 * Video stage overlays: per-frame detection boxes, custom EditableBox layer,
 * pointer-drag draw preview layer, and focused track SVG highlight.
 */
import { useCallback, useEffect } from "react";
import { useBoxDrawDrag } from "../hooks/useBoxDrawDrag";
import { customTrackBoxAt, DrawKind, DrawnTrack, FrameBox, MIN_DRAWN_BOX_PX } from "../video-tracks";
import { EditableBox } from "./ui/EditableBox";
import { boxToPercent } from "./ui/ImageStage";

/** Box style per drawn kind: dashed (drawn by the user, unlike the model's solid boxes), blue Redact or amber Unredact. */
const DRAWN_BOX_CLASS: Record<DrawKind, string> = {
  redact: "detection-box-redacted detection-box-drawn",
  unredact: "detection-box-unredact detection-box-drawn",
};

/**
 * Stops a mouse click from focusing a box on the video. Why: a focused box takes Space for itself, so after clicking
 * a box Space would toggle that box again instead of playing the video. Keyboard users still reach boxes with Tab.
 */
export function keepFocusOnPage(e: React.MouseEvent) {
  e.preventDefault();
}

export interface VideoStageOverlayProps {
  jobId: string;
  isEditing: boolean;
  isSubmitting: boolean;
  videoSize: { width: number; height: number } | null;
  currentFrame: number;
  currentMs: number;
  durationMs: number | null;
  activeFrameBoxes: FrameBox[];
  trackIndexById: Map<number, number>;
  effectiveRedactIds: Set<number>;
  hoveredIndex: number | null;
  unredactMisses: Map<number, { text: string; frame: number }>;
  customTracks: DrawnTrack[];
  selectedCustomIndex: number | null;
  drawKind: DrawKind;
  focused: { box: [number, number, number, number]; frame: number } | null;
  onToggleTrack: (trackId: number) => void;
  onHoverIndex: (index: number | null) => void;
  onSelectDrawnBox: (index: number) => void;
  onChangeCustomBox: (index: number, ms: number, box: [number, number, number, number]) => void;
  onRemoveCustomTrack: (index: number) => void;
  onPauseVideo: () => void;
  onDrawBox: (ms: number, box: [number, number, number, number], durationMs: number, kind: DrawKind) => void;
}

export function VideoStageOverlay({
  jobId,
  isEditing,
  isSubmitting,
  videoSize,
  currentFrame,
  currentMs,
  durationMs,
  activeFrameBoxes,
  trackIndexById,
  effectiveRedactIds,
  hoveredIndex,
  unredactMisses,
  customTracks,
  selectedCustomIndex,
  drawKind,
  focused,
  onToggleTrack,
  onHoverIndex,
  onSelectDrawnBox,
  onChangeCustomBox,
  onRemoveCustomTrack,
  onPauseVideo,
  onDrawBox,
}: VideoStageOverlayProps) {
  const getScaleRect = useCallback(
    (target: HTMLDivElement) => (target.parentElement ?? target).getBoundingClientRect(),
    [],
  );

  const onBeforeStart = useCallback(() => {
    onPauseVideo();
  }, [onPauseVideo]);

  const onCompleteDraw = useCallback(
    (box: [number, number, number, number]) => {
      if (!isSubmitting) {
        onDrawBox(currentMs, box, durationMs ?? currentMs, drawKind);
      }
    },
    [currentMs, drawKind, durationMs, isSubmitting, onDrawBox],
  );

  const { dragStart, dragCurrent, resetDrag, handlePointerDown, handlePointerMove, handlePointerUp } = useBoxDrawDrag({
    naturalSize: videoSize,
    minBoxPx: MIN_DRAWN_BOX_PX,
    getScaleRect,
    onBeforeStart,
    onComplete: onCompleteDraw,
  });

  useEffect(() => {
    resetDrag();
  }, [jobId, isEditing, resetDrag]);

  return (
    <>
      {isEditing && videoSize && (
        <div className="detection-overlay detection-overlay-editing" data-testid="detection-overlay">
          {activeFrameBoxes.map((entry) => {
            const index = trackIndexById.get(entry.trackId);
            if (index === undefined) return null;
            const { left, top, width, height } = boxToPercent(entry.box, videoSize.width, videoSize.height);
            const isChecked = effectiveRedactIds.has(entry.trackId);
            const variantClass = isChecked ? "detection-box-redacted" : "detection-box-whitelisted";
            const isHovered = hoveredIndex === index;
            const miss = unredactMisses.get(entry.trackId)?.text;

            // On a busy frame the tag and checkbox of one box covered the box under it, so nothing sits on top
            // now: the box itself is the checkbox, hovering (on the video or in the list) raises it above the
            // others, and the list's checkbox can still reach a box that is fully covered.
            return (
              <div
                key={`track-box-${entry.trackId}`}
                className={`detection-box ${variantClass} ${isHovered ? "is-highlighted" : ""} ${
                  miss ? "is-unredact-miss" : ""
                }`.trim()}
                title={miss}
                style={{
                  left: `${left}%`,
                  top: `${top}%`,
                  width: `${width}%`,
                  height: `${height}%`,
                }}
                role="checkbox"
                aria-checked={isChecked}
                aria-label={`Redact track #${index + 1}`}
                tabIndex={0}
                onMouseDown={keepFocusOnPage}
                data-testid={`detection-box-${index}`}
                onClick={() => onToggleTrack(entry.trackId)}
                onKeyDown={(e) => {
                  if (e.key === " " || e.key === "Enter") {
                    e.preventDefault();
                    onToggleTrack(entry.trackId);
                  }
                }}
                onMouseEnter={() => onHoverIndex(index)}
                onMouseLeave={() => onHoverIndex(null)}
              >
                <span className="detection-box-label">#{index + 1}</span>
              </div>
            );
          })}
          {customTracks.map((track, index) => {
            const box = customTrackBoxAt(track, currentMs);
            if (!box) return null;
            const label = `${track.kind === "unredact" ? "Unredact " : "+"}${index + 1}`;
            if (selectedCustomIndex === index) {
              return (
                <EditableBox
                  key={`drawn-box-${index}`}
                  box={box}
                  naturalSize={videoSize}
                  variant={track.kind}
                  label={label}
                  ariaLabel={`Drawn box ${index + 1}`}
                  onChange={(next) => onChangeCustomBox(index, currentMs, next)}
                  onDelete={() => onRemoveCustomTrack(index)}
                  deleteLabel={`Remove drawn box ${index + 1}`}
                />
              );
            }
            const { left, top, width, height } = boxToPercent(box, videoSize.width, videoSize.height);

            return (
              <div
                key={`drawn-box-${index}`}
                className={`detection-box ${DRAWN_BOX_CLASS[track.kind]}`}
                style={{
                  left: `${left}%`,
                  top: `${top}%`,
                  width: `${width}%`,
                  height: `${height}%`,
                }}
                role="button"
                aria-label={`Select drawn box ${index + 1}`}
                tabIndex={0}
                onMouseDown={keepFocusOnPage}
                data-testid={`drawn-box-${index}`}
                onClick={() => onSelectDrawnBox(index)}
                onKeyDown={(e) => {
                  if (e.key === "Enter") {
                    e.preventDefault();
                    onSelectDrawnBox(index);
                  }
                }}
              >
                <span className="detection-box-label">{label}</span>
              </div>
            );
          })}
        </div>
      )}
      {/* Always on in Edit mode, as on images: drag on the picture to draw. It sits under the boxes so they
          stay clickable; the player's controls are in the bar under the video, so it covers the whole picture. */}
      {isEditing && (
        <div
          className={`stage-draw-area video-draw-area ${drawKind === "unredact" ? "is-unredact-mode" : ""}`.trim()}
          data-testid="stage-draw-area"
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUp}
        >
          {dragStart && dragCurrent && (
            <div
              className={`detection-box ${DRAWN_BOX_CLASS[drawKind]} stage-drag-preview`}
              style={{
                left: `${Math.min(dragStart.x, dragCurrent.x)}px`,
                top: `${Math.min(dragStart.y, dragCurrent.y)}px`,
                width: `${Math.abs(dragCurrent.x - dragStart.x)}px`,
                height: `${Math.abs(dragCurrent.y - dragStart.y)}px`,
              }}
            />
          )}
        </div>
      )}
      {/* Box overlay: an SVG whose coordinate system is the video's pixels, so the Engine's box (also in video
          pixels) is drawn as-is and scales with the player. */}
      {focused && videoSize && (!isEditing || currentFrame === focused.frame) && (
        <svg className="video-box-overlay" viewBox={`0 0 ${videoSize.width} ${videoSize.height}`} aria-hidden="true">
          <rect
            x={focused.box[0]}
            y={focused.box[1]}
            width={focused.box[2] - focused.box[0]}
            height={focused.box[3] - focused.box[1]}
          />
        </svg>
      )}
    </>
  );
}
