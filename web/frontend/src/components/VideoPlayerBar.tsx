/**
 * Edit-mode playback controls, frame scrubber bar, draw/bulk toolbar, and keyboard hint bar
 * shown below the video player.
 */
import { CaretLeftIcon, CaretRightIcon, PauseIcon, PlayIcon } from "@phosphor-icons/react";
import { formatClock } from "../utils/format";
import { DrawKind, frameAtTime, MAX_SHORT_TRACK_FRAMES, PlayerKeyAction, SEEK_INTO_FRAME } from "../video-tracks";
import { keepFocusOnPage } from "./VideoStageOverlay";

export interface VideoPlayerBarProps {
  isPlaying: boolean;
  currentFrame: number;
  currentMs: number;
  durationMs: number;
  fps: number;
  onAction: (action: PlayerKeyAction) => void;
  onSeekFrame: (frame: number, seconds: number) => void;
}

export function VideoPlayerBar({
  isPlaying,
  currentFrame,
  currentMs,
  durationMs,
  fps,
  onAction,
  onSeekFrame,
}: VideoPlayerBarProps) {
  return (
    <div className="player-bar">
      <button
        type="button"
        className="ghost-button icon-button"
        aria-label={isPlaying ? "Pause" : "Play"}
        onMouseDown={keepFocusOnPage}
        onClick={() => onAction({ kind: "toggle-play" })}
      >
        {isPlaying ? <PauseIcon aria-hidden /> : <PlayIcon aria-hidden />}
      </button>
      <button
        type="button"
        className="ghost-button icon-button"
        aria-label="Previous frame"
        onMouseDown={keepFocusOnPage}
        onClick={() => onAction({ kind: "frame", delta: -1 })}
      >
        <CaretLeftIcon aria-hidden />
      </button>
      <button
        type="button"
        className="ghost-button icon-button"
        aria-label="Next frame"
        onMouseDown={keepFocusOnPage}
        onClick={() => onAction({ kind: "frame", delta: 1 })}
      >
        <CaretRightIcon aria-hidden />
      </button>
      <input
        type="range"
        aria-label="Seek"
        min={0}
        max={Math.max(0, frameAtTime(durationMs / 1000, fps) - 1)}
        value={currentFrame}
        onChange={(e) => {
          const frame = Number(e.target.value);
          onSeekFrame(frame, (frame + SEEK_INTO_FRAME) / fps);
        }}
        // Hands focus back after a drag, so the frame and play keys work again (a focused slider keeps them).
        onPointerUp={(e) => e.currentTarget.blur()}
      />
      <span className="player-time">
        {formatClock(currentMs)} / {formatClock(durationMs)}
      </span>
    </div>
  );
}

/**
 * Reads a number input as a whole number within [min, max]. Why the fallback: while the field is being retyped it is
 * briefly empty, and keeping the last value avoids a count of 0 flashing on the buttons.
 */
function clampInput(raw: string, min: number, max: number, fallback: number): number {
  const value = Math.round(Number(raw));
  if (raw.trim() === "" || !Number.isFinite(value)) return fallback;
  return Math.min(max, Math.max(min, value));
}

export interface VideoEditToolbarProps {
  drawKind: DrawKind;
  isSubmitting: boolean;
  hasReviewTracks: boolean;
  shortFrames: number;
  shortTrackCount: number;
  shortOffIds: Set<number> | null;
  bulkMessage: string | null;
  onToggleDrawKind: () => void;
  onNextFlagged: () => void;
  onChangeShortFrames: (frames: number) => void;
  onToggleShortTracks: () => void;
}

export function VideoEditToolbar({
  drawKind,
  isSubmitting,
  hasReviewTracks,
  shortFrames,
  shortTrackCount,
  shortOffIds,
  bulkMessage,
  onToggleDrawKind,
  onNextFlagged,
  onChangeShortFrames,
  onToggleShortTracks,
}: VideoEditToolbarProps) {
  return (
    <>
      <div className="viewer-controls">
        {/* One button that names the current mode and switches it; its colour matches the boxes it draws. */}
        <button
          type="button"
          className={`secondary-button draw-kind-button is-${drawKind}`}
          disabled={isSubmitting}
          onClick={onToggleDrawKind}
        >
          {drawKind === "redact" ? "Drawing: Redact" : "Drawing: Unredact"}
        </button>
        <span className="preview-note">
          {drawKind === "redact"
            ? "Drag on the video to add blur. Moving a box on another frame adds a keyframe."
            : "Drag around tracks to turn them off. A track counts only if it stays inside the box for its whole life."}
        </span>
        <button
          type="button"
          className="secondary-button"
          disabled={!hasReviewTracks}
          onMouseDown={keepFocusOnPage}
          onClick={onNextFlagged}
        >
          Next flagged ›
        </button>
      </div>
      <div className="viewer-controls">
        {/* One sentence: what it turns off, how many, and the button; after it, how to turn them back on. */}
        {shortOffIds === null ? (
          <label className="inline-number-field">
            Turn off tracks seen on
            <input
              type="number"
              min={1}
              max={MAX_SHORT_TRACK_FRAMES}
              value={shortFrames}
              onChange={(e) => onChangeShortFrames(clampInput(e.target.value, 1, MAX_SHORT_TRACK_FRAMES, shortFrames))}
            />
            frames or fewer ({shortTrackCount} {shortTrackCount === 1 ? "track" : "tracks"})
            <button
              type="button"
              className="secondary-button"
              aria-label={`Turn off ${shortTrackCount} short tracks`}
              disabled={isSubmitting || shortTrackCount === 0}
              onClick={onToggleShortTracks}
            >
              Turn off
            </button>
          </label>
        ) : (
          <span className="inline-number-field">
            {shortOffIds.size} tracks seen on {shortFrames} frames or fewer are turned off.
            <button
              type="button"
              className="secondary-button"
              aria-label={`Turn ${shortOffIds.size} short tracks back on`}
              disabled={isSubmitting}
              onClick={onToggleShortTracks}
            >
              Turn back on
            </button>
          </span>
        )}
        <span role="status" className="preview-note">
          {bulkMessage}
        </span>
      </div>
      <p className="preview-note">
        Keys: <kbd>,</kbd> <kbd>.</kbd> one frame · <kbd>←</kbd> <kbd>→</kbd> 1 second · <kbd>Space</kbd> play or pause
        · <kbd>N</kbd> next flagged · <kbd>Esc</kbd> deselect
      </p>
    </>
  );
}
