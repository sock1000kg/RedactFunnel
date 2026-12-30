/**
 * Right-hand detection/review list pane for `VideoResultViewer`.
 */
import { CaretLeftIcon, CaretRightIcon } from "@phosphor-icons/react";
import { Detection } from "../types";
import { formatClock } from "../utils/format";
import { adjacentKeyframeMs, customTrackBoxAt, DrawnTrack, msAtFrame } from "../video-tracks";
import { DetectionList } from "./DetectionList";

export interface VideoTrackListPaneProps {
  isEditing: boolean;
  listView: "frame" | "review";
  onChangeListView: (view: "frame" | "review") => void;
  unreviewedCount: number;
  detections: Detection[];
  listDetections: Detection[];
  redactIndices: Set<number>;
  onToggleRedact: (index: number) => void;
  showingReview: boolean;
  reviewIndices: Set<number>;
  listedTrackIndices: Set<number>;
  hoveredIndex: number | null;
  onHoverDetection: (index: number | null) => void;
  selectedTrackIndex: number | null;
  onSelectDetection: (index: number) => void;
  missNotes: Map<number, string>;
  unredactMisses: Map<number, { text: string; frame: number }>;
  reviewedTrackIds: ReadonlySet<number>;
  fps: number;
  currentMs: number;
  customTracks: DrawnTrack[];
  unredactByBox: Array<Set<number>>;
  redactTrackIds: Set<number>;
  forcedOnIds: ReadonlySet<number>;
  selectedCustomIndex: number | null;
  onToggleReviewTrack: (trackId: number) => void;
  onJumpToTrack: (track: Detection, ms: number) => void;
  onJumpToKeyframe: (index: number, ms: number) => void;
  onSelectAddedBox: (index: number | null) => void;
  onRemoveAddedBox: (index: number) => void;
  onEndCustomTrackAt: (index: number, ms: number) => void;
  onRemoveCustomKeyframe: (index: number, ms: number) => void;
}

export function VideoTrackListPane({
  isEditing,
  listView,
  onChangeListView,
  unreviewedCount,
  detections,
  listDetections,
  redactIndices,
  onToggleRedact,
  showingReview,
  reviewIndices,
  listedTrackIndices,
  hoveredIndex,
  onHoverDetection,
  selectedTrackIndex,
  onSelectDetection,
  missNotes,
  unredactMisses,
  reviewedTrackIds,
  fps,
  currentMs,
  customTracks,
  unredactByBox,
  redactTrackIds,
  forcedOnIds,
  selectedCustomIndex,
  onToggleReviewTrack,
  onJumpToTrack,
  onJumpToKeyframe,
  onSelectAddedBox,
  onRemoveAddedBox,
  onEndCustomTrackAt,
  onRemoveCustomKeyframe,
}: VideoTrackListPaneProps) {
  const flaggedMs = (track: Detection) => track.flaggedStartMs ?? track.startMs ?? 0;

  return (
    <div className="detection-pane">
      {isEditing ? (
        <div className="list-views">
          <button
            type="button"
            className="ghost-button"
            aria-pressed={listView === "frame"}
            onClick={() => onChangeListView("frame")}
          >
            This frame
          </button>
          <button
            type="button"
            className="ghost-button"
            aria-pressed={listView === "review"}
            onClick={() => onChangeListView("review")}
          >
            Needs review ({unreviewedCount})
          </button>
        </div>
      ) : (
        <h4 className="list-views">Needs review ({unreviewedCount})</h4>
      )}
      <DetectionList
        detections={listDetections}
        isEditing={isEditing}
        redactIndices={redactIndices}
        onToggleRedact={onToggleRedact}
        visibleIndices={showingReview ? reviewIndices : listedTrackIndices}
        emptyMessage={showingReview ? "No tracks are flagged." : undefined}
        hoveredIndex={hoveredIndex}
        onHoverDetection={onHoverDetection}
        selectedIndex={selectedTrackIndex}
        onSelectDetection={onSelectDetection}
        extraNotes={missNotes}
        renderDetectionActions={(index) => {
          const track = detections[index];
          if (!track) return null;
          const trackId = track.trackId;
          const miss = typeof trackId === "number" ? unredactMisses.get(trackId) : undefined;
          const isFlagged = typeof trackId === "number" && track.reviewReasons.length > 0;
          return (
            <>
              <button type="button" className="ghost-button" onClick={() => onJumpToTrack(track, track.startMs ?? 0)}>
                Start
              </button>
              {track.flaggedStartMs !== undefined && (
                <button type="button" className="ghost-button" onClick={() => onJumpToTrack(track, flaggedMs(track))}>
                  Flagged part
                </button>
              )}
              {miss && (
                <button
                  type="button"
                  className="ghost-button"
                  onClick={() => onJumpToTrack(track, msAtFrame(miss.frame, fps))}
                >
                  Where it sticks out
                </button>
              )}
              {isFlagged && (
                <button type="button" className="ghost-button" onClick={() => onToggleReviewTrack(trackId)}>
                  {reviewedTrackIds.has(trackId) ? "Flag" : "Unflag"}
                </button>
              )}
            </>
          );
        }}
        addedBoxes={
          showingReview
            ? undefined
            : customTracks.map((track, index) => {
                const firstMs = track.keyframes[0]?.ms ?? 0;
                const span = `${formatClock(firstMs)}–${formatClock(track.endMs)} · ${track.keyframes.length} keyframes`;
                const covered = [...unredactByBox[index]].filter(
                  (id) => redactTrackIds.has(id) && !forcedOnIds.has(id),
                ).length;
                return {
                  box: track.keyframes[0]?.box ?? [0, 0, 0, 0],
                  kind: track.kind,
                  detail:
                    track.kind === "unredact"
                      ? `${span} · turns off ${covered} ${covered === 1 ? "track" : "tracks"}`
                      : span,
                };
              })
        }
        onRemoveAddedBox={onRemoveAddedBox}
        selectedAddedIndex={selectedCustomIndex}
        onSelectAddedBox={(index) => {
          onSelectAddedBox(index);
          if (index === null) return;
          const track = customTracks[index];
          if (track && !customTrackBoxAt(track, currentMs)) {
            onJumpToKeyframe(index, track.keyframes[0]?.ms ?? 0);
          }
        }}
        keepFocusOnPage
        renderAddedActions={(index) => {
          const track = customTracks[index];
          if (!track) return null;
          const lastMs = track.keyframes[track.keyframes.length - 1]?.ms ?? 0;
          const hasKeyframeHere = track.keyframes.some((kf) => kf.ms === currentMs);
          const previousMs = adjacentKeyframeMs(track, currentMs, -1);
          const nextMs = adjacentKeyframeMs(track, currentMs, 1);
          const endsHere = track.endMs === currentMs;
          return (
            <>
              <button
                type="button"
                className="ghost-button icon-button"
                aria-label="Previous keyframe"
                disabled={previousMs === null}
                onClick={() => previousMs !== null && onJumpToKeyframe(index, previousMs)}
              >
                <CaretLeftIcon aria-hidden />
              </button>
              <button
                type="button"
                className="ghost-button icon-button"
                aria-label="Next keyframe"
                disabled={nextMs === null}
                onClick={() => nextMs !== null && onJumpToKeyframe(index, nextMs)}
              >
                <CaretRightIcon aria-hidden />
              </button>
              {/* Says when it already ends on this frame, and why it can't before the last keyframe. */}
              <button
                type="button"
                className="ghost-button"
                aria-pressed={endsHere}
                disabled={currentMs < lastMs || endsHere}
                title={currentMs < lastMs ? "Step past the box's last keyframe to end it here." : undefined}
                onClick={() => onEndCustomTrackAt(index, currentMs)}
              >
                {endsHere ? `Ends here (${formatClock(currentMs)})` : "End here"}
              </button>
              {selectedCustomIndex === index && hasKeyframeHere && track.keyframes.length > 1 && (
                <button type="button" className="ghost-button" onClick={() => onRemoveCustomKeyframe(index, currentMs)}>
                  Remove keyframe here
                </button>
              )}
            </>
          );
        }}
      />
    </div>
  );
}
