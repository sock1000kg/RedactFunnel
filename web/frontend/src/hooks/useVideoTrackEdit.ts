/**
 * Video Edit-mode track state: cached track-box loading, redact/forced-on track sets,
 * Unredact coverage and near-miss computation, bulk short-track toggles, dirty checking,
 * and edit submission.
 */
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { editVideoJob, getJobTrackBoxes } from "../api";
import { Detection, Job, TrackBoxesFile } from "../types";
import { useCustomTracks } from "./useCustomTracks";
import {
  customTrackBoxAt,
  DEFAULT_SHORT_TRACK_FRAMES,
  DrawKind,
  FrameBox,
  frameAtTime,
  indexTrackBoxesByFrame,
  msAtFrame,
  readCustomTracks,
  trackFrameCounts,
  tracksInsideDrawnTrack,
  tracksMostlyInsideDrawnTrack,
  unredactMiss,
} from "../video-tracks";
import { DEFAULT_FORM_CONFIG, editRedactionDefaults } from "../components/RedactionConfigForm";
import { REDACTION_STRENGTH_RANGES, RedactionStyle } from "../components/RedactionStyleControls";

/** Stable empty fallback so `activeFrameBoxes` and `visibleTrackIndices` memos do not rerun on every render. */
const NO_FRAME_BOXES: FrameBox[] = [];

export interface UseVideoTrackEditOptions {
  job: Job;
  detections: Detection[];
  batchConfig?: Record<string, unknown> | null;
  canEdit: boolean;
  detectionsReady: boolean;
  editRunning: boolean;
  isEditing: boolean;
  setIsEditing: (editing: boolean) => void;
  fps: number;
  setFps: (fps: number) => void;
  currentFrame: number;
  videoRef: React.MutableRefObject<HTMLVideoElement | null>;
  switchSource: (nextOriginal: boolean) => void;
  setCurrentFrame: (frame: number) => void;
  onBeforeStartEdit?: () => void;
  onSelectJob?: (id: string) => void;
  onRefresh?: () => Promise<void>;
  onError?: (message: string) => void;
}

export function useVideoTrackEdit({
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
  currentFrame,
  videoRef,
  switchSource,
  setCurrentFrame,
  onBeforeStartEdit,
  onSelectJob,
  onRefresh,
  onError,
}: UseVideoTrackEditOptions) {
  // The job's per-frame track boxes, loaded once per job (Edit mode, or the first jump to a track outside it).
  const trackFileRef = useRef<{ jobId: string; file: Promise<TrackBoxesFile> } | null>(null);

  const [isLoadingTracks, setIsLoadingTracks] = useState(false);
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [frameBoxes, setFrameBoxes] = useState<Map<number, FrameBox[]> | null>(null);
  const [redactTrackIds, setRedactTrackIds] = useState<Set<number>>(new Set());
  // Tracks the user turned back on although an Unredact box covers them: a person's call beats the box.
  const [forcedOnIds, setForcedOnIds] = useState<ReadonlySet<number>>(new Set());
  const [editStyle, setEditStyle] = useState<RedactionStyle>("blur");
  const [editStrength, setEditStrength] = useState<number>(REDACTION_STRENGTH_RANGES.blur.default);
  const [editPadding, setEditPadding] = useState<number>(DEFAULT_FORM_CONFIG.padding);
  // Edit mode: what a drag on the picture draws, a Redact box (adds blur) or an Unredact box (turns tracks off).
  const [drawKind, setDrawKind] = useState<DrawKind>("redact");
  const [shortFrames, setShortFrames] = useState(DEFAULT_SHORT_TRACK_FRAMES);
  // The tracks "Turn off short tracks" turned off, so pressing it again turns exactly those back on; null while off.
  // Why not an Undo: an Undo of only the last action lost earlier ones.
  const [shortOffIds, setShortOffIds] = useState<Set<number> | null>(null);
  const [bulkMessage, setBulkMessage] = useState<string | null>(null);

  const customTracksApi = useCustomTracks();
  const { tracks: customTracks, reset: resetCustomTracks } = customTracksApi;

  useEffect(() => {
    setIsEditing(false);
    setIsLoadingTracks(false);
    setIsSubmitting(false);
    setFrameBoxes(null);
    setForcedOnIds(new Set());
    setDrawKind("redact");
    setShortOffIds(null);
    setBulkMessage(null);
    resetCustomTracks([]);
  }, [job.id, resetCustomTracks, setIsEditing]);

  const initialDefaults = useMemo(() => editRedactionDefaults(batchConfig), [batchConfig]);
  const initialCustomTracks = useMemo(() => readCustomTracks(job.resultSummary?.customTracks), [job.resultSummary]);
  const initialUnredactTracks = useMemo(() => readCustomTracks(job.resultSummary?.unredactTracks), [job.resultSummary]);
  const initialRedactTrackIds = useMemo(() => {
    const ids = new Set<number>();
    for (const d of detections) {
      if (typeof d.trackId === "number" && d.redacted !== false) {
        ids.add(d.trackId);
      }
    }
    return ids;
  }, [detections]);

  const trackIndexById = useMemo(() => {
    const map = new Map<number, number>();
    detections.forEach((d, idx) => {
      if (typeof d.trackId === "number") {
        map.set(d.trackId, idx);
      }
    });
    return map;
  }, [detections]);

  // The tracks each Unredact box turns off (only those it covers for their whole life), and all of them together.
  const unredactByBox = useMemo(
    () =>
      customTracks.map((track) =>
        track.kind === "unredact" ? tracksInsideDrawnTrack(frameBoxes ?? new Map(), track, fps) : new Set<number>(),
      ),
    [customTracks, frameBoxes, fps],
  );
  // Per Unredact box: tracks that live mostly inside it but stick out somewhere, so its row can say how many it misses.
  const nearMissByBox = useMemo(
    () =>
      customTracks.map((track, index) =>
        track.kind === "unredact"
          ? new Set(
              [...tracksMostlyInsideDrawnTrack(frameBoxes ?? new Map(), track, fps)].filter(
                (id) => !unredactByBox[index].has(id),
              ),
            )
          : new Set<number>(),
      ),
    [customTracks, frameBoxes, fps, unredactByBox],
  );
  const unredactTrackIds = useMemo(() => new Set(unredactByBox.flatMap((ids) => [...ids])), [unredactByBox]);

  // What Apply sends: the checked tracks minus those under an Unredact box, unless the user turned one back on there.
  // The boxes themselves stay in the editor.
  const effectiveRedactIds = useMemo(
    () => new Set([...redactTrackIds].filter((id) => !unredactTrackIds.has(id) || forcedOnIds.has(id))),
    [redactTrackIds, unredactTrackIds, forcedOnIds],
  );
  // Redact boxes are the job's `customTracks` (Contract §2D). Unredact boxes are saved apart as `unredactTracks` only
  // so Edit mode can show them again: the tracks they turn off are already left out of redactTrackIds.
  const redactCustomTracks = useMemo(
    () => customTracks.filter((track) => track.kind === "redact").map(({ kind: _kind, ...track }) => track),
    [customTracks],
  );
  const unredactCustomTracks = useMemo(
    () => customTracks.filter((track) => track.kind === "unredact").map(({ kind: _kind, ...track }) => track),
    [customTracks],
  );

  // How many detected frames each track has, for "Turn off short tracks".
  const frameCounts = useMemo(() => trackFrameCounts(frameBoxes ?? new Map()), [frameBoxes]);

  // The redacted tracks each bulk button would turn off, so its label can say how many before it is pressed.
  const shortTrackIds = useMemo(
    () => new Set([...effectiveRedactIds].filter((id) => (frameCounts.get(id) ?? 0) <= shortFrames)),
    [effectiveRedactIds, frameCounts, shortFrames],
  );

  const redactIndices = useMemo(() => {
    const indices = new Set<number>();
    detections.forEach((d, idx) => {
      if (typeof d.trackId === "number" && effectiveRedactIds.has(d.trackId)) {
        indices.add(idx);
      }
    });
    return indices;
  }, [detections, effectiveRedactIds]);

  // Edit mode lists only the tracks whose boxes are on the current frame, because a video can have a thousand tracks.
  const activeFrameBoxes = useMemo(
    () => (isEditing ? (frameBoxes?.get(currentFrame) ?? NO_FRAME_BOXES) : NO_FRAME_BOXES),
    [isEditing, frameBoxes, currentFrame],
  );

  // Indices into `detections` for the tracks on this frame, so the list can hide every other row.
  const visibleTrackIndices = useMemo(() => {
    const indices = new Set<number>();
    for (const entry of activeFrameBoxes) {
      const index = trackIndexById.get(entry.trackId);
      if (index !== undefined) indices.add(index);
    }
    return indices;
  }, [activeFrameBoxes, trackIndexById]);

  const currentMs = msAtFrame(currentFrame, fps);

  // Redacted tracks an Unredact box seems to hold but does not turn off, with why and the first frame that shows it:
  // those living mostly inside a box, plus any sitting fully inside one on this frame. The rule looks at a track's
  // whole life, which the frame on screen does not show, so the list and the video say it instead.
  const unredactMisses = useMemo(() => {
    const misses = new Map<number, { text: string; frame: number }>();
    if (!frameBoxes) return misses;
    customTracks.forEach((track, index) => {
      if (track.kind !== "unredact") return;
      const area = customTrackBoxAt(track, currentMs);
      const onThisFrame = activeFrameBoxes
        .filter(({ box }) => area && box[0] >= area[0] && box[1] >= area[1] && box[2] <= area[2] && box[3] <= area[3])
        .map(({ trackId }) => trackId);
      for (const trackId of new Set([...nearMissByBox[index], ...onThisFrame])) {
        if (misses.has(trackId) || unredactByBox[index].has(trackId) || !effectiveRedactIds.has(trackId)) continue;
        const miss = unredactMiss(frameBoxes, track, fps, trackId);
        if (!miss) continue;
        const text =
          miss.reason === "time"
            ? `Still redacted: also seen before or after Unredact #${index + 1}'s time.`
            : `Still redacted: sticks out of Unredact #${index + 1} on some frames.`;
        misses.set(trackId, { text, frame: miss.frame });
      }
    });
    return misses;
  }, [activeFrameBoxes, customTracks, nearMissByBox, unredactByBox, effectiveRedactIds, frameBoxes, fps, currentMs]);

  // The same, per list index, for the rows' notes.
  const missNotes = useMemo(() => {
    const notes = new Map<number, string>();
    for (const [trackId, miss] of unredactMisses) {
      const index = trackIndexById.get(trackId);
      if (index !== undefined) notes.set(index, miss.text);
    }
    return notes;
  }, [unredactMisses, trackIndexById]);

  /** The job's track boxes file, fetched once per job and shared by Edit mode and track jumps. */
  const loadTrackFile = useCallback((): Promise<TrackBoxesFile> => {
    if (trackFileRef.current?.jobId !== job.id) {
      const file = getJobTrackBoxes(job.id);
      trackFileRef.current = { jobId: job.id, file };
      // A failed fetch is not kept, so the next jump or Edit retries it.
      file.catch(() => {
        if (trackFileRef.current?.file === file) trackFileRef.current = null;
      });
    }
    return trackFileRef.current.file;
  }, [job.id]);

  const handleStartEdit = async () => {
    if (!canEdit || !detectionsReady || isLoadingTracks || editRunning) return;
    setIsLoadingTracks(true);
    try {
      const file = await loadTrackFile();
      const index = indexTrackBoxesByFrame(file);
      setFrameBoxes(index);
      setFps(file.fps);
      setRedactTrackIds(new Set(initialRedactTrackIds));
      // A track still redacted under a saved Unredact box was turned back on by the user last time.
      const underSavedBoxes = new Set(
        initialUnredactTracks.flatMap((track) => [...tracksInsideDrawnTrack(index, track, file.fps)]),
      );
      setForcedOnIds(new Set([...initialRedactTrackIds].filter((id) => underSavedBoxes.has(id))));
      setEditStyle(initialDefaults.style);
      setEditStrength(initialDefaults.strength);
      setEditPadding(initialDefaults.padding);
      resetCustomTracks(initialCustomTracks, initialUnredactTracks);
      setDrawKind("redact");
      setShortOffIds(null);
      setBulkMessage(null);
      onBeforeStartEdit?.();
      setCurrentFrame(frameAtTime(videoRef.current?.currentTime ?? 0, file.fps));
      switchSource(true);
      setIsEditing(true);
    } catch (err) {
      const message = err instanceof Error ? err.message : "Failed to load track boxes";
      onError?.(message);
    } finally {
      setIsLoadingTracks(false);
    }
  };

  const handleCancel = () => {
    setIsEditing(false);
    switchSource(false);
    setFrameBoxes(null);
    setForcedOnIds(new Set());
    setDrawKind("redact");
    setShortOffIds(null);
    setBulkMessage(null);
    resetCustomTracks(initialCustomTracks, initialUnredactTracks);
  };

  const hasChanges = useMemo(() => {
    if (editStyle !== initialDefaults.style) return true;
    if (editStyle !== "blackout" && editStrength !== initialDefaults.strength) return true;
    if (Math.abs(editPadding - initialDefaults.padding) > 0.001) return true;
    if (effectiveRedactIds.size !== initialRedactTrackIds.size) return true;
    for (const id of initialRedactTrackIds) {
      if (!effectiveRedactIds.has(id)) return true;
    }
    if (JSON.stringify(redactCustomTracks) !== JSON.stringify(initialCustomTracks)) return true;
    if (JSON.stringify(unredactCustomTracks) !== JSON.stringify(initialUnredactTracks)) return true;
    return false;
  }, [
    editStyle,
    editStrength,
    editPadding,
    effectiveRedactIds,
    initialDefaults,
    initialRedactTrackIds,
    redactCustomTracks,
    initialCustomTracks,
    unredactCustomTracks,
    initialUnredactTracks,
  ]);

  const toggleTrackId = (trackId: number) => {
    setBulkMessage(null);
    setRedactTrackIds((prev) => {
      const next = new Set(prev);
      if (next.has(trackId)) {
        next.delete(trackId);
      } else {
        next.add(trackId);
      }
      return next;
    });
  };

  /**
   * One bulk toggle: when `offIds` is null, turns off the redacted tracks in `ids` and remembers them; otherwise
   * turns exactly the remembered tracks back on, leaving every other edit as it is.
   */
  const toggleBulk = (ids: Set<number>, offIds: Set<number> | null, setOffIds: (next: Set<number> | null) => void) => {
    if (offIds) {
      setRedactTrackIds((prev) => new Set([...prev, ...offIds]));
      setOffIds(null);
      return;
    }
    const changed = new Set([...ids].filter((id) => effectiveRedactIds.has(id)));
    if (changed.size === 0) return;
    setRedactTrackIds((prev) => new Set([...prev].filter((id) => !changed.has(id))));
    setOffIds(changed);
  };

  /**
   * Toggles a track from its box or list row. A track under an Unredact box is turned back on (or off again) by itself,
   * overriding the box for that track only: the user looked and decided.
   */
  const toggleUnlessUnredacted = (trackId: number) => {
    if (unredactTrackIds.has(trackId)) {
      setBulkMessage(null);
      setRedactTrackIds((prev) => new Set([...prev, trackId]));
      setForcedOnIds((prev) => {
        const next = new Set(prev);
        if (next.has(trackId)) next.delete(trackId);
        else next.add(trackId);
        return next;
      });
      return;
    }
    toggleTrackId(trackId);
    // After the toggle, which clears the message: say why the Unredact box around it did not turn it off.
    const miss = unredactMisses.get(trackId);
    if (miss) setBulkMessage(miss.text);
  };

  const handleToggleRedactIndex = (index: number) => {
    const trackId = detections[index]?.trackId;
    if (typeof trackId === "number") {
      toggleUnlessUnredacted(trackId);
    }
  };

  const handleApply = async () => {
    if (!hasChanges || isSubmitting) return;
    setIsSubmitting(true);
    try {
      const res = await editVideoJob(job.id, {
        redactTrackIds: Array.from(effectiveRedactIds).sort((a, b) => a - b),
        customTracks: redactCustomTracks,
        unredactTracks: unredactCustomTracks,
        style: editStyle,
        strength: editStyle !== "blackout" ? editStrength : undefined,
        padding: editPadding,
      });
      setIsEditing(false);
      setFrameBoxes(null);
      setForcedOnIds(new Set());
      setDrawKind("redact");
      setShortOffIds(null);
      setBulkMessage(null);
      switchSource(false);
      onSelectJob?.(res.job.id);
      await onRefresh?.();
    } catch (err) {
      const message = err instanceof Error ? err.message : "Failed to apply video edits";
      onError?.(message);
    } finally {
      setIsSubmitting(false);
    }
  };

  return {
    isLoadingTracks,
    isSubmitting,
    currentMs,
    redactTrackIds,
    forcedOnIds,
    editStyle,
    setEditStyle,
    editStrength,
    setEditStrength,
    editPadding,
    setEditPadding,
    drawKind,
    setDrawKind,
    shortFrames,
    setShortFrames,
    shortOffIds,
    setShortOffIds,
    bulkMessage,
    setBulkMessage,
    customTracksApi,
    trackIndexById,
    unredactByBox,
    effectiveRedactIds,
    shortTrackIds,
    redactIndices,
    activeFrameBoxes,
    visibleTrackIndices,
    unredactMisses,
    missNotes,
    hasChanges,
    loadTrackFile,
    handleStartEdit,
    handleCancel,
    handleApply,
    toggleBulk,
    toggleUnlessUnredacted,
    handleToggleRedactIndex,
  };
}
