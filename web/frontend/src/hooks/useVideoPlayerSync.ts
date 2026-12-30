/**
 * Video player lifecycle, sticky presigned URL recovery, original/redacted source swapping,
 * frame synchronization (requestVideoFrameCallback), and Edit-mode keyboard shortcuts.
 */
import { useCallback, useEffect, useRef, useState } from "react";
import { usePresignedUrl } from "./usePresignedUrl";
import { useStickyUrl } from "./useStickyUrl";
import { frameAtTime, PlayerKeyAction, playerKeyAction, seekTargetSeconds } from "../video-tracks";

export interface UseVideoPlayerSyncOptions {
  jobId: string;
  completed: boolean;
  isEditing: boolean;
  fps: number;
  onDeselect: () => void;
  onNextFlagged: () => void;
}

export function useVideoPlayerSync({
  jobId,
  completed,
  isEditing,
  fps,
  onDeselect,
  onNextFlagged,
}: UseVideoPlayerSyncOptions) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const resumeAt = useRef<{ time: number; playing: boolean } | null>(null);
  const onDeselectRef = useRef(onDeselect);
  const onNextFlaggedRef = useRef(onNextFlagged);
  onDeselectRef.current = onDeselect;
  onNextFlaggedRef.current = onNextFlagged;

  const [isPlaying, setIsPlaying] = useState(false);
  // One player shows either the redacted result or the original. Switching swaps the source of the same element and
  // puts it back at the same moment (and play state), so both versions stay in sync and a flagged track's time span
  // can be compared against the original.
  const [showOriginal, setShowOriginal] = useState(false);
  const [currentFrame, setCurrentFrame] = useState(0);

  /**
   * Keeps `videoRef` and stops the download of a <video> that leaves the page. Why: a removed <video> keeps its
   * connection to storage open until it is garbage-collected (browsers allow only 6 per host), and an open read keeps
   * MinIO from deleting the file.
   */
  const attachVideo = useCallback((element: HTMLVideoElement | null) => {
    const previous = videoRef.current;
    videoRef.current = element;
    if (!previous || previous === element) return;
    // Checked after the current render: React's dev checks detach and re-attach the same element without removing it,
    // and stripping its source then left a black player with no URL. Only an element that really left the page stops.
    queueMicrotask(() => {
      if (previous.isConnected) return;
      previous.pause?.();
      previous.removeAttribute("src");
      previous.load?.();
    });
  }, []);

  const resultPath = completed ? `/api/jobs/${jobId}/result-url?proxy=1` : null;
  const originalPath = completed && showOriginal ? `/api/jobs/${jobId}/original-url?proxy=1` : null;
  const result = usePresignedUrl(resultPath);
  const original = usePresignedUrl(originalPath);
  const shownPath = showOriginal ? originalPath : resultPath;
  const { url: latestUrl, forPath, loading, error } = showOriginal ? original : result;
  // Right after another video is picked, the hook still holds the previous file's URL; only a URL signed for the file
  // on screen may reach the player. The viewer is not remounted per job, so the sticky key is that file's path: only
  // refreshed signatures of the same file are ignored.
  const url = forPath === shownPath ? latestUrl : null;
  const { src: videoSrc, renew: renewVideoSrc } = useStickyUrl(url, shownPath ?? "");

  useEffect(() => {
    setCurrentFrame(0);
    setShowOriginal(false);
    // A position saved for the previous video must not move the next one.
    resumeAt.current = null;
  }, [jobId]);

  const switchSource = useCallback(
    (nextOriginal: boolean) => {
      if (nextOriginal !== showOriginal) {
        const video = videoRef.current;
        if (video) resumeAt.current = { time: video.currentTime, playing: !video.paused };
        setShowOriginal(nextOriginal);
      }
    },
    [showOriginal],
  );

  const toggleOriginal = useCallback(() => {
    switchSource(!showOriginal);
  }, [showOriginal, switchSource]);

  const restorePosition = useCallback(() => {
    const video = videoRef.current;
    const saved = resumeAt.current;
    if (!video || !saved) return;
    resumeAt.current = null;
    video.currentTime = saved.time;
    if (saved.playing) void video.play?.();
  }, []);

  const seekPaused = useCallback(
    (video: HTMLVideoElement, targetSeconds: number) => {
      if (video.readyState < 1 || (videoSrc && video.currentSrc !== videoSrc)) {
        resumeAt.current = { time: targetSeconds, playing: false };
      }
      video.currentTime = targetSeconds;
    },
    [videoSrc],
  );

  /**
   * Recovers from an expired signed URL without losing the viewer's place: remember the time and play state, ask the
   * sticky URL hook for a fresh URL, and let `restorePosition` put playback back when the new source is ready.
   */
  const handleVideoError = useCallback(() => {
    const video = videoRef.current;
    if (!video) return;
    // Saved either way: the new URL may only arrive after this (renewVideoSrc then waits for it), and the reload it
    // triggers must still come back to this moment.
    resumeAt.current = { time: video.currentTime, playing: !video.paused };
    renewVideoSrc();
  }, [renewVideoSrc]);

  // Keep `currentFrame` synchronized with the presented video frame while Edit mode is active.
  useEffect(() => {
    if (!isEditing) return;
    const video = videoRef.current;
    if (!video) return;

    const updateFromTime = () => {
      setCurrentFrame(frameAtTime(video.currentTime, fps));
    };
    updateFromTime();

    video.addEventListener("seeked", updateFromTime);
    video.addEventListener("timeupdate", updateFromTime);

    let callbackId: number | null = null;
    let cancelled = false;
    const hasRvfc = typeof video.requestVideoFrameCallback === "function";

    const onFrame = (_now: number, metadata: VideoFrameCallbackMetadata) => {
      if (cancelled) return;
      setCurrentFrame(frameAtTime(metadata.mediaTime, fps));
      callbackId = video.requestVideoFrameCallback(onFrame);
    };

    if (hasRvfc) {
      callbackId = video.requestVideoFrameCallback(onFrame);
    }

    return () => {
      cancelled = true;
      video.removeEventListener("seeked", updateFromTime);
      video.removeEventListener("timeupdate", updateFromTime);
      if (hasRvfc && callbackId !== null && typeof video.cancelVideoFrameCallback === "function") {
        video.cancelVideoFrameCallback(callbackId);
      }
    };
  }, [isEditing, fps, videoSrc]);

  // One place that carries out a player action, for the keys and for the Edit-mode player bar's buttons.
  const runPlayerAction = useCallback(
    (action: PlayerKeyAction) => {
      if (action.kind === "deselect") {
        onDeselectRef.current();
        return;
      }
      if (action.kind === "next-flagged") {
        onNextFlaggedRef.current();
        return;
      }
      const video = videoRef.current;
      if (!video) return;
      if (action.kind === "toggle-play") {
        video.paused ? void video.play?.() : video.pause?.();
        return;
      }
      if (action.kind === "frame") {
        video.pause?.();
      }
      video.currentTime = seekTargetSeconds(video.currentTime, action, fps, video.duration);
    },
    [fps],
  );

  /**
   * Edit-mode keys: Escape deselects, `,`/`.` step frames, the arrows seek, and Space toggles playback.
   *
   * Why one listener and why the guards: the shortcuts only apply while editing, and the skip rules leave keys
   * alone for a focused control (sliders, checkboxes, box toggles) that uses Space or the arrows itself, plus
   * modifier chords the browser or OS owns. `preventDefault` keeps the native video controls and page scrolling
   * from acting on a handled key too.
   */
  useEffect(() => {
    if (!isEditing) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.ctrlKey || event.metaKey || event.altKey) return;
      // Fields and sliders use every one of these keys themselves, so none of them reach the player there. Buttons,
      // checkboxes and the boxes on the video use only Space (to press or toggle), so the frame and seek keys still
      // work while one of them has focus.
      const target = event.target as Element | null;
      if (target?.closest?.("input, textarea, select, [contenteditable='true']")) return;
      if (event.key === " " && target?.closest?.("button, [role='checkbox'], [role='button']")) return;

      const action = playerKeyAction(event.key);
      if (!action) return;
      if (action.kind !== "deselect") event.preventDefault();
      runPlayerAction(action);
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [isEditing, runPlayerAction]);

  return {
    videoRef,
    attachVideo,
    isPlaying,
    setIsPlaying,
    showOriginal,
    loading,
    error,
    videoSrc,
    currentFrame,
    setCurrentFrame,
    switchSource,
    toggleOriginal,
    restorePosition,
    seekPaused,
    handleVideoError,
    runPlayerAction,
  };
}
