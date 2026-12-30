/**
 * Shared pointer-drag box drawing state and handlers for the image and video redaction editors.
 */
import { useCallback, useState } from "react";
import { stageCoordsToPixelBox } from "../components/ui/ImageStage";
import { MIN_DRAWN_BOX_PX } from "../video-tracks";

export interface PointerPoint {
  x: number;
  y: number;
}

/**
 * The pointer's position relative to the target element's top-left corner, in screen pixels.
 *
 * Why the fallback to clientX / clientY: an unmeasured stage (empty rect, as in happy-dom tests) has no offset to
 * subtract, so the raw position is used.
 */
export function localPointerPosition(e: React.PointerEvent<HTMLElement>): PointerPoint {
  const rect = e.currentTarget.getBoundingClientRect();
  return {
    x: rect.width > 0 ? e.clientX - rect.left : e.clientX,
    y: rect.height > 0 ? e.clientY - rect.top : e.clientY,
  };
}

export interface UseBoxDrawDragOptions {
  naturalSize: { width: number; height: number } | null;
  minBoxPx?: number;
  onComplete: (box: [number, number, number, number]) => void;
  /** Optional override for the bounding rect used to scale pointer coordinates to natural pixels. */
  getScaleRect?: (target: HTMLDivElement) => DOMRect;
  /** Optional hook called before starting a drag; returning false skips starting a box drag. */
  onBeforeStart?: (e: React.PointerEvent<HTMLDivElement>, point: PointerPoint, rect: DOMRect) => boolean | void;
}

export interface UseBoxDrawDragResult {
  dragStart: PointerPoint | null;
  dragCurrent: PointerPoint | null;
  resetDrag: () => void;
  handlePointerDown: (e: React.PointerEvent<HTMLDivElement>) => void;
  handlePointerMove: (e: React.PointerEvent<HTMLDivElement>) => void;
  handlePointerUp: (e: React.PointerEvent<HTMLDivElement>) => void;
}

/**
 * Manages pointer-drag box drawing on a stage element and emits pixel coordinates in `naturalSize`.
 */
export function useBoxDrawDrag({
  naturalSize,
  minBoxPx = MIN_DRAWN_BOX_PX,
  onComplete,
  getScaleRect,
  onBeforeStart,
}: UseBoxDrawDragOptions): UseBoxDrawDragResult {
  const [dragStart, setDragStart] = useState<PointerPoint | null>(null);
  const [dragCurrent, setDragCurrent] = useState<PointerPoint | null>(null);

  const resetDrag = useCallback(() => {
    setDragStart(null);
    setDragCurrent(null);
  }, []);

  const handlePointerDown = useCallback(
    (e: React.PointerEvent<HTMLDivElement>) => {
      const rect = e.currentTarget.getBoundingClientRect();
      const point = {
        x: rect.width > 0 ? e.clientX - rect.left : e.clientX,
        y: rect.height > 0 ? e.clientY - rect.top : e.clientY,
      };
      if (onBeforeStart && onBeforeStart(e, point, rect) === false) {
        return;
      }
      setDragStart(point);
      setDragCurrent(point);
      e.currentTarget.setPointerCapture?.(e.pointerId);
    },
    [onBeforeStart],
  );

  const handlePointerMove = useCallback(
    (e: React.PointerEvent<HTMLDivElement>) => {
      if (!dragStart) return;
      setDragCurrent(localPointerPosition(e));
    },
    [dragStart],
  );

  const handlePointerUp = useCallback(
    (e: React.PointerEvent<HTMLDivElement>) => {
      if (!dragStart || !naturalSize) {
        setDragStart(null);
        setDragCurrent(null);
        return;
      }
      const rect = getScaleRect ? getScaleRect(e.currentTarget) : e.currentTarget.getBoundingClientRect();
      const end = localPointerPosition(e);
      const stageWidth = rect.width > 0 ? rect.width : naturalSize.width;
      const stageHeight = rect.height > 0 ? rect.height : naturalSize.height;

      const box = stageCoordsToPixelBox(dragStart, end, { width: stageWidth, height: stageHeight }, naturalSize);
      if (box[2] - box[0] >= minBoxPx && box[3] - box[1] >= minBoxPx) {
        onComplete(box);
      }
      setDragStart(null);
      setDragCurrent(null);
    },
    [dragStart, getScaleRect, minBoxPx, naturalSize, onComplete],
  );

  return {
    dragStart,
    dragCurrent,
    resetDrag,
    handlePointerDown,
    handlePointerMove,
    handlePointerUp,
  };
}
