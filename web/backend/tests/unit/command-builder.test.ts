import { describe, expect, it } from "vitest";
import {
  buildImageRedactCommand,
  collectJobResultArtifactKeys,
  readSummaryKey,
  resolveOutputExtension,
  videoTracksKey,
} from "../../src/domain";
import { parseBatchConfig } from "../../src/dto";

describe("Command Builder and Extension Mapping (§2A & §5)", () => {
  it("resolves output extension from original input format", () => {
    expect(resolveOutputExtension("original", "photo.jpg")).toBe("jpg");
    expect(resolveOutputExtension("original", "photo.jpeg")).toBe("jpg");
    expect(resolveOutputExtension("original", "PHOTO.JPEG")).toBe("jpg");
    expect(resolveOutputExtension("original", "photo.png")).toBe("png");
    expect(resolveOutputExtension("original", "photo.webp")).toBe("webp");
    expect(resolveOutputExtension("original", "noext")).toBe("noext");
  });

  it("resolves output extension from explicit format setting", () => {
    expect(resolveOutputExtension("jpg", "photo.png")).toBe("jpg");
    expect(resolveOutputExtension("jpeg", "photo.png")).toBe("jpg");
    expect(resolveOutputExtension("png", "photo.jpg")).toBe("png");
    expect(resolveOutputExtension("webp", "photo.jpg")).toBe("webp");
  });

  it("always resolves videos to mp4, whatever the output format", () => {
    for (const format of ["original", "jpg", "jpeg", "png", "webp"] as const) {
      expect(resolveOutputExtension(format, "clip.mp4")).toBe("mp4");
    }
    expect(resolveOutputExtension("jpg", "CLIP.MP4")).toBe("mp4");
  });

  it("builds exact §2A command without whitelist", () => {
    const config = parseBatchConfig({
      style: "pixelate",
      padding: 0.1,
      quality: "high",
    });

    const command = buildImageRedactCommand({
      jobId: "job-123",
      batchId: "batch-456",
      inputKey: "batch-456/job-123/input.jpg",
      outputKey: "batch-456/job-123/result.jpg",
      config,
    });

    expect(command).toEqual({
      jobId: "job-123",
      batchId: "batch-456",
      type: "image-redact",
      input: { bucket: "uploads", key: "batch-456/job-123/input.jpg" },
      output: { bucket: "results", key: "batch-456/job-123/result.jpg" },
      params: {
        redaction: {
          targets: ["face", "plate"],
          style: "pixelate",
          strength: 8,
          padding: 0.1,
        },
        output: { quality: "high" },
        confidenceThresholds: { face: 0.17, plate: 0.11 },
        detection: { mode: "fast" },
        reviewThreshold: 0.25,
      },
    });
  });

  it("builds exact §2A command with whitelist reference faces", () => {
    const config = parseBatchConfig({
      targets: ["face"],
      style: "blur",
      strength: 30,
      padding: 0.2,
      quality: "max",
      similarityThreshold: 0.75,
    });

    const command = buildImageRedactCommand({
      jobId: "job-789",
      batchId: "batch-456",
      inputKey: "batch-456/job-789/input.png",
      outputKey: "batch-456/job-789/result.png",
      config,
      whitelistKeys: ["batch-456/whitelist/face-1.jpg", "batch-456/whitelist/face-2.png"],
    });

    expect(command).toEqual({
      jobId: "job-789",
      batchId: "batch-456",
      type: "image-redact",
      input: { bucket: "uploads", key: "batch-456/job-789/input.png" },
      output: { bucket: "results", key: "batch-456/job-789/result.png" },
      params: {
        redaction: {
          targets: ["face"],
          style: "blur",
          strength: 30,
          padding: 0.2,
        },
        output: { quality: "max" },
        confidenceThresholds: { face: 0.17, plate: 0.11 },
        detection: { mode: "fast" },
        reviewThreshold: 0.25,
        whitelist: {
          faces: [
            { bucket: "uploads", key: "batch-456/whitelist/face-1.jpg" },
            { bucket: "uploads", key: "batch-456/whitelist/face-2.png" },
          ],
          similarityThreshold: 0.75,
        },
      },
    });
  });

  it("supports blackout style without strength parameter", () => {
    const config = parseBatchConfig({ style: "blackout" });
    const command = buildImageRedactCommand({
      jobId: "job-001",
      batchId: "batch-001",
      inputKey: "input.jpg",
      outputKey: "result.jpg",
      config,
    });

    expect(command.params.redaction.style).toBe("blackout");
    expect(command.params.redaction.strength).toBeUndefined();
  });

  it("builds command with custom per-class confidence thresholds", () => {
    const config = parseBatchConfig({
      faceConfidenceThreshold: 0.25,
      plateConfidenceThreshold: 0.15,
      reviewThreshold: 0.4,
    });
    const command = buildImageRedactCommand({
      jobId: "job-custom",
      batchId: "batch-custom",
      inputKey: "input.jpg",
      outputKey: "result.jpg",
      config,
    });
    expect(command.params.confidenceThresholds).toEqual({ face: 0.25, plate: 0.15 });
    expect(command.params.reviewThreshold).toBe(0.4);
  });

  it("serializes detection mode and applies its default thresholds", () => {
    const config = parseBatchConfig({ detectionMode: "max_privacy" });
    const command = buildImageRedactCommand({
      jobId: "job-mode",
      batchId: "batch-mode",
      inputKey: "input.jpg",
      outputKey: "result.jpg",
      config,
    });

    expect(command.params.detection).toEqual({ mode: "max_privacy" });
    expect(command.params.confidenceThresholds).toEqual({ face: 0.08, plate: 0.05 });
  });
});

describe("Canonical summary key and artifact key helpers", () => {
  it("readSummaryKey rejects null, arrays, non-objects, non-strings, and empty strings", () => {
    expect(readSummaryKey(null, "tracksKey")).toBeNull();
    expect(readSummaryKey(undefined, "tracksKey")).toBeNull();
    expect(readSummaryKey(["tracksKey"], "0")).toBeNull();
    expect(readSummaryKey("not-an-object", "tracksKey")).toBeNull();
    expect(readSummaryKey({ tracksKey: "" }, "tracksKey")).toBeNull();
    expect(readSummaryKey({ tracksKey: 123 }, "tracksKey")).toBeNull();
    expect(readSummaryKey({ tracksKey: "b/j/tracks.json.gz" }, "tracksKey")).toBe("b/j/tracks.json.gz");
  });

  it("videoTracksKey delegates to readSummaryKey for tracksKey", () => {
    expect(videoTracksKey({ tracksKey: "b/j/tracks.json.gz" })).toBe("b/j/tracks.json.gz");
    expect(videoTracksKey({ sourceKey: "b/j/source.mp4" })).toBeNull();
    expect(videoTracksKey(null)).toBeNull();
  });

  it("collectJobResultArtifactKeys deduplicates keys and includes sibling sidecars for .mp4 outputs", () => {
    expect(
      collectJobResultArtifactKeys({
        outputKey: "batch/job/result.MP4",
        resultSummary: null,
      }),
    ).toEqual([
      "batch/job/result.MP4",
      "batch/job/proxy.mp4",
      "batch/job/original-proxy.mp4",
      "batch/job/tracks.json.gz",
      "batch/job/source.mp4",
    ]);

    expect(
      collectJobResultArtifactKeys({
        outputKey: "batch/job-2/result.mp4",
        resultSummary: {
          tracksKey: "batch/job-1/tracks.json.gz",
          sourceKey: "batch/job-1/source.mp4",
          proxyKey: "batch/job-2/proxy.mp4",
          originalProxyKey: "batch/job-1/original-proxy.mp4",
        },
      }),
    ).toEqual([
      "batch/job-2/result.mp4",
      "batch/job-2/proxy.mp4",
      "batch/job-1/tracks.json.gz",
      "batch/job-1/source.mp4",
      "batch/job-1/original-proxy.mp4",
      "batch/job-2/original-proxy.mp4",
      "batch/job-2/tracks.json.gz",
      "batch/job-2/source.mp4",
    ]);

    expect(
      collectJobResultArtifactKeys({
        outputKey: "batch/job/result.jpg",
        resultSummary: null,
      }),
    ).toEqual(["batch/job/result.jpg"]);

    expect(
      collectJobResultArtifactKeys({
        outputKey: "flat.mp4",
        resultSummary: null,
      }),
    ).toEqual(["flat.mp4"]);
  });

  it("collectJobResultArtifactKeys with includeShared: false keeps job-owned proxy.mp4 and excludes shared lineage keys", () => {
    expect(
      collectJobResultArtifactKeys(
        {
          outputKey: "batch/edit-job/result.mp4",
          resultSummary: {
            tracksKey: "batch/orig-job/tracks.json.gz",
            sourceKey: "batch/orig-job/source.mp4",
            originalProxyKey: "batch/orig-job/original-proxy.mp4",
          },
        },
        { includeShared: false },
      ),
    ).toEqual(["batch/edit-job/result.mp4", "batch/edit-job/proxy.mp4"]);
  });
});
