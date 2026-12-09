// Tests for the note guide: the melody's notes on the TV and each mic's pitch.

import { createRequire } from "node:module";
import { beforeEach, describe, expect, it, vi } from "vitest";

const require = createRequire(import.meta.url);

const loadGuide = () => {
  globalThis.PikaraokeConfig = { notesUrl: "/api/notes" };
  const path = require.resolve("../../pikaraoke/static/js/note-guide.js");
  delete require.cache[path];
  return require(path);
};

// [start, length, pitch]: three notes, then a gap, then one more.
const NOTES = [
  [10, 0.5, 60],
  [10.5, 0.5, 62],
  [11, 1, 64],
  [14, 1, 67],
];

describe("finding notes", () => {
  const { guideNoteAt } = loadGuide();

  it("finds the note sounding at a time", () => {
    expect(guideNoteAt(NOTES, 10.2)).toBe(0);
    expect(guideNoteAt(NOTES, 10.5)).toBe(1);
    expect(guideNoteAt(NOTES, 11.9)).toBe(2);
  });

  it("finds none in a gap, before the first or after the last", () => {
    expect(guideNoteAt(NOTES, 13)).toBe(-1);
    expect(guideNoteAt(NOTES, 2)).toBe(-1);
    expect(guideNoteAt(NOTES, 20)).toBe(-1);
    expect(guideNoteAt([], 10)).toBe(-1);
  });
});

describe("placing a sung note", () => {
  const { guideFold, guideRange } = loadGuide();

  it("folds a note sung an octave off onto the target", () => {
    expect(guideFold(48.3, 60)).toBeCloseTo(60.3);
    expect(guideFold(73, 60)).toBe(61);
    expect(guideFold(55, 60)).toBe(55);
  });

  it("spans the song's range with a margin, or a voice's range without a chart", () => {
    expect(guideRange(NOTES)).toEqual({ low: 58, high: 69 });
    expect(guideRange([])).toEqual({ low: 52, high: 76 });
  });

  it("leaves a stray note out of the range rather than squash the rest", () => {
    const melody = Array.from({ length: 60 }, (_, i) => [i, 0.5, 60 + (i % 5)]);
    melody.push([61, 0.5, 90]);
    expect(guideRange(melody)).toEqual({ low: 58, high: 66 });
  });
});

describe("drawing a mic's pitch", () => {
  const { guideTrailSegments, guideHitSpans } = loadGuide();

  it("bridges a short silence but breaks the line at a breath", () => {
    const trail = [[1.0, 60], [1.02, 60], [1.04, null], [1.1, 60], [1.6, 62], [1.62, 62]];
    const segments = guideTrailSegments(trail, 0, 2);
    expect(segments.map((s) => s.map(([t]) => t))).toEqual([[1.0, 1.02, 1.1], [1.6, 1.62]]);
  });

  it("smooths over a single wrong frame", () => {
    const trail = [[1.0, 60], [1.02, 72], [1.04, 60.2], [1.06, 60.1]];
    const [points] = guideTrailSegments(trail, 0, 2);
    expect(points[1][1]).toBe(60.2);
  });

  it("keeps only what is on screen", () => {
    const trail = [[0.5, 60], [1.5, 61], [3, 62]];
    expect(guideTrailSegments(trail, 1, 2)).toEqual([[[1.5, 61]]]);
  });

  it("finds the pitch at a moment, bridging a short silence", () => {
    const { guidePitchAt } = loadGuide();
    const trail = [[1.0, 60], [1.02, 62], [1.04, null], [1.1, 64], [1.6, 67]];
    expect(guidePitchAt(trail, 1.01)).toBeCloseTo(61);
    expect(guidePitchAt(trail, 1.07)).toBeCloseTo(63.25);
    expect(guidePitchAt(trail, 1.13)).toBe(64);
    expect(guidePitchAt(trail, 1.35)).toBeNull();
    expect(guidePitchAt([], 1)).toBeNull();
  });

  it("draws far enough behind now for late frames to have arrived", () => {
    const { guideLagFor } = loadGuide();
    const delays = Array.from({ length: 20 }, (_, i) => 0.05 + (i % 10) * 0.01);
    expect(guideLagFor(delays)).toBeCloseTo(0.14 + 0.03);
    expect(guideLagFor([])).toBeCloseTo(0.03);
    expect(guideLagFor([5])).toBe(1);
  });

  it("fills a bar's hits as stretches", () => {
    expect(guideHitSpans([1.04, 1.0, 1.02, 1.5])).toEqual([[1.0, 1.04], [1.5, 1.5]]);
    expect(guideHitSpans([])).toEqual([]);
  });
});

describe("the lyrics wipe", () => {
  const { guideLineProgress } = loadGuide();

  it("follows the notes sung in the line", () => {
    expect(guideLineProgress(NOTES, 10, 13, 9.9)).toBe(0);
    expect(guideLineProgress(NOTES, 10, 13, 10.25)).toBeCloseTo(0.5 / 3);
    expect(guideLineProgress(NOTES, 10, 13, 11.5)).toBeCloseTo(2.5 / 3);
    expect(guideLineProgress(NOTES, 10, 13, 12.5)).toBe(1);
  });

  it("has nothing to go by in a line without notes", () => {
    expect(guideLineProgress(NOTES, 12.5, 13.5, 13)).toBeNull();
    expect(guideLineProgress([], 10, 13, 11)).toBeNull();
  });
});

describe("the guide", () => {
  let NoteGuide;
  const playing = (extra = {}) => ({
    now_playing_url: "/stream/song",
    now_playing_chart: "found",
    note_guide: true,
    now_playing_lyrics: { offset: 2 },
    now_playing_transpose: 0,
    ...extra,
  });

  beforeEach(async () => {
    globalThis.fetch = vi.fn(async () => ({ ok: true, json: async () => NOTES }));
    ({ NoteGuide } = loadGuide());
    NoteGuide.update(playing());
    await vi.waitFor(() => expect(NoteGuide.lineProgress(12, 15, 12.6)).not.toBeNull());
  });

  it("fetches the chart and places it by the lyrics offset", () => {
    expect(globalThis.fetch).toHaveBeenCalledWith("/api/notes");
    // The first note, at 10 in the recording, sounds at 12 in the video.
    expect(NoteGuide.lineProgress(12, 15, 12.25)).toBeCloseTo(0.5 / 3);
  });

  it("shows while on with a chart, and not when turned off", () => {
    expect(NoteGuide.visible(12)).toBe(true);
    NoteGuide.update(playing({ note_guide: false }));
    expect(NoteGuide.visible(12)).toBe(false);
  });

  it("without a chart, shows only while someone sings", () => {
    window.requestAnimationFrame = () => {};
    NoteGuide.start(document.createElement("canvas"), () => 5.02);
    NoteGuide.update(playing({ now_playing_url: "/stream/other", now_playing_chart: "missing" }));
    expect(NoteGuide.visible(5)).toBe(false);
    NoteGuide.onPitch({ mic: 1, frames: [[5, 60.1], [5.02, null]] });
    expect(NoteGuide.visible(5.5)).toBe(true);
    expect(NoteGuide.visible(10)).toBe(false);
  });

  it("keeps each pitch frame at the time it was sung, however late it arrives", async () => {
    window.requestAnimationFrame = () => {};
    // The frame was sung at 12.25 but reaches the TV at 12.6.
    NoteGuide.start(document.createElement("canvas"), () => 12.6);
    NoteGuide.onPitch({ mic: 1, frames: [[12.25, 60]] });
    NoteGuide.update(playing({ now_playing_url: "/stream/other", now_playing_chart: "missing" }));
    NoteGuide.onPitch({ mic: 1, frames: [[12.25, 60]] });
    expect(NoteGuide.visible(12.25 + 2.9)).toBe(true);
    expect(NoteGuide.visible(12.25 + 3.1)).toBe(false);
  });

  it("forgets the chart when the song changes", () => {
    NoteGuide.update(playing({ now_playing_url: "/stream/other", now_playing_chart: null }));
    expect(NoteGuide.lineProgress(12, 15, 12.6)).toBeNull();
  });
});

describe("a chart made again", () => {
  it("is fetched again once it is found", async () => {
    const { NoteGuide } = loadGuide();
    globalThis.fetch = vi.fn(async () => ({ ok: true, json: async () => NOTES }));
    const playing = (chart) => ({ now_playing_url: "/stream/1", now_playing_chart: chart });

    NoteGuide.update(playing("found"));
    NoteGuide.update(playing("found"));
    expect(fetch).toHaveBeenCalledTimes(1);
    NoteGuide.update(playing("making"));
    NoteGuide.update(playing("found"));
    expect(fetch).toHaveBeenCalledTimes(2);
  });
});
