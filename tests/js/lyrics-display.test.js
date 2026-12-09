// Tests for the lyrics on the TV: which lines show, and the sweep over them.

import { createRequire } from "node:module";
import { beforeEach, describe, expect, it, vi } from "vitest";

const require = createRequire(import.meta.url);

const load = () => {
  const path = require.resolve("../../pikaraoke/static/js/lyrics-display.js");
  delete require.cache[path];
  return require(path);
};

const { lyricsLayout, lyricsRows, lyricsKnots, lyricsUnits, lyricsInterpolate, lyricsSweep } = load();

// Timed by line only; the empty line starts a break.
const LINES = [
  { t: 10, text: "first line" },
  { t: 14, text: "second line" },
  { t: 18, text: "third line" },
  { t: 22, text: "" },
  { t: 40, text: "after break" },
  { t: 44, text: "last line" },
];

describe("which lines show", () => {
  const lines = lyricsLayout(LINES);
  const at = (time) => lyricsRows(lines, time).map((i) => (i === null ? null : lines[i].text));

  it("shows the line being sung above the next", () => {
    expect(at(11)).toEqual(["first line", "second line"]);
  });

  it("puts the line after next in the row of the line just sung", () => {
    expect(at(15)).toEqual(["third line", "second line"]);
  });

  it("starts a line a beat early", () => {
    expect(at(13.8)).toEqual(["third line", "second line"]);
  });

  it("clears in a break, then brings both coming lines up from the top", () => {
    expect(at(19)).toEqual(["third line", null]);
    expect(at(25)).toEqual([null, null]);
    expect(at(37)).toEqual(["after break", "last line"]);
  });

  it("clears after the last line", () => {
    expect(at(80)).toEqual([null, null]);
  });

  it("finishes a line that runs into the next before replacing it", () => {
    const overlapping = lyricsLayout([
      { t: 1, end: 4, text: "a", words: [[1, 4, "a"]] },
      { t: 3, end: 6, text: "b", words: [[3, 6, "b"]] },
      { t: 6, end: 8, text: "c", words: [[6, 8, "c"]] },
    ]);
    expect(lyricsRows(overlapping, 3.5)).toEqual([0, 1]);
    expect(lyricsRows(overlapping, 4.5)).toEqual([2, 1]);
  });

  it("finds breaks by the words' ends when there are some", () => {
    const timed = lyricsLayout([
      { t: 1, end: 3, text: "a", words: [[1, 3, "a"]] },
      { t: 30, end: 32, text: "b", words: [[30, 32, "b"]] },
    ]);
    expect(lyricsRows(timed, 2)).toEqual([0, null]);
    expect(lyricsRows(timed, 10)).toEqual([null, null]);
    expect(lyricsRows(timed, 28)).toEqual([1, null]);
  });

  it("shows nothing for a song with no lines", () => {
    expect(lyricsRows(lyricsLayout([]), 5)).toEqual([null, null]);
  });
});

describe("the sweep's timing", () => {
  const line = (extra) => lyricsLayout([{ t: 1, text: "Hello, big world!", ...extra }])[0];

  it("follows the words, holding between them", () => {
    const knots = lyricsKnots(line({ end: 6, words: [[1, 2, "hello"], [4, 5, "big"], [5, 6, "world"]] }));
    expect(lyricsInterpolate(knots, 0.5)).toBe(0);
    expect(lyricsInterpolate(knots, 1.5)).toBe(2.5);
    expect(lyricsInterpolate(knots, 4)).toBe(7);
    expect(lyricsInterpolate(knots, 9)).toBe(17);
  });

  it("skips a word that is not in the line", () => {
    const knots = lyricsKnots(line({ end: 6, words: [[1, 2, "zzz"], [3, 4, "hello"]] }));
    expect(knots[0]).toEqual([3, 0]);
  });

  it("is guessed for a line timed only by its start, ending before the next", () => {
    const [first] = lyricsLayout(LINES);
    expect(first.end).toBeGreaterThan(12);
    expect(first.end).toBeLessThan(14);
    expect(lyricsInterpolate(lyricsKnots(first), 12)).toBeGreaterThan(0);
  });

  it("does not stretch a short line over a long wait", () => {
    const lines = lyricsLayout([...LINES.slice(0, 3), { t: 22, text: "oh" }, { t: 60, text: "x" }]);
    expect(lines[3].end).toBeLessThan(26);
  });
});

describe("the pieces of a line", () => {
  const japanese = {
    t: 1,
    text: "深い森",
    kana: "ふかいもり",
    romaji: "Fukai mori",
    segments: [["深", "ふか", 4], ["い", "い", 1], ["森", "もり", 4]],
  };

  it("carry furigana over kanji", () => {
    expect(lyricsUnits(japanese, "on").map((u) => [u.text, u.ruby])).toEqual([
      ["深", "ふか"],
      ["い", ""],
      ["森", "もり"],
    ]);
  });

  it("cover the same letters in kana", () => {
    expect(lyricsUnits(japanese, "kana").map((u) => [u.text, u.ruby, u.from, u.to])).toEqual([
      ["ふか", "", 0, 1],
      ["い", "", 1, 2],
      ["もり", "", 2, 3],
    ]);
  });

  it("place romaji words over the letters they spell", () => {
    const units = lyricsUnits(japanese, "romaji");
    expect(units.map((u) => u.text)).toEqual(["Fukai ", "mori"]);
    expect(units[0].to).toBeCloseTo(2);
    expect(units[1].to).toBeCloseTo(3);
  });

  it("are words otherwise", () => {
    expect(lyricsUnits({ text: "Hello big world" }, "on").map((u) => u.text).join("")).toBe("Hello big world");
  });

  it("are swept through by where they are drawn", () => {
    const units = [{ from: 0, to: 2 }, { from: 2, to: 4 }];
    const edges = [[0, 100], [100, 140]];
    expect(lyricsSweep(units, edges, 0)).toBe(0);
    expect(lyricsSweep(units, edges, 1)).toBe(50);
    expect(lyricsSweep(units, edges, 3)).toBe(120);
    expect(lyricsSweep(units, edges, 4)).toBe(Infinity);
  });
});

describe("on the TV", () => {
  let display;
  let time;
  let requests;
  let result;
  const overlay = () => document.getElementById("lyrics-overlay");
  const shown = () => [...overlay().children].map((row) => row.querySelector(".lyrics-waiting")?.textContent ?? "");
  const found = (mode, offset = 0, version = 1) => ({ status: "found", mode, offset, version });
  const playing = (state, url = "/stream/1.m3u8") =>
    display.update({ now_playing_url: url, now_playing_lyrics: state });

  beforeEach(() => {
    document.body.innerHTML =
      '<div id="lyrics-overlay" style="display: none"><div></div><div></div></div>';
    globalThis.PikaraokeConfig = { lyricsUrl: "/api/lyrics" };
    window.requestAnimationFrame = () => 0;
    requests = [];
    result = { japanese: false, lines: LINES };
    globalThis.fetch = async (url) => {
      requests.push(url);
      return { ok: true, json: async () => result };
    };
    time = 11;
    display = load().LyricsDisplay;
    display.start(() => time);
  });

  it("fetches a song's lyrics once and shows them", async () => {
    playing(found("on"));
    playing(found("on"));
    await vi.waitFor(() => expect(shown()).toEqual(["first line", "second line"]));
    expect(requests).toEqual(["/api/lyrics"]);
    expect(overlay().style.display).toBe("");
  });

  it("stays hidden while the lyrics are off", async () => {
    playing(found("off"));
    await new Promise((r) => setTimeout(r));
    expect(overlay().style.display).toBe("none");
  });

  it("shifts by the offset without fetching again", async () => {
    playing(found("on"));
    await vi.waitFor(() => expect(shown()[0]).toBe("first line"));
    time = 15;
    playing(found("on", 4));
    expect(shown()).toEqual(["first line", "second line"]);
    expect(requests).toHaveLength(1);
  });

  it("fetches again when the lyrics change", async () => {
    playing(found("on"));
    await vi.waitFor(() => expect(shown()[0]).toBe("first line"));
    result = { japanese: false, lines: [{ t: 10, text: "timed again" }] };
    playing(found("on", 0, 2));
    await vi.waitFor(() => expect(shown()[0]).toBe("timed again"));
  });

  it("drops the last song's lyrics when the song changes", async () => {
    playing(found("on"));
    await vi.waitFor(() => expect(shown()[0]).toBe("first line"));
    playing(null, "/stream/2.m3u8");
    expect(overlay().style.display).toBe("none");
  });

  it("asks for nothing while a lookup is running", () => {
    playing({ status: "searching", mode: "off", offset: 0 });
    expect(requests).toEqual([]);
  });
});
