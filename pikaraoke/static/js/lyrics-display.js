// The lyrics on the TV, the way a karaoke box shows them: two lines at a time,
// one to the left above one to the right, each coloured in smoothly as it is
// sung, with furigana over kanji. As a line finishes, the line after next takes
// its place.
//
// Lyrics are timed word by word by the karaoke pipeline (see results.py), or
// only to the start of each line; then the sweep follows the note chart if the
// song has one, and otherwise a guess from the line's length.

// A line counts as begun a beat before it is sung, to be read in time.
const LYRICS_LEAD_S = 0.3;
// After a break, the coming lines show this long before they are sung.
const LYRICS_PREVIEW_S = 4;
// The last line before a break stays up this long after it is sung.
const LYRICS_LINGER_S = 1;
// A silence longer than this is a break: the screen clears, and the lines
// after it start again from the top.
const LYRICS_BREAK_S = 6;
// Guessing how long a line timed only by its start takes to sing: the song's
// usual pace with some slack, but never quite up to the next line.
const LYRICS_PACE_SLACK = 1.2;
const LYRICS_GAP_SHARE = 0.92;
const LYRICS_DEFAULT_PACE_S = 0.25;
// A timed word is looked for this many letters ahead in its line at most, so
// one that is not there cannot match far along and skip the rest.
const LYRICS_WORD_SEARCH = 12;

const lyricsInterpolate = (knots, x) => {
  if (x < knots[0][0]) return 0;
  for (let i = 1; i < knots.length; i += 1) {
    const [x0, y0] = knots[i - 1];
    const [x1, y1] = knots[i];
    if (x < x1) return y0 + ((y1 - y0) * (x - x0)) / (x1 - x0);
  }
  return knots[knots.length - 1][1];
};

// How much there is to sing in a line: its kana, or its letters.
const lyricsWeight = (line) => {
  const text = line.segments ? line.segments.map(([, kana]) => kana).join("") : line.text;
  return Math.max(1, text.replace(/\s/g, "").length);
};

// Seconds per letter over the song, going by the time between lines.
const lyricsPace = (lines) => {
  const paces = [];
  for (let i = 0; i + 1 < lines.length; i += 1) {
    if (lines[i].text) paces.push((lines[i + 1].t - lines[i].t) / lyricsWeight(lines[i]));
  }
  paces.sort((a, b) => a - b);
  return paces.length ? paces[Math.floor(paces.length / 2)] : LYRICS_DEFAULT_PACE_S;
};

// The lines to sing, each with when it ends, when it leaves the screen
// (`hide`), which of the two rows it shows in, and whether a break is before it.
const lyricsLayout = (raw) => {
  const pace = lyricsPace(raw);
  const lines = [];
  raw.forEach((line, i) => {
    if (!line.text) return; // an empty line only marks where a break starts
    const following = raw[i + 1];
    const timed = Boolean(line.words && line.words.length);
    let end;
    let quiet; // when the singing is known to have stopped
    if (timed) {
      end = quiet = line.end ?? line.words[line.words.length - 1][1];
    } else {
      const guess = lyricsWeight(line) * pace * LYRICS_PACE_SLACK;
      const gap = following ? (following.t - line.t) * LYRICS_GAP_SHARE : Infinity;
      end = line.t + Math.min(guess, gap);
      quiet = following ? following.t : end;
    }
    const previous = lines[lines.length - 1];
    const opens = !previous || line.t - previous.quiet > LYRICS_BREAK_S;
    if (previous && !opens) previous.hide = line.t;
    lines.push({
      ...line,
      timed,
      end,
      quiet,
      opens,
      hide: quiet + LYRICS_LINGER_S,
      row: opens ? 0 : 1 - previous.row,
    });
  });
  return lines;
};

// Which line (by index) each of the two rows shows at `time`; null for none.
const lyricsRows = (lines, time) => {
  const rows = [null, null];
  const show = (i) => {
    rows[lines[i].row] = i;
  };
  const follows = (i) => i < lines.length && !lines[i].opens;
  let i = -1;
  while (i + 1 < lines.length && lines[i + 1].t <= time + LYRICS_LEAD_S) i += 1;
  if (i >= 0 && time <= Math.max(lines[i].hide, lines[i].t)) {
    show(i);
    // A line still being sung when the next begins keeps its row to its end.
    if (follows(i) && i > 0 && time < Math.min(lines[i - 1].end, lines[i].end)) show(i - 1);
    else if (follows(i + 1)) show(i + 1);
  } else if (i + 1 < lines.length && lines[i + 1].t - time <= LYRICS_PREVIEW_S) {
    show(i + 1);
    if (follows(i + 2)) show(i + 2);
  }
  return rows;
};

// When each letter of a line is reached: [time, letters sung] points.
const lyricsKnots = (line) => {
  const length = line.text.length;
  const knots = [];
  const text = line.text.toLowerCase();
  let cursor = 0;
  let clock = -Infinity;
  for (const [start, end, word] of line.words || []) {
    const wanted = word.trim().toLowerCase();
    const at = text.indexOf(wanted, cursor);
    if (!wanted || at < 0 || at - cursor > LYRICS_WORD_SEARCH) continue;
    cursor = at + wanted.length;
    const from = Math.max(clock, start);
    clock = Math.max(from, end);
    knots.push([from, at], [clock, cursor]);
  }
  if (!knots.length) return [[line.t, 0], [line.end, length]];
  knots[knots.length - 1][1] = length; // closing punctuation goes with the last word
  return knots;
};

// The pieces a line is drawn as. Each covers the letters `from`-`to` of the
// line as written, whatever it is shown as, so one timing sweeps every mode.
const lyricsUnits = (line, mode) => {
  const length = line.text.length;
  if (mode === "romaji" && line.romaji) return lyricsRomajiUnits(line);
  if (line.segments) {
    let at = 0;
    return line.segments.map(([text, kana]) => {
      const from = at;
      at += text.length;
      const ruby = mode === "on" && kana !== text ? kana : "";
      return { text: mode === "kana" ? kana : text, ruby, from, to: at };
    });
  }
  if (mode === "kana" && line.kana) return [{ text: line.kana, ruby: "", from: 0, to: length }];
  return [...line.text.matchAll(/\s*\S+\s*/g)].map((m) => ({
    text: m[0],
    ruby: "",
    from: m.index,
    to: m.index + m[0].length,
  }));
};

// Romaji is spaced its own way, so its words are placed by how many letters of
// romaji come before each letter as written.
const lyricsRomajiUnits = (line) => {
  const words = line.romaji.match(/\S+\s*/g);
  const letters = (word) => word.trim().length;
  const total = words.reduce((sum, word) => sum + letters(word), 0);
  const segments = line.segments || [[line.text, line.text, total]];
  const spelled = segments.reduce((sum, s) => sum + s[2], 0) || 1;
  const toWritten = [[0, 0]];
  let written = 0;
  let sounded = 0;
  for (const [text, , weight] of segments) {
    written += text.length;
    sounded += weight;
    toWritten.push([(sounded * total) / spelled, written]);
  }
  let at = 0;
  return words.map((word) => {
    const from = lyricsInterpolate(toWritten, at);
    at += letters(word);
    return { text: word, ruby: "", from, to: lyricsInterpolate(toWritten, at) };
  });
};

// How many pixels into a line the sweep is, from where its pieces are drawn.
const lyricsSweep = (units, edges, sung) => {
  if (sung <= 0) return 0;
  for (let i = 0; i < units.length; i += 1) {
    const { from, to } = units[i];
    if (sung < to) {
      const share = Math.max(0, (sung - from) / (to - from));
      return edges[i][0] + (edges[i][1] - edges[i][0]) * share;
    }
  }
  return Infinity;
};

const LyricsDisplay = (() => {
  let getTime = () => 0;
  let song = null;
  let lines = null;
  // The version of the lyrics fetched (see LyricsManager.state), or null.
  let fetched = null;
  let mode = "off";
  let offset = 0;
  let animating = false;
  // What each row has drawn: {line, mode, units, edges, knots, swept}.
  const drawn = [null, null];

  const overlay = () => document.getElementById("lyrics-overlay");

  const fetchLines = async () => {
    const wanted = song;
    const version = fetched;
    try {
      const response = await fetch(PikaraokeConfig.lyricsUrl);
      const data = response.ok ? await response.json() : null;
      if (wanted !== song || version !== fetched) return;
      lines = data ? lyricsLayout(data.lines) : null;
      render();
    } catch (e) {
      console.log("Lyrics unavailable", e);
    }
  };

  // The TV's state (see get_now_playing): the song, and how to show its lyrics.
  const update = (np) => {
    const state = np.now_playing_lyrics || null;
    const url = np.now_playing_url || null;
    if (url !== song) {
      song = url;
      lines = null;
      fetched = null;
    }
    mode = state ? state.mode : "off";
    offset = state ? state.offset || 0 : 0;
    const version = state ? state.version ?? "found" : null;
    if (song && state && state.status === "found" && fetched !== version) {
      fetched = version;
      fetchLines();
    }
    render();
  };

  const layer = (units, className) => {
    const el = document.createElement("div");
    el.className = className;
    for (const unit of units) {
      const piece = document.createElement(unit.ruby ? "ruby" : "span");
      piece.textContent = unit.text;
      if (unit.ruby) piece.appendChild(document.createElement("rt")).textContent = unit.ruby;
      el.appendChild(piece);
    }
    return el;
  };

  // Draw a line into a row: once as it waits to be sung, and over that once as
  // it looks sung, which the sweep uncovers.
  const draw = (row, el, line) => {
    const units = lyricsUnits(line, mode);
    const waiting = layer(units, "lyrics-waiting");
    const sung = layer(units, "lyrics-sung");
    sung.setAttribute("aria-hidden", "true");
    el.style.fontSize = "";
    el.replaceChildren(waiting, sung);
    // A line is never wrapped, which no sweep could follow; a long one shrinks.
    const room = overlay().clientWidth;
    const size = parseFloat(getComputedStyle(el).fontSize);
    if (el.offsetWidth > room) el.style.fontSize = `${(size * room) / el.offsetWidth}px`;
    const left = waiting.getBoundingClientRect().left;
    const edges = [...waiting.children].map((piece) => {
      const box = piece.getBoundingClientRect();
      return [box.left - left, box.right - left];
    });
    drawn[row] = { line, mode, units, edges, knots: lyricsKnots(line), sung, swept: null };
  };

  // How many letters of a line are sung by `time`, the video's.
  const sungBy = (row, time) => {
    const { line, knots } = drawn[row];
    if (!line.timed && typeof NoteGuide !== "undefined") {
      const share = NoteGuide.lineProgress(line.t + offset, line.quiet + offset, time);
      if (share !== null) return share * line.text.length;
    }
    return lyricsInterpolate(knots, time - offset);
  };

  const sweep = (row, time) => {
    const { units, edges, sung, swept } = drawn[row];
    const x = lyricsSweep(units, edges, sungBy(row, time));
    if (x === swept) return;
    drawn[row].swept = x;
    // Reaching past the letters takes in their outlines too.
    sung.style.setProperty("--sweep", x === Infinity ? "calc(100% + 1em)" : `${x.toFixed(1)}px`);
    sung.style.visibility = x > 0 ? "visible" : "hidden";
  };

  const render = () => {
    const el = overlay();
    if (!el) return;
    const show = Boolean(mode !== "off" && lines && song);
    el.style.display = show ? "" : "none";
    if (!show) return;
    const time = getTime();
    lyricsRows(lines, time - offset).forEach((index, row) => {
      const rowEl = el.children[row];
      if (index === null) {
        if (drawn[row]) rowEl.replaceChildren();
        drawn[row] = null;
        return;
      }
      const line = lines[index];
      if (!drawn[row] || drawn[row].line !== line || drawn[row].mode !== mode) draw(row, rowEl, line);
      sweep(row, time);
    });
    if (!animating) {
      animating = true;
      window.requestAnimationFrame(() => {
        animating = false;
        render();
      });
    }
  };

  // Begin following a video, whose time `currentTime` gives.
  const start = (currentTime) => {
    getTime = currentTime;
    window.addEventListener("resize", () => {
      drawn.fill(null); // sizes follow the screen's
      render();
    });
  };

  return { start, update, render };
})();

if (typeof module !== "undefined" && module.exports) {
  module.exports = {
    LyricsDisplay,
    lyricsLayout,
    lyricsRows,
    lyricsKnots,
    lyricsUnits,
    lyricsInterpolate,
    lyricsSweep,
  };
}
