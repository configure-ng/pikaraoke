// The note guide: the melody as bars scrolling toward a "now" line across the
// top of the TV, each mic's pitch drawn over them as it is sung, and the bars
// filling in where a singer hits them.
//
// Bars come from the song's note chart (made with the chart add-on); without
// one, the lane still draws each singer's pitch. The chart is in the time of
// the recording it was made from, so the lyrics' offset places it on the video.

// The lane shows this much of the song: a little just sung, more to come.
const GUIDE_PAST_S = 1.5;
const GUIDE_FUTURE_S = 4.5;
// The lane spans the song's range plus this margin, in semitones.
const GUIDE_MARGIN = 2;
// Without a chart, a range a singing voice sits in.
const GUIDE_DEFAULT_RANGE = { low: 52, high: 76 };
// A sung note within this of a bar, octaves aside, hits it.
const GUIDE_HIT_TOLERANCE = 1.0;
// Pitch frames are kept this long, enough to cross the visible past.
const GUIDE_TRAIL_S = 3;
// Without a chart, the lane shows only while someone has sung this recently.
const GUIDE_IDLE_S = 3;
// The least a bar's thickness may be, as a share of the lane's height.
const GUIDE_BAR_SHARE = 0.11;
// Silences shorter than this (a consonant, a dropped frame) do not break the
// sung line; longer ones are a breath.
const GUIDE_BRIDGE_S = 0.15;
// Hit moments closer than this fill a bar as one stretch, not as specks.
const GUIDE_HIT_JOIN_S = 0.15;
// A bar counts as sung through once this share of it was hit.
const GUIDE_FULL_HIT = 0.75;
// Pitch frames come timed to the moment they were sung, but reach the TV a
// little later and in bursts (the mic's buffering, the network). The line is
// drawn up to a moment just behind "now", far enough back that the frames for
// it have nearly always arrived, so its tip glides rather than jumping with
// each burst. That lag is the recent arrival delays' 90th percentile plus a
// margin, eased toward by this much per burst, or taken afresh after a jump.
const GUIDE_LAG_SAMPLES = 40;
const GUIDE_LAG_MARGIN_S = 0.03;
const GUIDE_LAG_EASE = 0.05;
const GUIDE_LAG_JUMP_S = 0.5;
const GUIDE_LAG_MAX_S = 1.0;
// A voiced frame this close to a moment gives the pitch there.
const GUIDE_FRAME_REACH_S = 0.05;
// The marker at the line's tip eases toward the sung pitch, and fades in and
// out, over about this long rather than jumping.
const GUIDE_HEAD_EASE_S = 0.06;
const GUIDE_HEAD_FADE_S = 0.18;
// Sparks given off while a bar is being hit.
const GUIDE_SPARK_LIFE_S = 0.55;
const GUIDE_SPARK_EVERY_S = 0.06;
const GUIDE_SPARKS_MAX = 90;

// Index of the note sounding at `time`, or -1. notes are [start, length, pitch]
// in video time, sorted by start.
const guideNoteAt = (notes, time) => {
  let lo = 0;
  let hi = notes.length - 1;
  let found = -1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (notes[mid][0] <= time) {
      found = mid;
      lo = mid + 1;
    } else {
      hi = mid - 1;
    }
  }
  return found >= 0 && time < notes[found][0] + notes[found][1] ? found : -1;
};

// A sung note moved by octaves to sit nearest the target: a man singing a
// woman's melody an octave down is singing it right.
const guideFold = (sung, target) => sung + 12 * Math.round((target - sung) / 12);

// The pitch span the lane draws: the whole song's, so bars do not jump about.
// A stray note far outside the melody is pinned to the edge rather than
// squashing every bar to make room for it.
const guideRange = (notes) => {
  if (!notes || notes.length === 0) return { ...GUIDE_DEFAULT_RANGE };
  const pitches = notes.map((note) => note[2]).sort((a, b) => a - b);
  const at = (share) => pitches[Math.min(pitches.length - 1, Math.floor(share * pitches.length))];
  return { low: at(0.03) - GUIDE_MARGIN, high: at(0.97) + GUIDE_MARGIN };
};

// How far through a lyrics line the singing is, 0-1, from the notes sung in
// it so far; null when the chart has no notes in the line to go by.
const guideLineProgress = (notes, start, end, time) => {
  if (!notes || notes.length === 0) return null;
  let count = 0;
  let done = 0;
  for (const [noteStart, length] of notes) {
    if (noteStart < start - 0.2) continue;
    if (noteStart >= end) break;
    count += 1;
    done += Math.min(1, Math.max(0, (time - noteStart) / length));
  }
  return count ? done / count : null;
};

// A mic's pitch frames, [[time, note or null]], as the stretches of singing to
// draw between `from` and `to`: short silences bridged, and each note the
// middle of it and its neighbours, so a single wrong frame (an octave slip, a
// consonant's noise) does not spike the line.
const guideTrailSegments = (trail, from, to) => {
  const segments = [];
  let current = null;
  let lastVoiced = -Infinity;
  for (const [time, note] of trail) {
    if (time < from - GUIDE_BRIDGE_S || time > to) continue;
    if (note === null) continue;
    if (!current || time - lastVoiced > GUIDE_BRIDGE_S) {
      current = [];
      segments.push(current);
    }
    current.push([time, note]);
    lastVoiced = time;
  }
  return segments.map((points) =>
    points.map(([time, note], i) => {
      if (i === 0 || i === points.length - 1) return [time, note];
      const three = [points[i - 1][1], note, points[i + 1][1]].sort((a, b) => a - b);
      return [time, three[1]];
    }),
  );
};

// The pitch sung at time t, from a mic's frames sorted by time: between two
// voiced frames close enough to bridge, the line between them; else a voiced
// frame within reach of t; else null (not singing then).
const guidePitchAt = (trail, t) => {
  let before = null;
  let after = null;
  for (const [time, note] of trail) {
    if (note === null) continue;
    if (time <= t) before = [time, note];
    else {
      after = [time, note];
      break;
    }
  }
  if (before && after && after[0] - before[0] <= GUIDE_BRIDGE_S) {
    const share = (t - before[0]) / (after[0] - before[0]);
    return before[1] + share * (after[1] - before[1]);
  }
  if (before && t - before[0] <= GUIDE_FRAME_REACH_S) return before[1];
  if (after && after[0] - t <= GUIDE_FRAME_REACH_S) return after[1];
  return null;
};

// How far behind "now" to draw the sung line: the recent arrival delays' 90th
// percentile plus a margin, within bounds.
const guideLagFor = (delays) => {
  if (!delays.length) return GUIDE_LAG_MARGIN_S;
  const sorted = [...delays].sort((a, b) => a - b);
  const p90 = sorted[Math.min(sorted.length - 1, Math.floor(0.9 * sorted.length))];
  return Math.min(GUIDE_LAG_MAX_S, Math.max(0, p90) + GUIDE_LAG_MARGIN_S);
};

// The moments a bar was hit, [time...], as stretches [start, end] to fill.
const guideHitSpans = (times) => {
  const sorted = [...times].sort((a, b) => a - b);
  const spans = [];
  for (const t of sorted) {
    const last = spans[spans.length - 1];
    if (last && t - last[1] <= GUIDE_HIT_JOIN_S) last[1] = t;
    else spans.push([t, t]);
  }
  return spans;
};

const NoteGuide = (() => {
  let canvas = null;
  let getTime = () => 0;
  let song = null;
  let fetched = false;
  let rawNotes = null; // [start, length, pitch] in the recording's time
  let notes = []; // in video time, transposed: what is drawn
  let offset = 0;
  let semitones = 0;
  let enabled = true;
  let status = null;
  let range = { ...GUIDE_DEFAULT_RANGE };
  // Per mic: [[time, note or null]] on the video's clock, and per chart note
  // the times it was hit.
  let trails = {};
  let hits = new Map();
  let lastSung = -Infinity;
  // Recent arrival delays of pitch frames, and how far behind "now" the sung
  // line is drawn (null until measured).
  let delays = [];
  let lag = null;
  // Per mic: the marker at the line's tip, and when it last gave off sparks.
  let heads = {};
  let sparks = [];
  let colors = null;
  let lastFrame = null;

  const reset = () => {
    trails = {};
    hits = new Map();
    heads = {};
    sparks = [];
    lastSung = -Infinity;
    delays = [];
    lag = null;
  };

  const place = () => {
    notes = (rawNotes || []).map(([start, length, pitch]) => [
      start + offset,
      length,
      pitch + semitones,
    ]);
    range = guideRange(notes);
  };

  const fetchNotes = async (forSong) => {
    try {
      const response = await fetch(PikaraokeConfig.notesUrl);
      const data = response.ok ? await response.json() : null;
      if (forSong === song) {
        rawNotes = data;
        place();
      }
    } catch (e) {
      console.log("Note chart unavailable", e);
    }
  };

  // From each now_playing update: which song, its chart, offset and key.
  const update = (np) => {
    const playing = np.now_playing_url || null;
    if (playing !== song) {
      song = playing;
      rawNotes = null;
      fetched = false;
      reset();
      place();
    }
    enabled = np.note_guide !== false;
    status = np.now_playing_chart || null;
    const lyrics = np.now_playing_lyrics || null;
    const newOffset = lyrics ? lyrics.offset || 0 : 0;
    const newSemitones = np.now_playing_transpose || 0;
    if (newOffset !== offset || newSemitones !== semitones) {
      offset = newOffset;
      semitones = newSemitones;
      hits = new Map();
      place();
    }
    // One being made again is fetched again once found.
    if (status !== "found") fetched = false;
    if (song && status === "found" && !fetched) {
      fetched = true;
      fetchNotes(song);
    }
  };

  // A mic's newest pitch frames, from the server: {mic, frames: [[time, note]]},
  // each at the time it was sung.
  const onPitch = (data) => {
    if (!song || !data.frames || data.frames.length === 0) return;
    delays.push(getTime() - data.frames[data.frames.length - 1][0]);
    if (delays.length > GUIDE_LAG_SAMPLES) delays.shift();
    const target = guideLagFor(delays);
    if (lag === null || Math.abs(target - lag) > GUIDE_LAG_JUMP_S) lag = target;
    else lag += (target - lag) * GUIDE_LAG_EASE;

    const trail = (trails[data.mic] = trails[data.mic] || []);
    heads[data.mic] = heads[data.mic] || { y: null, alpha: 0, sparked: -Infinity };
    for (const [time, note] of data.frames) {
      // Kept in time order: a frame stamped before the last (the song clock
      // corrected) goes in its place.
      let at = trail.length;
      while (at > 0 && trail[at - 1][0] > time) at -= 1;
      trail.splice(at, 0, [time, note]);
      if (note === null) continue;
      lastSung = Math.max(lastSung, time);
      const i = guideNoteAt(notes, time);
      if (i >= 0 && Math.abs(guideFold(note, notes[i][2]) - notes[i][2]) <= GUIDE_HIT_TOLERANCE) {
        if (!hits.has(i)) hits.set(i, []);
        hits.get(i).push(time);
      }
    }
    const cutoff = trail[trail.length - 1][0] - GUIDE_TRAIL_S;
    while (trail.length && trail[0][0] < cutoff) trail.shift();
  };

  const spark = (pitch, time) => {
    if (sparks.length >= GUIDE_SPARKS_MAX) sparks.shift();
    const angle = Math.PI * (0.55 + Math.random() * 0.9); // up and back, away from the bars
    const speed = 0.4 + Math.random() * 0.6;
    sparks.push({
      pitch,
      time,
      born: performance.now(),
      dx: Math.cos(angle) * speed,
      dy: -Math.abs(Math.sin(angle)) * speed,
    });
  };

  const visible = (time) =>
    Boolean(enabled && song && (notes.length > 0 || time - lastSung < GUIDE_IDLE_S));

  // Canvas colours from the lane's CSS variables, with alpha added in code.
  const readColors = () => {
    const style = getComputedStyle(canvas);
    const get = (name) => rgb(style.getPropertyValue(name).trim());
    return {
      bar: get("--note-bar"),
      hit: get("--note-hit"),
      now: get("--note-now"),
      shade: get("--note-shade"),
      mics: [get("--note-mic-1"), get("--note-mic-2"), get("--note-mic-3"), get("--note-mic-4")],
    };
  };

  // Any CSS colour as [r, g, b], by letting a canvas parse it.
  const rgb = (color) => {
    const probe = document.createElement("canvas").getContext("2d");
    probe.fillStyle = color || "white";
    probe.fillRect(0, 0, 1, 1);
    const [r, g, b] = probe.getImageData(0, 0, 1, 1).data;
    return [r, g, b];
  };
  const rgba = ([r, g, b], alpha) => `rgba(${r}, ${g}, ${b}, ${alpha})`;

  const draw = () => {
    const time = getTime();
    const show = visible(time);
    const opacity = show ? "1" : "0";
    if (canvas.style.opacity !== opacity) canvas.style.opacity = opacity;
    if (!show) return;

    const nowMs = performance.now();
    const dt = lastFrame === null ? 0 : Math.min(0.1, (nowMs - lastFrame) / 1000);
    lastFrame = nowMs;

    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    const scale = window.devicePixelRatio || 1;
    if (canvas.width !== Math.round(width * scale) || canvas.height !== Math.round(height * scale)) {
      canvas.width = Math.round(width * scale);
      canvas.height = Math.round(height * scale);
      colors = null;
    }
    colors = colors || readColors();
    const ctx = canvas.getContext("2d");
    ctx.setTransform(scale, 0, 0, scale, 0, 0);
    ctx.clearRect(0, 0, width, height);

    const span = GUIDE_PAST_S + GUIDE_FUTURE_S;
    const nowX = (GUIDE_PAST_S / span) * width;
    const x = (t) => nowX + ((t - time) / span) * width;
    // A little room above and below, so bars at the edges are not cut off.
    const pad = height * 0.08;
    const inner = height - 2 * pad;
    const rows = range.high - range.low + 1;
    const rowHeight = inner / rows;
    const clamp = (pitch) => Math.min(range.high, Math.max(range.low, pitch));
    // The centre of a pitch's row.
    const y = (pitch) => pad + inner - (clamp(pitch) - range.low + 0.5) * rowHeight;
    // Bars thick enough to read from the sofa; neighbouring notes may overlap.
    const barHeight = Math.max(rowHeight * 0.9, height * GUIDE_BAR_SHARE);
    const from = time - GUIDE_PAST_S;
    const to = time + GUIDE_FUTURE_S;
    // Singing is drawn up to here: just behind "now", where it has arrived.
    const tip = time - (lag || 0);

    drawStaff(ctx, width, y);
    // The part already sung is shaded, so the eye goes to what is coming.
    const shade = ctx.createLinearGradient(0, 0, 0, height);
    shade.addColorStop(0, rgba(colors.shade, 0));
    shade.addColorStop(0.15, rgba(colors.shade, 0.3));
    shade.addColorStop(0.85, rgba(colors.shade, 0.3));
    shade.addColorStop(1, rgba(colors.shade, 0));
    ctx.fillStyle = shade;
    ctx.fillRect(0, 0, nowX, height);

    drawBars(ctx, { time, tip, from, to, x, y, span, width, barHeight });
    drawNowLine(ctx, nowX, height);
    drawTrails(ctx, { tip, from, x, y, barHeight, dt, nowMs });
    drawSparks(ctx, { x, y, barHeight, nowMs });
    fadeEdges(ctx, width, height);
  };

  // Faint lines across the lane, a stronger one at each C, like a stave.
  const drawStaff = (ctx, width, y) => {
    ctx.lineWidth = 1;
    for (let pitch = Math.ceil(range.low); pitch <= range.high; pitch += 1) {
      const isC = pitch % 12 === 0;
      if (!isC && pitch % 2 !== 0) continue;
      ctx.strokeStyle = rgba(colors.bar, isC ? 0.12 : 0.05);
      ctx.beginPath();
      ctx.moveTo(0, Math.round(y(pitch)) + 0.5);
      ctx.lineTo(width, Math.round(y(pitch)) + 0.5);
      ctx.stroke();
    }
  };

  const drawBars = (ctx, { time, tip, from, to, x, y, span, width, barHeight }) => {
    notes.forEach(([start, length, pitch], i) => {
      if (start > to || start + length < from) return;
      const top = y(pitch) - barHeight / 2;
      const left = x(start);
      const barWidth = Math.max(barHeight / 2, (length / span) * width - 3);
      const radius = barHeight / 2;
      const passed = start + length < time;
      const current = start <= time && time < start + length;
      // Hits show as the line's tip reaches them, not before.
      const noteHits = (hits.get(i) || []).filter((t) => t <= tip);
      const spans = guideHitSpans(noteHits);
      const hitShare = spans.reduce((sum, [a, b]) => sum + (b - a + GUIDE_HIT_JOIN_S / 2), 0) / length;

      // The bar: a soft top-to-bottom sheen, brightest while it is sung.
      const alpha = passed ? 0.28 : current ? 1 : 0.85;
      const body = ctx.createLinearGradient(0, top, 0, top + barHeight);
      body.addColorStop(0, rgba(colors.bar, alpha));
      body.addColorStop(1, rgba(colors.bar, alpha * 0.62));
      ctx.save();
      if (current) {
        ctx.shadowColor = rgba(colors.bar, 0.6);
        ctx.shadowBlur = barHeight * 0.6;
      }
      roundRect(ctx, left, top, barWidth, barHeight, radius);
      ctx.fillStyle = body;
      ctx.fill();
      ctx.restore();

      // Where it was hit, filled gold, in stretches rather than specks.
      if (spans.length) {
        ctx.save();
        roundRect(ctx, left, top, barWidth, barHeight, radius);
        ctx.clip();
        const gold = ctx.createLinearGradient(0, top, 0, top + barHeight);
        gold.addColorStop(0, rgba(colors.hit, 1));
        gold.addColorStop(1, rgba(colors.hit, 0.75));
        ctx.fillStyle = gold;
        const pad = GUIDE_HIT_JOIN_S / 2;
        for (const [a, b] of spans) {
          const hitLeft = Math.max(left, x(a - pad));
          const hitRight = Math.min(left + barWidth, x(Math.min(b + pad, tip)));
          if (hitRight > hitLeft) ctx.fillRect(hitLeft, top, hitRight - hitLeft, barHeight);
        }
        ctx.restore();
      }

      // A thin gloss along the top edge, and a gold rim on a bar sung through.
      ctx.save();
      roundRect(ctx, left + 1, top + 1, barWidth - 2, barHeight - 2, radius - 1);
      ctx.lineWidth = 1.5;
      if (passed && hitShare >= GUIDE_FULL_HIT) {
        ctx.strokeStyle = rgba(colors.hit, 0.95);
        ctx.shadowColor = rgba(colors.hit, 0.8);
        ctx.shadowBlur = barHeight * 0.5;
      } else {
        ctx.strokeStyle = rgba(colors.bar, passed ? 0.15 : 0.45);
      }
      ctx.stroke();
      ctx.restore();
    });
  };

  // The "now" line: a soft glow with a bright core, fading at its ends.
  const drawNowLine = (ctx, nowX, height) => {
    const line = ctx.createLinearGradient(0, 0, 0, height);
    line.addColorStop(0, rgba(colors.now, 0));
    line.addColorStop(0.15, rgba(colors.now, 0.95));
    line.addColorStop(0.85, rgba(colors.now, 0.95));
    line.addColorStop(1, rgba(colors.now, 0));
    ctx.save();
    ctx.shadowColor = rgba(colors.now, 0.9);
    ctx.shadowBlur = 12;
    ctx.fillStyle = line;
    ctx.fillRect(nowX - 1.5, 0, 3, height);
    ctx.restore();
  };

  // Each mic's pitch, folded onto the bar it is singing against: a smooth line
  // fading into the past, up to a glowing marker at its tip.
  const drawTrails = (ctx, { tip, from, x, y, barHeight, dt, nowMs }) => {
    const lineWidth = Math.max(3, barHeight * 0.28);
    const tipX = x(tip);
    Object.keys(trails).forEach((mic) => {
      const color = colors.mics[(Number(mic) - 1) % colors.mics.length];
      const head = heads[mic];
      const trail = trails[mic];
      const segments = guideTrailSegments(trail, from, tip);
      const atTip = guidePitchAt(trail, tip);
      // The line runs right up to the tip while the voice is there.
      if (atTip !== null && segments.length) {
        const last = segments[segments.length - 1];
        if (tip - last[last.length - 1][0] <= GUIDE_BRIDGE_S) last.push([tip, atTip]);
      }

      ctx.save();
      const fade = ctx.createLinearGradient(x(from), 0, tipX, 0);
      fade.addColorStop(0, rgba(color, 0));
      fade.addColorStop(0.6, rgba(color, 0.75));
      fade.addColorStop(1, rgba(color, 1));
      ctx.strokeStyle = fade;
      ctx.lineWidth = lineWidth;
      ctx.lineCap = "round";
      ctx.lineJoin = "round";
      ctx.shadowColor = rgba(color, 0.8);
      ctx.shadowBlur = lineWidth * 1.5;
      for (const points of segments) {
        smoothPath(
          ctx,
          points.map(([t, note]) => [x(t), y(placePitch(note, t))]),
        );
        ctx.stroke();
      }
      ctx.restore();

      // The marker rides the tip, easing to the pitch there and fading in and
      // out as singing starts and stops.
      const fadeStep = dt / GUIDE_HEAD_FADE_S;
      head.alpha = Math.max(0, Math.min(1, head.alpha + (atTip !== null ? fadeStep : -fadeStep)));
      if (atTip !== null) {
        const targetY = y(placePitch(atTip, tip));
        const ease = 1 - Math.exp(-dt / GUIDE_HEAD_EASE_S);
        head.y = head.y === null || head.alpha <= fadeStep ? targetY : head.y + (targetY - head.y) * ease;
        // Sparks while the tip is on a bar.
        const i = guideNoteAt(notes, tip);
        const onBar = i >= 0 && Math.abs(guideFold(atTip, notes[i][2]) - notes[i][2]) <= GUIDE_HIT_TOLERANCE;
        if (onBar && nowMs - head.sparked >= GUIDE_SPARK_EVERY_S * 1000) {
          head.sparked = nowMs;
          spark(notes[i][2], tip);
        }
      }
      if (head.alpha <= 0 || head.y === null) return;
      const radius = Math.max(6, barHeight * 0.5);
      ctx.save();
      ctx.globalAlpha = head.alpha;
      const glow = ctx.createRadialGradient(tipX, head.y, 0, tipX, head.y, radius * 2.6);
      glow.addColorStop(0, rgba(color, 0.55));
      glow.addColorStop(1, rgba(color, 0));
      ctx.fillStyle = glow;
      ctx.fillRect(tipX - radius * 2.6, head.y - radius * 2.6, radius * 5.2, radius * 5.2);
      ctx.beginPath();
      ctx.arc(tipX, head.y, radius, 0, 2 * Math.PI);
      ctx.fillStyle = rgba(color, 1);
      ctx.fill();
      ctx.lineWidth = Math.max(1.5, radius * 0.22);
      ctx.strokeStyle = rgba(colors.bar, 0.9);
      ctx.stroke();
      ctx.restore();
    });
  };

  // Sparks drift up and back from where the note was hit, fading as they go.
  const drawSparks = (ctx, { x, y, barHeight, nowMs }) => {
    sparks = sparks.filter((s) => (nowMs - s.born) / 1000 < GUIDE_SPARK_LIFE_S);
    if (!sparks.length) return;
    ctx.save();
    ctx.shadowColor = rgba(colors.hit, 1);
    ctx.shadowBlur = 8;
    for (const s of sparks) {
      const age = (nowMs - s.born) / 1000 / GUIDE_SPARK_LIFE_S;
      const travel = age * barHeight * 2.2;
      const px = x(s.time) + s.dx * travel;
      const py = y(s.pitch) + s.dy * travel;
      ctx.fillStyle = rgba(colors.hit, (1 - age) * 0.95);
      ctx.beginPath();
      ctx.arc(px, py, Math.max(1.5, barHeight * 0.09 * (1 - age * 0.6)), 0, 2 * Math.PI);
      ctx.fill();
    }
    ctx.restore();
  };

  // The lane's ends fade out rather than cut bars off sharply.
  const fadeEdges = (ctx, width, height) => {
    ctx.save();
    ctx.globalCompositeOperation = "destination-out";
    const edge = (x0, x1) => {
      const g = ctx.createLinearGradient(x0, 0, x1, 0);
      g.addColorStop(0, "rgba(0, 0, 0, 1)");
      g.addColorStop(1, "rgba(0, 0, 0, 0)");
      ctx.fillStyle = g;
      ctx.fillRect(Math.min(x0, x1), 0, Math.abs(x1 - x0), height);
    };
    edge(0, width * 0.05);
    edge(width, width * 0.92);
    ctx.restore();
  };

  // A line through points, rounded off between them.
  const smoothPath = (ctx, points) => {
    ctx.beginPath();
    if (points.length === 1) {
      ctx.moveTo(points[0][0] - 0.5, points[0][1]);
      ctx.lineTo(points[0][0] + 0.5, points[0][1]);
      return;
    }
    ctx.moveTo(points[0][0], points[0][1]);
    for (let i = 1; i < points.length - 1; i += 1) {
      const midX = (points[i][0] + points[i + 1][0]) / 2;
      const midY = (points[i][1] + points[i + 1][1]) / 2;
      ctx.quadraticCurveTo(points[i][0], points[i][1], midX, midY);
    }
    const last = points[points.length - 1];
    ctx.lineTo(last[0], last[1]);
  };

  // Where to draw a sung note: on the bar sounding then, octave aside; with
  // no bar, inside the lane's range.
  const placePitch = (note, t) => {
    const i = guideNoteAt(notes, t);
    if (i >= 0) return guideFold(note, notes[i][2]);
    const middle = (range.low + range.high) / 2;
    return guideFold(note, middle);
  };

  const roundRect = (ctx, x, y, w, h, r) => {
    const radius = Math.max(0, Math.min(r, w / 2, h / 2));
    ctx.beginPath();
    ctx.moveTo(x + radius, y);
    ctx.arcTo(x + w, y, x + w, y + h, radius);
    ctx.arcTo(x + w, y + h, x, y + h, radius);
    ctx.arcTo(x, y + h, x, y, radius);
    ctx.arcTo(x, y, x + w, y, radius);
    ctx.closePath();
  };

  const loop = () => {
    try {
      draw();
    } catch (e) {
      console.log("Note guide draw failed", e);
    }
    window.requestAnimationFrame(loop);
  };

  const start = (laneCanvas, timeSource) => {
    canvas = laneCanvas;
    getTime = timeSource;
    window.requestAnimationFrame(loop);
  };

  // How far through a lyrics line the singing is, for the lyrics wipe.
  const lineProgress = (start, end, time) => guideLineProgress(notes, start, end, time);

  return { start, update, onPitch, lineProgress, visible };
})();

if (typeof module !== "undefined" && module.exports) {
  module.exports = {
    NoteGuide,
    guideNoteAt,
    guideFold,
    guideRange,
    guideLineProgress,
    guideTrailSegments,
    guideHitSpans,
    guidePitchAt,
    guideLagFor,
  };
}
