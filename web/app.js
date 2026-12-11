"use strict";

(() => {
  const $ = (id) => document.getElementById(id);
  const canvas = $("chart");
  const ctx = canvas.getContext("2d");
  const colors = ["#f3a7c5", "#b5a4ff", "#8dbdff", "#b1f5cf"];
  const keys = ["KeyD", "KeyF", "KeyJ", "KeyK"];
  const sections = ["intro", "buildup", "chorus", "outro"];
  const LOOKAHEAD = 8;
  const APPROACH = 2.2;
  const WINDOW = ChartJudgement.WINDOWS.good;
  const effects = new PlayFeedback.Effects();
  const reducedMotion = window.matchMedia?.("(prefers-reduced-motion: reduce)") || {matches: false};
  const tapVoices = new Set();
  let tapSoundsPlayed = 0, releaseJudgements = {}, lastJudgement = "";
  let scrollSpeed = 1;
  let noteThickness = 14;
  let noteSizePercent = 75;
  let noteShape = "rectangle";
  const holdDescriptions = {rice: "0% holds", rice_hybrid: "Current hold mix", ln_hybrid: "About 60% holds"};
  const modeDescriptions = {normal: "Four-section loops", stamina: "Intro and buildup once, then continuous chorus"};
  const musicStyleNames = {auto: "Auto", edm: "EDM", lofi: "LoFi", metal: "Metal", house: "House", techno: "Techno", drum_bass: "Drum & Bass", trap: "Trap", acoustic_rock: "Acoustic rock", jazz_brushes: "Jazz"};
  // One rounded shape drives both the canvas head and the scalable preview.
  const arrowOutline = "M38 0H62Q68 0 68 6V46Q68 52 74 52H94Q100 52 100 58Q100 60 98 62L56 98Q50 102 44 98L2 62Q0 60 0 58Q0 52 6 52H26Q32 52 32 46V6Q32 0 38 0Z";
  const arrowPath = new Path2D(arrowOutline);
  const arrowMask = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><path fill="white" d="${arrowOutline}"/></svg>`;
  $("note-thickness-preview").style.setProperty("--arrow-mask", `url("data:image/svg+xml,${encodeURIComponent(arrowMask)}")`);

  function updateHoldHelp() {
    const suffix = $("hold-mode").disabled ? "Stop to change hold frequency" : "Applies to a new session";
    $("hold-mode-help").textContent = `${holdDescriptions[$("hold-mode").value]} · ${suffix}`;
  }
  function updateMusicStyleHelp() {
    const selected = $("music-style").value;
    const description = selected === "auto" ? "Style selected for each loop" : `${musicStyleNames[selected]} arrangement`;
    const suffix = $("music-style").disabled ? "Stop to change music style" : "Applies to a new session";
    $("music-style-help").textContent = `${description} · ${suffix}`;
  }
  function updateModeDisplay() {
    const mode = $("game-mode").value;
    const stamina = mode === "stamina";
    const suffix = $("game-mode").disabled ? "Stop to change mode" : "Applies to a new session";
    $("game-mode-help").textContent = `${modeDescriptions[mode]} · ${suffix}`;
    $("structure-title").textContent = stamina ? "STAMINA STRUCTURE" : "LOOP STRUCTURE";
    $("chorus-label").textContent = stamina ? "Chorus ∞" : "Chorus";
    document.querySelector('.section-row[data-section="outro"]').hidden = stamina;
    $("structure-help").textContent = stamina
      ? "16-bar intro → 16-bar buildup → continuous chorus. Style changes every 64 bars. Tempo stays fixed."
      : "16 bars per section · 64 bars per loop. Style changes at the next loop. Tempo stays fixed.";
    if (!session) {
      $("style-key").textContent = "A new arrangement every 64 bars";
      $("loop-number").textContent = stamina ? "∞" : "01";
      $("section-progress").style.width = "0%";
      document.querySelectorAll(".section-row").forEach(el => el.classList.remove("active"));
    }
  }
  let state = "idle", session = null, audio = null, master = null, noise = null;
  let epoch = 0, bars = [], notes = [], music = [], lastTick = 0, nextBarIndex = 0, nextMusic = 0;
  let fetching = false, requestRetryAt = 0, generation = 0, audioScheduledUntil = 0;
  let lateEvents = 0, bufferPauses = 0, completed = 0, missed = 0, weightSum = 0, combo = 0, best = 0;
  let pressed = [false, false, false, false], feedbackUntil = 0, lastUi = 0, currentStyle = "";
  let lastError = "", width = 500, height = 590;
  const voices = new Set();

  const tickSeconds = (tick) => tick * 60 / (session.config.bpm * session.config.ticks_per_beat);
  const offsetSeconds = () => Math.max(-200, Math.min(200, Number($("offset").value) || 0)) / 1000;
  const elapsedAudio = () => audio ? audio.currentTime - epoch : 0;
  const playTime = () => elapsedAudio() - offsetSeconds();
  const bufferSeconds = () => session ? Math.max(0, tickSeconds(lastTick) - elapsedAudio()) : 0;

  function applyPlayView() {
    const immersive = $("play-view").value === "immersive";
    document.body.classList.toggle("immersive", immersive);
    if (immersive) window.scrollTo({top: 0, left: 0});
    resize();
  }
  async function showSettings() {
    if (state === "loading") await stop();
    else await pause();
    document.body.classList.remove("immersive");
    $("play-view").disabled = false;
    $("play-combo").hidden = true;
    resize();
    $("pause").focus({preventScroll: true});
    window.scrollTo({top: 0, left: 0});
  }
  function playTapSound(lane) {
    if (state !== "running" || !audio || !$("tap-sound").checked) return;
    for (const voice of tapVoices) if (voice.ended) tapVoices.delete(voice);
    if (tapVoices.size >= 16) {
      const oldest = tapVoices.values().next().value;
      oldest.stop(); tapVoices.delete(oldest);
    }
    const voice = PlayFeedback.tapSound(audio, master, lane, Number($("tap-volume").value) / 100);
    if (voice) { tapVoices.add(voice); tapSoundsPlayed++; }
  }
  function status(text, running = false) {
    $("play-state").innerHTML = '<span class="status-dot"></span>' + text;
    $("play-state").classList.toggle("running", running);
  }
  function overlay(title, copy) {
    $("overlay").hidden = false;
    $("overlay-title").textContent = title;
    $("overlay-copy").textContent = copy;
  }
  function error(message) {
    lastError = message;
    $("error").textContent = message;
    $("error").hidden = !message;
  }
  async function post(path, body) {
    const response = await fetch(path, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});
    const result = await response.json();
    if (!response.ok || result.error) throw new Error(result.error || `Request failed (${response.status})`);
    return result;
  }
  function addBars(incoming) {
    if (!Array.isArray(incoming) || !incoming.length) throw new Error("The generator returned no bars.");
    const barTicks = session.config.ticks_per_beat * session.config.beats_per_bar;
    if (!Number.isSafeInteger(barTicks) || barTicks <= 0) throw new Error("The session has an invalid metrical grid.");
    let expectedIndex = nextBarIndex, expectedTick = lastTick;
    // Validate the entire response before changing the committed client buffer.
    for (const bar of incoming) {
      if (!Number.isSafeInteger(bar.index) || bar.index !== expectedIndex ||
          !Number.isSafeInteger(bar.start_tick) || bar.start_tick !== expectedTick ||
          !Number.isSafeInteger(bar.end_tick) || bar.end_tick !== expectedTick + barTicks) {
        throw new Error(`Noncontiguous chart response at bar ${expectedIndex}.`);
      }
      if (!Array.isArray(bar.notes) || (bar.music !== undefined && !Array.isArray(bar.music))) {
        throw new Error(`Invalid event lists at bar ${expectedIndex}.`);
      }
      for (const event of [...bar.notes, ...(bar.music || [])]) {
        if (!Number.isSafeInteger(event.tick) || !Number.isSafeInteger(event.end_tick) ||
            event.tick < bar.start_tick || event.tick >= bar.end_tick || event.end_tick < event.tick) {
          throw new Error(`Invalid event timing at bar ${expectedIndex}.`);
        }
      }
      expectedIndex++; expectedTick = bar.end_tick;
    }
    for (const bar of incoming) {
      bars.push(bar);
      for (const note of bar.notes) notes.push({...note, status: "pending", headWeight: 0});
      const events = bar.music || bar.notes.map(note => ({...note, pitch: 60, backbone: true}));
      const holdIds = new Set(bar.notes.filter(note => note.end_tick > note.tick).map(note => note.id));
      for (let i = 0; i < events.length; i++) music.push({...events[i], chart_hold: events[i].chart_hold ?? holdIds.has(events[i].chart_note_id), style: bar.style, eventId: `${bar.index}:${i}`});
      lastTick = bar.end_tick;
      nextBarIndex = bar.index + 1;
    }
    notes.sort((a, b) => a.tick - b.tick || a.lane - b.lane);
    // Only unscheduled events can change position. Generated bars are chronological.
    const pending = music.slice(nextMusic).sort((a, b) => a.tick - b.tick);
    music = music.slice(0, nextMusic).concat(pending);
  }
  function makeNoise(context) {
    const buffer = context.createBuffer(1, context.sampleRate * 2, context.sampleRate);
    const data = buffer.getChannelData(0);
    let n = 0x21436587;
    for (let i = 0; i < data.length; i++) { n ^= n << 13; n ^= n >>> 17; n ^= n << 5; data[i] = (n >>> 0) / 2147483648 - 1; }
    return buffer;
  }
  function sourceLife(source, nodes, when, duration) {
    voices.add(source);
    source.onended = () => { voices.delete(source); for (const node of nodes) node.disconnect(); source.disconnect(); };
    source.start(when);
    source.stop(when + duration);
  }
  function percussion(role, when, velocity, event = null) {
    if (event?.drum_style) {
      const source = audio.createBufferSource();
      source.buffer = DrumSynth.createBuffer(audio, event);
      const amp = audio.createGain();
      const drumGain = Number.isFinite(event.drum_gain) ? Math.max(0, Math.min(2, event.drum_gain)) : 1;
      amp.gain.setValueAtTime(velocity * drumGain, when);
      source.connect(amp); amp.connect(master);
      sourceLife(source, [amp], when, source.buffer.duration);
      return;
    }
    const amp = audio.createGain();
    amp.connect(master);
    if (role === "kick") {
      const oscillator = audio.createOscillator();
      oscillator.type = "sine";
      oscillator.frequency.setValueAtTime(145, when);
      oscillator.frequency.exponentialRampToValueAtTime(43, when + 0.13);
      amp.gain.setValueAtTime(0.65 * velocity, when);
      amp.gain.exponentialRampToValueAtTime(0.0001, when + 0.32);
      oscillator.connect(amp);
      sourceLife(oscillator, [amp], when, 0.36);
      return;
    }
    const source = audio.createBufferSource();
    source.buffer = noise;
    const filter = audio.createBiquadFilter();
    filter.type = role === "snare" ? "bandpass" : "highpass";
    filter.frequency.value = role === "snare" ? 1700 : ["crash", "accent"].includes(role) ? 3800 : 6500;
    filter.Q.value = role === "snare" ? 0.7 : 0.6;
    const duration = role === "crash" ? 0.65 : role === "accent" ? 0.24 : role === "snare" ? 0.18 : 0.065;
    const strength = role === "snare" ? 0.3 : role === "crash" ? 0.18 : role === "accent" ? 0.16 : 0.13;
    amp.gain.setValueAtTime(strength * velocity, when);
    amp.gain.exponentialRampToValueAtTime(0.0001, when + duration);
    source.connect(filter); filter.connect(amp);
    sourceLife(source, [filter, amp], when, duration + 0.025);
  }
  function pitched(event, when, velocity) {
    const role = event.role;
    const pitch = Number.isFinite(event.pitch) ? event.pitch : 60;
    const symbolicDuration = tickSeconds(event.end_tick - event.tick);
    const duration = event.backbone && event.chart_hold ? symbolicDuration : Math.max(0.08, Math.min(6, symbolicDuration || 0.16));
    const oscillator = audio.createOscillator();
    const filter = audio.createBiquadFilter();
    const amp = audio.createGain();
    const program = event.program ?? (role === "bass" ? event.style.bass_program : event.style.lead_program) ?? 0;
    oscillator.type = role === "pad" ? "sine" : role === "bass" ? "triangle" : program % 3 === 0 ? "triangle" : "sawtooth";
    oscillator.frequency.value = 440 * Math.pow(2, (pitch - 69) / 12);
    filter.type = "lowpass";
    filter.frequency.value = role === "bass" ? 800 : role === "pad" ? 1600 : 2600 + program % 5 * 400;
    filter.Q.value = 0.7;
    const attack = Math.min(duration * 0.25, role === "pad" ? 0.08 : 0.004);
    const release = role === "pad" ? 0.3 : 0.09;
    const peak = (role === "pad" ? 0.055 : role === "bass" ? 0.25 : role === "arp" ? 0.09 : 0.14) * velocity;
    amp.gain.setValueAtTime(0, when);
    amp.gain.linearRampToValueAtTime(peak, when + attack);
    amp.gain.exponentialRampToValueAtTime(Math.max(0.0001, peak * 0.5), when + Math.max(attack, duration * 0.65));
    amp.gain.setValueAtTime(Math.max(0.0001, peak * 0.5), when + duration);
    amp.gain.exponentialRampToValueAtTime(0.0001, when + duration + release);
    oscillator.connect(filter); filter.connect(amp); amp.connect(master);
    sourceLife(oscillator, [filter, amp], when, duration + release + 0.015);
  }
  function schedule() {
    if (!audio || !session || !["running", "buffering", "paused"].includes(state)) return;
    const horizon = audio.currentTime + LOOKAHEAD;
    while (nextMusic < music.length) {
      const event = music[nextMusic];
      const when = epoch + tickSeconds(event.tick);
      if (when > horizon) break;
      if (when < audio.currentTime - 0.01) {
        lateEvents++;
        state = "interrupted";
        audio.suspend();
        status("TIMING INTERRUPTED");
        overlay("Timing interrupted", "Start a new session to restore the shared timeline.");
        error("The audio scheduler missed an event. Playback stopped before continuing with missing audio.");
        $("pause").disabled = true;
        return;
      }
      const safeWhen = Math.max(when, audio.currentTime + 0.001);
      const velocity = Math.max(0.05, Math.min(1, (event.velocity ?? 90) / 127));
      if (["kick", "snare", "hat", "crash", "accent"].includes(event.role)) percussion(event.role, safeWhen, velocity, event);
      else pitched(event, safeWhen, velocity);
      nextMusic++;
    }
    audioScheduledUntil = Math.min(tickSeconds(lastTick), elapsedAudio() + LOOKAHEAD);
  }
  async function refill() {
    if (!session || fetching || performance.now() < requestRetryAt || !["running", "paused", "buffering"].includes(state)) return;
    if (bufferSeconds() >= 18) return;
    const token = generation;
    const startBar = nextBarIndex;
    fetching = true;
    try {
      const result = await post("/api/next", {session_id: session.session_id, start_bar: startBar, count: 8});
      if (token !== generation) return;
      if (!Array.isArray(result.bars) || !result.bars.length) throw new Error("The generator returned no bars.");
      addBars(result.bars);
      error("");
      schedule();
      if (state === "buffering" && bufferSeconds() >= 8) {
        state = "paused";
        status("BUFFER READY");
        overlay("Ready to continue", "Press Resume to continue from the same clock position.");
        $("pause").textContent = "Resume";
      }
    } catch (cause) {
      if (token !== generation) return;
      error(`Generation paused: ${cause.message}. The client will retry.`);
      requestRetryAt = performance.now() + 2000;
    } finally { if (token === generation) fetching = false; }
  }
  async function pause(reason = "Session paused") {
    if (!audio || state !== "running") return;
    state = "paused";
    await audio.suspend();
    status("PAUSED");
    overlay(reason, "Press Resume when ready.");
    $("pause").textContent = "Resume";
    $("play-view").disabled = false;
    $("play-combo").hidden = true;
  }
  async function togglePause() {
    if (state === "running") return pause();
    if (state === "paused" && audio) {
      const missing = [...new Set(notes.filter(note => note.status === "holding" && !pressed[note.lane]).map(note => note.lane))];
      if (!$("autoplay").checked && missing.length) {
        overlay(`Hold ${missing.map(lane => keys[lane].slice(3)).join(" + ")} to resume`, "Keep those keys pressed, then press Space or Resume.");
        canvas.focus({preventScroll: true});
        return;
      }
      applyPlayView();
      schedule();
      if (state === "interrupted") return;
      await audio.resume();
      state = "running";
      $("play-view").disabled = true;
      status("PLAYING", true);
      $("pause").textContent = "Pause";
      $("overlay").hidden = true;
    }
  }
  async function stop() {
    generation++;
    state = "idle";
    session = null; fetching = false;
    document.body.classList.remove("immersive");
    $("play-combo").hidden = true;
    $("play-view").disabled = false;
    effects.clear();
    for (const voice of tapVoices) voice.stop();
    tapVoices.clear();
    const old = audio;
    audio = null; master = null;
    if (old && old.state !== "closed") await old.close();
    voices.clear();
    bars = []; notes = []; music = []; nextMusic = 0; lastTick = 0; nextBarIndex = 0;
    pressed.fill(false);
    document.querySelectorAll(".lane-keys span").forEach(el => el.classList.remove("pressed"));
    $("start").disabled = false; $("start").innerHTML = 'Start session <span aria-hidden="true">↗</span>';
    $("pause").disabled = true; $("stop").disabled = true;
    $("bpm").disabled = false; $("seed").disabled = false;
    $("difficulty").disabled = false;
    $("hold-mode").disabled = false; updateHoldHelp();
    $("game-mode").disabled = false; updateModeDisplay();
    $("music-style").disabled = false; updateMusicStyleHelp();
    $("difficulty-help").textContent = "Applies to a new session";
    $("pause").textContent = "Pause";
    resize();
    status("READY");
    overlay("Find the flow.", "Start a session. Use D, F, J and K to play.");
  }
  async function start() {
    await stop();
    const bpm = Number($("bpm").value), seed = Number($("seed").value), difficulty = Number($("difficulty").value);
    if (!Number.isInteger(bpm) || bpm < 80 || bpm > 280 || !Number.isSafeInteger(seed) || seed < 0) {
      error("Choose a whole-number tempo from 80 to 280 BPM and a nonnegative integer seed.");
      return;
    }
    if (!Number.isFinite(difficulty) || difficulty < 1 || difficulty > 10) {
      error("Choose a difficulty from 1.0 to 10.0.");
      return;
    }
    const holdMode = $("hold-mode").value;
    if (!Object.hasOwn(holdDescriptions, holdMode)) {
      error("Choose Rice, Rice Hybrid or LN Hybrid.");
      return;
    }
    const gameMode = $("game-mode").value;
    if (!Object.hasOwn(modeDescriptions, gameMode)) {
      error("Choose Normal or Stamina mode.");
      return;
    }
    const musicStyle = $("music-style").value;
    if (!Object.hasOwn(musicStyleNames, musicStyle)) {
      error("Choose a music style from the list.");
      return;
    }
    if (!["immersive", "debug"].includes($("play-view").value)) {
      error("Choose Play or Debug view.");
      return;
    }
    state = "loading";
    $("play-view").disabled = true;
    applyPlayView();
    $("start").disabled = true; $("bpm").disabled = true; $("seed").disabled = true;
    $("difficulty").disabled = true;
    $("hold-mode").disabled = true; updateHoldHelp();
    $("game-mode").disabled = true; updateModeDisplay();
    $("music-style").disabled = true; updateMusicStyleHelp();
    $("difficulty-help").textContent = "Preparing this difficulty";
    error(""); status("GENERATING"); overlay("Building the session", "Preparing the chart and its musical arrangement…");
    const token = generation;
    try {
      audio = new (window.AudioContext || window.webkitAudioContext)({latencyHint: "interactive"});
      await audio.resume();
      master = audio.createGain();
      master.gain.value = Number($("volume").value) / 100;
      const limiter = audio.createDynamicsCompressor();
      limiter.threshold.value = -8; limiter.knee.value = 12; limiter.ratio.value = 8;
      master.connect(limiter); limiter.connect(audio.destination);
      noise = makeNoise(audio);
      const result = await post("/api/session", {seed, bpm, difficulty, hold_mode: holdMode, game_mode: gameMode, music_style: musicStyle});
      if (token !== generation) return;
      if (!result.config || !result.session_id || !Array.isArray(result.bars)) throw new Error("Unexpected session response.");
      session = result;
      $("generator-info").textContent = (result.generator?.is_trained
        ? "Chart: trained Transformer" : "Chart: procedural baseline")
        + (result.arranger?.is_trained ? " · Music: trained Transformer" : " · Music: procedural arrangement");
      epoch = audio.currentTime + 3;
      completed = 0; missed = 0; weightSum = 0; combo = 0; best = 0; lateEvents = 0; bufferPauses = 0;
      effects.clear(); tapSoundsPlayed = 0; releaseJudgements = {}; lastJudgement = "";
      currentStyle = ""; requestRetryAt = 0;
      addBars(result.bars);
      state = "running";
      schedule();
      $("start").disabled = false; $("start").innerHTML = 'New session <span aria-hidden="true">↗</span>';
      $("pause").disabled = false; $("stop").disabled = false;
      $("difficulty-help").textContent = "Stop to change difficulty";
      status("COUNTING IN", true);
      $("connection").textContent = "LOCAL SESSION · CONNECTED";
      canvas.focus({preventScroll: true});
    } catch (cause) {
      if (token !== generation) return;
      await stop();
      error(`Unable to start: ${cause.message}`);
      overlay("Connection unavailable", "Check that the Infinite-Chart server is running.");
    }
  }
  function feedback(label, delta, color = "#b1f5cf") {
    lastJudgement = label;
    $("judgement").replaceChildren();
    $("judgement").append(document.createTextNode(label));
    if (delta !== null) {
      const timing = document.createElement("small");
      timing.textContent = `${delta >= 0 ? "+" : ""}${Math.round(delta * 1000)} ms`;
      $("judgement").append(timing);
    }
    $("judgement").style.color = color;
    $("judgement").classList.add("visible");
    feedbackUntil = performance.now() + 550;
  }
  function finish(note, weight, label, delta = null, effectKind = null) {
    if (["done", "missed"].includes(note.status)) return;
    note.status = weight ? "done" : "missed";
    note.finishedAt = playTime();
    completed++; weightSum += weight;
    if (weight) { combo++; best = Math.max(best, combo); }
    else { missed++; combo = 0; }
    const kind = effectKind || (weight ? label : "MISS");
    effects.emit(note.lane, kind, playTime());
    const gradeColor = !weight ? "#f49aa9" : label.startsWith("GREAT") ? "#8dbdff" : label.startsWith("GOOD") ? "#e8d6a2" : "#b1f5cf";
    feedback(label, delta, gradeColor);
    $("play-combo-value").textContent = combo;
    if (weight && !reducedMotion.matches) $("play-combo-value").animate?.([{transform: "scale(1.12)"}, {transform: "scale(1)"}], {duration: 150});
  }
  function finishHold(note, delta) {
    if (note.status !== "holding") return;
    const grade = ChartJudgement.gradeRelease(delta, note.headWeight);
    releaseJudgements[grade.label] = (releaseJudgements[grade.label] || 0) + 1;
    finish(note, grade.weight, grade.label, grade.delta, grade.releaseWeight ? "RELEASE" : "MISS");
  }
  function hit(lane, automatic = false) {
    if (state !== "running" || !session) return;
    const now = playTime();
    let target = null, delta = WINDOW + 1;
    for (const note of notes) {
      if (note.lane !== lane || note.status !== "pending") continue;
      const candidate = now - tickSeconds(note.tick);
      if (Math.abs(candidate) <= WINDOW + ChartJudgement.EPSILON && Math.abs(candidate) < Math.abs(delta)) { target = note; delta = candidate; }
      if (tickSeconds(note.tick) > now + WINDOW + ChartJudgement.EPSILON) break;
    }
    if (!target) return;
    if (automatic) delta = 0;
    const {weight, label} = ChartJudgement.gradeTap(delta);
    if (target.end_tick > target.tick) {
      target.status = "holding"; target.headWeight = weight; target.headDelta = delta; target.automatic = automatic;
      effects.emit(lane, "HOLD", now);
      feedback("HOLD", delta, "#b5a4ff");
    } else finish(target, weight, label, delta);
  }
  function release(lane) {
    if (state !== "running" || $("autoplay").checked) return;
    for (const note of notes) {
      if (note.lane !== lane || note.status !== "holding") continue;
      const difference = playTime() - tickSeconds(note.end_tick);
      finishHold(note, difference);
    }
  }
  function judge() {
    if (state !== "running" || !session) return;
    const now = playTime(), auto = $("autoplay").checked;
    for (const note of notes) {
      const onset = tickSeconds(note.tick), end = tickSeconds(note.end_tick);
      if (onset > now + WINDOW + ChartJudgement.EPSILON) break;
      if (note.status === "pending") {
        if (auto && now >= onset && now - onset <= WINDOW + ChartJudgement.EPSILON) hit(note.lane, true);
        else if (now > onset + WINDOW + ChartJudgement.EPSILON) finish(note, 0, "MISS");
      }
      if (note.status === "holding") {
        if (auto && now >= end) finishHold(note, 0);
        else if (ChartJudgement.releaseOverdue(now - end)) finishHold(note, now - end);
      }
    }
  }
  function rounded(x, y, w, h, radius) {
    ctx.beginPath(); ctx.roundRect(x, y, w, h, radius);
  }
  function drawNoteHead(centerX, centerY, headWidth, headHeight, lane) {
    const size = headWidth;
    if (noteShape === "rectangle") {
      rounded(centerX - headWidth / 2, centerY - headHeight / 2, headWidth, headHeight, Math.min(4, headHeight / 2));
    } else if (noteShape === "circle") {
      ctx.beginPath(); ctx.arc(centerX, centerY, size / 2, 0, Math.PI * 2);
    } else if (noteShape === "arrow") {
      ctx.save();
      ctx.translate(centerX, centerY);
      ctx.rotate([Math.PI / 2, 0, Math.PI, -Math.PI / 2][lane]);
      ctx.scale(size / 100, size / 100);
      ctx.translate(-50, -50);
      ctx.fill(arrowPath);
      ctx.restore();
      return;
    } else {
      const points = [[.5, 0], [1, .5], [.5, 1], [0, .5]];
      ctx.beginPath();
      points.forEach(([px, py], index) => {
        const x = centerX + (px - .5) * size, y = centerY + (py - .5) * size;
        if (index === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      });
      ctx.closePath();
    }
    ctx.fill();
  }
  function draw() {
    ctx.clearRect(0, 0, width, height);
    const left = width * 0.08, span = width * 0.84, laneWidth = span / 4;
    // Reserve room for a full-column head and key labels for every shape.
    // The target stays fixed when the player changes shape or size.
    const hitY = height - Math.max(64, laneWidth / 2 + 36);
    const now = session ? playTime() : 0;
    const approach = APPROACH / scrollSpeed;
    const yAt = seconds => hitY - (seconds - now) / approach * (hitY - 20);
    const gradient = ctx.createLinearGradient(0, 0, 0, height);
    gradient.addColorStop(0, "#10151e"); gradient.addColorStop(1, "#18212d");
    ctx.fillStyle = gradient; ctx.fillRect(0, 0, width, height);
    for (let lane = 0; lane < 4; lane++) {
      const x = left + lane * laneWidth;
      if (pressed[lane]) { const glow = ctx.createLinearGradient(0, hitY - 160, 0, height); glow.addColorStop(0, "#00000000"); glow.addColorStop(1, colors[lane] + "29"); ctx.fillStyle = glow; ctx.fillRect(x + 1, 0, laneWidth - 2, height); }
      ctx.strokeStyle = "#36405670"; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, height); ctx.stroke();
    }
    ctx.beginPath(); ctx.moveTo(left + span, 0); ctx.lineTo(left + span, height); ctx.stroke();
    if (session) {
      const beatSec = 60 / session.config.bpm;
      for (let beat = Math.max(0, Math.floor(now / beatSec)); beat <= (now + approach) / beatSec; beat++) {
        const y = yAt(beat * beatSec);
        ctx.strokeStyle = beat % 4 === 0 ? "#63749266" : "#46536c33";
        ctx.beginPath(); ctx.moveTo(left, y); ctx.lineTo(left + span, y); ctx.stroke();
        if (beat % 4 === 0) { ctx.fillStyle = "#5f6c83"; ctx.font = "9px Segoe UI"; ctx.textAlign = "right"; ctx.fillText(String(beat / 4 + 1).padStart(2, "0"), left - 8, y + 3); }
      }
      for (const note of notes) {
        if (note.status === "done") continue;
        const onset = tickSeconds(note.tick), end = tickSeconds(note.end_tick);
        const y = yAt(onset), tailY = yAt(end), x = left + note.lane * laneWidth + 7, w = laneWidth - 14;
        const color = note.status === "missed" ? "#a65b6a" : colors[note.lane];
        const headY = note.status === "holding" ? hitY : y;
        const headWidth = noteShape === "rectangle" ? w : laneWidth * noteSizePercent / 100;
        const headHeight = noteShape === "rectangle" ? noteThickness : headWidth;
        if (headY + headHeight / 2 < 0 || Math.min(headY - headHeight / 2, tailY - 3) > height) continue;
        ctx.globalAlpha = note.status === "missed" ? 0.35 : 1;
        if (end > onset) {
          const bodyWidth = headWidth;
          const bodyX = x + (w - bodyWidth) / 2;
          ctx.fillStyle = color + "45";
          rounded(bodyX, Math.max(-10, tailY), bodyWidth, Math.max(0, headY - Math.max(-10, tailY)), Math.min(5, bodyWidth / 2)); ctx.fill();
          ctx.fillStyle = color; rounded(bodyX, tailY - 3, bodyWidth, 5, Math.min(2, bodyWidth / 2)); ctx.fill();
        }
        ctx.fillStyle = color; drawNoteHead(x + w / 2, headY, headWidth, headHeight, note.lane);
        if (noteShape === "rectangle" && noteThickness >= 12 && w > 50 && y > 5 && note.status !== "holding") { ctx.fillStyle = "#1d2633"; ctx.textAlign = "center"; ctx.font = "8px Segoe UI"; ctx.fillText(note.role.toUpperCase(), x + w / 2, headY + 3); }
        ctx.globalAlpha = 1;
      }
    }
    ctx.fillStyle = "#dce5f3"; ctx.fillRect(left, hitY - 1, span, 2);
    for (let lane = 0; lane < 4; lane++) {
      ctx.fillStyle = pressed[lane] ? colors[lane] : colors[lane] + "48";
      rounded(left + lane * laneWidth + 7, hitY + 6, laneWidth - 14, 5, 2); ctx.fill();
    }
    effects.draw(ctx, {left, laneWidth, hitY, now, holdingLanes: new Set(notes.filter(note => note.status === "holding").map(note => note.lane)), reducedMotion: reducedMotion.matches});
    const fade = ctx.createLinearGradient(0, 0, 0, 70); fade.addColorStop(0, "#10151e"); fade.addColorStop(1, "#10151e00"); ctx.fillStyle = fade; ctx.fillRect(0, 0, width, 70);
  }
  function updateUi() {
    const time = Math.max(0, session ? playTime() : 0);
    $("elapsed").textContent = `${String(Math.floor(time / 60)).padStart(2, "0")}:${String(Math.floor(time % 60)).padStart(2, "0")}`;
    $("combo").textContent = combo;
    $("play-combo-value").textContent = combo;
    $("play-combo").hidden = !session || state !== "running" || time <= 0;
    $("focus-pause").disabled = $("pause").disabled;
    $("focus-pause").textContent = $("pause").textContent;
    $("best").textContent = best;
    $("completed").textContent = completed;
    $("missed").textContent = missed;
    const accuracy = completed ? `${(100 * weightSum / completed).toFixed(1)}%` : "—";
    $("accuracy").textContent = accuracy;
    $("play-accuracy-value").textContent = accuracy;
    $("score-mode").textContent = $("autoplay").checked ? "Autoplay demonstration" : "Manual play";
    $("buffer").textContent = session ? `${bufferSeconds().toFixed(1)} s` : "—";
    $("audio-buffer").textContent = session ? `${Math.max(0, audioScheduledUntil - elapsedAudio()).toFixed(1)} s` : "—";
    $("late-events").textContent = lateEvents;
    $("tap-sounds-count").textContent = tapSoundsPlayed;
    $("releases-count").textContent = Object.values(releaseJudgements).reduce((sum, count) => sum + count, 0);
    $("device-latency").textContent = audio && Number.isFinite(audio.outputLatency) ? `${Math.round(audio.outputLatency * 1000)} ms` : "Unreported";
    if (!session) return;
    const bar = bars.find(b => tickSeconds(b.start_tick) <= time && tickSeconds(b.end_tick) > time) || bars[0];
    if (!bar) return;
    const stamina = session.config.game_mode === "stamina";
    $("loop-number").textContent = stamina ? "∞" : String(bar.loop + 1).padStart(2, "0");
    document.querySelectorAll(".section-row").forEach(el => el.classList.toggle("active", el.dataset.section === bar.section));
    const sectionSec = session.config.bars_per_section * session.config.beats_per_bar * 60 / session.config.bpm;
    $("section-progress").style.width = stamina && bar.section === "chorus"
      ? "100%" : `${(time % sectionSec) / sectionSec * 100}%`;
    const value = Math.max(0, Math.min(1, bar.target_intensity));
    $("intensity").textContent = value.toFixed(2);
    $("intensity-fill").style.width = `${value * 100}%`;
    if (currentStyle !== `${bar.loop}:${bar.style.name}`) {
      currentStyle = `${bar.loop}:${bar.style.name}`;
      $("style-name").textContent = bar.style.name;
      const names = ["C", "C♯", "D", "E♭", "E", "F", "F♯", "G", "A♭", "A", "B♭", "B"];
      const musicStyle = bar.music_plan?.name;
      const styleLabel = musicStyle ? ` · ${musicStyle}` : "";
      $("style-key").textContent = `${names[((bar.style.key_midi ?? 60) % 12 + 12) % 12]} · ${stamina ? "Palette" : "Loop"} ${bar.loop + 1}${styleLabel}`;
    }
  }
  function frame(timestamp) {
    if (state === "running" && session) {
      const now = playTime();
      if (now < 0) overlay(String(Math.max(1, Math.ceil(-now))), $("autoplay").checked ? "Autoplay is on" : "D · F · J · K");
      else { $("overlay").hidden = true; status("PLAYING", true); judge(); }
    }
    if (performance.now() > feedbackUntil) $("judgement").classList.remove("visible");
    if (timestamp - lastUi > 100) { updateUi(); lastUi = timestamp; }
    draw();
    requestAnimationFrame(frame);
  }
  function resize() {
    const bounds = canvas.getBoundingClientRect(), ratio = Math.min(2, window.devicePixelRatio || 1);
    width = bounds.width; height = bounds.height;
    canvas.width = Math.round(width * ratio); canvas.height = Math.round(height * ratio);
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  }
  setInterval(() => {
    if (!session) return;
    if (state === "running" && bufferSeconds() < 0.8) {
      state = "buffering"; bufferPauses++;
      audio.suspend(); status("BUFFERING");
      overlay("Playback held", "Waiting for more chart data. The audio clock is paused.");
      $("pause").textContent = "Waiting…";
    }
    schedule(); refill();
    const before = playTime() - 8;
    notes = notes.filter(note => tickSeconds(note.end_tick) >= before);
    bars = bars.filter(bar => tickSeconds(bar.end_tick) >= before);
    if (nextMusic > 500) { music = music.slice(nextMusic); nextMusic = 0; }
  }, 100);
  document.addEventListener("keydown", event => {
    if (event.code === "Escape") { event.preventDefault(); if (!event.repeat) showSettings(); return; }
    if (["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement.tagName)) return;
    if (event.code === "Space") { event.preventDefault(); if (!event.repeat) togglePause(); return; }
    const lane = keys.indexOf(event.code);
    if (lane < 0) return;
    event.preventDefault();
    if (event.repeat) return;
    pressed[lane] = true;
    document.querySelector(`[data-lane="${lane}"]`).classList.add("pressed");
    playTapSound(lane);
    if (!$("autoplay").checked) hit(lane);
  });
  document.addEventListener("keyup", event => {
    const lane = keys.indexOf(event.code);
    if (lane < 0) return;
    pressed[lane] = false;
    document.querySelector(`[data-lane="${lane}"]`).classList.remove("pressed");
    release(lane);
  });
  window.addEventListener("blur", () => { pressed.fill(false); document.querySelectorAll(".lane-keys span").forEach(el => el.classList.remove("pressed")); pause("Window paused"); });
  document.addEventListener("visibilitychange", () => { if (document.hidden) pause("Tab paused"); });
  $("start").addEventListener("click", start);
  $("stop").addEventListener("click", stop);
  $("pause").addEventListener("click", togglePause);
  $("focus-pause").addEventListener("click", togglePause);
  $("focus-settings").addEventListener("click", showSettings);
  $("tap-volume").addEventListener("input", () => { $("tap-volume-value").value = `${Number($("tap-volume").value)}%`; });
  $("volume").addEventListener("input", () => { const value = Number($("volume").value); $("volume-value").value = `${value}%`; if (master) master.gain.setTargetAtTime(value / 100, audio.currentTime, 0.02); });
  $("difficulty").addEventListener("input", () => { $("difficulty-value").value = `${Number($("difficulty").value).toFixed(1)} / 10`; });
  $("hold-mode").addEventListener("change", updateHoldHelp);
  $("game-mode").addEventListener("change", updateModeDisplay);
  $("music-style").addEventListener("change", updateMusicStyleHelp);
  $("scroll-speed").addEventListener("input", () => {
    scrollSpeed = Math.max(0.5, Math.min(5, Number($("scroll-speed").value) || 1));
    $("scroll-speed-value").value = `${scrollSpeed.toFixed(1)}×`;
    $("scroll-travel").textContent = `${(APPROACH / scrollSpeed).toFixed(2)} s`;
  });
  function updateNotePreview() {
    const rectangular = noteShape === "rectangle";
    $("note-thickness-value").value = rectangular ? `${noteThickness} px` : `${noteSizePercent}%`;
    $("note-thickness-preview").style.setProperty("--note-thickness", `${noteThickness}px`);
    $("note-thickness-preview").style.setProperty("--note-size", `${noteSizePercent}%`);
    $("note-thickness-preview").dataset.shape = noteShape;
    $("note-thickness-preview").setAttribute("aria-label", rectangular
      ? `Live rectangle note preview at ${noteThickness} pixels thick`
      : `Live ${noteShape} note preview at ${noteSizePercent}% of column width`);
  }
  function updateNoteSizeControl() {
    const rectangular = noteShape === "rectangle";
    const control = $("note-thickness");
    const label = rectangular ? "Note thickness" : "Note size";
    $("note-size-label").textContent = label;
    control.setAttribute("aria-label", label);
    control.min = rectangular ? "4" : "25";
    control.max = rectangular ? "32" : "100";
    control.value = rectangular ? noteThickness : noteSizePercent;
    $("note-thickness-help").textContent = rectangular
      ? "Live preview · Applies immediately" : "Live preview · 100% fills the column";
    updateNotePreview();
  }
  $("note-thickness").addEventListener("input", () => {
    if (noteShape === "rectangle") {
      noteThickness = Math.round(Math.max(4, Math.min(32, Number($("note-thickness").value) || 14)));
    } else {
      noteSizePercent = Math.round(Math.max(25, Math.min(100, Number($("note-thickness").value) || 75)));
    }
    updateNotePreview();
  });
  $("note-shape").addEventListener("change", () => {
    noteShape = $("note-shape").value;
    updateNoteSizeControl();
  });
  $("autoplay").addEventListener("change", () => {
    for (const note of notes) if (note.status === "holding") note.automatic = $("autoplay").checked;
    if (!$("autoplay").checked && notes.some(note => note.status === "holding" && !pressed[note.lane])) pause("Re-grip the held keys before resuming");
  });
  window.infiniteChartDiagnostics = () => ({state, session_id: session?.session_id ?? null, elapsed_seconds: session ? playTime() : 0, scroll_speed_multiplier: scrollSpeed, note_travel_seconds: APPROACH / scrollSpeed, note_thickness_px: noteThickness, note_size_percent: noteSizePercent, note_shape: noteShape, buffer_seconds: bufferSeconds(), next_bar_index: nextBarIndex, late_audio_events: lateEvents, buffer_pauses: bufferPauses, retained_bars: bars.length, retained_notes: notes.length, retained_music_events: music.length, live_audio_sources: voices.size, completed_notes: completed, missed_notes: missed, accuracy: completed ? weightSum / completed : null, autoplay: $("autoplay").checked, play_view: $("play-view").value, immersive: document.body.classList.contains("immersive"), tap_sounds_played: tapSoundsPlayed, release_judgements: {...releaseJudgements}, last_judgement: lastJudgement, active_effects: effects.count, last_error: lastError, config: session?.config ?? null});
  window.addEventListener("resize", resize);
  new ResizeObserver(resize).observe($("playfield"));
  resize(); requestAnimationFrame(frame);
})();
