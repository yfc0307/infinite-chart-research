"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");
const ChartJudgement = require("../web/judgement.js");
const PlayFeedback = require("../web/play-feedback.js");

function playerHarness() {
  const defaults = {offset: "0", volume: "25", "tap-volume": "35", "play-view": "immersive", "game-mode": "normal", "hold-mode": "rice_hybrid"};
  const elements = new Map(), documentListeners = new Map(), windowListeners = new Map();
  let document;
  function element(id, tagName = "DIV") {
    if (elements.has(id)) return elements.get(id);
    const classes = new Set(), events = new Map();
    const target = {
      id, tagName, value: defaults[id] ?? "0", checked: id === "tap-sound", disabled: false, hidden: false,
      textContent: "", innerHTML: "", dataset: {}, children: [], attributes: {}, events,
      style: {setProperty(key, value) { this[key] = value; }},
      classList: {add(...names) { names.forEach(name => classes.add(name)); }, remove(...names) { names.forEach(name => classes.delete(name)); }, contains(name) { return classes.has(name); }, toggle(name, force) { const active = force ?? !classes.has(name); if (active) classes.add(name); else classes.delete(name); return active; }},
      addEventListener(name, callback) { events.set(name, callback); },
      setAttribute(name, value) { this.attributes[name] = String(value); },
      removeAttribute(name) { delete this.attributes[name]; },
      getAttribute(name) { return this.attributes[name] ?? null; },
      replaceChildren(...children) { this.children = children; },
      append(...children) { this.children.push(...children); },
      focus() { document.activeElement = this; },
      animate() { return {cancel() {}}; },
      getBoundingClientRect() { return {width: 600, height: 650, top: 0, left: 0}; },
      getContext() { return {setTransform() {}}; },
    };
    elements.set(id, target);
    return target;
  }
  document = {
    activeElement: element("chart", "CANVAS"), body: element("body", "BODY"), hidden: false,
    getElementById: id => element(id),
    createElement: name => element(`created-${elements.size}`, name.toUpperCase()),
    createTextNode: text => ({textContent: text}),
    querySelector: selector => element(selector),
    querySelectorAll: selector => selector === ".section-row"
      ? ["intro", "buildup", "chorus", "outro"].map(section => { const row = element(`section-${section}`); row.dataset.section = section; return row; })
      : selector === ".lane-keys span" ? [0, 1, 2, 3].map(lane => element(`[data-lane="${lane}"]`)) : [],
    addEventListener(name, callback) { documentListeners.set(name, callback); },
  };
  const parameter = () => ({value: 0, setValueAtTime() {}, exponentialRampToValueAtTime() {}, linearRampToValueAtTime() {}, setTargetAtTime() {}});
  const node = () => ({connect() {}, disconnect() {}, gain: parameter(), frequency: parameter(), start() {}, stop() {}, onended: null});
  const audio = {currentTime: 0, state: "running", outputLatency: .04,
    createOscillator: node, createGain: node,
    async suspend() { this.state = "suspended"; }, async resume() { this.state = "running"; }, async close() { this.state = "closed"; }};
  const sandbox = {
    document, ChartJudgement, PlayFeedback, console, __audio: audio, __master: node(),
    performance: {now: () => audio.currentTime * 1000},
    requestAnimationFrame() {}, setInterval() {},
    ResizeObserver: class { observe() {} }, Path2D: class {},
    devicePixelRatio: 1, matchMedia: () => ({matches: false}), scrollTo() {},
    addEventListener(name, callback) { windowListeners.set(name, callback); },
  };
  sandbox.window = sandbox;
  const hooks = `
    window.__test = {
      configure(input, autoplay = false) {
        state = "running"; session = {session_id: "test", config: {bpm: 120, ticks_per_beat: 480, beats_per_bar: 4, bars_per_section: 16, game_mode: "normal"}};
        audio = __audio; audio.state = "running"; audio.currentTime = 0; master = __master; epoch = 0;
        notes = input.map(n => ({id: "n", lane: 0, tick: 960, end_tick: 1920, role: "lead", velocity: 90, status: "pending", headWeight: 0, ...n}));
        bars = []; music = []; nextMusic = 0; lastTick = 100000;
        completed = 0; missed = 0; weightSum = 0; combo = 0; best = 0; tapSoundsPlayed = 0; releaseJudgements = {}; pressed.fill(false); effects.clear();
        $("autoplay").checked = autoplay;
      },
      at(time) { audio.currentTime = time; },
      snapshot() { return {state, completed, missed, weightSum, combo, best, tapSoundsPlayed, lastJudgement, pressed: [...pressed], notes: notes.map(note => ({...note})), releaseJudgements: {...releaseJudgements}}; },
      judge, pause, togglePause, updateUi, showSettings, applyPlayView
    };
  `;
  const source = fs.readFileSync(path.join(__dirname, "../web/app.js"), "utf8");
  assert.match(source, /\}\)\(\);\s*$/);
  vm.runInNewContext(source.replace(/\}\)\(\);\s*$/, `${hooks}\n})();`), sandbox, {filename: "app.js"});
  const api = sandbox.__test;
  api.configure([{}]);
  return {
    ...api, element,
    key(type, code, repeat = false) { return documentListeners.get(type)({code, repeat, preventDefault() {}}); },
    async toggleAutoplay(checked) { element("autoplay").checked = checked; element("autoplay").events.get("change")(); await Promise.resolve(); },
    blur() { windowListeners.get("blur")(); },
    async settled() { await Promise.resolve(); await Promise.resolve(); },
  };
}

test("manual key-up earns a distinct tail grade and completes a hold exactly once", () => {
  const p = playerHarness();
  p.at(1); p.key("keydown", "KeyD");
  assert.equal(p.snapshot().notes[0].status, "holding");
  p.at(2); p.judge();
  assert.equal(p.snapshot().completed, 0, "holding beyond the tail is not automatic success");
  p.at(2.08); p.key("keyup", "KeyD");
  assert.equal(p.snapshot().lastJudgement, "GREAT RELEASE");
  assert.equal(p.snapshot().weightSum, .75);
  assert.equal(p.snapshot().completed, 1);
  assert.equal(p.snapshot().combo, 1);
  p.key("keyup", "KeyD"); p.at(3); p.judge();
  assert.equal(p.snapshot().completed, 1);
  assert.equal(p.snapshot().releaseJudgements["GREAT RELEASE"], 1);
});

test("early release and continued overholding both fail through real key events", () => {
  const early = playerHarness();
  early.at(1); early.key("keydown", "KeyD");
  early.at(1.849); early.key("keyup", "KeyD");
  assert.equal(early.snapshot().lastJudgement, "EARLY RELEASE");
  assert.equal(early.snapshot().missed, 1);
  assert.equal(early.snapshot().weightSum, 0);

  const late = playerHarness();
  late.at(1); late.key("keydown", "KeyD");
  late.at(2.15); late.judge();
  assert.equal(late.snapshot().completed, 0);
  late.at(2.151); late.judge();
  assert.equal(late.snapshot().lastJudgement, "LATE RELEASE");
  assert.equal(late.snapshot().missed, 1);
  late.key("keyup", "KeyD"); late.judge();
  assert.equal(late.snapshot().completed, 1);
});

test("head grade limits hold score while feedback reports the actual release grade", () => {
  const p = playerHarness();
  p.at(1.08); p.key("keydown", "KeyD");
  p.at(2); p.key("keyup", "KeyD");
  assert.equal(p.snapshot().lastJudgement, "PERFECT RELEASE");
  assert.equal(p.snapshot().weightSum, .75);
  assert.equal(p.snapshot().missed, 0);
});

test("autoplay judges a scheduled tail without requiring a physical release", () => {
  const p = playerHarness();
  p.configure([{}], true);
  p.at(1.02); p.judge();
  p.at(2.02); p.judge();
  assert.equal(p.snapshot().lastJudgement, "PERFECT RELEASE");
  assert.equal(p.snapshot().weightSum, 1);
  assert.equal(p.snapshot().completed, 1);
  assert.equal(p.snapshot().tapSoundsPlayed, 0);
});

test("paused key-up does not score and resume requires re-gripping the held lane", async () => {
  const p = playerHarness();
  p.at(1); p.key("keydown", "KeyD");
  p.at(1.5); await p.pause();
  p.key("keyup", "KeyD");
  assert.equal(p.snapshot().completed, 0);
  await p.togglePause();
  assert.equal(p.snapshot().state, "paused");
  assert.match(p.element("overlay-title").textContent, /Hold D to resume/);
  const sounds = p.snapshot().tapSoundsPlayed;
  p.key("keydown", "KeyD");
  assert.equal(p.snapshot().tapSoundsPlayed, sounds, "re-gripping a paused hold is silent");
  assert.equal(p.snapshot().notes[0].headDelta, 0);
  p.key("keydown", "Space"); await p.settled();
  assert.equal(p.snapshot().state, "running");
  p.at(2); p.key("keyup", "KeyD");
  assert.equal(p.snapshot().weightSum, 1);
  assert.equal(p.snapshot().completed, 1);
});

test("turning off autoplay during a hold pauses for a manual re-grip", async () => {
  const p = playerHarness();
  p.configure([{}], true);
  p.at(1); p.judge();
  p.at(1.4); await p.toggleAutoplay(false);
  assert.equal(p.snapshot().state, "paused");
  assert.equal(p.snapshot().notes[0].automatic, false);
  await p.togglePause();
  assert.equal(p.snapshot().state, "paused");
  p.key("keydown", "KeyD");
  await p.togglePause();
  p.at(2.12); p.key("keyup", "KeyD");
  assert.equal(p.snapshot().lastJudgement, "GOOD RELEASE");
  assert.equal(p.snapshot().weightSum, .4);
});

test("physical tap sounds ignore key repeats, key-up and paused inputs", async () => {
  const p = playerHarness();
  p.configure([{end_tick: 960}]);
  p.at(1); p.key("keydown", "KeyD");
  assert.equal(p.snapshot().tapSoundsPlayed, 1);
  p.key("keydown", "KeyD", true); p.key("keyup", "KeyD");
  assert.equal(p.snapshot().tapSoundsPlayed, 1);
  await p.pause(); p.key("keydown", "KeyF");
  assert.equal(p.snapshot().tapSoundsPlayed, 1);
});

test("losing focus pauses and clears held keys without awarding a tail", async () => {
  const p = playerHarness();
  p.at(1); p.key("keydown", "KeyD"); p.at(1.5);
  p.blur(); await p.settled();
  assert.equal(p.snapshot().state, "paused");
  assert.equal(p.snapshot().pressed[0], false);
  assert.equal(p.snapshot().completed, 0);
  await p.togglePause();
  assert.equal(p.snapshot().state, "paused");
});
