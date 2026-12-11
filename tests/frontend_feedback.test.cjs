"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const {Effects, tapSound} = require("../web/play-feedback.js");

function drawingContext() {
  const stack = [], calls = [];
  const context = {
    globalAlpha: .7, globalCompositeOperation: "source-over", lineWidth: 1,
    save() { stack.push([this.globalAlpha, this.globalCompositeOperation, this.lineWidth]); },
    restore() { [this.globalAlpha, this.globalCompositeOperation, this.lineWidth] = stack.pop(); },
    createLinearGradient() { return {addColorStop() {}}; },
    fillRect(...args) { assert.ok(args.every(Number.isFinite)); calls.push(["fill", ...args]); },
    beginPath() {},
    ellipse(...args) { assert.ok(args.every(Number.isFinite)); calls.push(["ellipse", ...args]); },
    stroke() {},
  };
  return {context, calls, stack};
}

test("a long dense stream has bounded feedback and expires completely", () => {
  const effects = new Effects({maxEffects: 12});
  for (let index = 0; index < 1000; index++) effects.emit(index % 4, "PERFECT", index * .0001);
  assert.equal(effects.count, 12);
  const {context, stack} = drawingContext();
  effects.draw(context, {left: 20, laneWidth: 100, hitY: 500, now: .2});
  assert.equal(effects.count, 12);
  assert.equal(context.globalAlpha, .7);
  assert.equal(context.globalCompositeOperation, "source-over");
  assert.equal(stack.length, 0);
  effects.draw(context, {left: 20, laneWidth: 100, hitY: 500, now: 1});
  assert.equal(effects.count, 0);
});

test("invalid events and a reset playback clock cannot retain stale flashes", () => {
  const effects = new Effects();
  assert.equal(effects.emit(4, "HOLD", 0), false);
  assert.equal(effects.emit(0, "unknown", 0), false);
  assert.equal(effects.emit(0, "HOLD", NaN), false);
  effects.emit(0, "GREAT RELEASE", 50);
  const {context} = drawingContext();
  effects.draw(context, {left: 0, laneWidth: 70, hitY: 500, now: 0});
  assert.equal(effects.count, 0);
  effects.emit(2, "HOLD", 0);
  effects.clear();
  assert.equal(effects.count, 0);
});

test("held lane feedback is continuous without allocating transient effects", () => {
  const effects = new Effects();
  const {context, calls} = drawingContext();
  for (let frame = 0; frame < 120; frame++) {
    effects.draw(context, {left: 0, laneWidth: 90, hitY: 450, now: frame / 60,
      holdingLanes: [false, true, false, true], reducedMotion: true});
  }
  assert.equal(effects.count, 0);
  assert.ok(calls.length > 0);
  assert.ok(calls.every(call => call[1] >= 90));
});

function soundContext(state = "running") {
  const nodes = [];
  function parameter() {
    return {events: [], setValueAtTime(value, time) { this.events.push([value, time]); },
      linearRampToValueAtTime(value, time) { this.events.push([value, time]); },
      exponentialRampToValueAtTime(value, time) { this.events.push([value, time]); }};
  }
  const context = {
    state, currentTime: 10,
    createOscillator() {
      const node = {frequency: parameter(), disconnected: 0, starts: [], stops: [],
        connect(target) { this.target = target; }, disconnect() { this.disconnected++; },
        start(time) { this.starts.push(time); }, stop(time) { this.stops.push(time); }};
      nodes.push(node); return node;
    },
    createGain() {
      const node = {gain: parameter(), disconnected: 0,
        connect(target) { this.target = target; }, disconnect() { this.disconnected++; }};
      nodes.push(node); return node;
    },
  };
  return {context, nodes};
}

test("muted, suspended and invalid presses allocate no audio nodes", () => {
  const {context, nodes} = soundContext();
  const destination = {};
  assert.equal(tapSound(context, destination, 0, 0), null);
  assert.equal(tapSound(context, destination, 4, 1), null);
  assert.equal(tapSound(context, destination, 0, NaN), null);
  context.state = "suspended";
  assert.equal(tapSound(context, destination, 0, 1), null);
  assert.equal(nodes.length, 0);
});

test("tap synthesis is immediate, bounded and cleans up exactly once", () => {
  const {context, nodes} = soundContext();
  const destination = Object.freeze({});
  const voice = tapSound(context, destination, 2, 5);
  assert.ok(voice);
  assert.equal(nodes[0].starts.length, 1);
  assert.ok(nodes[0].starts[0] >= context.currentTime && nodes[0].starts[0] <= context.currentTime + .002);
  assert.ok(nodes[0].stops[0] - nodes[0].starts[0] < .05);
  assert.ok(nodes[1].gain.events.every(([value]) => value > 0 && value <= .12));
  assert.equal(nodes[1].target, destination);
  nodes[0].onended();
  voice.stop();
  assert.equal(voice.ended, true);
  assert.equal(nodes[0].disconnected, 1);
  assert.equal(nodes[1].disconnected, 1);
});

test("stopping an active tap voice disposes it before its scheduled end", () => {
  const {context, nodes} = soundContext();
  const voice = tapSound(context, {}, 1, .35);
  voice.stop();
  voice.stop();
  assert.equal(nodes[0].stops.at(-1), context.currentTime);
  assert.equal(nodes[0].stops.length, 2);
  assert.equal(nodes[0].disconnected, 1);
  assert.equal(nodes[1].disconnected, 1);
});
