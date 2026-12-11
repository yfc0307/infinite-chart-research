"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const drums = require("../web/drum-synth.js");

function context(sampleRate=24000) {
  return {sampleRate,allocations:0,createBuffer(channels,length,rate){
    this.allocations++;
    const samples = new Float32Array(length);
    return {duration:length/rate,length,sampleRate:rate,getChannelData(){return samples;}};
  }};
}

test("drum buffers are reused across velocities and gains, with context-local ownership",()=>{
  const audio = context(), event = {drum_style:"house",role:"kick",drum_variant:0};
  const first = drums.createBuffer(audio,event);
  assert.equal(first,drums.createBuffer(audio,{...event,velocity:10,drum_gain:.1}));
  assert.equal(audio.allocations,1);
  assert.notEqual(first,drums.createBuffer(context(),event));
  assert.notEqual(first,drums.createBuffer(audio,{...event,drum_variant:1}));
});

test("kit changes produce finite distinct one-shots without a delayed attack",()=>{
  const signatures = new Set();
  for(const drum_style of drums.styles){
    const samples = drums.renderSamples({drum_style,role:"snare",drum_variant:0},8000);
    assert.ok(samples.length>=640&&samples.length<=11200);
    assert.ok(samples.every(Number.isFinite));
    assert.ok(samples.slice(0,40).some(value=>Math.abs(value)>.01));
    signatures.add(Array.from(samples.slice(0,32)).join(","));
  }
  assert.equal(signatures.size,9);
});

test("invalid kit and variant never allocate an audio buffer",()=>{
  const audio = context();
  assert.throws(()=>drums.createBuffer(audio,{drum_style:"unknown",role:"kick"}),RangeError);
  assert.throws(()=>drums.createBuffer(audio,{drum_style:"edm",role:"kick",drum_variant:5}),RangeError);
  assert.equal(audio.allocations,0);
});
