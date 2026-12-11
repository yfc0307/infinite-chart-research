/* Original procedural one-shot kits. No external samples are used. */
(function (root, factory) {
  "use strict";
  const api = factory();
  if (typeof module === "object" && module.exports) module.exports = api;
  else root.DrumSynth = api;
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  "use strict";
  // Parameters match drum_synthesis.py and are verified by cross-runtime tests.
  const KITS = Object.freeze({
    edm:           [48,180,.120,.027,.22,1.6,185,.055,7200,.45,.35,.030,.22],
    lofi:          [42,100,.080,.045,.035,1.2,155,.075,2100,.65,.06,.045,.10],
    metal:         [58,220,.065,.014,.65,1.8,235,.085,9800,.75,.00,.027,.38],
    house:         [50,140,.105,.025,.12,1.2,205,.065,7800,.30,.68,.040,.26],
    techno:        [43,150,.155,.035,.28,2.7,175,.055,6800,.40,.15,.025,.44],
    drum_bass:     [62,180,.060,.018,.43,1.6,270,.042,10500,.60,.12,.022,.32],
    trap:          [38,130,.180,.045,.10,1.3,210,.038,8800,.25,.48,.018,.18],
    acoustic_rock: [57,125,.090,.032,.25,1.1,185,.115,8600,.90,.00,.050,.48],
    jazz_brushes:  [63,105,.065,.038,.025,1.0,165,.125,3400,.22,.00,.065,.08],
  });
  const ROLES = Object.freeze(["kick", "snare", "hat", "accent", "crash"]);
  const GAINS = {kick:.62,snare:.30,hat:.13,accent:.18,crash:.20};
  const buffers = new WeakMap();

  function parameters(event, sampleRate) {
    const style = event.drum_style, role = event.role, variant = event.drum_variant ?? 0;
    if (!Object.hasOwn(KITS, style) || !ROLES.includes(role)) throw new RangeError("Unknown drum kit or role");
    if (!Number.isInteger(variant) || variant < 0 || variant > 3) throw new RangeError("Invalid drum variant");
    if (!Number.isInteger(sampleRate) || sampleRate < 8000 || sampleRate > 96000) throw new RangeError("Invalid sample rate");
    const p = KITS[style], scale = .96 + .025 * variant;
    const decay = (role === "kick" ? p[2] : role === "snare" ? p[7] : p[11] * {hat:1,accent:3.2,crash:6.5}[role]) * scale;
    return {style,role,variant,p,decay,duration:Math.min(1.4,Math.max(.08,decay * 7 + .025))};
  }

  function renderSamples(event, sampleRate) {
    const {style,role,variant,p,decay,duration} = parameters(event,sampleRate);
    // Match the exporter's round-to-even allocation at an exact half sample.
    const exactSize = duration * sampleRate, floorSize = Math.floor(exactSize);
    const size = floorSize + (exactSize - floorSize > .5 || (exactSize - floorSize === .5 && floorSize % 2) ? 1 : 0);
    const data = new Float32Array(Math.max(1,size));
    const detune = 1 + (variant - 1.5) * .008;
    let seed = (0x6D2B79F5 ^ ((Object.keys(KITS).indexOf(style) + 1) * 7919) ^ ((ROLES.indexOf(role) + 1) * 104729) ^ ((variant + 1) * 15485863)) >>> 0;
    const cutoff = Math.min(.43 * sampleRate,p[8]);
    const alpha = 1 - Math.exp(-2 * Math.PI * cutoff / sampleRate);
    let low = 0, previousLow = 0, phase = .12;
    const gain = GAINS[role] * (style === "jazz_brushes" ? .78 : 1);
    for (let index = 0; index < data.length; index++) {
      const t = index / sampleRate;
      seed ^= seed << 13; seed ^= seed >>> 17; seed ^= seed << 5; seed >>>= 0;
      const noise = seed / 2147483648 - 1;
      low += alpha * (noise - low);
      const high = low - previousLow; previousLow = low;
      const attack = Math.min(1,(t + 1 / sampleRate) / .0004);
      const ending = Math.min(1,Math.max(0,(duration - t) / .008));
      let value;
      if (role === "kick") {
        const frequency = detune * (p[0] + (p[1] - p[0]) * Math.exp(-t / p[3]));
        phase += 2 * Math.PI * frequency / sampleRate;
        const body = (Math.sin(phase) + .10 * Math.sin(2 * phase)) * Math.exp(-t / decay);
        const click = p[4] * high * Math.exp(-t / .006);
        value = Math.tanh((body + click) * p[5]) / Math.tanh(p[5]);
      } else if (role === "snare") {
        const frequency = p[6] * detune;
        const body = p[9] * (.65 * Math.sin(2 * Math.PI * frequency * t) + .35 * Math.sin(2 * Math.PI * frequency * 1.47 * t)) * Math.exp(-t / (decay * .75));
        const envelope = Math.exp(-t / decay);
        const clap = [.009,.018].reduce((sum,offset)=>sum + (t >= offset ? Math.exp(-(t - offset) / (decay * .65)) : 0),0);
        const texture = ["lofi","jazz_brushes"].includes(style) ? low : .35 * low + .8 * high;
        value = Math.tanh((body + texture * (envelope + p[10] * clap)) * Math.min(1.6,p[5]));
      } else {
        const metallic = [4211,5987,7823].reduce((sum,frequency)=>sum + Math.sin(2 * Math.PI * frequency * detune * t),0) / 3;
        const texture = ["lofi","jazz_brushes"].includes(style) ? .85 * low : .25 * low + .9 * high;
        value = (texture + p[12] * metallic) * Math.exp(-t / decay);
        if (role === "accent") value += .10 * Math.sin(2 * Math.PI * 680 * detune * t) * Math.exp(-t / .035);
      }
      data[index] = value * gain * attack * ending;
    }
    return data;
  }

  function createBuffer(context,event) {
    const {style,role,variant} = parameters(event,context.sampleRate);
    let cache = buffers.get(context);
    if (!cache) { cache = new Map(); buffers.set(context,cache); }
    const key = `${style}:${role}:${variant}`;
    if (!cache.has(key)) {
      const samples = renderSamples(event,context.sampleRate);
      const buffer = context.createBuffer(1,samples.length,context.sampleRate);
      buffer.getChannelData(0).set(samples);
      cache.set(key,buffer);
    }
    return cache.get(key);
  }
  return Object.freeze({createBuffer,renderSamples,styles:Object.freeze(Object.keys(KITS)),roles:ROLES,version:"procedural_drum_kits_v1"});
});
