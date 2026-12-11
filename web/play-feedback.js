/* Lightweight feedback for the local player. All times are in seconds. */
(function (root, factory) {
  "use strict";
  const api = factory();
  if (typeof module === "object" && module.exports) module.exports = api;
  else root.PlayFeedback = api;
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  "use strict";

  const STYLES = Object.freeze({
    PERFECT: {color: "#b1f5cf", duration: .32, sparks: 6},
    GREAT: {color: "#8dbdff", duration: .28, sparks: 4},
    GOOD: {color: "#c7cfdf", duration: .22, sparks: 0},
    HOLD: {color: "#b5a4ff", duration: .30, sparks: 4},
    RELEASE: {color: "#b1f5cf", duration: .32, sparks: 6},
    MISS: {color: "#f49aa9", duration: .18, sparks: 0},
  });
  const validLane = lane => Number.isInteger(lane) && lane >= 0 && lane < 4;
  const finite = value => typeof value === "number" && Number.isFinite(value);

  function feedbackKind(kind) {
    const text = String(kind).trim().toUpperCase();
    if (Object.hasOwn(STYLES, text)) return text;
    if (text.startsWith("PERFECT")) return "PERFECT";
    if (text.startsWith("GREAT")) return "GREAT";
    if (text.startsWith("GOOD")) return "GOOD";
    if (text.includes("MISSED") || text.includes("EARLY") || text.includes("LATE")) return "MISS";
    return null;
  }

  function activeLanes(values) {
    if (Array.isArray(values) && values.length === 4 && values.every(value => typeof value === "boolean")) {
      return values.flatMap((active, lane) => active ? [lane] : []);
    }
    return Array.from(new Set(values || [])).filter(validLane);
  }

  class Effects {
    constructor(options = {}) {
      const maximum = options.maxEffects;
      this.maximum = Number.isInteger(maximum) ? Math.max(1, Math.min(128, maximum)) : 48;
      this.events = [];
      this.lastTime = null;
    }

    get count() { return this.events.length; }

    clear() {
      this.events.length = 0;
      this.lastTime = null;
    }

    prune(now) {
      // A new playback epoch cannot retain flashes from the previous session.
      if (this.lastTime !== null && now < this.lastTime) this.events.length = 0;
      this.lastTime = now;
      this.events = this.events.filter(event => now - event.time < STYLES[event.kind].duration);
    }

    emit(lane, kind, now) {
      const normalized = feedbackKind(kind);
      if (!validLane(lane) || !normalized || !finite(now)) return false;
      this.prune(now);
      if (this.events.length >= this.maximum) this.events.shift();
      this.events.push({lane, kind: normalized, time: now});
      return true;
    }

    draw(ctx, options) {
      const {left, laneWidth, hitY, now, holdingLanes = [], reducedMotion = false} = options;
      if (!ctx || ![left, laneWidth, hitY, now].every(finite) || laneWidth <= 0) return;
      this.prune(now);
      ctx.save();
      ctx.globalCompositeOperation = "lighter";

      for (const lane of activeLanes(holdingLanes)) {
        const x = left + lane * laneWidth;
        const glow = ctx.createLinearGradient(0, hitY - 94, 0, hitY + 10);
        glow.addColorStop(0, "#b5a4ff00");
        glow.addColorStop(1, "#b5a4ff");
        ctx.globalAlpha = reducedMotion ? .12 : .13 + .025 * Math.sin(now * 7);
        ctx.fillStyle = glow;
        ctx.fillRect(x + laneWidth * .14, hitY - 94, laneWidth * .72, 104);
        ctx.globalAlpha = .55;
        ctx.fillStyle = "#d2c7ff";
        ctx.fillRect(x + laneWidth * .17, hitY - 2, laneWidth * .66, 4);
      }

      for (const event of this.events) {
        const style = STYLES[event.kind];
        const elapsed = Math.max(0, now - event.time);
        const progress = Math.min(1, elapsed / style.duration);
        const opacity = (1 - progress) ** 2;
        const centerX = left + (event.lane + .5) * laneWidth;
        const scale = reducedMotion ? .72 : .36 + .54 * progress;
        const radiusX = Math.max(3, laneWidth * .45 * scale);
        const radiusY = Math.max(3, Math.min(24, laneWidth * .15) * scale);
        ctx.strokeStyle = style.color;
        ctx.fillStyle = style.color;
        ctx.globalAlpha = .85 * opacity;
        ctx.lineWidth = event.kind === "PERFECT" || event.kind === "RELEASE" ? 2.5 : 2;
        ctx.beginPath();
        ctx.ellipse(centerX, hitY, radiusX, radiusY, 0, 0, Math.PI * 2);
        ctx.stroke();
        ctx.globalAlpha = .55 * opacity;
        ctx.fillRect(centerX - laneWidth * .28, hitY - 2, laneWidth * .56, 4);

        if (!reducedMotion) {
          for (let index = 0; index < style.sparks; index++) {
            const angle = -Math.PI + (index + .5) * Math.PI / style.sparks;
            const travel = 9 + progress * Math.min(50, laneWidth * .4);
            const x = centerX + Math.cos(angle) * travel;
            const y = hitY + Math.sin(angle) * travel;
            const size = 1.5 + 1.5 * (1 - progress);
            ctx.globalAlpha = .7 * opacity;
            ctx.fillRect(x - size / 2, y - size / 2, size, size);
          }
        }
      }
      ctx.restore();
    }
  }

  function tapSound(context, destination, lane, volume = .35) {
    // Root input handling decides when a physical press is eligible for sound.
    // The click uses the audio clock immediately and never changes music timing.
    if (!context || context.state !== "running" || !destination || !validLane(lane) || !finite(volume)) return null;
    const strength = Math.max(0, Math.min(1, volume));
    if (!strength) return null;
    let source = null, gain = null, ended = false;
    const clean = () => {
      if (ended) return;
      ended = true;
      if (source) source.disconnect();
      if (gain) gain.disconnect();
    };
    try {
      const when = context.currentTime + .001;
      source = context.createOscillator();
      gain = context.createGain();
      source.type = "triangle";
      source.frequency.setValueAtTime(1250 + lane * 90, when);
      source.frequency.exponentialRampToValueAtTime(430 + lane * 35, when + .027);
      gain.gain.setValueAtTime(.0001, when);
      gain.gain.linearRampToValueAtTime(.12 * strength, when + .0015);
      gain.gain.exponentialRampToValueAtTime(.0001, when + .037);
      source.connect(gain);
      gain.connect(destination);
      source.onended = clean;
      source.start(when);
      source.stop(when + .045);
      return {
        get ended() { return ended; },
        stop() {
          if (ended) return;
          try { source.stop(context.currentTime); } catch (_) { /* The audio context may already be closed. */ }
          finally { clean(); }
        },
      };
    } catch (_) {
      clean();
      return null;
    }
  }

  return Object.freeze({Effects, tapSound});
});
