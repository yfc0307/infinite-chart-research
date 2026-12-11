"use strict";

(function (root, factory) {
  const api = factory();
  if (typeof module === "object" && module.exports) module.exports = api;
  else root.ChartJudgement = api;
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  const WINDOWS = Object.freeze({perfect: 0.045, great: 0.090, good: 0.150});
  // Absolute clock subtraction can move an exact boundary by a few ULPs.
  const EPSILON = 1e-9;

  function requireDelta(delta) {
    if (!Number.isFinite(delta)) throw new TypeError("Judgement delta must be finite seconds");
  }

  function timingWeight(delta) {
    const absolute = Math.abs(delta);
    if (absolute <= WINDOWS.perfect + EPSILON) return 1;
    if (absolute <= WINDOWS.great + EPSILON) return 0.75;
    if (absolute <= WINDOWS.good + EPSILON) return 0.4;
    return 0;
  }

  function gradeTap(delta) {
    requireDelta(delta);
    const weight = timingWeight(delta);
    const label = weight === 1 ? "PERFECT" : weight === 0.75 ? "GREAT" : weight === 0.4 ? "GOOD" : "MISS";
    return {weight, label, delta};
  }

  function gradeRelease(delta, headWeight = 1) {
    requireDelta(delta);
    if (!Number.isFinite(headWeight) || headWeight < 0 || headWeight > 1) {
      throw new RangeError("Hold head weight must be a finite number from 0 to 1");
    }
    const releaseWeight = timingWeight(delta);
    const label = releaseWeight === 1 ? "PERFECT RELEASE"
      : releaseWeight === 0.75 ? "GREAT RELEASE"
      : releaseWeight === 0.4 ? "GOOD RELEASE"
      : delta < 0 ? "EARLY RELEASE" : "LATE RELEASE";
    return {weight: Math.min(headWeight, releaseWeight), releaseWeight, label, delta};
  }

  function releaseOverdue(delta) {
    requireDelta(delta);
    return delta > WINDOWS.good + EPSILON;
  }

  return Object.freeze({WINDOWS, EPSILON, gradeTap, gradeRelease, releaseOverdue});
});
