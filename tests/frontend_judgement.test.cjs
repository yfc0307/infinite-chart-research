"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");
const judgement = require("../web/judgement.js");

test("tap grading retains its inclusive timing windows on both sides", () => {
  const examples = [[0, 1], [.045, 1], [.04501, .75], [.09, .75], [.09001, .4], [.15, .4], [.15001, 0]];
  for (const [absolute, expected] of examples) {
    for (const sign of [-1, 1]) assert.equal(judgement.gradeTap(absolute * sign).weight, expected);
  }
});

test("release grades measure key-up timing independently of the head", () => {
  for (const sign of [-1, 1]) {
    for (const [absolute, weight, label] of [[.03, 1, "PERFECT RELEASE"], [.075, .75, "GREAT RELEASE"], [.12, .4, "GOOD RELEASE"]]) {
      assert.deepEqual(judgement.gradeRelease(absolute * sign), {weight, releaseWeight: weight, label, delta: absolute * sign});
    }
  }
  assert.equal(judgement.gradeRelease(-.151).label, "EARLY RELEASE");
  assert.equal(judgement.gradeRelease(.151).label, "LATE RELEASE");
});

test("a weak head or tail limits the completed hold without averaging away a miss", () => {
  const perfectTailWeakHead = judgement.gradeRelease(0, .4);
  assert.equal(perfectTailWeakHead.weight, .4);
  assert.equal(perfectTailWeakHead.releaseWeight, 1);
  assert.equal(perfectTailWeakHead.label, "PERFECT RELEASE");
  assert.equal(judgement.gradeRelease(.12, 1).weight, .4);
  assert.equal(judgement.gradeRelease(.075, .75).weight, .75);
  assert.equal(judgement.gradeRelease(0, 0).weight, 0);
  assert.equal(judgement.gradeRelease(-.151, 1).weight, 0);
  assert.equal(judgement.gradeRelease(.151, 1).weight, 0);
});

test("exact release boundaries survive absolute clock subtraction", () => {
  for (const origin of [1, 100, 3600]) {
    for (const [offset, weight] of [[.045, 1], [.09, .75], [.15, .4]]) {
      for (const sign of [-1, 1]) {
        assert.equal(judgement.gradeRelease((origin + offset * sign) - origin).weight, weight);
      }
    }
    assert.equal(judgement.releaseOverdue((origin + .15) - origin), false);
  }
  assert.equal(judgement.gradeRelease(.045 + judgement.EPSILON * 2).weight, .75);
  assert.equal(judgement.releaseOverdue(.15 + judgement.EPSILON * 2), true);
});

test("an unreleased hold becomes overdue only after the late window", () => {
  for (const delta of [-.2, 0, .045, .09, .15]) assert.equal(judgement.releaseOverdue(delta), false);
  assert.equal(judgement.releaseOverdue(.15001), true);
  assert.equal(judgement.releaseOverdue(2), true);
});

test("invalid timing and head scores cannot silently become successful hits", () => {
  for (const value of [NaN, Infinity, -Infinity, undefined, null, "0"]) {
    assert.throws(() => judgement.gradeTap(value), TypeError);
    assert.throws(() => judgement.gradeRelease(value), TypeError);
    assert.throws(() => judgement.releaseOverdue(value), TypeError);
  }
  for (const value of [NaN, Infinity, -.1, 1.1, null, "1"]) assert.throws(() => judgement.gradeRelease(0, value), RangeError);
});

test("the browser global exposes the same grading rules without CommonJS", () => {
  const sandbox = {};
  vm.runInNewContext(fs.readFileSync(path.join(__dirname, "../web/judgement.js"), "utf8"), sandbox);
  assert.equal(sandbox.ChartJudgement.gradeRelease(.08).label, "GREAT RELEASE");
  assert.equal(sandbox.ChartJudgement.gradeRelease(0, .75).weight, .75);
  assert.equal(Object.isFrozen(sandbox.ChartJudgement.WINDOWS), true);
});
