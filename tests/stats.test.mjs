import assert from "node:assert/strict";
import test from "node:test";
import { CALIBRATION, TEST } from "../docs/data.js";
import { atCutoff, holdOut, outcomes, parseCsv, pickCutoff, rates } from "../docs/stats.js";

const load = (data) => data.map(([s, ok, , m]) => ({ score: s / 100, supported: !!ok, model: !!m }));

test("matches the published benchmark numbers", () => {
  const rows = load(TEST);
  assert.deepEqual(atCutoff(rows, 0.7), { caught: 101, missed: 216, blocked: 50, passed: 533 });
  assert.deepEqual(atCutoff(rows, 0.95), { caught: 269, missed: 48, blocked: 244, passed: 339 });
  assert.deepEqual(outcomes(rows, (r) => !r.model), { caught: 229, missed: 88, blocked: 44, passed: 539 });
  assert.equal(pickCutoff(load(CALIBRATION)), 0.95);
});

test("a catch target gives the lowest cutoff that reaches it", () => {
  const rows = load(CALIBRATION);
  const cutoff = pickCutoff(rows, 0.9);
  assert.ok(rates(atCutoff(rows, cutoff)).caught >= 0.9);
  assert.ok(rates(atCutoff(rows, cutoff - 0.01)).caught < 0.9);
  assert.equal(pickCutoff([{ score: 1, supported: false }], 0.5), null);
});

test("hold-out is repeatable and near perfect on separable data", () => {
  const rows = Array.from({ length: 100 }, (_, i) => ({ score: i < 50 ? 0.2 : 0.9, supported: i >= 50 }));
  const result = holdOut(rows);
  assert.equal(result.caught.mid, 1);
  assert.equal(result.goodBlocked.high, 0);
  assert.deepEqual(result, holdOut(rows));
});

test("reads CSV with or without a header and reports bad lines", () => {
  assert.equal(parseCsv("0.5,true\n0.2;no\n").rows.length, 2);
  const named = parseCsv("id,supported,score\nx,false,0.4");
  assert.deepEqual(named, { rows: [{ score: 0.4, supported: false }], errors: [] });
  assert.equal(parseCsv("score,supported\n1.4,true\n,true\n0.3,maybe").errors.length, 3);
});
