// Pure functions, shared by the page and the tests.
// rows: [{score: 0 to 1, supported: boolean}]. An answer is flagged below the cutoff.

export function outcomes(rows, isFlagged) {
  const o = { caught: 0, missed: 0, blocked: 0, passed: 0 };
  for (const r of rows) {
    const flagged = isFlagged(r);
    if (r.supported) flagged ? o.blocked++ : o.passed++;
    else flagged ? o.caught++ : o.missed++;
  }
  return o;
}

export function rates({ caught, missed, blocked, passed }) {
  const share = (a, b) => (b ? a / b : null);
  return {
    caught: share(caught, caught + missed),
    rightFlags: share(caught, caught + blocked),
    goodBlocked: share(blocked, blocked + passed),
    f1: share(2 * caught, 2 * caught + blocked + missed) ?? 0,
  };
}

export const atCutoff = (rows, cutoff) =>
  outcomes(rows, (r) => r.score < cutoff - 1e-9);

// Guardrails accept thresholds up to 0.99.
export const CUTOFFS = Array.from({ length: 100 }, (_, i) => i / 100);

/** goal: null for the best F1, or the share of unsupported answers to catch. */
export function pickCutoff(rows, goal = null) {
  if (goal !== null)
    return CUTOFFS.find((c) => rates(atCutoff(rows, c)).caught >= goal) ?? null;
  let best = 0;
  let bestF1 = -1;
  for (const c of CUTOFFS) {
    const { f1 } = rates(atCutoff(rows, c));
    if (f1 > bestF1) [best, bestF1] = [c, f1];
  }
  return best;
}

function random(seed) {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function shuffled(list, rng) {
  const out = [...list];
  for (let i = out.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [out[i], out[j]] = [out[j], out[i]];
  }
  return out;
}

/**
 * How a cutoff picked this way does on answers it was not picked on.
 * Picks on a random half, measures on the other half, and repeats.
 */
export function holdOut(rows, goal = null, repeats = 200, seed = 7) {
  const rng = random(seed);
  const groups = [true, false].map((s) => rows.filter((r) => r.supported === s));
  const seen = { cutoff: [], caught: [], rightFlags: [], goodBlocked: [] };
  for (let n = 0; n < repeats; n++) {
    const pick = [];
    const test = [];
    for (const group of groups) {
      const mixed = shuffled(group, rng);
      const half = Math.floor(mixed.length / 2);
      pick.push(...mixed.slice(0, half));
      test.push(...mixed.slice(half));
    }
    const cutoff = pickCutoff(pick, goal);
    if (cutoff === null) continue;
    seen.cutoff.push(cutoff);
    const r = rates(atCutoff(test, cutoff));
    for (const key of ["caught", "rightFlags", "goodBlocked"])
      if (r[key] !== null) seen[key].push(r[key]);
  }
  const range = (values) => {
    if (!values.length) return null;
    const s = values.sort((a, b) => a - b);
    const at = (q) => s[Math.round(q * (s.length - 1))];
    return { low: at(0.05), mid: at(0.5), high: at(0.95) };
  };
  return Object.fromEntries(Object.entries(seen).map(([k, v]) => [k, range(v)]));
}

const YES = new Set(["1", "true", "yes", "supported", "grounded"]);
const NO = new Set(["0", "false", "no", "unsupported", "ungrounded"]);

/** Reads "score,supported" lines. Returns {rows, errors}. */
export function parseCsv(text) {
  const rows = [];
  const errors = [];
  let scoreAt = 0;
  let labelAt = 1;
  let started = false;
  text.split(/\r?\n/).forEach((line, index) => {
    if (!line.trim()) return;
    const cells = line
      .split(/[,;\t]/)
      .map((c) => c.trim().replace(/^"|"$/g, "").toLowerCase());
    if (!started) {
      started = true;
      const s = cells.findIndex((c) => c === "score" || c === "guardrail_score");
      const l = cells.findIndex((c) => c === "supported" || c === "label");
      if (s >= 0 && l >= 0) {
        [scoreAt, labelAt] = [s, l];
        return;
      }
    }
    const score = cells[scoreAt] ? Number(cells[scoreAt]) : NaN;
    const label = cells[labelAt];
    if (!(score >= 0 && score <= 1))
      errors.push(`Line ${index + 1}: the score must be a number from 0 to 1.`);
    else if (!YES.has(label) && !NO.has(label))
      errors.push(`Line ${index + 1}: the label must be true or false.`);
    else rows.push({ score, supported: YES.has(label) });
  });
  return { rows, errors };
}
