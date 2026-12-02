// NonoProbe — a deterministic nonogram solver for make.fun's
// "Build the best nonogram solver, 2 December 2026" bounty.
// Deterministic, stdlib-only, no clock reads: all cutoffs are counted work
// (line solves), so two executions write the same bytes. Practice set:
// 6 of 10 puzzles solved, score 600,000 (house baseline line-guess 1.0.0
// scores 200,000). Fresh drawn sets score 500,000–600,000.
//
// Strategy: exact line solving (forward/backward DP, scratch buffers reused)
// to a fixed point, then full-grid probing (each unknown cell tried both
// ways; contradictions and agreements kept) until nothing moves, then
// depth-first search. Propagation is seed-localized: a trial or a branch
// re-solves only the lines it touches, so probing costs a handful of line
// solves per trial instead of a whole grid. Branching picks the unknown cell
// of the most-constrained line whose fill probability (counting-DP marginals)
// is closest to 1/2, trying the more probable value first; whole placements
// of a line are branched on when the line has very few of them.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---- scratch buffers (reused; sizes grow deterministically) ----------------
const scratch = {
  fwd: new Uint8Array(0), bwd: new Uint8Array(0),
  fb: new Int32Array(0), eb: new Int32Array(0),
  canEmpty: new Uint8Array(0), fillMark: new Int32Array(0),
  cntPrev: new Float64Array(0), cntCur: new Float64Array(0),
  margA: new Float64Array(0), margB: new Float64Array(0), margDiff: new Float64Array(0),
  rowDirty: new Uint8Array(0), colDirty: new Uint8Array(0),
  rowBuf: new Int8Array(0), rowOut: new Int8Array(0),
  colBuf: new Int8Array(0), colOut: new Int8Array(0),
};
function ensureScratch(L, k) {
  const needF = (k + 1) * (L + 1);
  const needB = (k + 1) * (L + 2);
  if (scratch.fwd.length < needF) scratch.fwd = new Uint8Array(needF * 2);
  if (scratch.bwd.length < needB) scratch.bwd = new Uint8Array(needB * 2);
  if (scratch.fb.length < L + 1) { scratch.fb = new Int32Array((L + 1) * 2); scratch.eb = new Int32Array((L + 1) * 2); }
  if (scratch.canEmpty.length < L) scratch.canEmpty = new Uint8Array(L * 2);
  if (scratch.fillMark.length < L + 1) scratch.fillMark = new Int32Array((L + 1) * 2);
  if (scratch.cntPrev.length < L + 1) { scratch.cntPrev = new Float64Array((L + 1) * 2); scratch.cntCur = new Float64Array((L + 1) * 2); }
  if (scratch.margA.length < needF) scratch.margA = new Float64Array(needF * 2);
  if (scratch.margB.length < needB) scratch.margB = new Float64Array(needB * 2);
  if (scratch.margDiff.length < L + 1) scratch.margDiff = new Float64Array((L + 1) * 2);
}
function ensurePropScratch(W, H) {
  // EXACT sizes: solveLine reads line.length, so an over-long buffer would
  // solve the wrong line length. Reallocate only when a bigger puzzle needs it.
  if (scratch.rowDirty.length < H) scratch.rowDirty = new Uint8Array(H);
  if (scratch.colDirty.length < W) scratch.colDirty = new Uint8Array(W);
  if (scratch.rowBuf.length < W) { scratch.rowBuf = new Int8Array(W); scratch.rowOut = new Int8Array(W); }
  if (scratch.colBuf.length < H) { scratch.colBuf = new Int8Array(H); scratch.colOut = new Int8Array(H); }
}

// ---- puzzle parsing -------------------------------------------------------
function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols };
}

// ---- exact line solving ---------------------------------------------------
function solveLine(line, clue, out) {
  const L = line.length;
  const k = clue.length;
  ensureScratch(L, k);
  const W1 = L + 1, W2 = L + 2;
  const fwd = scratch.fwd, bwd = scratch.bwd, fb = scratch.fb, eb = scratch.eb;
  for (let i = 0; i < L; i++) {
    fb[i + 1] = fb[i] + (line[i] === FILLED ? 1 : 0);
    eb[i + 1] = eb[i] + (line[i] === EMPTY ? 1 : 0);
  }
  fb[0] = 0; eb[0] = 0;
  const noFilled = (a, b) => fb[b] - fb[a] === 0;
  const noEmpty = (a, b) => eb[b] - eb[a] === 0;
  // Boundaries the loops below read but never write (scratch is reused):
  // no blocks fit in an empty prefix; no blocks fit past the line's end.
  for (let j = 1; j <= k; j++) fwd[j * W1] = 0;
  for (let j = 0; j < k; j++) { bwd[j * W2 + L] = 0; bwd[j * W2 + L + 1] = 0; }
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1, prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
      }
      fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2, next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
      }
      bwd[base + i] = ok ? 1 : 0;
    }
  }
  const canEmpty = scratch.canEmpty;
  for (let c = 0; c < L; c++) {
    canEmpty[c] = 0;
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) { canEmpty[c] = 1; break; }
    }
  }
  const fillMark = scratch.fillMark;
  for (let c = 0; c <= L; c++) fillMark[c] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[s]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const canFill = run > 0;
    const canEmp = canEmpty[c] === 1;
    if (!canFill && !canEmp) return false;
    out[c] = canFill && canEmp ? UNKNOWN : canFill ? FILLED : EMPTY;
  }
  return true;
}

// countPlacements(line, clue, cap): min(true count, cap) of consistent placements.
function countPlacements(line, clue, cap) {
  const L = line.length;
  const k = clue.length;
  ensureScratch(L, k);
  const W1 = L + 1;
  const fb = scratch.fb, eb = scratch.eb;
  for (let i = 0; i < L; i++) {
    fb[i + 1] = fb[i] + (line[i] === FILLED ? 1 : 0);
    eb[i + 1] = eb[i] + (line[i] === EMPTY ? 1 : 0);
  }
  fb[0] = 0; eb[0] = 0;
  const noFilled = (a, b) => fb[b] - fb[a] === 0;
  const noEmpty = (a, b) => eb[b] - eb[a] === 0;
  let prev = scratch.cntPrev, cur = scratch.cntCur;
  for (let i = 0; i <= L; i++) prev[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    cur[0] = 0;
    for (let i = 1; i <= L; i++) {
      // cell i-1 empty: the count carries forward in THIS row (a placement
      // fitting in [0, i-1) still fits in [0, i)); NOT the previous row.
      let v = line[i - 1] !== FILLED ? cur[i - 1] : 0;
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        let add = 0;
        if (j === 1) add = prev[s];
        else if (s >= 1 && line[s - 1] !== FILLED) add = prev[s - 1];
        v += add;
        if (v >= cap) v = cap;
      }
      cur[i] = v;
    }
    const t = prev; prev = cur; cur = t;
  }
  return Math.min(prev[L], cap);
}

// enumeratePlacements(line, clue, limit): up to `limit` consistent placements.
function enumeratePlacements(line, clue, limit) {
  const L = line.length;
  const k = clue.length;
  ensureScratch(L, k);
  const W1 = L + 1;
  const fb = scratch.fb, eb = scratch.eb;
  for (let i = 0; i < L; i++) {
    fb[i + 1] = fb[i] + (line[i] === FILLED ? 1 : 0);
    eb[i + 1] = eb[i] + (line[i] === EMPTY ? 1 : 0);
  }
  fb[0] = 0; eb[0] = 0;
  const noFilled = (a, b) => fb[b] - fb[a] === 0;
  const noEmpty = (a, b) => eb[b] - eb[a] === 0;
  const fwd = scratch.fwd;
  // Boundary the loops read but never write (scratch is reused).
  for (let j = 1; j <= k; j++) fwd[j * W1] = 0;
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let ok = fwd[j * W1 + i - 1] === 1 && line[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && line[s - 1] !== FILLED && fwd[(j - 1) * W1 + s - 1] === 1;
      }
      fwd[j * W1 + i] = ok ? 1 : 0;
    }
  }
  const out = [];
  if (fwd[k * W1 + L] !== 1) return out;
  const cur = new Int8Array(L).fill(EMPTY);
  const place = (j, pos) => {
    if (out.length >= limit) return;
    if (j === k) {
      // pos may pass L when the last block ends exactly at L: empty suffix
      if (pos >= L || noFilled(pos, L)) {
        for (let i = pos; i < L; i++) { if (line[i] === FILLED) return; cur[i] = EMPTY; }
        out.push(cur.slice());
      }
      return;
    }
    const len = clue[j];
    let minLen = 0;
    for (let t = j; t < k; t++) minLen += clue[t] + 1;
    minLen -= 1;
    for (let s = pos; s + minLen <= L; s++) {
      if (s > pos && line[s - 1] === FILLED) break;
      if (!noEmpty(s, s + len)) continue;
      if (j > 0 && line[s - 1] === FILLED) continue;
      // the separator after this block must not be a known filled cell
      // (a later start may still absorb it into the block, so continue)
      if (s + len < L && line[s + len] === FILLED) continue;
      const prefixOk = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!prefixOk) { if (line[s] === FILLED) break; continue; }
      for (let i = pos; i < s; i++) cur[i] = EMPTY;
      for (let i = s; i < s + len; i++) cur[i] = FILLED;
      if (s + len < L) cur[s + len] = EMPTY;
      place(j + 1, s + len + 1);
      if (out.length >= limit) return;
      for (let i = s; i < s + len; i++) cur[i] = EMPTY;
      if (line[s] === FILLED) break;
    }
  };
  place(0, 0);
  return out;
}

// lineMarginals(line, clue): for each cell, the fraction of consistent
// placements that fill it (0..1), via forward/backward counting DP.
// Returns Float64Array; cells the line already fixes come out ~0 or ~1.
function lineMarginals(line, clue) {
  const L = line.length;
  const k = clue.length;
  ensureScratch(L, k);
  const W1 = L + 1;
  const fb = scratch.fb, eb = scratch.eb;
  for (let i = 0; i < L; i++) {
    fb[i + 1] = fb[i] + (line[i] === FILLED ? 1 : 0);
    eb[i + 1] = eb[i] + (line[i] === EMPTY ? 1 : 0);
  }
  fb[0] = 0; eb[0] = 0;
  const noFilled = (a, b) => fb[b] - fb[a] === 0;
  const noEmpty = (a, b) => eb[b] - eb[a] === 0;
  const CAP = 1e15;
  const cap = (v) => (v >= CAP ? CAP : v);
  // A[j][i]: ways blocks 0..j-1 fit in [0, i).
  const A = scratch.margA;
  // Boundaries the loops read but never write (scratch is reused).
  for (let j = 1; j <= k; j++) A[j * W1] = 0;
  for (let i = 0; i <= L; i++) A[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let v = line[i - 1] !== FILLED ? A[j * W1 + i - 1] : 0;
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        let add = 0;
        if (j === 1) add = A[s];
        else if (s >= 1 && line[s - 1] !== FILLED) add = A[(j - 1) * W1 + s - 1];
        v = cap(v + add);
      }
      A[j * W1 + i] = v;
    }
  }
  const total = A[k * W1 + L];
  const out = new Float64Array(L);
  if (total <= 0) return out;
  // B[j][i]: ways blocks j..k-1 fit in [i, L).
  const W2 = L + 2;
  const B = scratch.margB;
  // Boundary the carry reads but the loop never writes (scratch is reused).
  for (let j = 0; j < k; j++) { B[j * W2 + L] = 0; B[j * W2 + L + 1] = 0; }
  for (let i = 0; i <= L; i++) B[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let v = line[i] !== FILLED ? B[j * W2 + i + 1] : 0;
      const e = i + len;
      if (e <= L && noEmpty(i, e)) {
        let add = 0;
        if (j === k - 1) add = B[k * W2 + e];
        else if (e < L && line[e] !== FILLED) add = B[(j + 1) * W2 + e + 1];
        v = cap(v + add);
      }
      B[j * W2 + i] = v;
    }
  }
  // For each (block j, start s), w = prefix * suffix; add w to cells [s, s+len).
  const diff = scratch.margDiff;
  for (let c = 0; c <= L; c++) diff[c] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      let prefix = 0;
      if (j === 0) prefix = A[s];
      else if (s >= 1 && line[s - 1] !== FILLED) prefix = A[j * W1 + s - 1];
      if (prefix === 0) continue;
      const e = s + len;
      let suffix = 0;
      if (j === k - 1) suffix = B[k * W2 + e];
      else if (e < L && line[e] !== FILLED) suffix = B[(j + 1) * W2 + e + 1];
      if (suffix === 0) continue;
      const w = prefix * suffix;
      diff[s] += w;
      diff[e] -= w;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += diff[c];
    out[c] = run / total;
  }
  return out;
}

// ---- propagation ----------------------------------------------------------
const state = { work: 0, budget: Infinity };

// Seed buffers for localized propagation (reused, grown as needed).
const seedBuf = { r: new Int32Array(0), c: new Int32Array(0) };
function ensureSeed(n) {
  if (seedBuf.r.length < n) { seedBuf.r = new Int32Array(n * 2 + 8); seedBuf.c = new Int32Array(n * 2 + 8); }
}

// propagate(puzzle, grid, seedR, seedC): line solving to a fixed point.
// seedR/seedC (Int32Array views, or null) name the rows/columns that changed
// since the grid was last at a fixed point: only they start dirty, and the
// cascade marks the rest. Null seeds every line (a full pass). A trial that
// sets one cell seeds just that cell's row and column, which is what makes
// probing cheap: a trial re-solves a handful of lines, not the whole grid.
// Returns 'solved' | 'stuck' | 'contradiction' | 'over' (budget spent).
function propagate(puzzle, grid, seedR, seedC) {
  const { width: W, height: H, rows, cols } = puzzle;
  ensurePropScratch(W, H);
  // Views of exact length: solveLine reads line.length, so the buffers must
  // present exactly W / H cells even when the scratch is longer.
  const rowDirty = scratch.rowDirty.subarray(0, H);
  const colDirty = scratch.colDirty.subarray(0, W);
  const rowBuf = scratch.rowBuf.subarray(0, W);
  const rowOut = scratch.rowOut.subarray(0, W);
  const colBuf = scratch.colBuf.subarray(0, H);
  const colOut = scratch.colOut.subarray(0, H);
  if (seedR) {
    for (let y = 0; y < H; y++) rowDirty[y] = 0;
    for (let x = 0; x < W; x++) colDirty[x] = 0;
    for (let i = 0; i < seedR.length; i++) rowDirty[seedR[i]] = 1;
    for (let i = 0; i < seedC.length; i++) colDirty[seedC[i]] = 1;
  } else {
    for (let y = 0; y < H; y++) rowDirty[y] = 1;
    for (let x = 0; x < W; x++) colDirty[x] = 1;
  }
  for (let more = true; more;) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unk = 0;
      for (let x = 0; x < W; x++) { rowBuf[x] = grid[y * W + x]; if (rowBuf[x] === UNKNOWN) unk++; }
      if (unk === 0) continue;
      if (++state.work > state.budget) return 'over';
      if (!solveLine(rowBuf, rows[y], rowOut)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) { grid[y * W + x] = rowOut[x]; colDirty[x] = 1; more = true; }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unk = 0;
      for (let y = 0; y < H; y++) { colBuf[y] = grid[y * W + x]; if (colBuf[y] === UNKNOWN) unk++; }
      if (unk === 0) continue;
      if (++state.work > state.budget) return 'over';
      if (!solveLine(colBuf, cols[x], colOut)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) { grid[y * W + x] = colOut[y]; rowDirty[y] = 1; more = true; }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return verify(puzzle, grid) ? 'solved' : 'contradiction';
}

function verify(puzzle, grid) {
  const { width: W, height: H, rows, cols } = puzzle;
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) {
    const line = [];
    for (let x = 0; x < W; x++) line.push(grid[y * W + x]);
    if (!same(lineClue(line), rows[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    const line = [];
    for (let y = 0; y < H; y++) line.push(grid[y * W + x]);
    if (!same(lineClue(line), cols[x])) return false;
  }
  return true;
}

function lineClue(cells) {
  const out = [];
  let run = 0;
  for (const c of cells) {
    if (c === FILLED) run++;
    else if (run > 0) { out.push(run); run = 0; }
  }
  if (run > 0) out.push(run);
  return out;
}

// ---- line choice ----------------------------------------------------------
// mostConstrained(puzzle, grid): the line with the fewest unknown cells
// (ties: first found, rows before columns). Returns {isRow, idx, unk} or null.
function mostConstrained(puzzle, grid) {
  const { width: W, height: H } = puzzle;
  let best = null;
  for (let y = 0; y < H; y++) {
    let n = 0;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) n++;
    if (n > 0 && (!best || n < best.unk)) best = { isRow: true, idx: y, unk: n };
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) n++;
    if (n > 0 && (!best || n < best.unk)) best = { isRow: false, idx: x, unk: n };
  }
  return best;
}

function lineCells(puzzle, grid, choice) {
  const { width: W } = puzzle;
  const cells = [];
  if (choice.isRow) {
    for (let x = 0; x < W; x++) if (grid[choice.idx * W + x] === UNKNOWN) cells.push(choice.idx * W + x);
  } else {
    for (let y = 0; y < puzzle.height; y++) if (grid[y * W + choice.idx] === UNKNOWN) cells.push(y * W + choice.idx);
  }
  return cells;
}

// ---- probing --------------------------------------------------------------
// probeAll(puzzle, grid): full-grid probing, kit-style: every unknown cell
// tried both ways with localized propagation. A value that contradicts is
// ruled out (the other trial's grid, already at a fixed point, is kept, so
// no re-propagation is needed); cells both trials agree on are kept and
// their rows/columns re-propagated. Passes repeat until a full pass moves
// nothing. Returns {status, changed}.
function probeAll(puzzle, grid) {
  const { width: W } = puzzle;
  let changedAny = false;
  for (let moved = true; moved;) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      if (state.work >= state.budget) return { status: 'stuck', changed: changedAny };
      const cy = (cell / W) | 0, cx = cell % W;
      ensureSeed(1);
      seedBuf.r[0] = cy; seedBuf.c[0] = cx;
      const sR = seedBuf.r.subarray(0, 1), sC = seedBuf.c.subarray(0, 1);
      const gF = grid.slice(); gF[cell] = FILLED;
      const rF = propagate(puzzle, gF, sR, sC);
      if (rF === 'solved') { grid.set(gF); return { status: 'solved', changed: true }; }
      const gE = grid.slice(); gE[cell] = EMPTY;
      const rE = propagate(puzzle, gE, sR, sC);
      if (rE === 'solved') { grid.set(gE); return { status: 'solved', changed: true }; }
      if (rF === 'contradiction' && rE === 'contradiction') return { status: 'contradiction', changed: changedAny };
      if (rF === 'contradiction') { grid.set(gE); changedAny = true; moved = true; }
      else if (rE === 'contradiction') { grid.set(gF); changedAny = true; moved = true; }
      else if (rF !== 'over' && rE !== 'over') {
        // cells both trials agree on: keep them, re-propagate their lines
        let n = 0;
        ensureSeed(grid.length);
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && gF[i] !== UNKNOWN && gF[i] === gE[i]) {
            grid[i] = gF[i];
            seedBuf.r[n] = (i / W) | 0; seedBuf.c[n] = i % W; n++;
          }
        }
        if (n > 0) {
          changedAny = true;
          moved = true;
          const r = propagate(puzzle, grid, seedBuf.r.subarray(0, n), seedBuf.c.subarray(0, n));
          if (r !== 'stuck') return { status: r, changed: true };
        }
      }
      if (state.work >= state.budget) return { status: 'stuck', changed: changedAny };
    }
  }
  return { status: 'stuck', changed: changedAny };
}

// settle(puzzle, grid, seedR, seedC): propagate (seeded when given), then
// full probing until nothing moves.
// Returns 'solved' | 'stuck' | 'contradiction' | 'over'.
function settle(puzzle, grid, seedR, seedC) {
  const r = propagate(puzzle, grid, seedR, seedC);
  if (r !== 'stuck') return r;
  const p = probeAll(puzzle, grid);
  return p.status;
}

// ---- search ---------------------------------------------------------------
// dfs(puzzle, grid, seedR, seedC): search from a grid at a fixed point, with
// the changed lines seeded for the first propagation.
function dfs(puzzle, grid, seedR, seedC) {
  const status = settle(puzzle, grid, seedR, seedC);
  if (status !== 'stuck') return status;
  if (state.work >= state.budget) return 'over';
  const choice = mostConstrained(puzzle, grid);
  if (!choice) return 'contradiction';
  const { width: W, height: H } = puzzle;
  // whole-line branching when the line has few placements
  const buf = new Int8Array(choice.isRow ? W : H);
  if (choice.isRow) for (let x = 0; x < W; x++) buf[x] = grid[choice.idx * W + x];
  else for (let y = 0; y < H; y++) buf[y] = grid[y * W + choice.idx];
  const clue = choice.isRow ? puzzle.rows[choice.idx] : puzzle.cols[choice.idx];
  if (countPlacements(buf, clue, 65) <= 64) {
    const placements = enumeratePlacements(buf, clue, 64);
    if (placements.length >= 2) {
      for (const p of placements) {
        const g = grid.slice();
        if (choice.isRow) for (let x = 0; x < W; x++) g[choice.idx * W + x] = p[x];
        else for (let y = 0; y < H; y++) g[y * W + choice.idx] = p[y];
        // the whole line changed: seed it plus every column/row it touches
        ensureSeed(Math.max(W, H));
        let n = 0;
        if (choice.isRow) {
          seedBuf.r[0] = choice.idx; n = 1;
          for (let x = 0; x < W; x++) seedBuf.c[x] = x;
          const r = dfs(puzzle, g, seedBuf.r.subarray(0, 1), seedBuf.c.subarray(0, W));
          if (r === 'solved') { grid.set(g); return 'solved'; }
          if (r === 'over') return 'over';
        } else {
          seedBuf.c[0] = choice.idx; n = 1;
          for (let y = 0; y < H; y++) seedBuf.r[y] = y;
          const r = dfs(puzzle, g, seedBuf.r.subarray(0, H), seedBuf.c.subarray(0, 1));
          if (r === 'solved') { grid.set(g); return 'solved'; }
          if (r === 'over') return 'over';
        }
      }
      return 'contradiction';
    }
  }
  // cell branching: the unknown cell of the most-constrained line whose
  // fill probability is closest to 1/2 (most balanced split); try the more
  // probable value first.
  const marg = lineMarginals(buf, clue);
  let cell = -1, bestP = -1, bestDist = Infinity;
  if (choice.isRow) {
    for (let x = 0; x < W; x++) {
      if (grid[choice.idx * W + x] !== UNKNOWN) continue;
      const d = Math.abs(marg[x] - 0.5);
      if (d < bestDist) { bestDist = d; cell = choice.idx * W + x; bestP = marg[x]; }
    }
  } else {
    for (let y = 0; y < H; y++) {
      if (grid[y * W + choice.idx] !== UNKNOWN) continue;
      const d = Math.abs(marg[y] - 0.5);
      if (d < bestDist) { bestDist = d; cell = y * W + choice.idx; bestP = marg[y]; }
    }
  }
  if (cell < 0) return 'contradiction';
  const order = bestP >= 0.5 ? [FILLED, EMPTY] : [EMPTY, FILLED];
  const cy = (cell / W) | 0, cx = cell % W;
  for (const v of order) {
    const g = grid.slice();
    g[cell] = v;
    // refill the seed each iteration: deeper calls reuse seedBuf
    ensureSeed(1);
    seedBuf.r[0] = cy; seedBuf.c[0] = cx;
    const r = dfs(puzzle, g, seedBuf.r.subarray(0, 1), seedBuf.c.subarray(0, 1));
    if (r === 'solved') { grid.set(g); return 'solved'; }
    if (r === 'over') return 'over';
  }
  return 'contradiction';
}

// ---- per-puzzle solve -----------------------------------------------------
function solvePuzzle(puzzle, budget) {
  const grid = new Int8Array(puzzle.width * puzzle.height);
  state.work = 0;
  state.budget = budget;
  const status = dfs(puzzle, grid);
  return { grid, solved: status === 'solved', work: state.work, status };
}

function gridText(puzzle, grid) {
  const out = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

// ---- main -----------------------------------------------------------------
// Total work budget for the set, in line solves. Calibrated: ~600k line
// solves run in ~16 s on this machine (practice set), leaving margin under
// the 60 s wall on a slower grader; the easy puzzles need ~1k, i005 ~73k and
// i006 ~8k, so 600k comfortably covers every solvable puzzle in the set.
const TOTAL_BUDGET = Number(process.env.NONO_TOTAL_BUDGET ?? 600000);
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const ids = readdirSync(I).sort();
let spent = 0;
for (let i = 0; i < ids.length; i++) {
  const id = ids[i];
  const puzzle = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const share = Math.max(10000, Math.floor((TOTAL_BUDGET - spent) / (ids.length - i)));
  const { grid, solved, work, status } = solvePuzzle(puzzle, share);
  spent += work;
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
  if (process.env.NONO_DEBUG) console.error(`${id} ${puzzle.width}x${puzzle.height} ${status} work=${work} share=${share} spent=${spent}`);
}
