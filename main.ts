// Nonogram solver v2 for make.fun nonogram-solver-01-run-20261202.
//
// Own implementation, written from first principles. Pipeline per puzzle:
//   1. exact line solving by forward/backward DP over block placements,
//      propagation to a fixed point (dirty-line driven), single-cell
//      probing and depth-first search on the most constrained line
//      (the v1 solver: solves the small and medium tiers);
//   2. for the large tier, belief propagation over the row/column factor
//      graph: each line's factor runs a weighted forward/backward DP and
//      returns cavity log-odds marginals; messages are damped and clamped,
//      iterated to a fixed point (or a sweep cap). The planted solution is
//      essentially unique, so the exact marginals are near 0/1 and BP's
//      beliefs are strongly informative (a belief-sign grid is typically
//      within a few dozen cells of a solution);
//   3. repair of the belief-sign grid by min-conflicts local search
//      (0/1 violated-line cost, then a min-flips-to-satisfy cost), with
//      seeded deterministic restarts;
//   4. a format-valid greedy completion as a fallback, so every puzzle is
//      always answered in the stated format.
//
// Determinism: every budget is counted in abstract work units, never the
// wall clock, and every random choice comes from a seeded generator, so
// two executions write the same bytes.
//
// Usage: node /bot/main.ts  (reads /input/<id>/puzzle.txt, writes
// /output/<id>/solution.txt; MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR
// override the directories for local testing, as in the kit starter.)
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------------------------------------------------------------------------
// Work budget: counted in abstract work units, never wall-clock time, so the
// program is deterministic. One line solve costs roughly (blocks+1)*(len+1)
// units; a BP line DP costs about 4x that (forward + backward + marginals).
// Calibrated on the dev machine so the whole set stays far inside the
// 60 s wall budget.
// ---------------------------------------------------------------------------
const TOTAL_WORK_BUDGET = 600000000;
const PER_PUZZLE_WORK_CAP = 150000000;
// Most work a single probe() call may spend at one search node.
const PROBE_WORK_CAP = 120000000;
// Most work the root probe may spend.
const ROOT_PROBE_CAP = 120000000;
// After the root probe, if more than this fraction of the cells is still
// unknown, the puzzle is past the probing threshold (single-cell trials
// cascade nothing there) and depth-first search cannot crack it: give up
// on it at once instead of burning the budget node by node.
const ABORT_UNKNOWN_FRACTION = 0.25;
// Puzzles up to this many cells take the v1 path first; larger ones take
// the BP path first (the 40-50 tier tops out at 2500 cells, the 60-70
// tier starts at 3600).
const V1_FIRST_MAX_CELLS = 2600;
// BP sweep cap (beliefs stabilise well before this on the large tier).
const BP_MAX_SWEEPS = 100;
// BP damping (fraction of the newly computed message kept).
const BP_DAMP = 0.5;
// BP message clamp (log-odds).
const BP_CLAMP = 25;

class Budget {
  constructor(limit) {
    this.limit = limit;
    this.used = 0;
  }
  add(n) {
    this.used += n;
    return this.used <= this.limit;
  }
  get exceeded() {
    return this.used > this.limit;
  }
}

// Deterministic seeded generator (mulberry32).
function mulberry32(a) {
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ---------------------------------------------------------------------------
// Puzzle: parsed clues.
// ---------------------------------------------------------------------------
function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = [];
  const cols = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y] ?? '0'));
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x] ?? '0'));
  return { width, height, rows, cols };
}

function lineClueOf(cells, len) {
  const out = [];
  let run = 0;
  for (let i = 0; i < len; i++) {
    if (cells[i] === FILLED) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

function cluesEqual(a, b) {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

// ---------------------------------------------------------------------------
// Solver: one puzzle, with reusable scratch buffers (the v1 exact solver).
// ---------------------------------------------------------------------------
class Solver {
  constructor(puzzle, budget) {
    this.p = puzzle;
    this.budget = budget;
    const { width: W, height: H, rows, cols } = puzzle;
    this.W = W;
    this.H = H;
    this.maxL = Math.max(W, H);
    let maxK = 0;
    for (const c of rows) maxK = Math.max(maxK, c.length);
    for (const c of cols) maxK = Math.max(maxK, c.length);
    this.maxK = maxK;
    const S = this.maxL + 1;
    const S2 = this.maxL + 2;
    this.S = S;
    this.S2 = S2;
    // Line-solve scratch.
    this.fwd = new Uint8Array((maxK + 1) * S);
    this.bwd = new Uint8Array((maxK + 1) * S2);
    this.emptyPref = new Int32Array(S);
    this.filledPref = new Int32Array(S);
    this.canEmpty = new Uint8Array(this.maxL);
    this.fillMark = new Int32Array(S);
    this.lineBuf = new Int8Array(this.maxL);
    this.lineOut = new Int8Array(this.maxL);
    // Probe scratch: a stamp array for intersecting two trials' changes.
    this.mark = new Int32Array(W * H);
    this.stamp = 0;
    this.nodes = 0;
    this.probeCalls = 0;
  }

  // Exact line solve: `line` (length L, values UNKNOWN/FILLED/EMPTY) against
  // `clue`. Writes the deduced line into `out` (known cells unchanged,
  // newly forced cells set, the rest UNKNOWN). Returns false on
  // contradiction, true otherwise. Counts work in the shared budget.
  solveLine(line, clue, out, L) {
    const k = clue.length;
    const S = this.S;
    const S2 = this.S2;
    const fwd = this.fwd;
    const bwd = this.bwd;
    const emptyPref = this.emptyPref;
    const filledPref = this.filledPref;
    if (!this.budget.add((k + 1) * (L + 1))) return false;
    emptyPref[0] = 0;
    filledPref[0] = 0;
    for (let i = 0; i < L; i++) {
      emptyPref[i + 1] = emptyPref[i] + (line[i] === EMPTY ? 1 : 0);
      filledPref[i + 1] = filledPref[i] + (line[i] === FILLED ? 1 : 0);
    }
    const noEmpty = (a, b) => emptyPref[b] - emptyPref[a] === 0;
    // fwd[j*S+i]: blocks 0..j-1 fit inside cells [0, i). The boundary
    // fwd[j*S+0] (j>=1) is 0 (no block fits in zero cells); it is never
    // written by the loop, so set it explicitly: the buffers are reused.
    for (let j = 1; j <= k; j++) fwd[j * S] = 0;
    for (let i = 0; i <= L; i++) fwd[i] = filledPref[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * S;
      const prev = (j - 1) * S;
      for (let i = 1; i <= L; i++) {
        let ok = 0;
        if (line[i - 1] !== FILLED && fwd[base + i - 1]) ok = 1;
        if (!ok) {
          const s = i - len;
          if (s >= 0 && noEmpty(s, i)) {
            if (j === 1) ok = fwd[s];
            else if (s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1]) ok = 1;
          }
        }
        fwd[base + i] = ok;
      }
    }
    if (!fwd[k * S + L]) return false;
    // bwd[j*S2+i]: blocks j..k-1 fit inside cells [i, L). The boundary
    // bwd[j*S2+L] (j<k) is 0; set it explicitly for the same reason.
    for (let j = 0; j < k; j++) bwd[j * S2 + L] = 0;
    for (let i = 0; i <= L; i++) bwd[k * S2 + i] = filledPref[L] - filledPref[i] === 0 ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const base = j * S2;
      const next = (j + 1) * S2;
      for (let i = L - 1; i >= 0; i--) {
        let ok = 0;
        if (line[i] !== FILLED && bwd[base + i + 1]) ok = 1;
        if (!ok) {
          const e = i + len;
          if (e <= L && noEmpty(i, e)) {
            if (j === k - 1) ok = bwd[k * S2 + e];
            else if (e < L && line[e] !== FILLED && bwd[next + e + 1]) ok = 1;
          }
        }
        bwd[base + i] = ok;
      }
    }
    // Cells that may be empty: some split of the blocks leaves cell c out.
    const canEmpty = this.canEmpty;
    for (let c = 0; c < L; c++) {
      canEmpty[c] = 0;
      if (line[c] === FILLED) continue;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * S + c] && bwd[j * S2 + c + 1]) {
          canEmpty[c] = 1;
          break;
        }
      }
    }
    // Cells that may be filled: covered by some consistent block placement.
    const fillMark = this.fillMark;
    for (let i = 0; i <= L; i++) fillMark[i] = 0;
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let s = 0; s + len <= L; s++) {
        if (!noEmpty(s, s + len)) continue;
        let left;
        if (j === 0) left = fwd[s];
        else left = s >= 1 && line[s - 1] !== FILLED && fwd[j * S + s - 1] ? 1 : 0;
        if (!left) continue;
        const e = s + len;
        let right;
        if (j === k - 1) right = bwd[k * S2 + e];
        else right = e < L && line[e] !== FILLED && bwd[(j + 1) * S2 + e + 1] ? 1 : 0;
        if (!right) continue;
        fillMark[s]++;
        fillMark[e]--;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += fillMark[c];
      if (line[c] === FILLED) {
        out[c] = FILLED;
        continue;
      }
      if (line[c] === EMPTY) {
        out[c] = EMPTY;
        continue;
      }
      const f = run > 0;
      const e = canEmpty[c] === 1;
      if (!f && !e) return false;
      out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
    }
    return true;
  }

  // Propagate forced cells to a fixed point, solving only the lines flagged
  // in rowDirty/colDirty (consumed as they are processed). `changed`, when
  // given, collects the indices of cells this call sets. Returns 'solved' |
  // 'stuck' | 'contradiction'. `grid` is changed in place.
  propagate(grid, rowDirty, colDirty, changed) {
    const { width: W, height: H, rows, cols } = this.p;
    const rowBuf = this.lineBuf;
    const rowOut = this.lineOut;
    const colBuf = new Int8Array(H);
    const colOut = new Int8Array(H);
    for (let more = true; more; ) {
      more = false;
      for (let y = 0; y < H; y++) {
        if (!rowDirty[y]) continue;
        rowDirty[y] = 0;
        let unknown = 0;
        for (let x = 0; x < W; x++) {
          rowBuf[x] = grid[y * W + x];
          if (rowBuf[x] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (!this.solveLine(rowBuf, rows[y], rowOut, W)) return 'contradiction';
        for (let x = 0; x < W; x++) {
          if (rowOut[x] !== rowBuf[x]) {
            grid[y * W + x] = rowOut[x];
            colDirty[x] = 1;
            more = true;
            if (changed) changed.push(y * W + x);
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!colDirty[x]) continue;
        colDirty[x] = 0;
        let unknown = 0;
        for (let y = 0; y < H; y++) {
          colBuf[y] = grid[y * W + x];
          if (colBuf[y] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (!this.solveLine(colBuf, cols[x], colOut, H)) return 'contradiction';
        for (let y = 0; y < H; y++) {
          if (colOut[y] !== colBuf[y]) {
            grid[y * W + x] = colOut[y];
            rowDirty[y] = 1;
            more = true;
            if (changed) changed.push(y * W + x);
          }
        }
      }
      if (this.budget.exceeded) return 'stuck';
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    return this.verify(grid) ? 'solved' : 'contradiction';
  }

  // Propagate with every line dirty.
  fullPropagate(grid, changed) {
    const rowDirty = new Uint8Array(this.H).fill(1);
    const colDirty = new Uint8Array(this.W).fill(1);
    return this.propagate(grid, rowDirty, colDirty, changed);
  }

  verify(grid) {
    const { width: W, height: H, rows, cols } = this.p;
    const tmp = new Int8Array(Math.max(W, H));
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) tmp[x] = grid[y * W + x];
      if (!cluesEqual(lineClueOf(tmp, W), rows[y])) return false;
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) tmp[y] = grid[y * W + x];
      if (!cluesEqual(lineClueOf(tmp, H), cols[x])) return false;
    }
    return true;
  }

  // One trial: copy `grid`, set `cell` to `value`, propagate from that
  // cell's row and column only. Returns {grid, status, changed}: changed
  // lists every cell that differs from the input grid (trial cell first).
  trial(grid, cell, value) {
    const { width: W } = this.p;
    const g = grid.slice();
    g[cell] = value;
    const changed = [cell];
    const rowDirty = new Uint8Array(this.H);
    const colDirty = new Uint8Array(this.W);
    rowDirty[(cell / W) | 0] = 1;
    colDirty[cell % W] = 1;
    const status = this.propagate(g, rowDirty, colDirty, changed);
    return { grid: g, status, changed };
  }

  // Probing on `grid` (changed in place): propagate, then try every unknown
  // cell both ways. A value that contradicts is ruled out (the other value
  // is adopted with all its deductions); cells both trials agree on are
  // forced. Repeats until a full pass moves nothing. Returns 'solved' |
  // 'stuck' | 'contradiction'. Stops early when the probe work cap is hit.
  probe(grid, cap) {
    this.probeCalls++;
    const startWork = this.budget.used;
    let status = this.fullPropagate(grid);
    if (status !== 'stuck') return status;
    const { width: W, height: H } = this.p;
    const N = W * H;
    for (let moved = true; moved; ) {
      moved = false;
      for (let cell = 0; cell < N; cell++) {
        if (grid[cell] !== UNKNOWN) continue;
        if (this.budget.used - startWork > cap || this.budget.exceeded) return 'stuck';
        const a = this.trial(grid, cell, FILLED);
        if (a.status === 'solved') {
          grid.set(a.grid);
          return 'solved';
        }
        const b = this.trial(grid, cell, EMPTY);
        if (b.status === 'solved') {
          grid.set(b.grid);
          return 'solved';
        }
        if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
        if (a.status === 'contradiction') {
          grid.set(b.grid);
          moved = true;
          continue;
        }
        if (b.status === 'contradiction') {
          grid.set(a.grid);
          moved = true;
          continue;
        }
        // Agreement: cells both trials changed to the same value.
        const stamp = ++this.stamp;
        const mark = this.mark;
        for (const c of b.changed) mark[c] = stamp;
        const agree = [];
        for (const c of a.changed) {
          if (mark[c] === stamp && grid[c] === UNKNOWN && a.grid[c] === b.grid[c]) agree.push(c);
        }
        if (agree.length > 0) {
          const rowDirty = new Uint8Array(H);
          const colDirty = new Uint8Array(W);
          for (const c of agree) {
            grid[c] = a.grid[c];
            rowDirty[(c / W) | 0] = 1;
            colDirty[c % W] = 1;
          }
          const st = this.propagate(grid, rowDirty, colDirty);
          if (st !== 'stuck') return st;
          moved = true;
        }
      }
    }
    return 'stuck';
  }

  // First unknown cell of the line with the fewest unknown cells.
  pickBranchCell(grid) {
    const { width: W, height: H } = this.p;
    let bestCell = -1;
    let bestUnknown = Infinity;
    for (let y = 0; y < H; y++) {
      let n = 0;
      let first = -1;
      for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
      if (n > 0 && n < bestUnknown) { bestUnknown = n; bestCell = first; }
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      let first = -1;
      for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
      if (n > 0 && n < bestUnknown) { bestUnknown = n; bestCell = first; }
    }
    return bestCell;
  }

  // Depth-first search. `rowDirty`/`colDirty` flag the lines to propagate
  // first (all lines at the root). Returns a solved grid or null.
  search(grid, rowDirty, colDirty) {
    this.nodes++;
    if (this.nodes % 32 === 0 && this.budget.exceeded) return null;
    let status = this.propagate(grid, rowDirty, colDirty);
    if (status === 'solved') return grid;
    if (status === 'contradiction' || this.budget.exceeded) return null;
    status = this.probe(grid, PROBE_WORK_CAP);
    if (status === 'solved') return grid;
    if (status === 'contradiction' || this.budget.exceeded) return null;
    const cell = this.pickBranchCell(grid);
    if (cell < 0) return null;
    const { width: W } = this.p;
    for (const v of [FILLED, EMPTY]) {
      if (this.budget.exceeded) return null;
      const g = grid.slice();
      g[cell] = v;
      const rd = new Uint8Array(this.H);
      const cd = new Uint8Array(this.W);
      rd[(cell / W) | 0] = 1;
      cd[cell % W] = 1;
      const solved = this.search(g, rd, cd);
      if (solved) return solved;
    }
    return null;
  }

  // Solve this puzzle. Returns {grid, solved}. First propagate and probe
  // at the root; if the probe leaves most cells unknown the puzzle is past
  // the probing threshold and search is hopeless, so return unsolved at
  // once (the caller falls back to a well-formed grid) instead of burning
  // the work budget node by node.
  solve() {
    const grid = new Int8Array(this.W * this.H);
    let status = this.fullPropagate(grid);
    if (status === 'solved') return { grid, solved: true };
    if (status !== 'stuck') return { grid, solved: false };
    status = this.probe(grid, ROOT_PROBE_CAP);
    if (status === 'solved') return { grid, solved: true };
    if (status !== 'stuck') return { grid, solved: false };
    let unknown = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unknown++;
    if (unknown > ABORT_UNKNOWN_FRACTION * grid.length) return { grid, solved: false };
    const rowDirty = new Uint8Array(this.H).fill(1);
    const colDirty = new Uint8Array(this.W).fill(1);
    const solved = this.search(grid, rowDirty, colDirty);
    if (solved) return { grid: solved, solved: true };
    return { grid, solved: false };
  }

  // Deterministic fallback: complete every row with its first placement
  // consistent with the known cells (ignoring columns), so the answer is
  // always a well-formed grid even when the search budget ran out.
  fallbackComplete(grid) {
    const { width: W, height: H, rows } = this.p;
    const out = grid.slice();
    const line = new Int8Array(W);
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) line[x] = out[y * W + x];
      const placed = this.firstPlacement(line, rows[y], W);
      if (placed) for (let x = 0; x < W; x++) out[y * W + x] = placed[x];
      else for (let x = 0; x < W; x++) if (out[y * W + x] === UNKNOWN) out[y * W + x] = EMPTY;
    }
    return out;
  }

  // First placement of `clue` consistent with `line`, as a full line, or
  // null when none exists. Deterministic: block starts ascending.
  firstPlacement(line, clue, L) {
    const k = clue.length;
    const cur = new Int8Array(L);
    const emptyPref = this.emptyPref;
    emptyPref[0] = 0;
    for (let i = 0; i < L; i++) emptyPref[i + 1] = emptyPref[i] + (line[i] === EMPTY ? 1 : 0);
    let found = null;
    const place = (j, pos) => {
      if (found) return;
      if (j === k) {
        for (let i = pos; i < L; i++) {
          if (line[i] === FILLED) return;
          cur[i] = EMPTY;
        }
        found = cur.slice();
        return;
      }
      const len = clue[j];
      let minTail = 0;
      for (let t = j + 1; t < k; t++) minTail += clue[t] + 1;
      const lastStart = j === k - 1 ? L - len : L - len - minTail + 1;
      for (let s = pos; s <= lastStart; s++) {
        if (emptyPref[s + len] - emptyPref[s] !== 0) continue;
        let gapOk = true;
        for (let i = pos; i < s; i++) if (line[i] === FILLED) { gapOk = false; break; }
        if (!gapOk) continue;
        for (let i = pos; i < s; i++) cur[i] = EMPTY;
        if (j > 0) cur[s - 1] = EMPTY;
        for (let i = s; i < s + len; i++) cur[i] = FILLED;
        place(j + 1, s + len + 1);
        if (found) return;
      }
    };
    place(0, 0);
    return found;
  }
}

// ---------------------------------------------------------------------------
// Belief propagation over the row/column factor graph.
//
// Variables are the cells; each row and each column is a factor, uniform
// over the placements consistent with its clue. Messages are log-odds.
// A row factor's message to a cell is computed by a weighted
// forward/backward DP over the row's placements (weights: the column
// messages), with the cell's own weight removed (cavity). Damping and a
// clamp keep loopy BP from diverging. Work is counted in the shared
// budget: one line DP costs 4x a line solve (forward + backward +
// marginals).
// ---------------------------------------------------------------------------
const BP_NEG = -1e100;

function bpLogAddExp(a, b) {
  if (a === BP_NEG) return b;
  if (b === BP_NEG) return a;
  const d = a - b;
  if (d > 30) return a;
  if (d < -30) return b;
  return (d > 0 ? a : b) + Math.log1p(Math.exp(-Math.abs(d)));
}

class BP {
  constructor(puzzle, budget) {
    this.p = puzzle;
    this.budget = budget;
    const { width: W, height: H, rows, cols } = puzzle;
    this.W = W;
    this.H = H;
    this.maxL = Math.max(W, H);
    let maxK = 0;
    for (const c of rows) maxK = Math.max(maxK, c.length);
    for (const c of cols) maxK = Math.max(maxK, c.length);
    this.maxK = maxK;
    this.fwd = new Float64Array((maxK + 1) * (this.maxL + 1));
    this.bwd = new Float64Array((maxK + 1) * (this.maxL + 2));
    this.P0 = new Float64Array(this.maxL + 1);
    this.P1 = new Float64Array(this.maxL + 1);
    this.l0 = new Float64Array(this.maxL);
    this.l1 = new Float64Array(this.maxL);
    this.msg = new Float64Array(this.maxL);
  }

  // Weighted line DP: returns the factor->cell log-odds for every cell of
  // the line (cavity: each cell's own incoming weight removed), or null on
  // contradiction (no placement has positive weight).
  lineMessages(clue, l0, l1, L) {
    const k = clue.length;
    const { fwd, bwd, P0, P1 } = this;
    if (!this.budget.add(4 * (k + 1) * (L + 1))) return null;
    P0[0] = 0; P1[0] = 0;
    for (let i = 0; i < L; i++) {
      P0[i + 1] = P0[i] + l0[i];
      P1[i + 1] = P1[i] + l1[i];
    }
    const S = L + 1, S2 = L + 2;
    for (let i = 0; i <= L; i++) fwd[i] = P0[i];
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * S, prev = (j - 1) * S;
      fwd[base] = BP_NEG;
      for (let i = 1; i <= L; i++) {
        let v = fwd[base + i - 1] + l0[i - 1];
        const s = i - len;
        if (s >= 0) {
          const block = P1[i] - P1[s];
          if (block > BP_NEG / 2) {
            const left = j === 1 ? fwd[s] : (s >= 1 ? fwd[prev + s - 1] + l0[s - 1] : BP_NEG);
            if (left > BP_NEG / 2) v = bpLogAddExp(v, left + block);
          }
        }
        fwd[base + i] = v;
      }
    }
    if (fwd[k * S + L] <= BP_NEG / 2) return null;
    for (let i = 0; i <= L; i++) bwd[k * S2 + i] = P0[L] - P0[i];
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const base = j * S2, next = (j + 1) * S2;
      bwd[base + L] = BP_NEG;
      for (let i = L - 1; i >= 0; i--) {
        let v = bwd[base + i + 1] + l0[i];
        const e = i + len;
        if (e <= L) {
          const block = P1[e] - P1[i];
          if (block > BP_NEG / 2) {
            const right = j === k - 1 ? bwd[k * S2 + e] : (e < L ? bwd[next + e + 1] + l0[e] : BP_NEG);
            if (right > BP_NEG / 2) v = bpLogAddExp(v, right + block);
          }
        }
        bwd[base + i] = v;
      }
    }
    const msg = this.msg;
    for (let c = 0; c < L; c++) {
      let le = BP_NEG;
      for (let j = 0; j <= k; j++) {
        const a = fwd[j * S + c], b = bwd[j * S2 + c + 1];
        if (a > BP_NEG / 2 && b > BP_NEG / 2) le = bpLogAddExp(le, a + l0[c] + b);
      }
      let lf = BP_NEG;
      for (let j = 0; j < k; j++) {
        const len = clue[j];
        const sMin = Math.max(0, c - len + 1), sMax = Math.min(c, L - len);
        for (let s = sMin; s <= sMax; s++) {
          const e = s + len;
          const block = P1[e] - P1[s];
          if (block <= BP_NEG / 2) continue;
          const left = j === 0 ? P0[s] : (s >= 1 ? fwd[j * S + s - 1] + l0[s - 1] : BP_NEG);
          if (left <= BP_NEG / 2) continue;
          const right = j === k - 1 ? bwd[k * S2 + e] : (e < L ? bwd[(j + 1) * S2 + e + 1] + l0[e] : BP_NEG);
          if (right <= BP_NEG / 2) continue;
          lf = bpLogAddExp(lf, left + block + right);
        }
      }
      msg[c] = (lf - l1[c]) - (le - l0[c]);
    }
    return msg;
  }

  // Run BP on `grid` (UNKNOWN/FILLED/EMPTY; known cells are clamped).
  // Returns {mR, mC, sweeps, converged, contradiction}: mR/mC are the
  // row->cell and column->cell log-odds; the belief log-odds of a cell is
  // mR + mC. Stops on convergence, the sweep cap, contradiction, or the
  // work budget.
  run(grid, maxSweeps) {
    const { width: W, height: H, rows, cols } = this.p;
    const N = W * H;
    const mR = new Float64Array(N);
    const mC = new Float64Array(N);
    const { l0, l1 } = this;
    let sweeps = 0;
    let converged = false;
    let contradiction = false;
    for (let s = 0; s < maxSweeps; s++) {
      sweeps++;
      let maxDelta = 0;
      for (let y = 0; y < H; y++) {
        let unk = 0;
        for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) unk++;
        if (unk === 0) continue;
        for (let x = 0; x < W; x++) {
          const v = grid[y * W + x];
          if (v === FILLED) { l0[x] = BP_NEG; l1[x] = 0; }
          else if (v === EMPTY) { l0[x] = 0; l1[x] = BP_NEG; }
          else { l0[x] = 0; l1[x] = Math.max(-BP_CLAMP, Math.min(BP_CLAMP, mC[y * W + x])); }
        }
        const msg = this.lineMessages(rows[y], l0, l1, W);
        if (!msg) {
          if (this.budget.exceeded) break;
          contradiction = true; break;
        }
        for (let x = 0; x < W; x++) {
          if (grid[y * W + x] !== UNKNOWN) continue;
          const nv = Math.max(-BP_CLAMP, Math.min(BP_CLAMP, mR[y * W + x] * (1 - BP_DAMP) + msg[x] * BP_DAMP));
          const d = Math.abs(nv - mR[y * W + x]);
          if (d > maxDelta) maxDelta = d;
          mR[y * W + x] = nv;
        }
        if (this.budget.exceeded) break;
      }
      if (contradiction || this.budget.exceeded) break;
      for (let x = 0; x < W; x++) {
        let unk = 0;
        for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) unk++;
        if (unk === 0) continue;
        for (let y = 0; y < H; y++) {
          const v = grid[y * W + x];
          if (v === FILLED) { l0[y] = BP_NEG; l1[y] = 0; }
          else if (v === EMPTY) { l0[y] = 0; l1[y] = BP_NEG; }
          else { l0[y] = 0; l1[y] = Math.max(-BP_CLAMP, Math.min(BP_CLAMP, mR[y * W + x])); }
        }
        const msg = this.lineMessages(cols[x], l0, l1, H);
        if (!msg) {
          if (this.budget.exceeded) break;
          contradiction = true; break;
        }
        for (let y = 0; y < H; y++) {
          if (grid[y * W + x] !== UNKNOWN) continue;
          const nv = Math.max(-BP_CLAMP, Math.min(BP_CLAMP, mC[y * W + x] * (1 - BP_DAMP) + msg[y] * BP_DAMP));
          const d = Math.abs(nv - mC[y * W + x]);
          if (d > maxDelta) maxDelta = d;
          mC[y * W + x] = nv;
        }
        if (this.budget.exceeded) break;
      }
      if (contradiction || this.budget.exceeded) break;
      if (maxDelta < 0.01) { converged = true; break; }
    }
    return { mR, mC, sweeps, converged, contradiction };
  }
}

// ---------------------------------------------------------------------------
// Repair of a complete grid by local search. Cost helpers use the puzzle's
// clues; `belief` (log-odds per cell) breaks ties toward the cells BP is
// least sure about.
// ---------------------------------------------------------------------------
function lineBadCells(cells, clue) {
  let run = 0, j = 0;
  for (let i = 0; i < cells.length; i++) {
    if (cells[i] === FILLED) run++;
    else if (run > 0) {
      if (j >= clue.length || clue[j] !== run) return true;
      j++; run = 0;
    }
  }
  if (run > 0) {
    if (j >= clue.length || clue[j] !== run) return true;
    j++;
  }
  return j !== clue.length;
}

// Minimum flips to make `cells` satisfy `clue` (exact DP).
function minFlips(cells, clue, L, fwd, emptyPref, filledPref) {
  const k = clue.length;
  emptyPref[0] = 0; filledPref[0] = 0;
  for (let i = 0; i < L; i++) {
    emptyPref[i + 1] = emptyPref[i] + (cells[i] === EMPTY ? 1 : 0);
    filledPref[i + 1] = filledPref[i] + (cells[i] === FILLED ? 1 : 0);
  }
  const S = L + 1;
  for (let i = 0; i <= L; i++) fwd[i] = filledPref[i];
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * S, prev = (j - 1) * S;
    fwd[base] = Infinity;
    for (let i = 1; i <= L; i++) {
      let v = fwd[base + i - 1] + (cells[i - 1] === FILLED ? 1 : 0);
      const s = i - len;
      if (s >= 0) {
        const fillCost = emptyPref[i] - emptyPref[s];
        const left = j === 1 ? fwd[s] : (s >= 1 ? fwd[prev + s - 1] + (cells[s - 1] === FILLED ? 1 : 0) : Infinity);
        if (left < Infinity) v = Math.min(v, left + fillCost);
      }
      fwd[base + i] = v;
    }
  }
  return fwd[k * S + L];
}

class Repair {
  constructor(puzzle, budget) {
    this.p = puzzle;
    this.budget = budget;
    const { width: W, height: H, rows, cols } = puzzle;
    this.W = W;
    this.H = H;
    this.maxL = Math.max(W, H);
    let maxK = 0;
    for (const c of rows) maxK = Math.max(maxK, c.length);
    for (const c of cols) maxK = Math.max(maxK, c.length);
    this.fwd = new Float64Array((maxK + 1) * (this.maxL + 1));
    this.eP = new Int32Array(this.maxL + 1);
    this.fP = new Int32Array(this.maxL + 1);
    this.rowCells = new Int8Array(W);
    this.colCells = new Int8Array(H);
  }

  // Number of violated lines (0/1 per line).
  cost01(g) {
    const { width: W, height: H, rows, cols } = this.p;
    let c = 0;
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) this.rowCells[x] = g[y * W + x];
      if (lineBadCells(this.rowCells, rows[y])) c++;
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) this.colCells[y] = g[y * W + x];
      if (lineBadCells(this.colCells, cols[x])) c++;
    }
    return c;
  }

  isBadRow(g, y) {
    const { width: W, rows } = this.p;
    for (let x = 0; x < W; x++) this.rowCells[x] = g[y * W + x];
    return lineBadCells(this.rowCells, rows[y]);
  }

  isBadCol(g, x) {
    const { width: W, height: H, cols } = this.p;
    for (let y = 0; y < H; y++) this.colCells[y] = g[y * W + x];
    return lineBadCells(this.colCells, cols[x]);
  }

  // Min-conflicts repair with the 0/1 violated-line cost: pick a violated
  // line, flip its best cell (lowest cost delta, weakest belief on ties),
  // with occasional random-walk moves. Stops solved, on the step cap, on
  // the work budget, or after `patience` steps without improvement.
  // `g` is changed in place. Returns true when the grid verifies.
  greedy01(g, belief, maxSteps, rng, patience) {
    const { width: W, height: H } = this.p;
    const rowBad = new Uint8Array(H);
    const colBad = new Uint8Array(W);
    let cost = 0;
    for (let y = 0; y < H; y++) { rowBad[y] = this.isBadRow(g, y) ? 1 : 0; cost += rowBad[y]; }
    for (let x = 0; x < W; x++) { colBad[x] = this.isBadCol(g, x) ? 1 : 0; cost += colBad[x]; }
    let bestCost = cost, sinceBest = 0;
    for (let step = 0; step < maxSteps; step++) {
      if (cost === 0) return true;
      if (this.budget.exceeded) return false;
      const badLines = [];
      for (let y = 0; y < H; y++) if (rowBad[y]) badLines.push(0, y);
      for (let x = 0; x < W; x++) if (colBad[x]) badLines.push(1, x);
      const pick = ((rng() * (badLines.length / 2)) | 0) * 2;
      const kind = badLines[pick], idx = badLines[pick + 1];
      let cell = -1;
      if (rng() < 0.15) {
        if (kind === 0) cell = idx * W + ((rng() * W) | 0);
        else cell = ((rng() * H) | 0) * W + idx;
      } else {
        let bestD = Infinity, bestB = Infinity;
        const consider = (y, x) => {
          const i = y * W + x;
          const oldRowBad = rowBad[y], oldColBad = colBad[x];
          g[i] = g[i] === FILLED ? EMPTY : FILLED;
          const nbRow = this.isBadRow(g, y) ? 1 : 0, nbCol = this.isBadCol(g, x) ? 1 : 0;
          g[i] = g[i] === FILLED ? EMPTY : FILLED;
          const d = (nbRow - oldRowBad) + (nbCol - oldColBad);
          const b = Math.abs(belief[i]);
          if (d < bestD || (d === bestD && b < bestB)) { bestD = d; bestB = b; cell = i; }
        };
        if (kind === 0) for (let x = 0; x < W; x++) consider(idx, x);
        else for (let y = 0; y < H; y++) consider(y, idx);
      }
      const y = (cell / W) | 0, x = cell % W;
      g[cell] = g[cell] === FILLED ? EMPTY : FILLED;
      rowBad[y] = this.isBadRow(g, y) ? 1 : 0;
      colBad[x] = this.isBadCol(g, x) ? 1 : 0;
      cost = 0;
      for (let yy = 0; yy < H; yy++) cost += rowBad[yy];
      for (let xx = 0; xx < W; xx++) cost += colBad[xx];
      if (cost < bestCost) { bestCost = cost; sinceBest = 0; } else sinceBest++;
      if (sinceBest > patience) return false;
    }
    return cost === 0;
  }

  // Min-conflicts repair with the sum of per-line min-flips as the cost:
  // a finer gradient than 0/1, which can cross plateaus the 0/1 cost
  // cannot. Same stopping rules as greedy01.
  greedyMF(g, belief, maxSteps, rng, patience) {
    const { width: W, height: H, rows, cols } = this.p;
    const { fwd, eP, fP } = this;
    const rowCost = new Float64Array(H);
    const colCost = new Float64Array(W);
    const rc = (y) => {
      for (let x = 0; x < W; x++) this.rowCells[x] = g[y * W + x];
      return minFlips(this.rowCells, rows[y], W, fwd, eP, fP);
    };
    const cc = (x) => {
      for (let y = 0; y < H; y++) this.colCells[y] = g[y * W + x];
      return minFlips(this.colCells, cols[x], H, fwd, eP, fP);
    };
    let cost = 0;
    for (let y = 0; y < H; y++) { rowCost[y] = rc(y); cost += rowCost[y]; }
    for (let x = 0; x < W; x++) { colCost[x] = cc(x); cost += colCost[x]; }
    let bestCost = cost, sinceBest = 0;
    const tabu = new Int32Array(W * H);
    for (let step = 0; step < maxSteps; step++) {
      if (cost === 0) return true;
      if (this.budget.exceeded) return false;
      if (!this.budget.add(2000)) return false;
      let nBad = 0;
      for (let y = 0; y < H; y++) if (rowCost[y] > 0) nBad++;
      for (let x = 0; x < W; x++) if (colCost[x] > 0) nBad++;
      const pick = (rng() * nBad) | 0;
      let kind = 0, idx = 0, seen = -1;
      for (let y = 0; y < H; y++) if (rowCost[y] > 0) { seen++; if (seen === pick) { kind = 0; idx = y; break; } }
      if (seen < pick) for (let x = 0; x < W; x++) if (colCost[x] > 0) { seen++; if (seen === pick) { kind = 1; idx = x; break; } }
      let cell = -1;
      if (rng() < 0.12) {
        if (kind === 0) cell = idx * W + ((rng() * W) | 0);
        else cell = ((rng() * H) | 0) * W + idx;
      } else {
        let bestD = Infinity, bestB = Infinity;
        const consider = (y, x) => {
          if (tabu[y * W + x] > step) return;
          const i = y * W + x;
          g[i] = g[i] === FILLED ? EMPTY : FILLED;
          const d = (rc(y) - rowCost[y]) + (cc(x) - colCost[x]);
          g[i] = g[i] === FILLED ? EMPTY : FILLED;
          const b = Math.abs(belief[i]);
          if (d < bestD || (d === bestD && b < bestB)) { bestD = d; bestB = b; cell = i; }
        };
        if (kind === 0) for (let x = 0; x < W; x++) consider(idx, x);
        else for (let y = 0; y < H; y++) consider(y, idx);
        if (cell < 0) {
          if (kind === 0) cell = idx * W + ((rng() * W) | 0);
          else cell = ((rng() * H) | 0) * W + idx;
        }
      }
      const y = (cell / W) | 0, x = cell % W;
      g[cell] = g[cell] === FILLED ? EMPTY : FILLED;
      rowCost[y] = rc(y); colCost[x] = cc(x);
      cost = 0;
      for (let yy = 0; yy < H; yy++) cost += rowCost[yy];
      for (let xx = 0; xx < W; xx++) cost += colCost[xx];
      tabu[cell] = step + 7;
      if (cost < bestCost) { bestCost = cost; sinceBest = 0; } else sinceBest++;
      if (sinceBest > patience) return false;
    }
    return cost === 0;
  }
}

// ---------------------------------------------------------------------------
// Per-puzzle orchestration.
// ---------------------------------------------------------------------------
function gridText(puzzle, grid) {
  const out = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

// Solve one puzzle. Returns a complete grid (format-valid) and whether it
// verifies against every clue.
function solvePuzzle(puzzle, budget, seedBase) {
  const { width: W, height: H } = puzzle;
  const N = W * H;
  const solver = new Solver(puzzle, budget);
  const small = N <= V1_FIRST_MAX_CELLS;

  if (small) {
    // v1 path first: exact solving, probing, DFS.
    const result = solver.solve();
    if (result.solved) return { grid: result.grid, solved: true };
    // Unsolved: keep the propagated grid for the BP path below.
    var grid = result.grid;
  } else {
    const grid0 = new Int8Array(N);
    const status = solver.fullPropagate(grid0);
    if (status === 'solved') return { grid: grid0, solved: true };
    var grid = grid0;
  }

  // BP path: beliefs over the propagated grid.
  const bp = new BP(puzzle, budget);
  const res = bp.run(grid, BP_MAX_SWEEPS);
  if (res.contradiction) {
    return { grid: solver.fallbackComplete(grid), solved: false };
  }
  // Even if the work budget ran out mid-BP, the beliefs computed so far
  // are deterministic and usable; the repairs below check the budget and
  // simply stop early when it is gone.
  const belief = new Float64Array(N);
  const beliefGrid = new Int8Array(N);
  for (let i = 0; i < N; i++) {
    if (grid[i] !== UNKNOWN) {
      belief[i] = grid[i] === FILLED ? 50 : -50;
      beliefGrid[i] = grid[i];
    } else {
      belief[i] = res.mR[i] + res.mC[i];
      beliefGrid[i] = belief[i] > 0 ? FILLED : EMPTY;
    }
  }

  const repair = new Repair(puzzle, budget);
  let bestGrid = beliefGrid;
  let bestCost = repair.cost01(beliefGrid);

  // 0/1 min-conflicts repair, a few seeded restarts.
  for (let r = 0; r < 2; r++) {
    if (budget.exceeded) break;
    const g = beliefGrid.slice();
    const rng = mulberry32(seedBase + r * 7919);
    const ok = repair.greedy01(g, belief, 20000, rng, 800);
    const ver = ok && solver.verify(g);
    if (ver) {
      return { grid: g, solved: true };
    }
    const c = repair.cost01(g);
    if (c < bestCost) { bestCost = c; bestGrid = g; }
  }
  // Min-flips min-conflicts repair, a few seeded restarts.
  for (let r = 0; r < 2; r++) {
    if (budget.exceeded) break;
    const g = beliefGrid.slice();
    const rng = mulberry32(seedBase + 100003 + r * 104729);
    if (repair.greedyMF(g, belief, 1200, rng, 800) && solver.verify(g)) {
      return { grid: g, solved: true };
    }
    const c = repair.cost01(g);
    if (c < bestCost) { bestCost = c; bestGrid = g; }
  }

  // A large puzzle the BP path could not finish: if it never had the v1
  // treatment, give it one now with whatever budget is left.
  if (!small && !budget.exceeded) {
    const result = solver.solve();
    if (result.solved) return { grid: result.grid, solved: true };
  }

  return { grid: bestGrid, solved: false };
}

// ---------------------------------------------------------------------------
// Main: solve every instance in the input directory, in id order.
// ---------------------------------------------------------------------------
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const globalBudget = new Budget(TOTAL_WORK_BUDGET);
let puzzleIndex = 0;
for (const id of readdirSync(I).sort()) {
  let puzzle;
  try {
    puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  } catch {
    continue;
  }
  const perPuzzleBudget = new Budget(
    Math.min(PER_PUZZLE_WORK_CAP, Math.max(0, TOTAL_WORK_BUDGET - globalBudget.used)),
  );
  // The per-puzzle budget shares the global counter: charge its use to the
  // global budget as well, so the whole set stays inside TOTAL_WORK_BUDGET.
  const sharedAdd = perPuzzleBudget.add.bind(perPuzzleBudget);
  perPuzzleBudget.add = (n) => {
    const okLocal = sharedAdd(n);
    globalBudget.used += n;
    return okLocal && globalBudget.used <= TOTAL_WORK_BUDGET;
  };
  Object.defineProperty(perPuzzleBudget, 'exceeded', {
    get() {
      return this.used > this.limit || globalBudget.used > TOTAL_WORK_BUDGET;
    },
  });
  const solver = new Solver(puzzle, perPuzzleBudget);
  let grid;
  try {
    const result = solvePuzzle(puzzle, perPuzzleBudget, 12345 + puzzleIndex * 1000003);
    grid = result.solved ? result.grid : result.grid;
    // Ensure the answer is a complete, format-valid grid even if the
    // solver returned a partial one.
    let hasUnknown = false;
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) { hasUnknown = true; break; }
    if (hasUnknown) grid = solver.fallbackComplete(grid);
  } catch {
    grid = solver.fallbackComplete(new Int8Array(puzzle.width * puzzle.height));
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
  puzzleIndex++;
}
