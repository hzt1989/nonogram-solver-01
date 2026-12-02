// Nonogram solver for make.fun nonogram-solver-01-run-20261202.
//
// Own implementation, written from first principles:
//   * exact line solving by forward/backward dynamic programming over block
//     placements (a cell is forced when every consistent placement agrees),
//   * propagation of forced cells across rows and columns to a fixed point,
//     driven by dirty-line flags so a trial only re-solves the lines it can
//     affect,
//   * probing: every unknown cell is tried both ways; a value that
//     contradicts is ruled out, and cells both trials agree on are forced,
//   * depth-first search branching on a single cell of the most constrained
//     line, probing at every node,
//   * a deterministic work budget (counted in line solves, never the clock),
//     so two executions always write the same bytes; when the budget runs
//     out a puzzle is answered with a format-valid greedy completion.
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
// units. Calibrated on the dev machine so the whole set stays far inside
// the 60 s wall budget.
// ---------------------------------------------------------------------------
const TOTAL_WORK_BUDGET = 400000000;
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
// Solver: one puzzle, with reusable scratch buffers.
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

function gridText(puzzle, grid) {
  const out = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

// ---------------------------------------------------------------------------
// Main: solve every instance in the input directory, in id order.
// ---------------------------------------------------------------------------
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const globalBudget = new Budget(TOTAL_WORK_BUDGET);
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
    const result = solver.solve();
    grid = result.solved ? result.grid : solver.fallbackComplete(result.grid);
  } catch {
    grid = solver.fallbackComplete(new Int8Array(puzzle.width * puzzle.height));
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
}
