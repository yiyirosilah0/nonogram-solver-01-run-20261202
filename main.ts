// Nonogram solver for make.fun nonogram-solver-01-run-20261202.
//
// One program answers all 10 puzzles of a set. Method, in order:
//   1. Loopy belief propagation: row and column factors exchange extrinsic
//      log-odds messages (forward-backward DP over each line's automaton)
//      until the per-cell beliefs settle. Rounding the beliefs often
//      solves a puzzle outright; otherwise the most confident cells are
//      fixed and exact line solving propagates from them.
//   2. Exact DP line solving (every placement of a line's blocks weighed,
//      forced cells kept), propagated to a fixed point, then depth-first
//      search branching on the row or column with the fewest consistent
//      placements (falling back to a single-cell branch when every line
//      has too many placements).
//
// Determinism: the search budget is counted in line solves, never in wall
// time, and belief propagation is pure arithmetic on the puzzle, so two
// executions write the same bytes. A puzzle that exhausts its budget
// still gets a valid-format best-effort answer, so every instance is
// always answered.
//
// Usage: node main.ts (Node 22, TypeScript stripped natively).
// Input:  $MAKEFUN_INPUT_DIR (default /input), i001..i010/puzzle.txt
// Output: $MAKEFUN_OUTPUT_DIR (default /output), <id>/solution.txt
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

type Clue = number[];
interface Puzzle {
  width: number;
  height: number;
  rows: Clue[];
  cols: Clue[];
}

/** Work counter: one unit per exact line solve. Budgets are counted in it. */
let work = 0;
/**
 * Global work cap for the whole set (line solves). Bounds the worst-case
 * wall time however many puzzles fail: the solvable ones use far less
 * than this, and a failing puzzle must not starve the rest of the set.
 */
const GLOBAL_WORK_CAP = 250000;
/** Belief log-odds guiding the search (null when BP gave none). Branch
 * placements are tried in order of agreement with these beliefs, so a
 * wrong belief costs search time instead of making the puzzle unsolvable. */
let bpGuide: Float64Array | null = null;
/** Debug counters (reported on stderr only when MAKEFUN_DEBUG is set). */
let dbgNodes = 0;
let dbgProbes = 0;
let dbgProbeRounds = 0;

/**
 * One line solved exactly: `line` (UNKNOWN/FILLED/EMPTY cells) against
 * `clue` (block lengths). Writes the cells every consistent placement
 * agrees on into `out`; answers false when no placement fits.
 * Forward/backward DP over the blocks, the standard exact line solve.
 */
function solveLine(line: Int8Array, clue: number[], out: Int8Array): boolean {
  const L = line.length;
  const k = clue.length;
  const emptyBefore = new Int32Array(L + 1);
  const filledBefore = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a: number, b: number): boolean => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a: number, b: number): boolean => filledBefore[b] - filledBefore[a] === 0;

  // fwd[j*(L+1)+i]: blocks 0..j-1 fit in [0, i).
  const W1 = L + 1;
  const fwd = new Uint8Array((k + 1) * W1);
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
  if (fwd[k * W1 + L] !== 1) return false;

  // bwd[j*(L+2)+i]: blocks j..k-1 fit in [i, L).
  const W2 = L + 2;
  const bwd = new Uint8Array((k + 1) * W2);
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[j * W2 + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      }
      bwd[j * W2 + i] = ok ? 1 : 0;
    }
  }

  // A cell may be empty when some split of the blocks leaves it out.
  const canEmpty = new Uint8Array(L);
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
        canEmpty[c] = 1;
        break;
      }
    }
  }
  // A cell may be filled when some block's placement covers it.
  const fillMark = new Int32Array(L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0
        ? fwd[s] === 1
        : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1
        ? bwd[k * W2 + e] === 1
        : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[s]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

/** The clues of one solved line (FILLED or not). */
function lineClue(cells: Int8Array | number[]): number[] {
  const out: number[] = [];
  let run = 0;
  for (let i = 0; i < cells.length; i++) {
    if (cells[i] === FILLED) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

function sameClue(a: number[], b: number[]): boolean {
  return a.length === b.length && a.every((v, i) => v === b[i]);
}

/** Whether a complete grid satisfies every clue. */
function verify(p: Puzzle, grid: Int8Array): boolean {
  const W = p.width;
  const H = p.height;
  for (let y = 0; y < H; y++) {
    if (!sameClue(lineClue(grid.subarray(y * W, (y + 1) * W)), p.rows[y])) return false;
  }
  const col = new Int8Array(H);
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) col[y] = grid[y * W + x];
    if (!sameClue(lineClue(col), p.cols[x])) return false;
  }
  return true;
}

/**
 * Line solving to a fixed point on `grid` (changed in place).
 * 'solved' | 'stuck' | 'contradiction' | 'budget' (work budget spent).
 */
function propagate(
  p: Puzzle,
  grid: Int8Array,
  budget: number,
  initRowDirty: Uint8Array | null = null,
  initColDirty: Uint8Array | null = null,
): string {
  const W = p.width;
  const H = p.height;
  const rowDirty = initRowDirty !== null ? initRowDirty.slice() : new Uint8Array(H).fill(1);
  const colDirty = initColDirty !== null ? initColDirty.slice() : new Uint8Array(W).fill(1);
  const rowBuf = new Int8Array(W);
  const rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const colOut = new Int8Array(H);
  for (;;) {
    let more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x];
        if (rowBuf[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++work > budget) return 'budget';
      if (!solveLine(rowBuf, p.rows[y], rowOut)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x];
          colDirty[x] = 1;
          more = true;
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
      if (++work > budget) return 'budget';
      if (!solveLine(colBuf, p.cols[x], colOut)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y];
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
    if (!more) break;
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return verify(p, grid) ? 'solved' : 'contradiction';
}

/**
 * Every placement of a line's blocks consistent with its known cells,
 * each placement an Int8Array of FILLED/EMPTY over the line.
 * Returns null when more than `cap` placements exist.
 */
function enumeratePlacements(line: Int8Array, clue: number[], cap: number): Int8Array[] | null {
  const L = line.length;
  const k = clue.length;
  const out: Int8Array[] = [];
  const cur = new Int8Array(L).fill(EMPTY);
  // Suffix sums: min length of blocks j..k-1 placed from an index.
  const suffix = new Int32Array(k + 1);
  for (let j = k - 1; j >= 0; j--) suffix[j] = suffix[j + 1] + clue[j] + 1;
  const rec = (j: number, pos: number): boolean => {
    if (out.length > cap) return false;
    // The separator cell before this block must not be filled.
    if (j > 0 && line[pos - 1] === FILLED) return true;
    if (j === k) {
      for (let i = pos; i < L; i++) if (line[i] === FILLED) return true;
      out.push(cur.slice());
      return true;
    }
    // Earliest filled cell at or after pos: this block must cover it.
    let f = -1;
    for (let i = pos; i < L; i++) {
      if (line[i] === FILLED) {
        f = i;
        break;
      }
    }
    const len = clue[j];
    const latest = L - (suffix[j] - 1);
    const last = f === -1 ? latest : Math.min(latest, f);
    for (let s = pos; s <= last; s++) {
      if (f !== -1 && s + len <= f) continue; // does not cover the filled cell
      let ok = true;
      for (let i = s; i < s + len; i++) {
        if (line[i] === EMPTY) {
          ok = false;
          break;
        }
      }
      if (!ok) continue;
      for (let i = s; i < s + len; i++) cur[i] = FILLED;
      if (!rec(j + 1, s + len + 1)) return false;
      for (let i = s; i < s + len; i++) cur[i] = EMPTY;
    }
    return true;
  };
  rec(0, 0);
  return out.length > cap ? null : out;
}

/**
 * How many placements of a line's blocks fit its known cells, capped at
 * cap+1 (a return of cap+1 means "more than cap"). DP over the blocks,
 * O(blocks x length), far cheaper than enumerating placements.
 */
function countPlacements(line: Int8Array, clue: number[], cap: number): number {
  const L = line.length;
  const k = clue.length;
  const CAP = cap + 1;
  const emptyBefore = new Int32Array(L + 1);
  const filledBefore = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a: number, b: number): boolean => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a: number, b: number): boolean => filledBefore[b] - filledBefore[a] === 0;
  // cnt[j*(L+1)+i]: placements of blocks 0..j-1 in [0, i), capped at CAP.
  const W1 = L + 1;
  const cnt = new Int32Array((k + 1) * W1);
  for (let i = 0; i <= L; i++) cnt[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let n = 0;
      if (line[i - 1] !== FILLED) n += cnt[j * W1 + i - 1];
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        if (j === 1) n += cnt[s];
        else if (s >= 1 && line[s - 1] !== FILLED) n += cnt[(j - 1) * W1 + s - 1];
      }
      cnt[j * W1 + i] = Math.min(n, CAP);
    }
  }
  return cnt[k * W1 + L];
}

/** The most constrained line: fewest placements (2..cap), or null. */
function bestLine(p: Puzzle, grid: Int8Array, cap: number): { isRow: boolean; index: number; count: number; line: Int8Array } | null {
  const W = p.width;
  const H = p.height;
  let best: { isRow: boolean; index: number; count: number; line: Int8Array } | null = null;
  const rowBuf = new Int8Array(W);
  const colBuf = new Int8Array(H);
  for (let y = 0; y < H; y++) {
    let unknown = 0;
    for (let x = 0; x < W; x++) {
      rowBuf[x] = grid[y * W + x];
      if (rowBuf[x] === UNKNOWN) unknown++;
    }
    if (unknown === 0) continue;
    const c = countPlacements(rowBuf, p.rows[y], cap);
    if (c >= 2 && (best === null || c < best.count)) {
      best = { isRow: true, index: y, count: c, line: rowBuf.slice() };
      if (c === 2) return best;
    }
  }
  for (let x = 0; x < W; x++) {
    let unknown = 0;
    for (let y = 0; y < H; y++) {
      colBuf[y] = grid[y * W + x];
      if (colBuf[y] === UNKNOWN) unknown++;
    }
    if (unknown === 0) continue;
    const c = countPlacements(colBuf, p.cols[x], cap);
    if (c >= 2 && (best === null || c < best.count)) {
      best = { isRow: false, index: x, count: c, line: colBuf.slice() };
      if (c === 2) return best;
    }
  }
  return best;
}

/**
 * Placement probing on the most constrained line: try each of its few
 * placements, propagate each trial, and keep what every surviving trial
 * agrees on. When one placement survives it is applied whole. Repeats
 * while a round sets new cells. 'solved' | 'stuck' | 'contradiction' |
 * 'budget'.
 */
function probePlacements(p: Puzzle, grid: Int8Array, budget: number): string {
  const W = p.width;
  const H = p.height;
  dbgProbes++;
  for (let round = 0; round < 12; round++) {
    dbgProbeRounds++;
    const best = bestLine(p, grid, 8);
    if (best === null) return 'stuck';
    const placements = enumeratePlacements(best.line, best.isRow ? p.rows[best.index] : p.cols[best.index], 8);
    if (placements === null || placements.length < 2) return 'stuck';
    const trials: Int8Array[] = [];
    for (const pl of placements) {
      const g = grid.slice();
      const rowDirty = new Uint8Array(H);
      const colDirty = new Uint8Array(W);
      if (best.isRow) {
        rowDirty[best.index] = 1;
        for (let x = 0; x < W; x++) {
          g[best.index * W + x] = pl[x];
          colDirty[x] = 1;
        }
      } else {
        colDirty[best.index] = 1;
        for (let y = 0; y < H; y++) {
          g[y * W + best.index] = pl[y];
          rowDirty[y] = 1;
        }
      }
      const st = propagate(p, g, budget, rowDirty, colDirty);
      if (st === 'solved') {
        grid.set(g);
        return 'solved';
      }
      if (st === 'budget') return 'budget';
      if (st === 'contradiction') continue;
      trials.push(g);
    }
    if (trials.length === 0) return 'contradiction';
    if (trials.length === 1) {
      grid.set(trials[0]);
      continue;
    }
    // Intersect the surviving trials: cells they all agree on are forced.
    let changed = false;
    const rowDirty = new Uint8Array(H);
    const colDirty = new Uint8Array(W);
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] !== UNKNOWN) continue;
      const v = trials[0][i];
      if (v === UNKNOWN) continue;
      let agree = true;
      for (let t = 1; t < trials.length; t++) {
        if (trials[t][i] !== v) {
          agree = false;
          break;
        }
      }
      if (agree) {
        grid[i] = v;
        rowDirty[(i / W) | 0] = 1;
        colDirty[i % W] = 1;
        changed = true;
      }
    }
    if (!changed) return 'stuck';
    const st = propagate(p, grid, budget, rowDirty, colDirty);
    if (st === 'solved') return 'solved';
    if (st !== 'stuck') return st;
  }
  return 'stuck';
}

interface Branch {
  isRow: boolean;
  index: number;
  placements: Int8Array[] | null;
  cell: number; // single-cell fallback when placements is null
}

/** Pick the branch: the line with the fewest placements (2..CAP). */
function pickBranch(p: Puzzle, grid: Int8Array): Branch | null {
  const CAP = 16;
  const best = bestLine(p, grid, CAP);
  if (best !== null) {
    const placements = enumeratePlacements(best.line, best.isRow ? p.rows[best.index] : p.cols[best.index], CAP);
    if (placements !== null && placements.length >= 2) {
      return { isRow: best.isRow, index: best.index, placements, cell: -1 };
    }
  }
  // Every line has too many placements: branch on one cell of the line
  // with the fewest unknown cells.
  const W = p.width;
  const H = p.height;
  let bestCell = -1;
  let bestUnknown = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0;
    let first = -1;
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestUnknown) {
      bestUnknown = n;
      bestCell = first;
    }
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    let first = -1;
    for (let y = 0; y < H; y++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestUnknown) {
      bestUnknown = n;
      bestCell = first;
    }
  }
  if (bestCell < 0) return null;
  return { isRow: true, index: -1, placements: null, cell: bestCell };
}

/** Order branch placements by agreement with the BP beliefs (best first). */
function orderPlacements(p: Puzzle, branch: Branch, placements: Int8Array[]): Int8Array[] {
  if (bpGuide === null) return placements;
  const W = p.width;
  const guide = bpGuide;
  const scored = placements.map((pl) => {
    let score = 0;
    if (branch.isRow) {
      const base = branch.index * W;
      for (let x = 0; x < W; x++) score += pl[x] === FILLED ? guide[base + x] : -guide[base + x];
    } else {
      for (let y = 0; y < p.height; y++) {
        score += pl[y] === FILLED ? guide[y * W + branch.index] : -guide[y * W + branch.index];
      }
    }
    return { pl, score };
  });
  scored.sort((a, b) => b.score - a.score);
  return scored.map((s) => s.pl);
}

/** Depth-first search; on success `grid` holds a solution. */
function dfs(p: Puzzle, grid: Int8Array, budget: number): boolean {
  dbgNodes++;
  let status = propagate(p, grid, budget);
  if (status === 'solved') return true;
  if (status !== 'stuck') return false;
  status = probePlacements(p, grid, budget);
  if (status === 'solved') return true;
  if (status !== 'stuck') return false;
  const branch = pickBranch(p, grid);
  if (branch === null) return false;
  const W = p.width;
  if (branch.placements !== null) {
    for (const pl of orderPlacements(p, branch, branch.placements)) {
      const g = grid.slice();
      if (branch.isRow) {
        for (let x = 0; x < W; x++) g[branch.index * W + x] = pl[x];
      } else {
        for (let y = 0; y < p.height; y++) g[y * W + branch.index] = pl[y];
      }
      if (dfs(p, g, budget)) {
        grid.set(g);
        return true;
      }
      if (work > budget) return false;
    }
    return false;
  }
  const firstValue = bpGuide !== null && bpGuide[branch.cell] < 0 ? EMPTY : FILLED;
  for (const v of [firstValue, firstValue === FILLED ? EMPTY : FILLED]) {
    const g = grid.slice();
    g[branch.cell] = v;
    if (dfs(p, g, budget)) {
      grid.set(g);
      return true;
    }
    if (work > budget) return false;
  }
  return false;
}

/**
 * Best-effort completion of a stalled grid: each unknown cell takes the
 * majority value over its row's and column's consistent placements.
 * Always returns a valid-format grid.
 */
function bestEffort(p: Puzzle, grid: Int8Array): Int8Array {
  const W = p.width;
  const H = p.height;
  const out = grid.slice();
  const rowBuf = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const rowFrac = new Float64Array(W * H);
  const colFrac = new Float64Array(W * H);
  const CAP = 32;
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) rowBuf[x] = grid[y * W + x];
    const pl = enumeratePlacements(rowBuf, p.rows[y], CAP);
    if (pl === null || pl.length === 0) continue;
    for (let x = 0; x < W; x++) {
      if (rowBuf[x] !== UNKNOWN) continue;
      let f = 0;
      for (const q of pl) if (q[x] === FILLED) f++;
      rowFrac[y * W + x] = f / pl.length;
    }
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) colBuf[y] = grid[y * W + x];
    const pl = enumeratePlacements(colBuf, p.cols[x], CAP);
    if (pl === null || pl.length === 0) continue;
    for (let y = 0; y < H; y++) {
      if (colBuf[y] !== UNKNOWN) continue;
      let f = 0;
      for (const q of pl) if (q[y] === FILLED) f++;
      colFrac[y * W + x] = f / pl.length;
    }
  }
  for (let i = 0; i < out.length; i++) {
    if (out[i] !== UNKNOWN) continue;
    out[i] = rowFrac[i] + colFrac[i] >= 1 ? FILLED : EMPTY;
  }
  return out;
}

/**
 * Belief propagation over the puzzle.
 *
 * Each line (row or column) is a factor over its cells, an automaton with
 * states (block j, run). A line's factor, given the other direction's
 * log-odds messages, returns the line's marginal probability of each cell
 * being filled (forward-backward DP). Row and column factors exchange
 * extrinsic messages (a factor's marginal minus the message it received)
 * until they settle. The result is a log-odds belief per cell.
 */

interface LineFactor {
  clue: number[];
  n: number;
  k: number;
  nS: number;
  trans: Int16Array;
  endA: number;
  endB: number;
}

function makeLineFactor(clue: number[], n: number): LineFactor {
  const k = clue.length;
  const maxLen = Math.max(0, ...clue);
  const S = maxLen + 1;
  const nS = (k + 1) * S;
  const idx = (j: number, run: number): number => j * S + run;
  const trans = new Int16Array(nS * 2).fill(-1);
  for (let j = 0; j <= k; j++) {
    for (let run = 0; run <= maxLen; run++) {
      if (run > (j < k ? clue[j] : 0)) continue;
      const s = idx(j, run);
      if (run === 0) trans[s * 2] = idx(j, 0);
      else if (j < k && run === clue[j]) trans[s * 2] = idx(j + 1, 0);
      if (run === 0) {
        if (j < k) trans[s * 2 + 1] = idx(j, 1);
      } else if (j < k && run < clue[j]) {
        trans[s * 2 + 1] = idx(j, run + 1);
      }
    }
  }
  return {
    clue,
    n,
    k,
    nS,
    trans,
    endA: idx(k, 0),
    endB: k > 0 ? idx(k - 1, clue[k - 1]) : -1,
  };
}

/** Shared forward/backward scratch for the belief passes, grown as needed. */
let bpFwd = new Float64Array(0);
let bpBwd = new Float64Array(0);
let bpW = new Float64Array(0);

function ensureBpScratch(cells: number, states: number): void {
  if (bpFwd.length < states) {
    bpFwd = new Float64Array(states);
    bpBwd = new Float64Array(states);
  }
  if (bpW.length < cells) bpW = new Float64Array(cells);
}

function logit(p: number): number {
  const pc = Math.min(0.999999, Math.max(0.000001, p));
  return Math.log(pc / (1 - pc));
}

/**
 * One line's marginals given incoming log-odds per cell (filled vs empty).
 * Writes P(filled) per cell into `out`; answers false when the line is
 * infeasible under the incoming messages.
 */
function lineMarginals(f: LineFactor, logOdds: Float64Array, out: Float64Array): boolean {
  const n = f.n;
  const nS = f.nS;
  const trans = f.trans;
  const size = (n + 1) * nS;
  ensureBpScratch(n, size);
  const Fwd = bpFwd;
  const Bwd = bpBwd;
  Fwd.fill(0, 0, size);
  Bwd.fill(0, 0, size);
  for (let i = 0; i < n; i++) {
    const lo = logOdds[i];
    bpW[i] = Math.exp(Math.max(-30, Math.min(30, lo)));
  }
  // Forward pass, normalised per step.
  Fwd[0] = 1;
  for (let i = 0; i < n; i++) {
    const base = i * nS;
    const nbase = (i + 1) * nS;
    const w1 = bpW[i];
    let mx = 0;
    for (let s = 0; s < nS; s++) {
      const fv = Fwd[base + s];
      if (fv === 0) continue;
      const t0 = trans[s * 2];
      if (t0 >= 0) {
        Fwd[nbase + t0] += fv;
        if (fv > mx) mx = fv;
      }
      const t1 = trans[s * 2 + 1];
      if (t1 >= 0) {
        const nv = fv * w1;
        Fwd[nbase + t1] += nv;
        if (nv > mx) mx = nv;
      }
    }
    if (mx === 0) return false;
    for (let s = 0; s < nS; s++) Fwd[nbase + s] /= mx;
  }
  // Backward pass, normalised per step.
  Bwd[n * nS + f.endA] = 1;
  if (f.endB >= 0) Bwd[n * nS + f.endB] = 1;
  for (let i = n - 1; i >= 0; i--) {
    const base = i * nS;
    const nbase = (i + 1) * nS;
    const w1 = bpW[i];
    let mx = 0;
    for (let s = 0; s < nS; s++) {
      let tot = 0;
      const t0 = trans[s * 2];
      if (t0 >= 0) tot += Bwd[nbase + t0];
      const t1 = trans[s * 2 + 1];
      if (t1 >= 0) tot += w1 * Bwd[nbase + t1];
      Bwd[base + s] = tot;
      if (tot > mx) mx = tot;
    }
    if (mx === 0) return false;
    for (let s = 0; s < nS; s++) Bwd[base + s] /= mx;
  }
  // Marginals.
  for (let i = 0; i < n; i++) {
    const w1 = bpW[i];
    let m0 = 0;
    let m1 = 0;
    for (let s = 0; s < nS; s++) {
      const fv = Fwd[i * nS + s];
      if (fv === 0) continue;
      const t0 = trans[s * 2];
      if (t0 >= 0) m0 += fv * Bwd[(i + 1) * nS + t0];
      const t1 = trans[s * 2 + 1];
      if (t1 >= 0) m1 += fv * w1 * Bwd[(i + 1) * nS + t1];
    }
    const tot = m0 + m1;
    if (tot === 0) return false;
    out[i] = m1 / tot;
  }
  return true;
}

/**
 * Loopy belief propagation on the puzzle. Returns the log-odds belief per
 * cell (row-major), or null when a line turns out infeasible. Damped
 * (0.5) extrinsic messages; stops when the largest message change falls
 * under 0.05 or after 30 rounds.
 */
function bpBeliefs(p: Puzzle): Float64Array | null {
  const W = p.width;
  const H = p.height;
  const rowFactors = p.rows.map((clue) => makeLineFactor(clue, W));
  const colFactors = p.cols.map((clue) => makeLineFactor(clue, H));
  const rowMsg = new Float64Array(W * H);
  const colMsg = new Float64Array(W * H);
  const tmp = new Float64Array(Math.max(W, H));
  const marg = new Float64Array(Math.max(W, H));
  const DAMP = 0.3;
  for (let it = 0; it < 120; it++) {
    let maxChange = 0;
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) tmp[x] = colMsg[y * W + x];
      if (!lineMarginals(rowFactors[y], tmp, marg)) return null;
      for (let x = 0; x < W; x++) {
        const extrinsic = logit(marg[x]) - colMsg[y * W + x];
        const nv = DAMP * rowMsg[y * W + x] + (1 - DAMP) * extrinsic;
        const ch = Math.abs(nv - rowMsg[y * W + x]);
        if (ch > maxChange) maxChange = ch;
        rowMsg[y * W + x] = nv;
      }
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) tmp[y] = rowMsg[y * W + x];
      if (!lineMarginals(colFactors[x], tmp, marg)) return null;
      for (let y = 0; y < H; y++) {
        const extrinsic = logit(marg[y]) - rowMsg[y * W + x];
        const nv = DAMP * colMsg[y * W + x] + (1 - DAMP) * extrinsic;
        const ch = Math.abs(nv - colMsg[y * W + x]);
        if (ch > maxChange) maxChange = ch;
        colMsg[y * W + x] = nv;
      }
    }
    if (maxChange < 0.02) break;
  }
  const lo = new Float64Array(W * H);
  for (let i = 0; i < W * H; i++) lo[i] = rowMsg[i] + colMsg[i];
  return lo;
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l: string): number[] => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return {
    width,
    height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

/** Work budget for one puzzle, by size (line solves). Kept low: a correct
 * residual solves in far less, and a wrong fixed set must fail cheaply. */
function budgetFor(p: Puzzle): number {
  const cells = p.width * p.height;
  if (cells <= 700) return 20000;
  if (cells <= 1300) return 40000;
  if (cells <= 2200) return 60000;
  return 100000;
}

function gridText(p: Puzzle, grid: Int8Array): string {
  const W = p.width;
  const lines: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let s = '';
    for (let x = 0; x < W; x++) s += grid[y * W + x] === FILLED ? '#' : '.';
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}

/** Whether one row of a complete grid satisfies its clue. */
function rowOk(p: Puzzle, grid: Int8Array, y: number): boolean {
  return sameClue(lineClue(grid.subarray(y * p.width, (y + 1) * p.width)), p.rows[y]);
}

/** Whether one column of a complete grid satisfies its clue. */
function colOk(p: Puzzle, grid: Int8Array, x: number): boolean {
  const col = new Int8Array(p.height);
  for (let y = 0; y < p.height; y++) col[y] = grid[y * p.width + x];
  return sameClue(lineClue(col), p.cols[x]);
}

/** Solve one puzzle: belief propagation first, then exact search. */
function solvePuzzle(puzzle: Puzzle, id: string): Int8Array {
  // The puzzle's budget is its size budget, capped by what the global
  // cap still leaves for the rest of the set.
  const budget = Math.max(0, Math.min(budgetFor(puzzle), GLOBAL_WORK_CAP - work));
  const startWork = work;
  const t0 = Date.now();
  let solved = false;
  let method = 'best-effort';
  let final: Int8Array | null = null;
  // 1. Belief propagation.
  const lo = bpBeliefs(puzzle);
  bpGuide = lo;
  if (lo !== null) {
    // 1a. Rounding the beliefs solves many puzzles outright.
    const rounded = new Int8Array(puzzle.width * puzzle.height);
    for (let i = 0; i < rounded.length; i++) rounded[i] = lo[i] >= 0 ? FILLED : EMPTY;
    if (verify(puzzle, rounded)) {
      final = rounded;
      solved = true;
      method = 'bp-round';
    } else {
      // 1b. The rounded grid is nearly right: its violated lines mark
      // where it can be wrong. Fix every cell outside a violated line
      // and let exact propagation (then search) settle the rest. If
      // that fixing contradicts, retry fixing only confident cells
      // outside violated lines — a wrong confident cell is rarer there.
      const W = puzzle.width;
      const H = puzzle.height;
      const badR = new Uint8Array(H);
      const badC = new Uint8Array(W);
      for (let y = 0; y < H; y++) badR[y] = rowOk(puzzle, rounded, y) ? 0 : 1;
      for (let x = 0; x < W; x++) badC[x] = colOk(puzzle, rounded, x) ? 0 : 1;
      const attempts: { threshold: number; frac: number; label: string }[] = [
        { threshold: 0, frac: 0.4, label: 'bp-lines' },
        { threshold: 8, frac: 0.7, label: 'bp-lines8' },
      ];
      for (const att of attempts) {
        if (solved) break;
        const grid = new Int8Array(W * H);
        for (let y = 0; y < H; y++) {
          for (let x = 0; x < W; x++) {
            const i = y * W + x;
            grid[i] = (badR[y] || badC[x] || Math.abs(lo[i]) <= att.threshold) ? UNKNOWN : rounded[i];
          }
        }
        const st = propagate(puzzle, grid, Number.POSITIVE_INFINITY);
        if (st === 'solved') {
          final = grid;
          solved = true;
          method = att.label;
          break;
        }
        if (st === 'contradiction') continue;
        if (dfs(puzzle, grid, startWork + Math.floor(budget * att.frac)) && verify(puzzle, grid)) {
          final = grid;
          solved = true;
          method = att.label + '-dfs';
          break;
        }
      }
    }
  }
  // 2. Exact search with the full budget: guided by the BP beliefs when
  // there are any (a wrong belief then only costs search time), unguided
  // when BP gave none.
  if (!solved) {
    const grid = new Int8Array(puzzle.width * puzzle.height);
    if (dfs(puzzle, grid, startWork + budget) && verify(puzzle, grid)) {
      final = grid;
      solved = true;
      method = lo !== null ? 'bp-guided-dfs' : 'dfs';
    }
  }
  if (final === null) {
    const base = new Int8Array(puzzle.width * puzzle.height);
    propagate(puzzle, base, Number.POSITIVE_INFINITY);
    final = bestEffort(puzzle, base);
  }
  if (process.env.MAKEFUN_DEBUG !== undefined) {
    // eslint-disable-next-line no-console
    console.error(
      `${id} ${puzzle.width}x${puzzle.height} solved=${solved} method=${method} work=${work - startWork} nodes=${dbgNodes} probes=${dbgProbes} probeRounds=${dbgProbeRounds} ms=${Date.now() - t0}`,
    );
    dbgNodes = 0;
    dbgProbes = 0;
    dbgProbeRounds = 0;
  }
  return final;
}

function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(inputDir).sort();
  for (const id of ids) {
    const puzzle = parsePuzzle(readFileSync(join(inputDir, id, 'puzzle.txt'), 'utf8'));
    const final = solvePuzzle(puzzle, id);
    mkdirSync(join(outputDir, id), { recursive: true });
    writeFileSync(join(outputDir, id, 'solution.txt'), gridText(puzzle, final));
  }
}

main();
