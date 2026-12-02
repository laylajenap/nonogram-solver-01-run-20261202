// Nonogram solver — original implementation, written for make.fun
// nonogram-solver-01-run-20261202.
//
// Method: exact line solving by forward/backward dynamic programming over
// block placements (a cell is forced when every consistent placement agrees
// on it), iterated to a fixed point over rows and columns; full probing at
// the root (try each unknown cell both ways, keep what both trials agree on
// or what a contradiction rules out); then deterministic depth-first search
// that branches over all placements of the most constrained line when its
// domain is small, and otherwise over a single cell of the line with the
// fewest unknown cells. Search is cut off by counted work (dynamic
// programming steps), never by the wall clock, so two runs agree byte for
// byte. Node 22 erasable TypeScript only; no dependencies, no network.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

const SOLVED = 0;
const STUCK = 1;
const CONTRADICTION = 2;
const OVER = 3;

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.split(' ').map(Number);
  const clue = (l: string): number[] => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height!).map(clue);
  const cols = lines.slice(1 + height!, 1 + height! + width!).map(clue);
  return { width: width!, height: height!, rows, cols };
}

/** Counted work for one instance: dynamic-programming steps and placements. */
interface Work {
  units: number;
  budget: number;
}

function over(w: Work): boolean {
  return w.units > w.budget;
}

// Scratch buffers reused by the hot line routines (a line is at most 70
// cells, at most ~35 blocks). solveLine / countPlacements never hold their
// tables across a call, so one shared set is safe; forEachPlacement keeps
// its tables across its callback and allocates its own set per call.
const SCRATCH = {
  prefF: new Int32Array(128),
  prefE: new Int32Array(128),
  fwd: new Uint8Array(8192),
  bwd: new Uint8Array(8192),
  canEmpty: new Uint8Array(128),
  fillMark: new Int32Array(128),
  ways: new Float64Array(8192),
  rowBuf: new Int8Array(128),
  rowOut: new Int8Array(128),
  colBuf: new Int8Array(128),
  colOut: new Int8Array(128),
};

// ---------------------------------------------------------------------------
// One line: forward/backward placement tables.
//
// fwd[j * (L + 1) + i] = 1 when blocks 0..j-1 fit inside cells [0, i).
// bwd[j * (L + 2) + i] = 1 when blocks j..k-1 fit inside cells [i, L).
// A cell can be empty when some split of the blocks leaves it uncovered;
// a block can sit at a start when the blocks before it fit to its left and
// the blocks after it fit to its right. Both tables are built from prefix
// counts of known filled / known empty cells, so every test is O(1).
// ---------------------------------------------------------------------------

/**
 * Fill the forward/backward placement tables for one line into the given
 * buffers (sized (k+1)*(L+1) / (k+1)*(L+2) / L+1). True when at least one
 * placement fits. See the section comment for what the tables mean.
 */
function lineTables(
  line: Int8Array,
  clue: number[],
  fwd: Uint8Array,
  bwd: Uint8Array,
  prefF: Int32Array,
  prefE: Int32Array,
): boolean {
  const L = line.length;
  const k = clue.length;
  prefF[0] = 0;
  prefE[0] = 0;
  for (let i = 0; i < L; i++) {
    prefF[i + 1] = prefF[i] + (line[i] === FILLED ? 1 : 0);
    prefE[i + 1] = prefE[i] + (line[i] === EMPTY ? 1 : 0);
  }
  const hasF = (a: number, b: number): boolean => prefF[b] - prefF[a] > 0;
  const hasE = (a: number, b: number): boolean => prefE[b] - prefE[a] > 0;

  const W = L + 1;
  for (let i = 0; i <= L; i++) fwd[i] = hasF(0, i) ? 0 : 1;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    // Boundary: j blocks never fit in zero cells. (The buffers are reused
    // across calls, so a stale 1 here would poison the whole table.)
    fwd[j * W] = 0;
    for (let i = 1; i <= L; i++) {
      let ok = 0;
      if (fwd[j * W + i - 1] === 1 && line[i - 1] !== FILLED) ok = 1;
      const s = i - len;
      if (ok === 0 && s >= 0 && !hasE(s, i)) {
        if (j === 1) ok = fwd[s];
        else ok = s >= 1 && line[s - 1] !== FILLED && fwd[(j - 1) * W + s - 1] === 1 ? 1 : 0;
      }
      fwd[j * W + i] = ok;
    }
  }
  if (fwd[k * W + L] !== 1) return false;

  const W2 = L + 2;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = hasF(i, L) ? 0 : 1;
  // The tail check can ask about position L + 1 (a block ending exactly
  // at L): the empty range past the line holds no filled cell.
  bwd[k * W2 + L + 1] = 1;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    // Boundary: blocks j..k-1 never fit in the empty range past the line.
    bwd[j * W2 + L] = 0;
    for (let i = L - 1; i >= 0; i--) {
      let ok = 0;
      if (line[i] !== FILLED && bwd[j * W2 + i + 1] === 1) ok = 1;
      const e = i + len;
      if (ok === 0 && e <= L && !hasE(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e];
        else ok = e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1 ? 1 : 0;
      }
      bwd[j * W2 + i] = ok;
    }
  }
  return true;
}

/**
 * Solve one line exactly: write into `out` every cell all consistent
 * placements agree on, keep the rest unknown. False when no placement fits.
 */
function solveLine(line: Int8Array, clue: number[], out: Int8Array, w: Work): boolean {
  const L = line.length;
  const k = clue.length;
  w.units += (k + 1) * (L + 1);
  const { fwd, bwd, prefF, prefE, canEmpty, fillMark } = SCRATCH;
  if (!lineTables(line, clue, fwd, bwd, prefF, prefE)) return false;
  const W = L + 1;
  const W2 = L + 2;

  for (let c = 0; c < L; c++) canEmpty[c] = 0;
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W + c] === 1 && bwd[j * W2 + c + 1] === 1) {
        canEmpty[c] = 1;
        break;
      }
    }
  }
  for (let c = 0; c <= L; c++) fillMark[c] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let s = 0; s + len <= L; s++) {
      // A block can start at s when its span holds no known empty cell,
      // the blocks before it fit to its left and the ones after it to its right.
      if (prefE[s + len] - prefE[s] > 0) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W + s - 1] === 1;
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
    const mustFill = run > 0;
    const mayEmpty = canEmpty[c] === 1;
    if (!mustFill && !mayEmpty) return false;
    if (line[c] !== UNKNOWN) {
      out[c] = line[c];
      continue;
    }
    out[c] = mustFill && mayEmpty ? UNKNOWN : mustFill ? FILLED : EMPTY;
  }
  return true;
}

/** How many consistent placements a line has, saturating at `cap`. */
function countPlacements(line: Int8Array, clue: number[], cap: number, w: Work): number {
  const L = line.length;
  const k = clue.length;
  w.units += (k + 1) * (L + 1);
  const { prefF, prefE, ways } = SCRATCH;
  prefF[0] = 0;
  prefE[0] = 0;
  for (let i = 0; i < L; i++) {
    prefF[i + 1] = prefF[i] + (line[i] === FILLED ? 1 : 0);
    prefE[i + 1] = prefE[i] + (line[i] === EMPTY ? 1 : 0);
  }
  const hasF = (a: number, b: number): boolean => prefF[b] - prefF[a] > 0;
  const hasE = (a: number, b: number): boolean => prefE[b] - prefE[a] > 0;
  const W = L + 1;
  for (let i = 0; i <= L; i++) ways[i] = hasF(0, i) ? 0 : 1;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    // Boundary: j blocks never fit in zero cells (reused buffer).
    ways[j * W] = 0;
    for (let i = 1; i <= L; i++) {
      let n = 0;
      if (ways[j * W + i - 1] > 0 && line[i - 1] !== FILLED) n += ways[j * W + i - 1];
      const s = i - len;
      if (s >= 0 && !hasE(s, i)) {
        if (j === 1) n += ways[s];
        else if (s >= 1 && line[s - 1] !== FILLED) n += ways[(j - 1) * W + s - 1];
      }
      ways[j * W + i] = n >= cap ? cap : n;
    }
  }
  return ways[k * W + L];
}

/**
 * Call `cb` with every consistent placement of the line (a full line of
 * FILLED/EMPTY), in start order, until `cb` returns true. Placements are
 * generated lazily from the forward/backward tables, so no placement list
 * is ever materialised.
 */
function forEachPlacement(
  line: Int8Array,
  clue: number[],
  cb: (placed: Int8Array) => boolean,
  w: Work,
): void {
  const L = line.length;
  const k = clue.length;
  w.units += (k + 1) * (L + 1);
  // This call keeps its tables across the callback, so it uses its own
  // buffers (a nested search must not clobber them).
  const fwd = new Uint8Array((k + 1) * (L + 1));
  const bwd = new Uint8Array((k + 1) * (L + 2));
  const prefF = new Int32Array(L + 1);
  const prefE = new Int32Array(L + 1);
  if (!lineTables(line, clue, fwd, bwd, prefF, prefE)) return;
  const W = L + 1;
  const W2 = L + 2;
  const hasE = (a: number, b: number): boolean => prefE[b] - prefE[a] > 0;

  const placed = new Int8Array(L).fill(EMPTY);
  let stopped = false;
  const place = (j: number, minStart: number): void => {
    if (stopped) return;
    if (j === k) {
      // Tail after the last block must hold no filled cell.
      if (bwd[k * W2 + minStart] !== 1) return;
      w.units += L;
      if (cb(placed)) stopped = true;
      return;
    }
    const len = clue[j]!;
    // Blocks after this one need at least their lengths plus separators.
    let rest = 0;
    for (let q = j + 1; q < k; q++) rest += clue[q]! + 1;
    const maxStart = L - len - rest;
    for (let s = minStart; s <= maxStart; s++) {
      if (hasE(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      for (let c = s; c < e; c++) placed[c] = FILLED;
      place(j + 1, e + 1);
      for (let c = s; c < e; c++) placed[c] = EMPTY;
      if (stopped) return;
    }
  };
  place(0, 0);
}

// ---------------------------------------------------------------------------
// Propagation over the whole grid.
// ---------------------------------------------------------------------------

function verifyGrid(puz: Puzzle, grid: Int8Array): boolean {
  const { width: W, height: H } = puz;
  const lineClue = (cells: Int8Array): number[] => {
    const out: number[] = [];
    let run = 0;
    for (const c of cells) {
      if (c === FILLED) run++;
      else if (run > 0) {
        out.push(run);
        run = 0;
      }
    }
    if (run > 0) out.push(run);
    return out;
  };
  const same = (a: number[], b: number[]): boolean => a.length === b.length && a.every((v, i) => v === b[i]);
  const row = new Int8Array(W);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) row[x] = grid[y * W + x];
    if (!same(lineClue(row), puz.rows[y]!)) return false;
  }
  const col = new Int8Array(H);
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) col[y] = grid[y * W + x];
    if (!same(lineClue(col), puz.cols[x]!)) return false;
  }
  return true;
}

function countUnknown(grid: Int8Array): number {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
  return n;
}

/**
 * Line solving to a fixed point. Only lines flagged dirty are solved; a
 * solved line marks the crossing lines dirty. Returns SOLVED, STUCK,
 * CONTRADICTION or OVER (work budget spent).
 */
function propagate(
  puz: Puzzle,
  grid: Int8Array,
  w: Work,
  rowDirty: Uint8Array,
  colDirty: Uint8Array,
): number {
  const { width: W, height: H } = puz;
  const { rowBuf, rowOut, colBuf, colOut } = SCRATCH;
  // The shared buffers are oversized: solveLine reads line.length, so it
  // must see views of exactly the line's length, never the whole buffer.
  const row = rowBuf.subarray(0, W);
  const rowSolved = rowOut.subarray(0, W);
  const col = colBuf.subarray(0, H);
  const colSolved = colOut.subarray(0, H);
  for (let more = true; more; ) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (rowDirty[y] === 0) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        row[x] = grid[y * W + x];
        if (row[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (over(w)) return OVER;
      if (!solveLine(row, puz.rows[y]!, rowSolved, w)) return CONTRADICTION;
      for (let x = 0; x < W; x++) {
        if (rowSolved[x] !== row[x]) {
          grid[y * W + x] = rowSolved[x];
          colDirty[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (colDirty[x] === 0) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        col[y] = grid[y * W + x];
        if (col[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (over(w)) return OVER;
      if (!solveLine(col, puz.cols[x]!, colSolved, w)) return CONTRADICTION;
      for (let y = 0; y < H; y++) {
        if (colSolved[y] !== col[y]) {
          grid[y * W + x] = colSolved[y];
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  if (countUnknown(grid) === 0) return verifyGrid(puz, grid) ? SOLVED : CONTRADICTION;
  return STUCK;
}

function allDirty(puz: Puzzle): [Uint8Array, Uint8Array] {
  return [new Uint8Array(puz.height).fill(1), new Uint8Array(puz.width).fill(1)];
}

/** One trial: set one cell on a copy and propagate from its row/column. */
function trial(
  puz: Puzzle,
  grid: Int8Array,
  cell: number,
  value: number,
  w: Work,
): { grid: Int8Array; status: number } {
  const g = grid.slice();
  g[cell] = value;
  const { width: W, height: H } = puz;
  const rowDirty = new Uint8Array(H);
  const colDirty = new Uint8Array(W);
  rowDirty[(cell / W) | 0] = 1;
  colDirty[cell % W] = 1;
  const status = propagate(puz, g, w, rowDirty, colDirty);
  return { grid: g, status };
}

/**
 * Cheap settle for deeper search nodes: propagate, then trial only a spread
 * sample of the unknown cells (enough to find forced cells and the most
 * informative next branch cell). A full probe pass costs ~40M work units
 * on a 60-70 puzzle and the tree needs hundreds of nodes, so deep nodes
 * cannot afford it; sampling keeps them ~100x cheaper.
 */
const SAMPLE_TRIALS = 160;
function settleCheap(
  puz: Puzzle,
  grid: Int8Array,
  w: Work,
  rowDirty: Uint8Array,
  colDirty: Uint8Array,
  salt: number,
): { status: number; bestCell: number } {
  let status = propagate(puz, grid, w, rowDirty, colDirty);
  if (status !== STUCK) return { status, bestCell: -1 };
  let unknown = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unknown++;
  if (unknown === 0) return { status, bestCell: -1 };
  const stride = Math.max(1, Math.floor(unknown / SAMPLE_TRIALS));
  let bestCell = -1;
  let bestScore = -1;
  for (let cell = 0; cell < grid.length; cell++) {
    if (grid[cell] !== UNKNOWN) continue;
    // Spread sample by a deterministic hash of (cell, depth): a fixed
    // row-major stride would trial the same lattice at every node and
    // could systematically miss informative cells.
    const h = ((cell * 2654435761) ^ (salt * 40503)) >>> 0;
    if (h % stride !== 0) continue;
    if (over(w)) return { status: OVER, bestCell };
    const workBeforeA = w.units;
    const a = trial(puz, grid, cell, FILLED, w);
    const workA = w.units - workBeforeA;
    if (a.status === SOLVED) {
      grid.set(a.grid);
      return { status: SOLVED, bestCell: -1 };
    }
    const workBeforeB = w.units;
    const b = trial(puz, grid, cell, EMPTY, w);
    const workB = w.units - workBeforeB;
    if (b.status === SOLVED) {
      grid.set(b.grid);
      return { status: SOLVED, bestCell: -1 };
    }
    if (a.status === CONTRADICTION && b.status === CONTRADICTION) return { status: CONTRADICTION, bestCell: -1 };
    if (a.status === OVER || b.status === OVER) return { status: OVER, bestCell: -1 };
    const score = workA < workB ? workA : workB;
    if (score > bestScore) {
      bestScore = score;
      bestCell = cell;
    }
    if (a.status === CONTRADICTION) {
      grid.set(b.grid);
      const s = propagate(puz, grid, w, ...allDirty(puz));
      if (s !== STUCK) return { status: s, bestCell: -1 };
    } else if (b.status === CONTRADICTION) {
      grid.set(a.grid);
      const s = propagate(puz, grid, w, ...allDirty(puz));
      if (s !== STUCK) return { status: s, bestCell: -1 };
    }
  }
  return { status: STUCK, bestCell };
}

/**
 * Settle a node: propagate to a fixed point, then probe — every unknown
 * cell tried filled and empty, a value that contradicts ruled out, cells
 * both trials agree on kept — until a full pass moves nothing or the probe
 * work cap for this node is spent. Probing at every search node is what
 * keeps the tree small: one branch cell can cascade through the whole grid
 * once both of its values are weighed.
 */
function settle(
  puz: Puzzle,
  grid: Int8Array,
  w: Work,
  probeCap: number,
  rowDirty: Uint8Array,
  colDirty: Uint8Array,
): { status: number; bestCell: number } {
  let status = propagate(puz, grid, w, rowDirty, colDirty);
  if (status !== STUCK) return { status, bestCell: -1 };
  const startUnits = w.units;
  // Best branch cell seen while probing: the cell whose two trials both
  // propagate furthest (by counted work), i.e. the most informative
  // decision at this node. Probing already runs both trials for every
  // unknown cell, so this costs nothing extra.
  let bestCell = -1;
  let bestScore = -1;
  for (let moved = true; moved; ) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      if (w.units - startUnits > probeCap) return { status: STUCK, bestCell };
      const workBeforeA = w.units;
      const a = trial(puz, grid, cell, FILLED, w);
      const workA = w.units - workBeforeA;
      if (a.status === SOLVED) {
        grid.set(a.grid);
        return { status: SOLVED, bestCell: -1 };
      }
      const workBeforeB = w.units;
      const b = trial(puz, grid, cell, EMPTY, w);
      const workB = w.units - workBeforeB;
      if (b.status === SOLVED) {
        grid.set(b.grid);
        return { status: SOLVED, bestCell: -1 };
      }
      if (a.status === CONTRADICTION && b.status === CONTRADICTION) return { status: CONTRADICTION, bestCell: -1 };
      if (a.status === OVER || b.status === OVER) return { status: OVER, bestCell: -1 };
      const score = workA < workB ? workA : workB;
      if (score > bestScore) {
        bestScore = score;
        bestCell = cell;
      }
      let changed = false;
      if (a.status === CONTRADICTION) {
        grid.set(b.grid);
        changed = true;
      } else if (b.status === CONTRADICTION) {
        grid.set(a.grid);
        changed = true;
      } else {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
            grid[i] = a.grid[i];
            changed = true;
          }
        }
        if (changed) {
          const s = propagate(puz, grid, w, ...allDirty(puz));
          if (s !== STUCK) return { status: s, bestCell: -1 };
        }
      }
      if (changed) moved = true;
    }
  }
  return { status: STUCK, bestCell };
}

// ---------------------------------------------------------------------------
// Depth-first search.
// ---------------------------------------------------------------------------

/**
 * Pick the branching move at a stuck node. Returns either a line to branch
 * over (its placements, fewest first) or a single cell. The line with the
 * fewest consistent placements wins; a small domain is branched over whole,
 * a large one falls back to one cell of the line with the fewest unknowns.
 */
function pickBranch(
  puz: Puzzle,
  grid: Int8Array,
  w: Work,
): { line: 'row' | 'col'; index: number; placements: number } | { cell: number } {
  const { width: W, height: H } = puz;
  const rowBuf = new Int8Array(W);
  const colBuf = new Int8Array(H);
  let bestLine: 'row' | 'col' = 'row';
  let bestIndex = 0;
  let bestCount = Infinity;
  let fewestUnknownLine: 'row' | 'col' = 'row';
  let fewestUnknownIndex = 0;
  let fewestUnknown = Infinity;
  for (let y = 0; y < H; y++) {
    let unknown = 0;
    for (let x = 0; x < W; x++) {
      rowBuf[x] = grid[y * W + x];
      if (rowBuf[x] === UNKNOWN) unknown++;
    }
    if (unknown === 0) continue;
    if (unknown < fewestUnknown) {
      fewestUnknown = unknown;
      fewestUnknownLine = 'row';
      fewestUnknownIndex = y;
    }
    const n = countPlacements(rowBuf, puz.rows[y]!, 64, w);
    if (n > 1 && n < bestCount) {
      bestCount = n;
      bestLine = 'row';
      bestIndex = y;
    }
  }
  for (let x = 0; x < W; x++) {
    let unknown = 0;
    for (let y = 0; y < H; y++) {
      colBuf[y] = grid[y * W + x];
      if (colBuf[y] === UNKNOWN) unknown++;
    }
    if (unknown === 0) continue;
    if (unknown < fewestUnknown) {
      fewestUnknown = unknown;
      fewestUnknownLine = 'col';
      fewestUnknownIndex = x;
    }
    const n = countPlacements(colBuf, puz.cols[x]!, 64, w);
    if (n > 1 && n < bestCount) {
      bestCount = n;
      bestLine = 'col';
      bestIndex = x;
    }
  }
  if (bestCount <= 8) return { line: bestLine, index: bestIndex, placements: bestCount };
  // Single cell: first unknown cell of the line with the fewest unknowns.
  const { width: WW } = puz;
  if (fewestUnknownLine === 'row') {
    for (let x = 0; x < WW; x++) if (grid[fewestUnknownIndex * WW + x] === UNKNOWN) return { cell: fewestUnknownIndex * WW + x };
  } else {
    for (let y = 0; y < puz.height; y++) if (grid[y * WW + fewestUnknownIndex] === UNKNOWN) return { cell: y * WW + fewestUnknownIndex };
  }
  return { cell: -1 };
}

function search(
  puz: Puzzle,
  grid: Int8Array,
  w: Work,
  depth: number,
  rowDirty: Uint8Array,
  colDirty: Uint8Array,
  alreadySettled = false,
  hintCell = -1,
): number {
  // Deep nodes use the sampled settle: a full probe pass here costs ~40M
  // work units and the tree needs hundreds of nodes. The root already had
  // its full probe in solveInstance.
  const settled = alreadySettled
    ? { status: STUCK, bestCell: hintCell }
    : settleCheap(puz, grid, w, rowDirty, colDirty, depth);
  const status = settled.status;
  if (status !== STUCK) return status;
  if (over(w)) return OVER;
  const branch = pickBranch(puz, grid, w);
  if (over(w)) return OVER;
  const { width: W, height: H } = puz;
  if ('cell' in branch) {
    // Prefer the cell probing found most informative; fall back to the
    // fewest-unknown line's first cell when the hint is spent or missing.
    let cell = branch.cell;
    if (settled.bestCell >= 0 && grid[settled.bestCell] === UNKNOWN) cell = settled.bestCell;
    if (cell < 0) return STUCK;
    for (const value of [FILLED, EMPTY]) {
      const g = grid.slice();
      g[cell] = value;
      const rd = new Uint8Array(H);
      const cd = new Uint8Array(W);
      rd[(cell / W) | 0] = 1;
      cd[cell % W] = 1;
      const s = search(puz, g, w, depth + 1, rd, cd);
      if (s === SOLVED) {
        grid.set(g);
        return SOLVED;
      }
      if (s === OVER) return OVER;
    }
    return CONTRADICTION;
  }
  // Branch over every placement of the chosen line, in start order.
  const isRow = branch.line === 'row';
  const lineLen = isRow ? W : H;
  const line = new Int8Array(lineLen);
  for (let i = 0; i < lineLen; i++) line[i] = isRow ? grid[branch.index * W + i] : grid[i * W + branch.index];
  const clue = isRow ? puz.rows[branch.index]! : puz.cols[branch.index]!;
  let outcome = CONTRADICTION;
  forEachPlacement(line, clue, (placed) => {
    const g = grid.slice();
    for (let i = 0; i < lineLen; i++) {
      if (isRow) g[branch.index * W + i] = placed[i]!;
      else g[i * W + branch.index] = placed[i]!;
    }
    // Setting a whole line dirties every crossing line.
    const rd = new Uint8Array(H);
    const cd = new Uint8Array(W);
    if (isRow) cd.fill(1);
    else rd.fill(1);
    const s = search(puz, g, w, depth + 1, rd, cd);
    if (s === SOLVED) {
      grid.set(g);
      outcome = SOLVED;
      return true;
    }
    if (s === OVER) {
      outcome = OVER;
      return true;
    }
    return false;
  }, w);
  return outcome;
}

/** Solve one puzzle; the returned grid always has the puzzle's size. */
function solveInstance(puz: Puzzle): Int8Array {
  const cells = puz.width * puz.height;
  // Work budget scales with puzzle size: large puzzles get the most room,
  // and the cap is generous against the practice set's measured work.
  const budget = 40000 * cells + 20000000;
  const w: Work = { units: 0, budget };
  const grid = new Int8Array(cells);
  const probeCap = budget;
  const rootSettled = settle(puz, grid, w, probeCap, ...allDirty(puz));
  const rootStatus = rootSettled.status;
  if (rootStatus === SOLVED) return grid;
  if (rootStatus === STUCK) {
    const s = search(puz, grid, w, 0, ...allDirty(puz), true, rootSettled.bestCell);
    if (s === SOLVED) return grid;
  }
  // Budget spent or puzzle resisted: answer with what propagation settled
  // (unknown cells empty). Valid format, even when it scores nothing.
  return grid;
}

function gridText(puz: Puzzle, grid: Int8Array): string {
  const out: string[] = [];
  for (let y = 0; y < puz.height; y++) {
    let row = '';
    for (let x = 0; x < puz.width; x++) row += grid[y * puz.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

for (const id of readdirSync(INPUT).sort()) {
  const puz = parsePuzzle(readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8'));
  const grid = solveInstance(puz);
  mkdirSync(join(OUTPUT, id), { recursive: true });
  writeFileSync(join(OUTPUT, id, 'solution.txt'), gridText(puz, grid));
}
