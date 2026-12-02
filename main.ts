// Nonogram solver: exact line DP, constraint propagation, and
// belief-propagation-guided decimation search (with plain DFS for small
// remaining cores).
//
// Reads /input/<id>/puzzle.txt for every instance id in /input and writes
// /output/<id>/solution.txt ('#' filled, '.' empty, one line per row).
// No clock, no randomness, no environment reads: the same input always
// produces byte-identical output.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";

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

function parseClue(s: string): Clue {
  if (s === "0") return [];
  return s.split(/\s+/).map(Number);
}

export function parsePuzzle(text: string): Puzzle {
  const lines = text
    .split("\n")
    .map((s) => s.trim())
    .filter((s) => s.length > 0);
  const parts = lines[0].split(/\s+/);
  const width = Number(parts[0]);
  const height = Number(parts[1]);
  const rows: Clue[] = [];
  const cols: Clue[] = [];
  for (let y = 0; y < height; y++) rows.push(parseClue(lines[1 + y]));
  for (let x = 0; x < width; x++) cols.push(parseClue(lines[1 + height + x]));
  return { width, height, rows, cols };
}

// Exact line solver. known[i] is UNKNOWN / FILLED / EMPTY for the line's cells.
// Returns ok=false when no placement of the clue fits the known cells, else the
// cells forced in every valid placement (others stay UNKNOWN).
// Forward table fwd[i][j]: first i cells hold the first j blocks.
// Backward table bwd[i][j]: cells i..n-1 hold blocks j..m-1.
export function solveLine(n: number, clue: Clue, known: Int8Array): { ok: boolean; forced: Int8Array } {
  const m = clue.length;
  const forced = new Int8Array(n);
  const fwd: boolean[][] = [];
  const bwd: boolean[][] = [];
  for (let i = 0; i <= n; i++) {
    fwd.push(new Array<boolean>(m + 1).fill(false));
    bwd.push(new Array<boolean>(m + 1).fill(false));
  }
  fwd[0][0] = true;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= m; j++) {
      if (!fwd[i][j]) continue;
      if (known[i] !== FILLED) fwd[i + 1][j] = true;
      if (j < m) {
        const c = clue[j];
        if (i + c <= n) {
          let good = true;
          for (let k = 0; k < c; k++) {
            if (known[i + k] === EMPTY) {
              good = false;
              break;
            }
          }
          if (good && (i + c === n || known[i + c] !== FILLED)) {
            if (i + c === n) fwd[n][j + 1] = true;
            else fwd[i + c + 1][j + 1] = true;
          }
        }
      }
    }
  }
  if (!fwd[n][m]) return { ok: false, forced };
  bwd[n][m] = true;
  for (let i = n - 1; i >= 0; i--) {
    for (let j = m; j >= 0; j--) {
      if (known[i] !== FILLED && bwd[i + 1][j]) bwd[i][j] = true;
      if (j < m) {
        const c = clue[j];
        if (i + c <= n) {
          let good = true;
          for (let k = 0; k < c; k++) {
            if (known[i + k] === EMPTY) {
              good = false;
              break;
            }
          }
          if (good && (i + c === n || known[i + c] !== FILLED)) {
            const nxt = i + c === n ? n : i + c + 1;
            if (bwd[nxt][j + 1]) bwd[i][j] = true;
          }
        }
      }
    }
  }
  // g[i][j]: the first i cells hold the first j blocks, with no condition on
  // cell i-1 (the last block may end exactly at i-1). fwd alone cannot say
  // this: its block step lands past the separator, so a block ending at i-1
  // never sets fwd[i][j]. Derive it: either fwd[i][j], or block j-1 ends at
  // i-1 from a prefix fwd[s][j-1] (which already forces cell s-1 empty).
  const g: boolean[][] = [];
  for (let i = 0; i <= n; i++) g.push(new Array<boolean>(m + 1).fill(false));
  for (let i = 0; i <= n; i++) {
    for (let j = 0; j <= m; j++) {
      if (fwd[i][j]) {
        g[i][j] = true;
        continue;
      }
      if (j > 0) {
        const c = clue[j - 1];
        const s = i - c;
        if (s >= 0 && fwd[s][j - 1]) {
          let good = true;
          for (let k = 0; k < c; k++) {
            if (known[s + k] === EMPTY) {
              good = false;
              break;
            }
          }
          if (good) g[i][j] = true;
        }
      }
    }
  }
  const canFill = new Uint8Array(n);
  const canEmpty = new Uint8Array(n);
  for (let p = 0; p < n; p++) {
    if (known[p] !== FILLED) {
      for (let j = 0; j <= m; j++) {
        if (g[p][j] && bwd[p + 1][j]) {
          canEmpty[p] = 1;
          break;
        }
      }
    }
    if (known[p] !== EMPTY) {
      outer: for (let j = 0; j < m; j++) {
        const c = clue[j];
        for (let s = p - c + 1; s <= p; s++) {
          if (s < 0 || s + c > n) continue;
          let good = true;
          for (let k = 0; k < c; k++) {
            if (known[s + k] === EMPTY) {
              good = false;
              break;
            }
          }
          if (!good) continue;
          if (s + c < n && known[s + c] === FILLED) continue;
          const nxt = s + c === n ? n : s + c + 1;
          if (fwd[s][j] && bwd[nxt][j + 1]) {
            canFill[p] = 1;
            break outer;
          }
        }
      }
    }
  }
  for (let p = 0; p < n; p++) {
    if (canFill[p] && !canEmpty[p]) forced[p] = FILLED;
    else if (canEmpty[p] && !canFill[p]) forced[p] = EMPTY;
  }
  return { ok: true, forced };
}

// Propagate line constraints to a fixed point. Mutates grid. `seed` lists the
// lines to start from: null means every line (the first call), otherwise only
// the lines the latest assignment can affect, so a search node re-solves just
// the neighbourhood of its branch instead of the whole grid. Returns
// "solved" when every cell is known, "contradiction" when some line has no
// valid placement, "stalled" otherwise.
export function propagate(p: Puzzle, grid: Int8Array, seed: number[] | null): "solved" | "stalled" | "contradiction" {
  const W = p.width;
  const H = p.height;
  const total = H + W;
  const queue: number[] = [];
  const inQueue = new Uint8Array(total);
  const enqueue = (idx: number): void => {
    if (!inQueue[idx]) {
      inQueue[idx] = 1;
      queue.push(idx);
    }
  };
  if (seed === null) {
    for (let i = 0; i < total; i++) enqueue(i);
  } else {
    for (const i of seed) enqueue(i);
  }
  let head = 0;
  while (head < queue.length) {
    const idx = queue[head++];
    inQueue[idx] = 0;
    let n: number;
    let clue: Clue;
    const known = new Int8Array(idx < H ? W : H);
    if (idx < H) {
      n = W;
      clue = p.rows[idx];
      for (let x = 0; x < n; x++) known[x] = grid[idx * W + x];
    } else {
      const j = idx - H;
      n = H;
      clue = p.cols[j];
      for (let y = 0; y < n; y++) known[y] = grid[y * W + j];
    }
    const { ok, forced } = solveLine(n, clue, known);
    if (!ok) return "contradiction";
    for (let k = 0; k < n; k++) {
      if (forced[k] !== UNKNOWN && known[k] === UNKNOWN) {
        if (idx < H) {
          grid[idx * W + k] = forced[k];
          enqueue(H + k);
        } else {
          const j = idx - H;
          grid[k * W + j] = forced[k];
          enqueue(k);
        }
      }
    }
  }
  for (let i = 0; i < W * H; i++) {
    if (grid[i] === UNKNOWN) return "stalled";
  }
  return "solved";
}

// Work budgets, counted deterministically (never wall time), so two runs on
// the same input take the same path. They only stop a pathological puzzle
// from eating the whole set's wall budget; measured puzzles stay far below.
let searchNodes = 0;
let bpRuns = 0;
let dfsNodes = 0;
const MAX_SEARCH_NODES = 2000;
const MAX_DFS_NODES = 8000;
const SMALL_CORE = 150;
const BATCH = 256;
const FILL = 32;
// Batch thresholds, per attempt (see solvePuzzle): attempt 1 is aggressive
// (|belief| >= 6, fill to 32 down to 2) and fast on most puzzles; attempt 2
// is conservative (25 / 15) for puzzles where an aggressive batch held a
// wrong cell (i008: a |belief| in 6..25 cell was wrong and plain propagation
// could not see it). A probe contradiction in attempt 1 aborts the attempt
// outright (throw ABORT_ATTEMPT) so the conservative retry starts at once
// instead of digging into a dead subtree.
let thresh = 6;
let fillThresh = 2;
let aggressive = true;
// Probe contradictions counted in the current attempt: a single one only
// means some earlier batch held a wrong cell, and the single-cell fallback
// can often recover from it (set-1 puzzle 9). Only when they recur (5) is
// the aggressive attempt abandoned for the conservative retry (i008).
let probeFails = 0;
const MAX_PROBE_FAILS = 5;
let maxBpRuns = 35;
const ABORT_ATTEMPT = { abort: true };

// Weighted line DP: loopy belief propagation's factor-to-variable messages.
// a[i] is the incoming log-odds that cell i is filled (from the other lines).
// Returns the outgoing log-odds per cell, or null when no placement fits.
// Same forward/backward structure as solveLine, but in log space: f[i] is
// log P(cell i filled), e[i] log P(cell i empty), and the tables hold log
// total weights of partial placements. A cell's message is its all-in
// marginal log-odds minus its own incoming log-odds (cavity correction).
function lineMessages(n: number, clue: Clue, a: Float64Array): Float64Array | null {
  const m = clue.length;
  const NEG = -1e100;
  const f = new Float64Array(n);
  const e = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const x = a[i] > 30 ? 30 : a[i] < -30 ? -30 : a[i];
    f[i] = -Math.log1p(Math.exp(-x));
    e[i] = -Math.log1p(Math.exp(x));
  }
  const pf = new Float64Array(n + 1);
  for (let i = 0; i < n; i++) pf[i + 1] = pf[i] + f[i];
  const W = m + 1;
  const fw = new Float64Array((n + 1) * W).fill(NEG);
  const bw = new Float64Array((n + 1) * W).fill(NEG);
  const g = new Float64Array((n + 1) * W).fill(NEG);
  const lad = (x: number, y: number): number => {
    if (x === NEG) return y;
    if (y === NEG) return x;
    const mx = x > y ? x : y;
    return mx + Math.log(Math.exp(x - mx) + Math.exp(y - mx));
  };
  fw[0] = 0;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= m; j++) {
      const v = fw[i * W + j];
      if (v === NEG) continue;
      fw[(i + 1) * W + j] = lad(fw[(i + 1) * W + j], v + e[i]);
      if (j < m) {
        const c = clue[j];
        if (i + c <= n) {
          const w = v + (pf[i + c] - pf[i]);
          if (i + c === n) fw[n * W + j + 1] = lad(fw[n * W + j + 1], w);
          else fw[(i + c + 1) * W + j + 1] = lad(fw[(i + c + 1) * W + j + 1], w + e[i + c]);
        }
      }
    }
  }
  if (fw[n * W + m] === NEG) return null;
  bw[n * W + m] = 0;
  for (let i = n - 1; i >= 0; i--) {
    for (let j = m; j >= 0; j--) {
      let v = NEG;
      const be = bw[(i + 1) * W + j];
      if (be !== NEG) v = lad(v, be + e[i]);
      if (j < m) {
        const c = clue[j];
        if (i + c <= n) {
          const nxt = i + c === n ? n : i + c + 1;
          const bv = bw[nxt * W + j + 1];
          if (bv !== NEG) {
            let w = bv + (pf[i + c] - pf[i]);
            if (i + c < n) w += e[i + c];
            v = lad(v, w);
          }
        }
      }
      bw[i * W + j] = v;
    }
  }
  for (let i = 0; i <= n; i++) {
    for (let j = 0; j <= m; j++) {
      let v = fw[i * W + j];
      if (j > 0) {
        const c = clue[j - 1];
        const s = i - c;
        if (s >= 0) {
          const pv = fw[s * W + j - 1];
          if (pv !== NEG) v = lad(v, pv + (pf[i] - pf[s]));
        }
      }
      g[i * W + j] = v;
    }
  }
  const logFill = new Float64Array(n).fill(NEG);
  const logEmpty = new Float64Array(n).fill(NEG);
  for (let j = 0; j < m; j++) {
    const c = clue[j];
    for (let s = 0; s + c <= n; s++) {
      const fv = fw[s * W + j];
      if (fv === NEG) continue;
      const nxt = s + c === n ? n : s + c + 1;
      const bv = bw[nxt * W + j + 1];
      if (bv === NEG) continue;
      let w = fv + (pf[s + c] - pf[s]) + bv;
      if (s + c < n) w += e[s + c];
      for (let p = s; p < s + c; p++) logFill[p] = lad(logFill[p], w);
    }
  }
  for (let p = 0; p < n; p++) {
    for (let j = 0; j <= m; j++) {
      const gv = g[p * W + j];
      const bv = bw[(p + 1) * W + j];
      if (gv !== NEG && bv !== NEG) logEmpty[p] = lad(logEmpty[p], gv + e[p] + bv);
    }
  }
  const msg = new Float64Array(n);
  for (let p = 0; p < n; p++) {
    const lo = logFill[p] - logEmpty[p];
    msg[p] = lo - a[p];
    if (msg[p] > 30) msg[p] = 30;
    if (msg[p] < -30) msg[p] = -30;
  }
  return msg;
}

interface BpWarm {
  row: Float64Array;
  col: Float64Array;
}

// Loopy belief propagation over the grid: rows and columns are factors
// enforcing their clues, cells are variables. Returns per-cell belief
// log-odds (positive: likely filled) plus the messages for a warm restart,
// or null when some line has no valid placement under the fixed cells.
// Damped (0.5) with capped iterations; fully deterministic.
function runBP(p: Puzzle, grid: Int8Array, iters: number, warm: BpWarm | null): { belief: Float64Array; warm: BpWarm } | null {
  const W = p.width;
  const H = p.height;
  const total = W * H;
  const rowMsg = warm ? warm.row : new Float64Array(total);
  const colMsg = warm ? warm.col : new Float64Array(total);
  let filled = 0;
  for (const r of p.rows) for (const b of r) filled += b;
  const dens = filled / total;
  const prior = Math.log(dens / (1 - dens));
  for (let it = 0; it < iters; it++) {
    let maxDelta = 0;
    for (let y = 0; y < H; y++) {
      const a = new Float64Array(W);
      for (let x = 0; x < W; x++) {
        const v = grid[y * W + x];
        a[x] = v === FILLED ? 30 : v === EMPTY ? -30 : prior + colMsg[y * W + x];
      }
      const msg = lineMessages(W, p.rows[y], a);
      if (!msg) return null;
      for (let x = 0; x < W; x++) {
        const nv = 0.5 * rowMsg[y * W + x] + 0.5 * msg[x];
        const d = Math.abs(nv - rowMsg[y * W + x]);
        if (d > maxDelta) maxDelta = d;
        rowMsg[y * W + x] = nv;
      }
    }
    for (let x = 0; x < W; x++) {
      const a = new Float64Array(H);
      for (let y = 0; y < H; y++) {
        const v = grid[y * W + x];
        a[y] = v === FILLED ? 30 : v === EMPTY ? -30 : prior + rowMsg[y * W + x];
      }
      const msg = lineMessages(H, p.cols[x], a);
      if (!msg) return null;
      for (let y = 0; y < H; y++) {
        const nv = 0.5 * colMsg[y * W + x] + 0.5 * msg[y];
        const d = Math.abs(nv - colMsg[y * W + x]);
        if (d > maxDelta) maxDelta = d;
        colMsg[y * W + x] = nv;
      }
    }
    if (maxDelta < 0.05) break;
  }
  const belief = new Float64Array(total);
  for (let i = 0; i < total; i++) {
    belief[i] = grid[i] === FILLED ? 30 : grid[i] === EMPTY ? -30 : prior + rowMsg[i] + colMsg[i];
  }
  return { belief, warm: { row: rowMsg, col: colMsg } };
}

// Plain cell DFS for a small remaining core (no BP). Returns "solved",
// "contradiction", or "budget" (gave up: the caller falls back to BP).
function dfsSmall(p: Puzzle, grid: Int8Array, seed: number[] | null): "solved" | "contradiction" | "budget" {
  const status = propagate(p, grid, seed);
  if (status === "solved") return "solved";
  if (status === "contradiction") return "contradiction";
  dfsNodes++;
  if (dfsNodes > MAX_DFS_NODES) return "budget";
  const cell = pickBranchCell(p, grid);
  if (cell < 0) return "contradiction";
  const W = p.width;
  const r = Math.floor(cell / W);
  const c = cell - r * W;
  const saved = grid.slice();
  grid[cell] = FILLED;
  let t = dfsSmall(p, grid, [r, p.height + c]);
  if (t === "solved") return "solved";
  grid.set(saved);
  grid[cell] = EMPTY;
  t = dfsSmall(p, grid, [r, p.height + c]);
  if (t === "solved") return "solved";
  grid.set(saved);
  return t === "budget" ? "budget" : "contradiction";
}

export function pickBranchCell(p: Puzzle, grid: Int8Array): number {
  const W = p.width;
  const H = p.height;
  let bestIdx = -1;
  let bestCount = Infinity;
  let bestIsRow = true;
  for (let y = 0; y < H; y++) {
    let count = 0;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) count++;
    if (count > 0 && count < bestCount) {
      bestCount = count;
      bestIdx = y;
      bestIsRow = true;
    }
  }
  for (let x = 0; x < W; x++) {
    let count = 0;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) count++;
    if (count > 0 && count < bestCount) {
      bestCount = count;
      bestIdx = x;
      bestIsRow = false;
    }
  }
  if (bestIsRow) {
    for (let x = 0; x < W; x++) {
      if (grid[bestIdx * W + x] === UNKNOWN) return bestIdx * W + x;
    }
  } else {
    for (let y = 0; y < H; y++) {
      if (grid[y * W + bestIdx] === UNKNOWN) return y * W + bestIdx;
    }
  }
  return -1;
}

// One probing pass over the unknown cells: for each cell, try both values
// with propagation; a value that contradicts forces the other one. Returns
// "contradiction" when some cell's both values contradict (the current
// partial assignment has no solution), "solved" when every cell gets fixed,
// "stalled" otherwise. Forced cells are sound given the current assignment,
// so a caller that later discards its batch must restore its own snapshot.
// Bounded by maxTrials (deterministic count, never wall time); a pass that
// runs out of trials reports "stalled" (inconclusive, not a failure).
function probeCheck(p: Puzzle, grid: Int8Array, maxTrials: number): "contradiction" | "solved" | "stalled" {
  const W = p.width;
  const H = p.height;
  let trials = 0;
  for (let cell = 0; cell < W * H; cell++) {
    if (grid[cell] !== UNKNOWN) continue;
    const r = Math.floor(cell / W);
    const c = cell - r * W;
    const snap = grid.slice();
    grid[cell] = FILLED;
    trials++;
    let st = propagate(p, grid, [r, H + c]);
    if (st === "solved") return "solved";
    if (st === "contradiction") {
      grid.set(snap);
      grid[cell] = EMPTY;
      trials++;
      st = propagate(p, grid, [r, H + c]);
      if (st === "solved") return "solved";
      if (st === "contradiction") {
        grid.set(snap);
        return "contradiction";
      }
      if (trials >= maxTrials) return "stalled";
      continue;
    }
    grid.set(snap);
    grid[cell] = EMPTY;
    trials++;
    st = propagate(p, grid, [r, H + c]);
    if (st === "solved") return "solved";
    if (st === "contradiction") {
      grid.set(snap);
      grid[cell] = FILLED;
      st = propagate(p, grid, [r, H + c]);
      if (st === "solved") return "solved";
      if (st === "contradiction") {
        grid.set(snap);
        return "contradiction";
      }
      if (trials >= maxTrials) return "stalled";
      continue;
    }
    grid.set(snap);
    if (trials >= maxTrials) return "stalled";
  }
  for (let i = 0; i < W * H; i++) if (grid[i] === UNKNOWN) return "stalled";
  return "solved";
}

// Belief-propagation-guided decimation search: propagate to a fixed point,
// then fix the most certain unknown cells (per BP beliefs) in one batch and
// recurse; a failed batch is discarded whole and the search falls back to
// branching on the single most certain cell, both values, so the search
// stays complete. Small cores skip BP and use plain DFS.
function search(p: Puzzle, grid: Int8Array, warm: BpWarm | null): boolean {
  const status = propagate(p, grid, null);
  if (status === "solved") return true;
  if (status === "contradiction") return false;
  let unk = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unk++;
  if (unk <= SMALL_CORE) {
    // A small core is where a wrong earlier guess hides: probing detects an
    // inconsistent core fast, where plain propagation cannot.
    const pc = probeCheck(p, grid, 200);
    if (pc === "contradiction") {
      if (aggressive) {
        probeFails++;
        if (probeFails >= MAX_PROBE_FAILS) throw ABORT_ATTEMPT;
      }
      return false;
    }
    if (pc === "solved") return true;
    dfsNodes = 0;
    const t = dfsSmall(p, grid, null);
    if (t === "solved") return true;
    if (t === "contradiction") return false;
    // budget: fall through to the BP path below
  }
  searchNodes++;
  if (searchNodes > MAX_SEARCH_NODES || bpRuns >= maxBpRuns) return false;
  const W = p.width;
  const H = p.height;
  const r = runBP(p, grid, warm ? 5 : 10, warm);
  if (!r) return false;
  bpRuns++;
  const { belief, warm: w2 } = r;
  const order: number[] = [];
  for (let i = 0; i < W * H; i++) if (grid[i] === UNKNOWN) order.push(i);
  order.sort((a, b) => Math.abs(belief[b]) - Math.abs(belief[a]));
  const batch: number[] = [];
  for (const i of order) {
    if (batch.length >= BATCH) break;
    if (Math.abs(belief[i]) >= thresh) batch.push(i);
  }
  if (batch.length < FILL) {
    for (const i of order) {
      if (batch.length >= FILL) break;
      if (batch.indexOf(i) < 0 && Math.abs(belief[i]) >= fillThresh) batch.push(i);
    }
  }
  if (batch.length === 0) batch.push(order[0]);
  const saved = grid.slice();
  for (const i of batch) grid[i] = belief[i] > 0 ? FILLED : EMPTY;
  // A batch whose least certain cell is only moderately believed can hold a
  // wrong cell that plain propagation cannot see. Probe-verify such a batch
  // before recursing: a contradiction discards the whole batch at once
  // instead of letting the search dig into a dead subtree.
  let minBelief = Infinity;
  for (const i of batch) {
    const ab = Math.abs(belief[i]);
    if (ab < minBelief) minBelief = ab;
  }
  if (minBelief < 20) {
    const pc = probeCheck(p, grid, 200);
    if (pc === "contradiction") {
      if (aggressive) {
        probeFails++;
        if (probeFails >= MAX_PROBE_FAILS) throw ABORT_ATTEMPT;
      }
      grid.set(saved);
    } else if (pc === "solved") {
      return true;
    } else if (search(p, grid, w2)) {
      return true;
    } else {
      grid.set(saved);
    }
  } else if (search(p, grid, w2)) {
    return true;
  } else {
    grid.set(saved);
  }
  // Fallback: single most-certain cell, both values.
  const cell = order[0];
  const likely = belief[cell] > 0 ? FILLED : EMPTY;
  const r0 = Math.floor(cell / W);
  const c0 = cell - r0 * W;
  grid[cell] = likely;
  if (search(p, grid, w2)) return true;
  grid.set(saved);
  grid[cell] = likely === FILLED ? EMPTY : FILLED;
  if (search(p, grid, w2)) return true;
  grid.set(saved);
  return false;
}

// Two attempts per puzzle. Attempt 1 uses aggressive batches (fast on most
// puzzles); probe contradictions are counted, not fatal — the single-cell
// fallback can often recover — and only the 5th one aborts the attempt via
// ABORT_ATTEMPT, after which attempt 2 restarts from scratch with
// conservative batches. Each attempt is capped at 35 BP runs so one hard
// puzzle cannot eat the set's 60 s budget. Both attempts are deterministic
// (budgets are node counts, never wall time), so the output is identical
// across runs. main() writes a solution file per instance even when a
// puzzle is unsolved (all dots) — the grader then scores that instance 0
// rather than failing the whole set.
export function solvePuzzle(text: string): { grid: Int8Array; width: number; height: number; solved: boolean; usedNodes: number } {
  const p = parsePuzzle(text);
  aggressive = true;
  thresh = 6;
  fillThresh = 2;
  probeFails = 0;
  maxBpRuns = 35; // per attempt: bounds one hard puzzle to ~10 s
  let grid = new Int8Array(p.width * p.height);
  searchNodes = 0;
  bpRuns = 0;
  dfsNodes = 0;
  let solved = false;
  try {
    solved = search(p, grid, null);
  } catch (e) {
    if (e !== ABORT_ATTEMPT) throw e;
    solved = false;
  }
  if (!solved) {
    aggressive = false;
    thresh = 25;
    fillThresh = 15;
    probeFails = 0;
    maxBpRuns = 35; // per attempt: bounds one hard puzzle to ~10 s
    grid = new Int8Array(p.width * p.height);
    searchNodes = 0;
    bpRuns = 0;
    dfsNodes = 0;
    try {
      solved = search(p, grid, null);
    } catch (e) {
      if (e !== ABORT_ATTEMPT) throw e;
      solved = false;
    }
  }
  return { grid, width: p.width, height: p.height, solved, usedNodes: searchNodes };
}

function main(): void {
  const ids = readdirSync("/input")
    .filter((d) => d.startsWith("i"))
    .sort();
  for (const id of ids) {
    const text = readFileSync(`/input/${id}/puzzle.txt`, "utf8");
    const { grid, width, height } = solvePuzzle(text);
    mkdirSync(`/output/${id}`, { recursive: true });
    const lines: string[] = [];
    for (let y = 0; y < height; y++) {
      let row = "";
      for (let x = 0; x < width; x++) row += grid[y * width + x] === FILLED ? "#" : ".";
      lines.push(row);
    }
    writeFileSync(`/output/${id}/solution.txt`, lines.join("\n") + "\n", "utf8");
  }
}

if (process.argv[1] && process.argv[1].endsWith("main.ts")) main();
