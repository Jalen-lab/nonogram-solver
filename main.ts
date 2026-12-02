// Nonogram solver: exact line DP, constraint propagation, deterministic DFS.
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
function propagate(p: Puzzle, grid: Int8Array, seed: number[] | null): "solved" | "stalled" | "contradiction" {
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

// Deterministic node budget: counted in branch nodes, never in wall time, so
// two runs on the same input take the same path. Large enough that ordinary
// puzzles never touch it; it only stops a pathological puzzle from eating
// the whole set's wall budget.
let nodes = 0;
let nodeBudget = 0;

function pickBranchCell(p: Puzzle, grid: Int8Array): number {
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

function search(p: Puzzle, grid: Int8Array, seed: number[] | null): boolean {
  const status = propagate(p, grid, seed);
  if (status === "solved") return true;
  if (status === "contradiction") return false;
  nodes++;
  if (nodes > nodeBudget) return false;
  const cell = pickBranchCell(p, grid);
  if (cell < 0) return false;
  const W = p.width;
  const r = Math.floor(cell / W);
  const c = cell - r * W;
  const saved = grid.slice();
  grid[cell] = FILLED;
  if (search(p, grid, [r, p.height + c])) return true;
  grid.set(saved);
  grid[cell] = EMPTY;
  if (search(p, grid, [r, p.height + c])) return true;
  grid.set(saved);
  return false;
}

function budgetFor(p: Puzzle): number {
  const cells = p.width * p.height;
  // Generous per-puzzle budget, scaled with size; measured practice sets use
  // only a tiny fraction of this.
  return 20000 + cells * 40;
}

export function solvePuzzle(text: string): { grid: Int8Array; width: number; height: number; solved: boolean; usedNodes: number } {
  const p = parsePuzzle(text);
  const grid = new Int8Array(p.width * p.height);
  nodes = 0;
  nodeBudget = budgetFor(p);
  const solved = search(p, grid, null);
  return { grid, width: p.width, height: p.height, solved, usedNodes: nodes };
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
