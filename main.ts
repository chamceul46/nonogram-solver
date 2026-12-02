// Nonogram solver — entry for make.fun "Build the best nonogram solver".
//
// Reads every instance under the input directory (i001, i002, ...), each
// holding puzzle.txt: "W H", then H row-clue lines, then W column-clue
// lines (space-separated block lengths; an empty line or "0" is no blocks).
// Writes /output/<id>/solution.txt: H lines of W cells, '#' filled, '.'
// empty — any grid that satisfies every clue scores, planted or not.
//
// Method: exact line deduction by forward/backward dynamic programming
// over block placements (for each cell, whether some consistent placement
// fills it and whether some leaves it empty), line solving to a fixed
// point, then full probing — every unknown cell is tried both ways on a
// copy; a value whose line solving contradicts is ruled out, and the
// cells both trials settle the same way are forced — and finally
// depth-first search with probing at every node, branching on the first
// unknown cell of the line with the fewest unknowns left. Work is counted
// in line solves and the search is bounded by those counters, never by
// the clock, and nothing is random: two executions answer byte for byte
// the same.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0, FILLED = 1, EMPTY = 2;

// ---------- one line, solved exactly ----------
// A line object caches the clue and the DP scratch for its length.
// solveLine writes into `out` every cell that is the same in all
// placements of the blocks consistent with `cells`, and returns false
// when no placement fits.

function buildLine(blocks, n) {
  const k = blocks.length;
  return {
    blocks, k, n,
    fwd: new Uint8Array((k + 1) * (n + 1)),
    bwd: new Uint8Array((k + 1) * (n + 2)),
    emptyBefore: new Int32Array(n + 1),
    filledBefore: new Int32Array(n + 1),
    canEmpty: new Uint8Array(n),
    fillMark: new Int32Array(n + 1),
  };
}

function solveLine(cells, L, out) {
  const { blocks, k, n, fwd, bwd, emptyBefore, filledBefore, canEmpty, fillMark } = L;
  for (let i = 0; i < n; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (cells[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (cells[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a, b) => filledBefore[b] - filledBefore[a] === 0;
  // fwd[j][i]: blocks 0..j-1 fit in the prefix [0, i).
  const W1 = n + 1;
  for (let i = 0; i <= n; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = blocks[j - 1];
    for (let i = 1; i <= n; i++) {
      let ok = fwd[j * W1 + i - 1] === 1 && cells[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && cells[s - 1] !== FILLED && fwd[(j - 1) * W1 + s - 1] === 1;
      }
      fwd[j * W1 + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + n] !== 1) return false;
  // bwd[j][i]: blocks j..k-1 fit in the suffix [i, n).
  const W2 = n + 2;
  for (let i = 0; i <= n; i++) bwd[k * W2 + i] = noFilled(i, n) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = blocks[j];
    for (let i = n - 1; i >= 0; i--) {
      let ok = cells[i] !== FILLED && bwd[j * W2 + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= n && noEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < n && cells[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      }
      bwd[j * W2 + i] = ok ? 1 : 0;
    }
  }
  // A cell may stay empty when a block boundary can pass over it.
  canEmpty.fill(0);
  for (let c = 0; c < n; c++) {
    if (cells[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) { canEmpty[c] = 1; break; }
    }
  }
  // A cell may be filled when some block can cover it: mark every
  // placement of every block that the two passes allow.
  fillMark.fill(0);
  for (let j = 0; j < k; j++) {
    const len = blocks[j];
    for (let s = 0; s + len <= n; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && cells[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < n && cells[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[s]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < n; c++) {
    run += fillMark[c];
    const f = run > 0, e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

// ---------- puzzle ----------

function parsePuzzle(text) {
  const lines = text.split('\n');
  const [W, H] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (ln) => {
    const t = (ln ?? '').trim();
    if (!t || t === '0') return [];
    return t.split(/\s+/).map(Number);
  };
  const rowLines = [], colLines = [];
  for (let r = 0; r < H; r++) rowLines.push(buildLine(clue(lines[1 + r]), W));
  for (let c = 0; c < W; c++) colLines.push(buildLine(clue(lines[1 + H + c]), H));
  return { W, H, rowLines, colLines };
}

// Line solving to a fixed point, from the dirty lines given (ids r for
// rows, H+c for columns). Mutates grid; stats.lines counts the line
// solves and the run stops 'stuck' past the budget. Returns
// 'solved' | 'stuck' | 'contradiction'.
function lineSolve(P, grid, dirty, stats) {
  const { W, H, rowLines, colLines } = P;
  const inQ = new Uint8Array(H + W);
  const queue = [];
  for (const d of dirty) if (!inQ[d]) { inQ[d] = 1; queue.push(d); }
  const line = new Uint8Array(Math.max(W, H));
  const out = new Uint8Array(Math.max(W, H));
  while (queue.length) {
    const d = queue.pop(); inQ[d] = 0;
    const isRow = d < H, idx = isRow ? d : d - H;
    const n = isRow ? W : H, L = isRow ? rowLines[idx] : colLines[idx];
    let unknowns = 0;
    for (let i = 0; i < n; i++) {
      line[i] = isRow ? grid[idx * W + i] : grid[i * W + idx];
      if (line[i] === UNKNOWN) unknowns++;
    }
    if (++stats.lines > stats.budget) return 'stuck';
    if (!solveLine(line.subarray(0, n), L, out)) return 'contradiction';
    if (unknowns > 0) {
      for (let i = 0; i < n; i++) {
        if (out[i] === line[i] || out[i] === UNKNOWN) continue;
        if (isRow) grid[idx * W + i] = out[i]; else grid[i * W + idx] = out[i];
        const cross = isRow ? H + i : i;
        if (!inQ[cross]) { inQ[cross] = 1; queue.push(cross); }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return 'solved';
}

function allLines(P) {
  const all = [];
  for (let r = 0; r < P.H; r++) all.push(r);
  for (let c = 0; c < P.W; c++) all.push(P.H + c);
  return all;
}

// One probing trial: grid copy with one cell set, line solved from that
// cell's row and column.
function trial(P, grid, cell, value, stats) {
  const g = Uint8Array.from(grid);
  g[cell] = value;
  const status = lineSolve(P, g, [Math.floor(cell / P.W), P.H + (cell % P.W)], stats);
  return { grid: g, status };
}

// Full probing: line solve, then try every unknown cell both ways. A
// contradicting value is ruled out (the surviving trial's grid is
// adopted whole); cells both trials settle alike are set; repeat until
// a whole pass moves nothing.
function probe(P, grid, stats) {
  let status = lineSolve(P, grid, allLines(P), stats);
  if (status !== 'stuck') return status;
  for (let moved = true; moved; ) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      if (stats.lines > stats.budget) return 'stuck';
      const a = trial(P, grid, cell, FILLED, stats);
      if (a.status === 'solved') { grid.set(a.grid); return 'solved'; }
      const b = trial(P, grid, cell, EMPTY, stats);
      if (b.status === 'solved' && a.status === 'contradiction') { grid.set(b.grid); return 'solved'; }
      if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
      let changed = false;
      if (a.status === 'contradiction') { grid.set(b.grid); changed = true; }
      else if (b.status === 'contradiction') { grid.set(a.grid); changed = true; }
      else {
        const cross = new Set();
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
            grid[i] = a.grid[i];
            cross.add(Math.floor(i / P.W)); cross.add(P.H + (i % P.W));
            changed = true;
          }
        }
        if (changed) {
          status = lineSolve(P, grid, [...cross], stats);
          if (status !== 'stuck') return status;
        }
      }
      if (changed) moved = true;
    }
  }
  return 'stuck';
}

// The branch cell: the first unknown cell of the line (row or column)
// with the fewest unknown cells.
function branchCell(P, grid) {
  const { W, H } = P;
  let best = -1, bestCount = Infinity;
  for (let r = 0; r < H; r++) {
    let n = 0, first = -1;
    for (let c = 0; c < W; c++) if (grid[r * W + c] === UNKNOWN) { n++; if (first < 0) first = r * W + c; }
    if (n > 0 && n < bestCount) { bestCount = n; best = first; }
  }
  for (let c = 0; c < W; c++) {
    let n = 0, first = -1;
    for (let r = 0; r < H; r++) if (grid[r * W + c] === UNKNOWN) { n++; if (first < 0) first = r * W + c; }
    if (n > 0 && n < bestCount) { bestCount = n; best = first; }
  }
  return best;
}

// The set shares one wall, so work is capped twice: a per-puzzle cap by
// grid area (small tiers finish far below theirs; a big puzzle that
// resists gives up its share instead of starving the rest) and a global
// cap across the whole set. Both are line-solve counters, never the
// clock, so two executions still answer byte for byte the same.
const GLOBAL_WORK_CAP = 550000;

function perPuzzleCap(P) {
  const area = P.W * P.H;
  if (area <= 1000) return 150000;
  if (area <= 2500) return 200000;
  return 120000;
}

function solve(P, stats) {
  const allowance = Math.max(0, Math.min(perPuzzleCap(P), GLOBAL_WORK_CAP - stats.lines));
  stats.budget = stats.lines + allowance;
  const visit = (grid) => {
    const g = Uint8Array.from(grid);
    // Probing at a node may spend at most 60% of what the node has left;
    // the rest is reserved for the search below it.
    const full = stats.budget;
    stats.budget = Math.min(full, stats.lines + Math.floor((full - stats.lines) * 0.6));
    const status = probe(P, g, stats);
    stats.budget = full;
    if (status === 'solved') return g;
    if (status === 'contradiction' || stats.lines > stats.budget) return null;
    const cell = branchCell(P, g);
    if (cell < 0) return null;
    for (const v of [FILLED, EMPTY]) {
      const child = Uint8Array.from(g);
      child[cell] = v;
      const solved = visit(child);
      if (solved) return solved;
      if (stats.lines > stats.budget) return null;
    }
    return null;
  };
  const solved = visit(new Uint8Array(P.W * P.H));
  if (solved) return solved;
  // Budget exhausted: answer with the line-solved grid, unknowns empty —
  // valid format, and the fixed point is often most of the picture.
  const g = new Uint8Array(P.W * P.H);
  lineSolve(P, g, allLines(P), { lines: 0, budget: Infinity });
  for (let i = 0; i < g.length; i++) if (g[i] === UNKNOWN) g[i] = EMPTY;
  return g;
}

// ---------- main ----------

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const stats = { lines: 0, budget: Infinity };
for (const id of readdirSync(I).sort()) {
  const P = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const g = solve(P, stats);
  const rows = [];
  for (let r = 0; r < P.H; r++) {
    let s = '';
    for (let c = 0; c < P.W; c++) s += g[r * P.W + c] === FILLED ? '#' : '.';
    rows.push(s);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), rows.join('\n') + '\n');
}
