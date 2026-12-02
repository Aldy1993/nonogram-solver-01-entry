// Nonogram solver: belief propagation + agreement decimation + backtracking search.
//
// Strategy (written from scratch for this bounty):
//  - Exact line DP (forward/backward) propagates forced cells to a fixed point.
//  - Belief propagation over the row/column factor graph: each line factor sends
//    log-odds messages computed by a weighted forward/backward DP over its
//    placements; beliefs combine the row and column message of each cell.
//  - Decimation: fix every cell whose row AND column messages strongly agree,
//    then propagate. A batch that contradicts is bisected (most confident half
//    first); a single contradicting cell is flipped to its forced opposite.
//  - If no cell is confident enough, branch on the most confident unknown cell.
//  - Work is budgeted in BP sweeps and search nodes only (no wall clock), so
//    two runs write identical bytes. A puzzle that exhausts its budget is still
//    answered in format, completed from its beliefs.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const U = 0, F = 1, E = 2;
const NEG = -1e100;
const TH = 4.6; // agreement threshold: both factors |log-odds| above this
const NODE_CAP = 80;
const SWEEP_CAP = 1200;

// log(1+exp(-d)) table, d in [0,40] step 0.01: fast logsumexp.
const TAB = new Float64Array(4001);
for (let i = 0; i <= 4000; i++) TAB[i] = Math.log1p(Math.exp(-i / 100));
function lse(a, b) {
  if (a === NEG) return b;
  if (b === NEG) return a;
  const m = a > b ? a : b, d = a > b ? a - b : b - a;
  return d > 40 ? m : m + TAB[(d * 100) | 0];
}
const clampL = (v) => (v < -30 ? -30 : v > 30 ? 30 : v);

// Factor -> variable log-odds for one line. lam[i]: log-odds from the other
// factor (cavity-corrected: a cell's own message does not feed back into it).
// Returns null when no placement fits.
function lineMsg(L, clue, lam) {
  const k = clue.length;
  const S = new Float64Array(L + 1);
  for (let i = 0; i < L; i++) S[i + 1] = S[i] + lam[i];
  const W1 = L + 1;
  const fwd = new Float64Array((k + 1) * W1).fill(NEG);
  for (let i = 0; i <= L; i++) fwd[i] = 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let v = fwd[j * W1 + i - 1];
      const s = i - len;
      if (s >= 0) {
        const prev = j === 1 ? 0 : s >= 1 ? fwd[(j - 1) * W1 + s - 1] : NEG;
        if (prev !== NEG) v = lse(v, prev + (S[i] - S[s]));
      }
      fwd[j * W1 + i] = v;
    }
  }
  const Z = fwd[k * W1 + L];
  if (Z === NEG) return null;
  const W2 = L + 2;
  const bwd = new Float64Array((k + 1) * W2).fill(NEG);
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let v = bwd[j * W2 + i + 1];
      const e = i + len;
      if (e <= L) {
        const nxt = j === k - 1 ? 0 : e + 1 <= L ? bwd[(j + 1) * W2 + e + 1] : NEG;
        if (nxt !== NEG) v = lse(v, S[e] - S[i] + nxt);
      }
      bwd[j * W2 + i] = v;
    }
  }
  const out = new Float64Array(L);
  for (let c = 0; c < L; c++) {
    let A = NEG;
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let s = Math.max(0, c - len + 1); s <= Math.min(c, L - len); s++) {
        const e = s + len;
        const left = j === 0 ? 0 : s >= 1 ? fwd[j * W1 + s - 1] : NEG;
        if (left === NEG) continue;
        const right = j === k - 1 ? 0 : e + 1 <= L ? bwd[(j + 1) * W2 + e + 1] : NEG;
        if (right === NEG) continue;
        A = lse(A, left + (S[e] - S[s]) + right);
      }
    }
    if (A === NEG) { out[c] = -30; continue; }
    const Ap = A - lam[c];
    const d = Math.min(A - Z, -1e-9);
    const Zp = lse(Z + Math.log1p(-Math.exp(d)), Ap);
    const logP = Ap - Zp;
    const p = logP <= -30 ? 0 : Math.exp(logP);
    const pc = p < 1e-9 ? 1e-9 : p > 1 - 1e-9 ? 1 - 1e-9 : p;
    out[c] = Math.log(pc / (1 - pc));
  }
  return out;
}

// One line solved exactly: writes forced cells into out, false on contradiction.
function solveLine(line, clue, out) {
  const L = line.length, k = clue.length;
  const pE = new Int32Array(L + 1), pF = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) { pE[i + 1] = pE[i] + (line[i] === E ? 1 : 0); pF[i + 1] = pF[i] + (line[i] === F ? 1 : 0); }
  const noE = (a, b) => pE[b] - pE[a] === 0, noF = (a, b) => pF[b] - pF[a] === 0;
  const W1 = L + 1;
  const fwd = new Uint8Array((k + 1) * W1);
  for (let i = 0; i <= L; i++) fwd[i] = noF(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let ok = 0;
      if (fwd[j * W1 + i - 1] && line[i - 1] !== F) ok = 1;
      const s = i - len;
      if (!ok && s >= 0 && noE(s, i)) {
        if (j === 1) ok = fwd[s] ? 1 : 0;
        else if (s >= 1 && line[s - 1] !== F && fwd[(j - 1) * W1 + s - 1]) ok = 1;
      }
      fwd[j * W1 + i] = ok;
    }
  }
  if (!fwd[k * W1 + L]) return false;
  const W2 = L + 2;
  const bwd = new Uint8Array((k + 1) * W2);
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noF(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let ok = 0;
      if (line[i] !== F && bwd[j * W2 + i + 1]) ok = 1;
      const e = i + len;
      if (!ok && e <= L && noE(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] ? 1 : 0;
        else if (e < L && line[e] !== F && bwd[(j + 1) * W2 + e + 1]) ok = 1;
      }
      bwd[j * W2 + i] = ok;
    }
  }
  const canE = new Uint8Array(L);
  for (let c = 0; c < L; c++) {
    if (line[c] === F) continue;
    for (let j = 0; j <= k; j++) if (fwd[j * W1 + c] && bwd[j * W2 + c + 1]) { canE[c] = 1; break; }
  }
  const fillMark = new Int32Array(L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noE(s, s + len)) continue;
      const left = j === 0 ? fwd[s] : s >= 1 && line[s - 1] !== F && fwd[j * W1 + s - 1];
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] : e < L && line[e] !== F && bwd[(j + 1) * W2 + e + 1];
      if (!right) continue;
      fillMark[s]++; fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const f = run > 0, e = canE[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? U : f ? F : E;
  }
  return true;
}

function lineClueOf(cells) {
  const out = [];
  let run = 0;
  for (const c of cells) {
    if (c === F) run++;
    else if (run) { out.push(run); run = 0; }
  }
  if (run) out.push(run);
  return out;
}
function verify(p, g) {
  const { W, H } = p;
  const eq = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) if (!eq(lineClueOf(g.subarray(y * W, (y + 1) * W)), p.rows[y])) return false;
  for (let x = 0; x < W; x++) {
    const col = new Int8Array(H);
    for (let y = 0; y < H; y++) col[y] = g[y * W + x];
    if (!eq(lineClueOf(col), p.cols[x])) return false;
  }
  return true;
}

function propagate(p, g) {
  const { W, H, rows, cols } = p;
  const rD = new Uint8Array(H).fill(1), cD = new Uint8Array(W).fill(1);
  const rB = new Int8Array(W), rO = new Int8Array(W), cB = new Int8Array(H), cO = new Int8Array(H);
  let changed = true;
  while (changed) {
    changed = false;
    for (let y = 0; y < H; y++) {
      if (!rD[y]) continue;
      rD[y] = 0;
      let unk = 0;
      for (let x = 0; x < W; x++) { rB[x] = g[y * W + x]; if (rB[x] === U) unk++; }
      if (!unk) continue;
      if (!solveLine(rB, rows[y], rO)) return 'contradiction';
      for (let x = 0; x < W; x++) if (rO[x] !== rB[x]) { g[y * W + x] = rO[x]; cD[x] = 1; changed = true; }
    }
    for (let x = 0; x < W; x++) {
      if (!cD[x]) continue;
      cD[x] = 0;
      let unk = 0;
      for (let y = 0; y < H; y++) { cB[y] = g[y * W + x]; if (cB[y] === U) unk++; }
      if (!unk) continue;
      if (!solveLine(cB, cols[x], cO)) return 'contradiction';
      for (let y = 0; y < H; y++) if (cO[y] !== cB[y]) { g[y * W + x] = cO[y]; rD[y] = 1; changed = true; }
    }
  }
  for (let i = 0; i < g.length; i++) if (g[i] === U) return 'stuck';
  return 'solved';
}

// BP sweeps (damped, warm-started via bp state). Returns max message change,
// or -1 when a line has no placement under the fixed cells.
function bpSweeps(p, bp, grid, n) {
  const { W, H } = p;
  let maxCh = 0;
  let used = 0;
  for (let s = 0; s < n; s++) {
    used = s + 1;
    maxCh = 0;
    for (let y = 0; y < H; y++) {
      // A line with no unknown cell cannot move any belief: skip it.
      let unk = 0;
      for (let x = 0; x < W; x++) if (grid[y * W + x] === U) unk++;
      if (!unk) continue;
      for (let x = 0; x < W; x++) bp.lam[x] = grid[y * W + x] === U ? clampL(bp.lc[y * W + x]) : grid[y * W + x] === F ? 30 : -30;
      const m = lineMsg(W, p.rows[y], bp.lam);
      if (!m) { bp.used = used; return -1; }
      for (let x = 0; x < W; x++) {
        const nv = 0.5 * bp.lr[y * W + x] + 0.5 * clampL(m[x]);
        const d = Math.abs(nv - bp.lr[y * W + x]);
        if (d > maxCh) maxCh = d;
        bp.lr[y * W + x] = nv;
      }
    }
    for (let x = 0; x < W; x++) {
      let unk = 0;
      for (let y = 0; y < H; y++) if (grid[y * W + x] === U) unk++;
      if (!unk) continue;
      for (let y = 0; y < H; y++) bp.lam[y] = grid[y * W + x] === U ? clampL(bp.lr[y * W + x]) : grid[y * W + x] === F ? 30 : -30;
      const m = lineMsg(H, p.cols[x], bp.lam);
      if (!m) { bp.used = used; return -1; }
      for (let y = 0; y < H; y++) {
        const nv = 0.5 * bp.lc[y * W + x] + 0.5 * clampL(m[y]);
        const d = Math.abs(nv - bp.lc[y * W + x]);
        if (d > maxCh) maxCh = d;
        bp.lc[y * W + x] = nv;
      }
    }
    if (maxCh < 0.05) break;
  }
  bp.used = used;
  return maxCh;
}

// Whole-set work budget (sweeps): once spent, later puzzles answer from
// propagation alone, so a hard set can never blow the 60 s wall.
let totalSweeps = 0;
const TOTAL_SWEEP_CAP = 3600;

function solvePuzzle(p) {
  const { W, H } = p;
  const N = W * H;
  const bp = { lr: new Float64Array(N), lc: new Float64Array(N), lam: new Float64Array(Math.max(W, H)), used: 0 };
  let nodes = 0, sweeps = 0, fallback = null;
  const dfs = (grid, lr, lc, depth) => {
    nodes++;
    if (nodes > NODE_CAP || sweeps > SWEEP_CAP) return null;
    bp.lr.set(lr);
    bp.lc.set(lc);
    const g = grid.slice();
    let batchLimit = Infinity;
    for (;;) {
      if (sweeps > SWEEP_CAP) { fallback = g.slice(); return null; }
      const r = bpSweeps(p, bp, g, depth === 0 ? 40 : 6);
      sweeps += bp.used;
      totalSweeps += bp.used;
      if (r < 0) return null;
      let bestCell = -1, bestConf = 0, bestVal = F;
      const cands = [];
      for (let i = 0; i < N; i++) {
        if (g[i] !== U) continue;
        const b = 1 / (1 + Math.exp(-(bp.lr[i] + bp.lc[i])));
        const conf = Math.abs(b - 0.5);
        if (conf > bestConf) { bestConf = conf; bestCell = i; bestVal = b > 0.5 ? F : E; }
        const a = bp.lr[i], c = bp.lc[i];
        if ((a > TH && c > TH) || (a < -TH && c < -TH)) cands.push([Math.min(Math.abs(a), Math.abs(c)), i, a > 0 ? F : E]);
      }
      if (cands.length === 0) {
        if (bestCell < 0) return verify(p, g) ? g : null;
        for (const v of [bestVal, bestVal === F ? E : F]) {
          const g2 = g.slice();
          g2[bestCell] = v;
          const st = propagate(p, g2);
          if (st === 'contradiction') continue;
          if (st === 'solved') { if (verify(p, g2)) return g2; continue; }
          const res = dfs(g2, bp.lr, bp.lc, depth + 1);
          if (res) return res;
          if (nodes > NODE_CAP || sweeps > SWEEP_CAP) return null;
        }
        return null;
      }
      cands.sort((x, y) => y[0] - x[0]);
      const take = cands.slice(0, batchLimit);
      const before = g.slice();
      for (const [, i, v] of take) g[i] = v;
      const st = propagate(p, g);
      if (st === 'contradiction') {
        g.set(before);
        if (take.length === 1) {
          const [, i, v] = take[0];
          g[i] = v === F ? E : F;
          const st2 = propagate(p, g);
          if (st2 === 'contradiction') return null;
          if (st2 === 'solved') return verify(p, g) ? g : null;
          batchLimit = Infinity;
          continue;
        }
        batchLimit = Math.max(1, Math.floor(take.length / 2));
        continue;
      }
      if (st === 'solved') return verify(p, g) ? g : null;
      batchLimit = Infinity;
    }
  };
  const g0 = new Int8Array(N);
  const st0 = propagate(p, g0);
  if (st0 === 'solved') return verify(p, g0) ? g0 : g0;
  if (totalSweeps > TOTAL_SWEEP_CAP) {
    for (let i = 0; i < N; i++) if (g0[i] === U) g0[i] = E;
    return g0;
  }
  const sol = dfs(g0, new Float64Array(N), new Float64Array(N), 0);
  if (sol) return sol;
  const fb = fallback || g0;
  for (let i = 0; i < N; i++) if (fb[i] === U) fb[i] = bp.lr[i] + bp.lc[i] > 0 ? F : E;
  return fb;
}

function parsePuzzle(text) {
  const lines = text.trimEnd().split('\n');
  const [W, H] = lines[0].split(' ').map(Number);
  const clue = (s) => (s.trim() === '0' ? [] : s.trim().split(/\s+/).map(Number));
  return { W, H, rows: lines.slice(1, 1 + H).map(clue), cols: lines.slice(1 + H, 1 + H + W).map(clue) };
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const p = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const g = solvePuzzle(p);
  const rows = [];
  for (let y = 0; y < p.H; y++) {
    let s = '';
    for (let x = 0; x < p.W; x++) s += g[y * p.W + x] === F ? '#' : '.';
    rows.push(s);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), rows.join('\n') + '\n');
}
