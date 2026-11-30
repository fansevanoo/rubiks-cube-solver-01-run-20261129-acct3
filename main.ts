// Rubik's Cube solver — Meet-in-the-Middle + Search Optimization (akun 3, fansevanoo).
// v2: fast engine rewrite of the v1 solver (same algorithm, new execution).
//  - Clean-room Kociemba two-phase, extended with bidirectional search (NISS):
//    solve the cube and its inverse, keep the shorter.
//  - Phase-1 meet-in-the-middle table (BFS depth 5 from identity, ~95k entries)
//    plus runtime-built pruning tables; phase 2 tried on each prefix as soon as
//    it is found, keeping the shortest total (iterative deepening on HTM length).
//  - Speed: flat Int8Array(40) cubie state, flat Int32Array move tables,
//    in-place apply/undo with one scratch buffer, iterative DFS with explicit
//    stacks, heuristic child check inline before push, zero allocation in the
//    hot loop. Node budgets only (never the wall clock) -> deterministic.
//  - Validation: every solution is replayed on the cube and must leave it solved.
//  - No network, no clock, no environment reads beyond the harness I/O dirs.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const FACES = 'URFDLB';
const moveName = (m) => FACES[(m / 3) | 0] + ['', '2', "'"][m % 3];
const invMove = (m) => (m / 3 | 0) * 3 + (2 - (m % 3)) % 3;
const faceOf = (m) => (m / 3) | 0;

// The six face turns as cubie permutations (Kociemba's cubie model, as the kit's
// checker defines it: new[to] = old[table[to]], orientation added mod 3 / mod 2).
// Each entry: cp[8], co[8], ep[12], eo[12]. Faces U R F D L B.
const BASIC = [
  [3, 0, 1, 2, 4, 5, 6, 7, 0, 0, 0, 0, 0, 0, 0, 0, 3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [4, 1, 2, 0, 7, 5, 6, 3, 2, 0, 0, 1, 1, 0, 0, 2, 8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [1, 5, 2, 3, 0, 4, 6, 7, 1, 2, 0, 0, 2, 1, 0, 0, 0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0],
  [0, 1, 2, 3, 5, 6, 7, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 2, 6, 3, 4, 1, 5, 7, 0, 1, 2, 0, 0, 2, 1, 0, 0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 1, 3, 7, 4, 5, 2, 6, 0, 0, 1, 2, 0, 0, 2, 1, 0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1],
];

// ------------------------------------------------------------------ flat moves
// A cube is one flat array of 40 numbers: cp[8], co[8], ep[12], eo[12].
// For each of the 18 moves we precompute flat tables: corner perm (8), corner
// orientation delta (8), edge perm (12), edge orientation delta (12). Applying
// a move is then: copy the state to a scratch buffer once, then write the new
// state back from the scratch — no allocation per move.
const MPC = new Int32Array(18 * 8);  // corner permutation
const MDC = new Int32Array(18 * 8);  // corner orientation delta
const MPE = new Int32Array(18 * 12); // edge permutation
const MDE = new Int32Array(18 * 12); // edge orientation delta
{
  // Compose two quarter-turn moves a then b (same face): new[to] = old[a[b[to]]].
  const comp = (fa, fb) => {
    const p = new Int32Array(40);
    for (let i = 0; i < 8; i++) { p[i] = fa[fb[i]]; p[8 + i] = (fa[8 + fb[i]] + fb[8 + i]) % 3; }
    for (let i = 0; i < 12; i++) { p[16 + i] = fa[16 + fb[16 + i]]; p[28 + i] = (fa[28 + fb[16 + i]] + fb[28 + i]) % 2; }
    return p;
  };
  for (let f = 0; f < 6; f++) {
    const q = BASIC[f];
    let cur = q;
    for (let pw = 0; pw < 3; pw++) {
      const m = f * 3 + pw;
      for (let i = 0; i < 8; i++) { MPC[m * 8 + i] = cur[i]; MDC[m * 8 + i] = cur[8 + i]; }
      for (let i = 0; i < 12; i++) { MPE[m * 12 + i] = cur[16 + i]; MDE[m * 12 + i] = cur[28 + i]; }
      cur = comp(q, cur);
    }
  }
}
const _tmp = new Int8Array(40); // scratch for in-place apply
function applyFlat(s, m) {
  _tmp.set(s);
  const p8 = m * 8, p12 = m * 12;
  for (let i = 0; i < 8; i++) { s[i] = _tmp[MPC[p8 + i]]; s[8 + i] = (_tmp[8 + MPC[p8 + i]] + MDC[p8 + i]) % 3; }
  for (let i = 0; i < 12; i++) { s[16 + i] = _tmp[16 + MPE[p12 + i]]; s[28 + i] = (_tmp[28 + MPE[p12 + i]] + MDE[p12 + i]) % 2; }
  return s;
}
const solved = () => { const c = new Int8Array(40); for (let i = 0; i < 8; i++) c[i] = i; for (let i = 0; i < 12; i++) c[16 + i] = i; return c; };
function applySeq(s, seq, n) { for (let i = 0; i < n; i++) applyFlat(s, seq[i]); return s; }
function isSolved(c) {
  for (let i = 0; i < 8; i++) if (c[i] !== i || c[8 + i] !== 0) return false;
  for (let i = 0; i < 12; i++) if (c[16 + i] !== i || c[28 + i] !== 0) return false;
  return true;
}
// The inverse cube: undoing it solves the original (NISS / bidirectional search).
function inverseCube(c) {
  const d = solved();
  for (let i = 0; i < 8; i++) { d[c[i]] = i; d[8 + c[i]] = (3 - c[8 + i]) % 3; }
  for (let i = 0; i < 12; i++) { d[16 + c[16 + i]] = i; d[28 + c[16 + i]] = (2 - c[28 + i]) % 2; }
  return d;
}

// Facelet string -> cube, per the kit's facelet order (U,R,F,D,L,B, 9 each).
const F = (face, n) => 9 * FACES.indexOf(face) + n - 1;
const CORNER_FACELET = [
  [F('U', 9), F('R', 1), F('F', 3)], [F('U', 7), F('F', 1), F('L', 3)],
  [F('U', 1), F('L', 1), F('B', 3)], [F('U', 3), F('B', 1), F('R', 3)],
  [F('D', 3), F('F', 9), F('R', 7)], [F('D', 1), F('L', 9), F('F', 7)],
  [F('D', 7), F('B', 9), F('L', 7)], [F('D', 9), F('R', 9), F('B', 7)],
];
const EDGE_FACELET = [
  [F('U', 6), F('R', 2)], [F('U', 8), F('F', 2)], [F('U', 4), F('L', 2)], [F('U', 2), F('B', 2)],
  [F('D', 6), F('R', 8)], [F('D', 2), F('F', 8)], [F('D', 4), F('L', 8)], [F('D', 8), F('B', 8)],
  [F('F', 6), F('R', 4)], [F('F', 4), F('L', 6)], [F('B', 6), F('L', 4)], [F('B', 4), F('R', 6)],
];
const CORNER_COLOR = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_COLOR = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];
function fromFacelets(s) {
  if (typeof s !== 'string' || !/^[URFDLB]{54}$/.test(s)) return null;
  for (let i = 0; i < 6; i++) if (s[9 * i + 4] !== FACES[i]) return null;
  const c = solved();
  for (let i = 0; i < 8; i++) {
    let ori = 0;
    while (ori < 3 && s[CORNER_FACELET[i][ori]] !== 'U' && s[CORNER_FACELET[i][ori]] !== 'D') ori++;
    if (ori === 3) return null;
    const col1 = s[CORNER_FACELET[i][(ori + 1) % 3]];
    const col2 = s[CORNER_FACELET[i][(ori + 2) % 3]];
    const j = CORNER_COLOR.findIndex((cc) => cc[0] === s[CORNER_FACELET[i][ori]] && cc[1] === col1 && cc[2] === col2);
    if (j < 0) return null;
    c[i] = j; c[8 + i] = ori;
  }
  for (let i = 0; i < 12; i++) {
    const a = s[EDGE_FACELET[i][0]], b = s[EDGE_FACELET[i][1]];
    let j = EDGE_COLOR.findIndex((ec) => ec[0] === a && ec[1] === b);
    let o = 0;
    if (j < 0) { j = EDGE_COLOR.findIndex((ec) => ec[0] === b && ec[1] === a); o = 1; }
    if (j < 0) return null;
    c[16 + i] = j; c[28 + i] = o;
  }
  return c;
}

// ------------------------------------------------------------------ coordinates
// Allocation-free getters on a flat cube. Setters write a representative cube
// (all other coordinates at identity) so move tables can be built by set->apply->get.
const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];
const Cnk = (n, k) => {
  if (k < 0 || k > n) return 0;
  if (k > n - k) k = n - k;
  let r = 1;
  for (let i = 0; i < k; i++) r = (r * (n - i)) / (i + 1);
  return r;
};
const getTwist = (c) => { let v = 0; for (let i = 0; i < 7; i++) v = v * 3 + c[8 + i]; return v; };
const setTwist = (c, v) => { let s = 0; for (let i = 6; i >= 0; i--) { c[8 + i] = v % 3; s += v % 3; v = (v / 3) | 0; } c[15] = (3 - (s % 3)) % 3; };
const getFlip = (c) => { let v = 0; for (let i = 0; i < 11; i++) v = v * 2 + c[28 + i]; return v; };
const setFlip = (c, v) => { let s = 0; for (let i = 10; i >= 0; i--) { c[28 + i] = v % 2; s += v % 2; v = (v / 2) | 0; } c[39] = (2 - (s % 2)) % 2; };
const getSlice = (c) => {
  let v = 0, k = 0;
  for (let i = 0; i < 12; i++) if (c[16 + i] >= 8) { v += Cnk(i, k + 1); k++; }
  return 494 - v; // solved (slice edges in slots 8..11) -> 0
};
const comboFrom = (idx, k, n) => {
  const q = [];
  for (let i = n - 1; i >= 0 && q.length < k; i--) {
    const c = Cnk(i, k - q.length);
    if (idx >= c) { idx -= c; q.unshift(i); }
  }
  return q;
};
const setSlice = (c, v) => {
  const q = comboFrom(494 - v, 4, 12);
  let s = 0, n = 0;
  for (let i = 0; i < 12; i++) {
    if (s < 4 && q[s] === i) { c[16 + i] = 8 + s; s++; }
    else { c[16 + i] = n; n++; }
  }
};
// Lehmer code of a permutation read straight from the flat state (no copy).
const permIdxFlat = (c, off, n) => {
  let v = 0;
  for (let i = 0; i < n; i++) {
    let cnt = 0;
    for (let j = i + 1; j < n; j++) if (c[off + j] < c[off + i]) cnt++;
    v = v * (n - i) + cnt;
  }
  return v;
};
const permFrom = (idx, n) => {
  const a = [];
  for (let i = 0; i < n; i++) a.push(i);
  const p = [];
  for (let i = 0; i < n; i++) { const f = FACT[n - 1 - i]; const k = (idx / f) | 0; idx -= k * f; p.push(a.splice(k, 1)[0]); }
  return p;
};
const getCP = (c) => permIdxFlat(c, 0, 8);
const setCP = (c, v) => { const p = permFrom(v, 8); for (let i = 0; i < 8; i++) c[i] = p[i]; };
const getEP = (c) => permIdxFlat(c, 16, 8);
const setEP = (c, v) => { const p = permFrom(v, 8); for (let i = 0; i < 8; i++) c[16 + i] = p[i]; };
const getSP = (c) => {
  let v = 0;
  for (let i = 0; i < 4; i++) {
    let cnt = 0;
    for (let j = i + 1; j < 4; j++) if (c[24 + j] < c[24 + i]) cnt++;
    v = v * (4 - i) + cnt;
  }
  return v;
};
const setSP = (c, v) => { const p = permFrom(v, 4); for (let i = 0; i < 4; i++) c[24 + i] = p[i] + 8; };

// ------------------------------------------------------------------ move tables
const MOVES18 = Array.from({ length: 18 }, (_, i) => i);
const MOVES2 = [0, 1, 2, 4, 7, 9, 10, 11, 13, 16]; // U U2 U' R2 F2 D D2 D' L2 B2
function buildMoveTable(size, setFn, getFn, moves) {
  const t = new Int32Array(size * moves.length);
  const c = solved(), save = new Int8Array(40);
  for (let i = 0; i < size; i++) {
    c.set(solved());
    setFn(c, i);
    save.set(c);
    for (let mi = 0; mi < moves.length; mi++) {
      applyFlat(c, moves[mi]);
      t[i * moves.length + mi] = getFn(c);
      c.set(save);
    }
  }
  return t;
}
const twistT = buildMoveTable(2187, setTwist, getTwist, MOVES18);
const flipT = buildMoveTable(2048, setFlip, getFlip, MOVES18);
const sliceT = buildMoveTable(495, setSlice, getSlice, MOVES18);
const cpT = buildMoveTable(40320, setCP, getCP, MOVES2);
const epT = buildMoveTable(40320, setEP, getEP, MOVES2);
const spT = buildMoveTable(24, setSP, getSP, MOVES2);

// ------------------------------------------------------------------ pruning tables (queue BFS from solved)
function pruningTable(size, moves, next) {
  const t = new Uint8Array(size).fill(255);
  t[0] = 0;
  const q = new Int32Array(size);
  let head = 0, tail = 0;
  q[tail++] = 0;
  while (head < tail) {
    const s = q[head++];
    const d = t[s] + 1;
    for (let mi = 0; mi < moves.length; mi++) {
      const j = next(s, moves[mi], mi);
      if (t[j] === 255) { t[j] = d; q[tail++] = j; }
    }
  }
  return t;
}
const sliceTwist = pruningTable(2187 * 495, MOVES18, (s, m) => twistT[((s / 495) | 0) * 18 + m] * 495 + sliceT[(s % 495) * 18 + m]);
const sliceFlip = pruningTable(2048 * 495, MOVES18, (s, m) => flipT[((s / 495) | 0) * 18 + m] * 495 + sliceT[(s % 495) * 18 + m]);
const cpSlice = pruningTable(40320 * 24, MOVES2, (s, m, mi) => cpT[((s / 24) | 0) * 10 + mi] * 24 + spT[(s % 24) * 10 + mi]);
const epSlice = pruningTable(40320 * 24, MOVES2, (s, m, mi) => epT[((s / 24) | 0) * 10 + mi] * 24 + spT[(s % 24) * 10 + mi]);

// Phase-1 distance-to-G1 lower bound from the two combined tables.
const dist1 = (t, f, s) => Math.max(sliceTwist[t * 495 + s], sliceFlip[f * 495 + s]);
const dist2 = (cp, ep, sp) => Math.max(cpSlice[cp * 24 + sp], epSlice[ep * 24 + sp]);

// ------------------------------------------------------------------ MITM table (phase 1, from solved)
// BFS from the identity coordinates to depth 5: key (twist, flip, slice) ->
// packed shortest sequence. The meet-in-the-middle: a search from the
// scrambled cube meets this forward table, giving phase-1 prefixes without a
// full depth-12 IDA* sweep. Packed as len * 2000000 + base-18 code.
const MITM_DEPTH = 5;
const mitmKey = (t, f, s) => (t * 2048 + f) * 495 + s;
const mitm = new Map();
{
  const q = [[0, 0, 0, 0, 0, 6]]; // twist, flip, slice, code, len, lastFace
  mitm.set(0, 0);
  let head = 0;
  while (head < q.length) {
    const [t, f, s, code, len, last] = q[head++];
    if (len >= MITM_DEPTH) continue;
    for (let m = 0; m < 18; m++) {
      const fc = faceOf(m);
      if (fc === last || (last < 3 && fc === last + 3)) continue;
      const nt = twistT[t * 18 + m], nf = flipT[f * 18 + m], ns = sliceT[s * 18 + m];
      const key = mitmKey(nt, nf, ns);
      if (mitm.has(key)) continue;
      mitm.set(key, (len + 1) * 2000000 + code + m * Math.pow(18, len));
      q.push([nt, nf, ns, code + m * Math.pow(18, len), len + 1, fc]);
    }
  }
}
const _suf = new Int8Array(6); // scratch: decoded MITM sequence
const mitmDecode = (v) => {
  const len = (v / 2000000) | 0;
  let code = v % 2000000;
  for (let i = 0; i < len; i++) { _suf[i] = code % 18; code = (code / 18) | 0; }
  return len;
};

// ------------------------------------------------------------------ search
// Allowed next moves after a face `last` (6 = none yet): no face twice in a
// row, and opposite faces in one order only (U before D, R before L, F before
// B) — the two orders give the same cube, so one is enough.
const NEXT1 = [];
const NEXT2 = [];
for (let last = 0; last <= 6; last++) {
  const a1 = [], a2 = [];
  for (let m = 0; m < 18; m++) {
    const fc = faceOf(m);
    if (last === 6 || (fc !== last && !(last < 3 && fc === last + 3))) a1.push(m);
  }
  for (let mi = 0; mi < MOVES2.length; mi++) {
    const fc = faceOf(MOVES2[mi]);
    if (last === 6 || (fc !== last && !(last < 3 && fc === last + 3))) a2.push(mi);
  }
  NEXT1.push(a1);
  NEXT2.push(a2);
}
const IN_MOVES2 = new Uint8Array(18);
for (const m of MOVES2) IN_MOVES2[m] = 1;

// Phase-2 IDA*, recursive. Returns true on the first (shortest) hit at
// exactly `togo` depth; writes the moves into path2. A child whose heuristic
// already exceeds the remaining depth is skipped before the call, so pruned
// children never cost a frame.
function phase2DFS(depth, togo, cp, ep, sp, last, path2, counter) {
  if (++counter.nodes > counter.cap || counter.nodes > counter.deadline) return false;
  if (togo === 0) return cp === 0 && ep === 0 && sp === 0;
  if (dist2(cp, ep, sp) > togo) return false;
  for (const mi of NEXT2[last]) {
    const m = MOVES2[mi];
    const ncp = cpT[cp * 10 + mi], nep = epT[ep * 10 + mi], nsp = spT[sp * 10 + mi];
    if (dist2(ncp, nep, nsp) > togo - 1) continue; // prune before the call
    path2[depth] = m;
    if (phase2DFS(depth + 1, togo - 1, ncp, nep, nsp, faceOf(m), path2, counter)) return true;
    if (counter.nodes > counter.cap || counter.nodes > counter.deadline) return false;
  }
  return false;
}

// Solve one cube: phase-1 prefixes (MITM-assisted, increasing length) with
// phase 2 tried on each prefix as soon as it is found, keeping the shortest
// total. Interleaved like this, the first solution comes fast and the budget
// is spent deepening it, not enumerating prefixes. `cap` is the node budget.
function solveCube(cube, cap) {
  const counter = { nodes: 0, cap, deadline: Infinity };
  const t0 = getTwist(cube), f0 = getFlip(cube), s0 = getSlice(cube);
  let best = null, bestLen = 23;
  const path = new Int8Array(32);  // path[k] = move from depth k to depth k+1
  const path2 = new Int8Array(24);
  const seen = new Set();          // dedup of tried prefixes (32-bit hash)
  let tried = 0;
  const PREFIX_CAP = 4000; // prefixes tried per phase-1 length, then move on
  const c2 = new Int8Array(40); // scratch cube for tryPhase2
  function tryPhase2(d1, depth, sufLen) {
    if (tried >= PREFIX_CAP) return;
    // The last move of a phase-1 prefix must not be a phase-2 move: the same
    // solution is found with a shorter prefix, so skip the duplicate.
    const total = depth + sufLen;
    let lastMove = -1;
    if (total > 0) lastMove = sufLen > 0 ? invMove(_suf[0]) : path[depth - 1];
    if (lastMove >= 0 && IN_MOVES2[lastMove]) return;
    // Rolling 32-bit hash of the full prefix for dedup (no string built).
    let h = 0;
    for (let i = 0; i < depth; i++) h = (h * 18 + path[i] + 1) >>> 0;
    for (let i = sufLen - 1; i >= 0; i--) h = (h * 18 + invMove(_suf[i]) + 1) >>> 0;
    if (seen.has(h)) return;
    seen.add(h);
    tried++;
    c2.set(cube);
    applySeq(c2, path, depth);
    for (let i = sufLen - 1; i >= 0; i--) applyFlat(c2, invMove(_suf[i]));
    const cp = getCP(c2), ep = getEP(c2), sp = getSP(c2);
    const d2min = dist2(cp, ep, sp);
    // One prefix gets a bounded slice of the node budget: if phase 2 cannot
    // settle it quickly, its lower bound was loose and the nodes are better
    // spent trying the next prefix.
    counter.deadline = counter.nodes + 40000;
    const lastFace = total > 0 ? faceOf(lastMove) : 6;
    for (let d2 = d2min; d1 + d2 < bestLen; d2++) {
      if (phase2DFS(0, d2, cp, ep, sp, lastFace, path2, counter)) {
        const sol = [];
        for (let i = 0; i < depth; i++) sol.push(path[i]);
        for (let i = sufLen - 1; i >= 0; i--) sol.push(invMove(_suf[i]));
        for (let i = 0; i < d2; i++) sol.push(path2[i]);
        best = sol;
        bestLen = sol.length;
        break;
      }
      if (counter.nodes >= cap || counter.nodes >= counter.deadline) break;
    }
    counter.deadline = Infinity;
  }
  // Phase-1 DFS for one exact length d1, recursive. The MITM meet is only
  // possible when depth + a == d1 with a <= 5, so nodes shallower than
  // d1 - MITM_DEPTH cannot meet the table at all and skip the lookup
  // entirely (that is most of the tree). A node whose heuristic already
  // exceeds the remaining depth cannot meet the table at this d1 either.
  function dfs1(depth, togo, t, f, s, last, d1) {
    if (counter.nodes >= cap || tried >= PREFIX_CAP) return;
    counter.nodes++;
    if (depth >= d1 - MITM_DEPTH) {
      const tv = mitm.get(mitmKey(t, f, s));
      if (tv !== undefined) {
        const a = (tv / 2000000) | 0;
        if (depth + a === d1) {
          const sufLen = mitmDecode(tv);
          tryPhase2(d1, depth, sufLen);
          // Fall through: the subtree below this node holds more prefixes of
          // the same length, and different prefixes reach phase 2 at
          // different distances, so one table hit must not end the branch.
        }
      }
    }
    if (togo === 0) return;
    if (sliceTwist[t * 495 + s] > togo || sliceFlip[f * 495 + s] > togo) return;
    for (const m of NEXT1[last]) {
      path[depth] = m;
      dfs1(depth + 1, togo - 1, twistT[t * 18 + m], flipT[f * 18 + m], sliceT[s * 18 + m], faceOf(m), d1);
      if (counter.nodes >= cap || tried >= PREFIX_CAP) return;
    }
  }
  for (let d1 = 0; d1 < bestLen && d1 <= 13 && counter.nodes < cap; d1++) {
    tried = 0;
    dfs1(0, d1, t0, f0, s0, 6, d1);
  }
  return best;
}

// Whole-cube rotations for multi-axis search (verified in dev/rotations.mjs:
// relabeling commutes with moves, 1080/1080 pairs). PI = facelet permutation,
// COL = old color -> new color, BACK = new face -> old face (for mapping a
// solution back). R1 makes the F/B axis the phase-1 axis; R2 the R/L axis.
const PI1 = [53,52,51,50,49,48,47,46,45,11,14,17,10,13,16,9,12,15,0,1,2,3,4,5,6,7,8,18,19,20,21,22,23,24,25,26,42,39,36,43,40,37,44,41,38,35,34,33,32,31,30,29,28,27];
const SIG1_COL = ['B','R','U','F','L','D'];
const BACK1 = [2,1,3,5,4,0];
const PI2 = [42,39,36,43,40,37,44,41,38,6,3,0,7,4,1,8,5,2,24,21,18,25,22,19,26,23,20,15,12,9,16,13,10,17,14,11,33,30,27,34,31,28,35,32,29,47,50,53,46,49,52,45,48,51];
const SIG2_COL = ['L','U','F','R','D','B'];
const BACK2 = [1,3,2,4,0,5];

// Views as data: the identity view plus the two axis rotations. The main loop
// iterates this array instead of repeating one block per view, so adding a
// view is one array entry. The identity entry is a no-op relabel (pi = 0..53,
// col = the faces themselves, back = the faces themselves).
const IDENTITY_PI = [];
for (let i = 0; i < 54; i++) IDENTITY_PI.push(i);
const IDENTITY_COL = ['U', 'R', 'F', 'D', 'L', 'B'];
const IDENTITY_BACK = [0, 1, 2, 3, 4, 5];
const VIEWS = [
  { pi: IDENTITY_PI, col: IDENTITY_COL, back: IDENTITY_BACK },
  { pi: PI1, col: SIG1_COL, back: BACK1 },
  { pi: PI2, col: SIG2_COL, back: BACK2 },
];

// Relabel a facelet string by a whole-cube rotation: the sticker at position i
// moves to pi[i] and its color is relabeled by col (old face -> new face).
function relabelFacelets(s, pi, col) {
  const out = new Array(54);
  for (let i = 0; i < 54; i++) out[pi[i]] = col[FACES.indexOf(s[i])];
  return out.join('');
}
// Map a solution found in a rotated frame back to the original frame: a move
// on new face f is a move on old face back[f], same power and direction.
function mapMovesBack(seq, back) {
  return seq.map((m) => back[faceOf(m)] * 3 + (m % 3));
}

// Bidirectional (NISS): solve the cube and its inverse; the inverse's solution,
// inverted, solves the original. Keep the shorter of the two.
function solveOne(cube, budget) {
  const total = budget;
  let best = solveCube(cube, (total * 3 / 5) | 0);
  if (best && best.length <= 15) return best; // near-optimal already; save budget
  const inv = inverseCube(cube);
  const r = solveCube(inv, (total * 2 / 5) | 0);
  if (r) {
    const s = r.slice().reverse().map(invMove);
    if (!best || s.length < best.length) best = s;
  }
  return best;
}

// Merge adjacent same-face moves (U U -> U2, U U' -> nothing, ...).
function optimize(seq) {
  const st = [];
  for (const m of seq) {
    const f = faceOf(m), p = (m % 3) + 1;
    if (st.length && st[st.length - 1][0] === f) {
      const np = (st[st.length - 1][1] + p) % 4;
      st.pop();
      if (np) st.push([f, np]);
    } else st.push([f, p]);
  }
  return st.map(([f, p]) => f * 3 + (p - 1));
}

// Validate a solution by replaying it; returns the (optimized) moves or null.
const _vc = new Int8Array(40); // scratch cube for validation
function validated(cube, seq) {
  if (!seq) return null;
  const opt = optimize(seq);
  _vc.set(cube);
  applySeq(_vc, opt, opt.length);
  return isSolved(_vc) ? opt : null;
}

const NODE_BUDGET = 12000000; // nodes per cube, both directions together
const solutionCache = new Map();

for (const id of readdirSync(I).sort()) {
  const facelets = readFileSync(join(I, id, 'cube.txt'), 'utf8').trim();
  let sol = solutionCache.get(facelets);
  if (sol === undefined) {
    const cube = fromFacelets(facelets);
    sol = [];
    if (cube !== null) {
      // One view per axis (U/D, F/B, R/L); the node budget is split evenly
      // across views, so the total work stays bounded. A different axis finds
      // different (often shorter) two-phase solutions; keep the shortest.
      // Later views are skipped once a view found a near-optimal solution.
      const perView = (NODE_BUDGET / VIEWS.length) | 0;
      let best = null;
      for (const v of VIEWS) {
        if (best && best.length <= 15) break;
        const vc = fromFacelets(relabelFacelets(facelets, v.pi, v.col));
        if (vc === null) continue;
        const r = solveOne(vc, perView);
        if (r) {
          const m = mapMovesBack(r, v.back);
          if (!best || m.length < best.length) best = m;
        }
      }
      sol = validated(cube, best) ?? [];
      if (sol.length === 0 && !isSolved(cube)) {
        // Last resort: a plain first solution, so the instance stays answered.
        // Try the cube first, then its inverse (inverted back) — the two
        // directions can differ in how fast the fallback finds a solution.
        const fb = solveCube(cube, 400000);
        sol = validated(cube, fb) ?? [];
        if (sol.length === 0) {
          const inv = inverseCube(cube);
          const fb2 = solveCube(inv, 400000);
          if (fb2) sol = validated(cube, fb2.slice().reverse().map(invMove)) ?? [];
        }
      }
    }
    solutionCache.set(facelets, sol);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), sol.map(moveName).join(' ') + '\n');
}
