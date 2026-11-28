// png-squeeze-01 entry: a lossless PNG recompressor.
//
// Pipeline per image: decode to RGBA; screen the lossless forms (palette orders, grey/RGB/RGBA
// with optional tRNS key) and row-filter choices by zlib level 6, with per-row brute-force
// filter trials for the leading forms; then write the winning filtered data with the
// optimal-parsing DEFLATE below (hash-chain Pareto match candidates, backward dynamic
// programming against the previous round's Huffman lengths, package-merge length-limited
// Huffman codes, entropy-guided block splitting) whenever it beats the level-6 stream.
// The plain scale stream is always a candidate, so the output is never larger than it.
// Node standard library only; every choice is a function of the input bytes, so two runs
// of the same input produce byte-identical files.

import { deflateSync, inflateSync } from 'node:zlib';
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// Optimal-parse DEFLATE compressor (zopfli-style), Node stdlib only, deterministic.
// Exports deflateZlib(data, opts) -> Uint8Array holding a complete zlib stream.
// Method: hash-chain LZ77 match finding; backward dynamic-programming parse priced by the
// Huffman code lengths of the previous parse (iterated); length-limited Huffman via
// package-merge; dynamic vs fixed block chosen by exact bit count; optional block splitting.

// ---------------------------------------------------------------- length/distance tables

const LEN_BASE = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LEN_EXTRA = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
// LEN_SYM[L], LEN_COSTIDX: for a match length L, symbol = 257 + idx.
const LEN_SYM = new Int32Array(259);
const LEN_XBITS = new Int32Array(259);
for (let L = 3; L <= 258; L++) {
  let s = 0;
  while (s < 28 && LEN_BASE[s + 1] <= L) s++;
  LEN_SYM[L] = 257 + s;
  LEN_XBITS[L] = LEN_EXTRA[s];
}
// Run-end lengths: within a run of equal (symbol, extra bits) the cheapest length for a fixed
// distance is the run's largest (suffix costs are non-increasing), so the DP only needs these.
const LEN_RUN_ENDS = [];
for (let L = 3; L <= 258; L++) {
  if (L === 258 || LEN_SYM[L + 1] !== LEN_SYM[L] || LEN_XBITS[L + 1] !== LEN_XBITS[L]) LEN_RUN_ENDS.push(L);
}
const DIST_BASE = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
const DIST_EXTRA = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];
const DIST_SYM = new Int32Array(32769);
for (let d = 1; d <= 32768; d++) {
  let s = 0;
  while (s < 29 && DIST_BASE[s + 1] <= d) s++;
  DIST_SYM[d] = s;
}

// ---------------------------------------------------------------- package-merge Huffman

/** Optimal length-limited code lengths for `freq` (array of counts), max length `maxLen`. */
function huffmanLengths(freq, maxLen) {
  const n = freq.length;
  const lengths = new Int32Array(n);
  const used = [];
  for (let i = 0; i < n; i++) if (freq[i] > 0) used.push(i);
  if (used.length === 0) return lengths;
  if (used.length === 1) { lengths[used[0]] = 1; return lengths; }
  // Package-merge: work with lists of (weight, symbol-set) — implemented with the standard
  // coin-collector formulation on sorted leaves, tracking counts per symbol.
  const leaves = used.map((s) => ({ w: freq[s], syms: [s] })).sort((a, b) => a.w - b.w);
  let level = leaves.map((l) => ({ w: l.w, syms: l.syms }));
  for (let iter = 1; iter < maxLen; iter++) {
    const packaged = [];
    for (let i = 0; i + 1 < level.length; i += 2) {
      packaged.push({ w: level[i].w + level[i + 1].w, syms: level[i].syms.concat(level[i + 1].syms) });
    }
    // Merge packaged with the original leaves, sorted by weight.
    const merged = [];
    let a = 0;
    let b = 0;
    const leafList = leaves;
    while (a < leafList.length || b < packaged.length) {
      if (b >= packaged.length || (a < leafList.length && leafList[a].w <= packaged[b].w)) merged.push(leafList[a++]);
      else merged.push(packaged[b++]);
    }
    level = merged;
  }
  const need = 2 * used.length - 2;
  for (let i = 0; i < need; i++) {
    for (const s of level[i].syms) lengths[s]++;
  }
  return lengths;
}

/** Canonical codes from lengths: returns {codes, maxLen} with codes bit-reversed-ready values. */
function canonicalCodes(lengths) {
  let maxLen = 0;
  for (let i = 0; i < lengths.length; i++) if (lengths[i] > maxLen) maxLen = lengths[i];
  const blCount = new Int32Array(maxLen + 1);
  for (let i = 0; i < lengths.length; i++) if (lengths[i] > 0) blCount[lengths[i]]++;
  const nextCode = new Int32Array(maxLen + 1);
  let code = 0;
  for (let bits = 1; bits <= maxLen; bits++) {
    code = (code + blCount[bits - 1]) << 1;
    nextCode[bits] = code;
  }
  const codes = new Int32Array(lengths.length);
  for (let i = 0; i < lengths.length; i++) {
    if (lengths[i] > 0) codes[i] = nextCode[lengths[i]]++;
  }
  return { codes, maxLen };
}

function reverseBits(code, len) {
  let r = 0;
  for (let i = 0; i < len; i++) { r = (r << 1) | (code & 1); code >>= 1; }
  return r;
}

// ---------------------------------------------------------------- bit writer

class BitWriter {
  constructor() {
    this.bytes = new Uint8Array(1 << 16);
    this.len = 0;
    this.bitbuf = 0;
    this.bitcnt = 0;
  }
  ensure(extra) {
    if (this.len + extra > this.bytes.length) {
      const nb = new Uint8Array(Math.max(this.bytes.length * 2, this.len + extra));
      nb.set(this.bytes.subarray(0, this.len));
      this.bytes = nb;
    }
  }
  bits(value, count) {
    this.bitbuf |= value << this.bitcnt;
    this.bitcnt += count;
    while (this.bitcnt >= 8) {
      this.ensure(1);
      this.bytes[this.len++] = this.bitbuf & 0xff;
      this.bitbuf >>= 8;
      this.bitcnt -= 8;
    }
  }
  huff(code, len) {
    this.bits(reverseBits(code, len), len);
  }
  finish() {
    if (this.bitcnt > 0) {
      this.ensure(1);
      this.bytes[this.len++] = this.bitbuf & 0xff;
      this.bitbuf = 0;
      this.bitcnt = 0;
    }
    return this.bytes.subarray(0, this.len);
  }
}

// ---------------------------------------------------------------- match finding

const HASH_SIZE = 1 << 15;
const HASH_MASK = HASH_SIZE - 1;

function hash3(data, i) {
  return (((data[i] << 16) ^ (data[i + 1] << 8) ^ data[i + 2]) * 0x9e3779b1 >>> 8) & HASH_MASK;
}

/**
 * For every position, find Pareto-optimal candidate matches: walking the hash chain from the
 * nearest distance out, a match is kept when it is strictly longer than every nearer match
 * (so the kept set trades distance against length). Up to 4 candidates per position are
 * stored in lenC/distC (stride 4, zero-padded). Lengths cap at 258 and at the data end.
 */
const CANDS = 4;
function findMatches(data, maxChain, goodLen) {
  const n = data.length;
  const lenC = new Uint16Array(n * CANDS);
  const distC = new Int32Array(n * CANDS);
  const head = new Int32Array(HASH_SIZE).fill(-1);
  const prev = new Int32Array(n).fill(-1);
  for (let i = 0; i < n; i++) {
    const maxLen = Math.min(258, n - i);
    if (maxLen >= 3) {
      const h = hash3(data, i);
      let cand = head[h];
      let tries = 0;
      const base = i * CANDS;
      // Pareto frontier: increasing distance, strictly increasing length.
      const fLen = [0, 0, 0, 0, 0, 0];
      const fDist = [0, 0, 0, 0, 0, 0];
      let fN = 0;
      let bestLen = 0;
      while (cand >= 0 && tries < maxChain) {
        const dist = i - cand;
        if (dist > 32768) break;
        tries++;
        // Quick reject: a kept match must beat bestLen, so it must match at offset bestLen.
        if (bestLen === 0 || data[cand + bestLen] === data[i + bestLen]) {
          let l = 0;
          while (l < maxLen && data[cand + l] === data[i + l]) l++;
          if (l > bestLen) {
            bestLen = l;
            if (fN < CANDS) {
              fLen[fN] = l;
              fDist[fN] = dist;
              fN++;
            } else {
              // Frontier full: append the new longest, evict the interior point with the
              // smallest length gain over its predecessor (the least useful trade-off).
              let evict = 1;
              let evictGain = Infinity;
              for (let k = 1; k < fN - 1; k++) {
                const gain = fLen[k] - fLen[k - 1];
                if (gain < evictGain) { evictGain = gain; evict = k; }
              }
              for (let k = evict; k < fN - 1; k++) { fLen[k] = fLen[k + 1]; fDist[k] = fDist[k + 1]; }
              fLen[fN - 1] = l;
              fDist[fN - 1] = dist;
            }
            if (bestLen >= goodLen || bestLen >= maxLen) break;
          }
        }
        cand = prev[cand];
      }
      for (let k = 0; k < fN; k++) {
        lenC[base + k] = fLen[k];
        distC[base + k] = fDist[k];
      }
      prev[i] = head[h];
      head[h] = i;
    }
  }
  return { lenC, distC };
}

/** The longest candidate length at position i (the last kept Pareto candidate). */
function longestAt(m, i) {
  const base = i * CANDS;
  let l = 0;
  for (let c = 0; c < CANDS; c++) if (m.lenC[base + c] > 0) l = m.lenC[base + c];
  return l;
}

/** Greedy parse (longest match, one-step lazy) returning symbol counts for the initial model. */
function greedyCounts(data, m) {
  const litFreq = new Float64Array(288);
  const distFreq = new Float64Array(30);
  const n = data.length;
  let i = 0;
  while (i < n) {
    const base = i * CANDS;
    let l = 0;
    let d = 0;
    for (let c = 0; c < CANDS; c++) {
      if (m.lenC[base + c] > 0) { l = m.lenC[base + c]; d = m.distC[base + c]; }
    }
    if (l >= 3) {
      // Lazy: take the match only if the next position has no longer match.
      if (i + 1 < n && longestAt(m, i + 1) > l) {
        litFreq[data[i]]++;
        i++;
        continue;
      }
      litFreq[LEN_SYM[l]]++;
      distFreq[DIST_SYM[d]]++;
      i += l;
    } else {
      litFreq[data[i]]++;
      i++;
    }
  }
  litFreq[256] = 1;
  return { litFreq, distFreq };
}

/** Costs (bits) per literal/length symbol and per distance symbol, from code lengths. */
function costsFromLengths(litLen, distLen) {
  const litCost = new Float64Array(288);
  for (let s = 0; s < 288; s++) litCost[s] = litLen[s] > 0 ? litLen[s] : 25;
  const lenCost = new Float64Array(259);
  for (let L = 3; L <= 258; L++) lenCost[L] = litCost[LEN_SYM[L]] + LEN_XBITS[L];
  const distCost = new Float64Array(32769);
  for (let d = 1; d <= 32768; d++) {
    const s = DIST_SYM[d];
    distCost[d] = (distLen[s] > 0 ? distLen[s] : 25) + DIST_EXTRA[s];
  }
  return { litCost, lenCost, distCost };
}

/**
 * Backward DP optimal parse. Returns {choiceLen (Uint16, 0 = literal), choiceDist (Int32),
 * litFreq, distFreq} for the parse under the given costs.
 */
function dpParse(data, m, costs, evalAll = false) {
  const n = data.length;
  const cost = new Float64Array(n + 1);
  const choiceLen = new Uint16Array(n);
  const choiceDist = new Int32Array(n);
  const { litCost, lenCost, distCost } = costs;
  const { lenC, distC } = m;
  cost[n] = 0;
  for (let i = n - 1; i >= 0; i--) {
    let best = litCost[data[i]] + cost[i + 1];
    let bl = 0;
    let bd = 0;
    const base = i * CANDS;
    for (let c = 0; c < CANDS; c++) {
      const Lmax = lenC[base + c];
      if (Lmax < 3) break;
      const d = distC[base + c];
      const dc = distCost[d];
      if (evalAll) {
        for (let L = 3; L <= Lmax; L++) {
          const cc = lenCost[L] + dc + cost[i + L];
          if (cc < best) { best = cc; bl = L; bd = d; }
        }
        continue;
      }
      let hitMax = false;
      for (let r = 0; r < LEN_RUN_ENDS.length; r++) {
        const L = LEN_RUN_ENDS[r];
        if (L > Lmax) break;
        if (L === Lmax) hitMax = true;
        const cc = lenCost[L] + dc + cost[i + L];
        if (cc < best) { best = cc; bl = L; bd = d; }
      }
      if (!hitMax) {
        const cc = lenCost[Lmax] + dc + cost[i + Lmax];
        if (cc < best) { best = cc; bl = Lmax; bd = d; }
      }
    }
    cost[i] = best;
    choiceLen[i] = bl;
    choiceDist[i] = bd;
  }
  // Walk forward, collecting frequencies.
  const litFreq = new Float64Array(288);
  const distFreq = new Float64Array(30);
  let i = 0;
  while (i < n) {
    const l = choiceLen[i];
    if (l === 0) { litFreq[data[i]]++; i++; }
    else {
      litFreq[LEN_SYM[l]]++;
      distFreq[DIST_SYM[choiceDist[i]]]++;
      i += l;
    }
  }
  litFreq[256] = 1;
  return { choiceLen, choiceDist, litFreq, distFreq };
}

// ---------------------------------------------------------------- block encoding

const FIXED_LIT_LEN = new Int32Array(288);
for (let s = 0; s < 288; s++) FIXED_LIT_LEN[s] = s < 144 ? 8 : s < 256 ? 9 : s < 280 ? 7 : 8;
const FIXED_DIST_LEN = new Int32Array(30).fill(5);

const CL_ORDER = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];

/** RLE-encode a code-length sequence; returns symbols [{sym, extra, extraBits}]. */
function rleLengths(seq) {
  const out = [];
  let i = 0;
  while (i < seq.length) {
    const v = seq[i];
    let run = 1;
    while (i + run < seq.length && seq[i + run] === v) run++;
    if (v === 0) {
      let left = run;
      while (left >= 11) {
        const take = Math.min(left, 138);
        out.push({ sym: 18, extra: take - 11, extraBits: 7 });
        left -= take;
      }
      if (left >= 3) {
        out.push({ sym: 17, extra: left - 3, extraBits: 3 });
        left = 0;
      }
      while (left-- > 0) out.push({ sym: 0, extra: 0, extraBits: 0 });
    } else {
      out.push({ sym: v, extra: 0, extraBits: 0 });
      let left = run - 1;
      while (left >= 3) {
        const take = Math.min(left, 6);
        out.push({ sym: 16, extra: take - 3, extraBits: 2 });
        left -= take;
      }
      while (left-- > 0) out.push({ sym: v, extra: 0, extraBits: 0 });
    }
    i += run;
  }
  return out;
}

/** Exact bit cost + emission plan for a dynamic header over the given code lengths. */
function dynamicHeader(litLen, distLen) {
  const seq = [];
  for (let s = 0; s < litLen.length; s++) seq.push(litLen[s]);
  for (let s = 0; s < distLen.length; s++) seq.push(distLen[s]);
  const rle = rleLengths(seq);
  const clFreq = new Float64Array(19);
  for (const r of rle) clFreq[r.sym]++;
  const clLen = huffmanLengths(clFreq, 7);
  // Transmitted CL lengths in CL_ORDER, trimmed of trailing zeros (at least 4).
  let hclen = 19;
  while (hclen > 4 && clLen[CL_ORDER[hclen - 1]] === 0) hclen--;
  let bits = 14 + hclen * 3;
  for (const r of rle) bits += clLen[r.sym] + r.extraBits;
  return { bits, rle, clLen, hclen };
}

function trimLengths(litLen, distLen) {
  let hlit = 257;
  for (let s = 285; s >= 257; s--) if (litLen[s] > 0) { hlit = s + 1; break; }
  let hdist = 1;
  for (let s = 29; s >= 1; s--) if (distLen[s] > 0) { hdist = s + 1; break; }
  return { lit: litLen.subarray(0, Math.max(hlit, 257)), dist: distLen.subarray(0, hdist) };
}

/** Encode the symbol sequence of one block; returns {bytes} of the block (no zlib wrapper). */
function encodeBlock(w, data, choiceLen, choiceDist, from, to, final, litLenFull, distLenFull) {
  const trim = trimLengths(litLenFull, distLenFull);
  const litLen = trim.lit;
  const distLen = trim.dist;
  const dyn = dynamicHeader(litLen, distLen);
  // Fixed block cost estimate.
  let fixedBits = 3;
  {
    let i = from;
    while (i < to) {
      const l = choiceLen[i];
      if (l === 0) { fixedBits += FIXED_LIT_LEN[data[i]]; i++; }
      else {
        fixedBits += FIXED_LIT_LEN[LEN_SYM[l]] + LEN_XBITS[l] + 5 + DIST_EXTRA[DIST_SYM[choiceDist[i]]];
        i += l;
      }
    }
    fixedBits += FIXED_LIT_LEN[256];
  }
  const dynTotal = 3 + dyn.bits + blockDataBits(data, choiceLen, choiceDist, from, to, litLenFull, distLenFull);
  const useDyn = dynTotal <= fixedBits;
  w.bits(final ? 1 : 0, 1);
  w.bits(useDyn ? 2 : 1, 2);
  let litCodes;
  let distCodes;
  let useLitLen;
  let useDistLen;
  if (useDyn) {
    w.bits(litLen.length - 257, 5);
    w.bits(distLen.length - 1, 5);
    w.bits(dyn.hclen - 4, 4);
    const cl = canonicalCodes(dyn.clLen);
    for (let i = 0; i < dyn.hclen; i++) w.bits(dyn.clLen[CL_ORDER[i]], 3);
    for (const r of dyn.rle) {
      w.huff(cl.codes[r.sym], dyn.clLen[r.sym]);
      if (r.extraBits > 0) w.bits(r.extra, r.extraBits);
    }
    useLitLen = litLenFull;
    useDistLen = distLenFull;
  } else {
    useLitLen = FIXED_LIT_LEN;
    useDistLen = FIXED_DIST_LEN;
  }
  litCodes = canonicalCodes(useLitLen);
  distCodes = canonicalCodes(useDistLen);
  let i = from;
  while (i < to) {
    const l = choiceLen[i];
    if (l === 0) {
      w.huff(litCodes.codes[data[i]], useLitLen[data[i]]);
      i++;
    } else {
      const ls = LEN_SYM[l];
      w.huff(litCodes.codes[ls], useLitLen[ls]);
      if (LEN_XBITS[l] > 0) w.bits(l - LEN_BASE[ls - 257], LEN_XBITS[l]);
      const ds = DIST_SYM[choiceDist[i]];
      w.huff(distCodes.codes[ds], useDistLen[ds]);
      if (DIST_EXTRA[ds] > 0) w.bits(choiceDist[i] - DIST_BASE[ds], DIST_EXTRA[ds]);
      i += l;
    }
  }
  w.huff(litCodes.codes[256], useLitLen[256]);
}

function blockDataBits(data, choiceLen, choiceDist, from, to, litLen, distLen) {
  let bits = 0;
  let i = from;
  while (i < to) {
    const l = choiceLen[i];
    if (l === 0) { bits += litLen[data[i]]; i++; }
    else {
      bits += litLen[LEN_SYM[l]] + LEN_XBITS[l] + distLen[DIST_SYM[choiceDist[i]]] + DIST_EXTRA[DIST_SYM[choiceDist[i]]];
      i += l;
    }
  }
  bits += litLen[256];
  return bits;
}

// ---------------------------------------------------------------- block splitting

/** Symbol start positions of a parse: starts[s] = data index of symbol s; starts[S] = n. */
function symbolStarts(data, choiceLen) {
  const starts = [];
  let i = 0;
  while (i < data.length) {
    starts.push(i);
    i += choiceLen[i] === 0 ? 1 : choiceLen[i];
  }
  starts.push(data.length);
  return Int32Array.from(starts);
}

function segmentFreq(data, choiceLen, choiceDist, starts, a, b) {
  const litFreq = new Float64Array(288);
  const distFreq = new Float64Array(30);
  for (let s = a; s < b; s++) {
    const i = starts[s];
    const l = choiceLen[i];
    if (l === 0) litFreq[data[i]]++;
    else {
      litFreq[LEN_SYM[l]]++;
      distFreq[DIST_SYM[choiceDist[i]]]++;
    }
  }
  litFreq[256] = 1;
  return { litFreq, distFreq };
}

/** Bits of one block over symbols [a, b) with its own optimal lengths (dynamic or fixed). */
function segmentPlan(data, choiceLen, choiceDist, starts, a, b) {
  const { litFreq, distFreq } = segmentFreq(data, choiceLen, choiceDist, starts, a, b);
  const litLen = huffmanLengths(litFreq, 15);
  const distLen = huffmanLengths(distFreq, 15);
  fixSingleDist(distLen, distFreq);
  const from = starts[a];
  const to = starts[b];
  const trim = trimLengths(litLen, distLen);
  const dyn = dynamicHeader(trim.lit, trim.dist);
  const dynBits = 3 + dyn.bits + blockDataBits(data, choiceLen, choiceDist, from, to, litLen, distLen);
  let fixedBits = 3 + FIXED_LIT_LEN[256];
  let i = from;
  while (i < to) {
    const l = choiceLen[i];
    if (l === 0) { fixedBits += FIXED_LIT_LEN[data[i]]; i++; }
    else {
      fixedBits += FIXED_LIT_LEN[LEN_SYM[l]] + LEN_XBITS[l] + 5 + DIST_EXTRA[DIST_SYM[choiceDist[i]]];
      i += l;
    }
  }
  return { a, b, bits: Math.min(dynBits, fixedBits), litLen, distLen };
}

/** Recursively split the symbol range where two blocks beat one by a clear margin. */
function splitPlan(data, choiceLen, choiceDist, starts, a, b, depth) {
  const whole = segmentPlan(data, choiceLen, choiceDist, starts, a, b);
  if (depth <= 0 || b - a < 3000) return [whole];
  const mid = (a + b) >> 1;
  const left = segmentPlan(data, choiceLen, choiceDist, starts, a, mid);
  const right = segmentPlan(data, choiceLen, choiceDist, starts, mid, b);
  if (left.bits + right.bits < whole.bits - 40) {
    return [
      ...splitPlan(data, choiceLen, choiceDist, starts, a, mid, depth - 1),
      ...splitPlan(data, choiceLen, choiceDist, starts, mid, b, depth - 1),
    ];
  }
  return [whole];
}

// ---------------------------------------------------------------- top level

function adler32(bytes) {
  let a = 1;
  let b = 0;
  for (let i = 0; i < bytes.length;) {
    const end = Math.min(bytes.length, i + 5552);
    for (; i < end; i++) { a += bytes[i]; b += a; }
    a %= 65521;
    b %= 65521;
  }
  return ((b << 16) | a) >>> 0;
}

/**
 * Compress `data` to a zlib stream with the optimal parser. Options:
 * iterations (DP passes after the greedy seed), maxChain, goodLen.
 * Always at least as good as the returned candidates it is compared against by callers.
 */
function deflateOptimal(data, { iterations = 2, maxChain = 96, goodLen = 96, splitDepth = 3, evalAll = false } = {}) {
  const m = findMatches(data, maxChain, goodLen);
  let { litFreq, distFreq } = greedyCounts(data, m);
  let parse = null;
  for (let it = 0; it < iterations; it++) {
    const litLen = huffmanLengths(litFreq, 15);
    const distLen = huffmanLengths(distFreq, 15);
    const costs = costsFromLengths(litLen, distLen);
    parse = dpParse(data, m, costs, evalAll);
    litFreq = parse.litFreq;
    distFreq = parse.distFreq;
  }
  const starts = symbolStarts(data, parse.choiceLen);
  const plan = splitPlan(data, parse.choiceLen, parse.choiceDist, starts, 0, starts.length - 1, splitDepth);
  const w = new BitWriter();
  plan.forEach((seg, idx) => {
    encodeBlock(w, data, parse.choiceLen, parse.choiceDist, starts[seg.a], starts[seg.b], idx === plan.length - 1, seg.litLen, seg.distLen);
  });
  const body = w.finish();
  const out = new Uint8Array(2 + body.length + 4);
  out[0] = 0x78;
  out[1] = 0xda;
  out.set(body, 2);
  new DataView(out.buffer).setUint32(2 + body.length, adler32(data));
  return out;
}

function fixSingleDist(distLen, distFreq) {
  let used = 0;
  let theOne = -1;
  for (let s = 0; s < 30; s++) if (distFreq[s] > 0) { used++; theOne = s; }
  if (used === 1) {
    // Give an unused symbol the same length so the code is a valid prefix code.
    const other = theOne === 0 ? 1 : 0;
    distLen[other] = distLen[theOne];
  }
}

/** Reference: plain zlib level 9 stream (for comparison in tests). */
function deflateZlib9(data) {
  return deflateSync(data, { level: 9, memLevel: 9 });
}

// ---------------------------------------------------------------- PNG codec

const CRC_TABLE = (() => {
  const table = new Int32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    table[n] = c;
  }
  return table;
})();

function crc32(bytes) {
  let c = 0xffffffff;
  for (let i = 0; i < bytes.length; i++) c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

function chunk(type, data) {
  const out = new Uint8Array(12 + data.length);
  const view = new DataView(out.buffer);
  view.setUint32(0, data.length);
  for (let i = 0; i < 4; i++) out[4 + i] = type.charCodeAt(i);
  out.set(data, 8);
  view.setUint32(8 + data.length, crc32(out.subarray(4, 8 + data.length)));
  return out;
}

function paeth(a, b, c) {
  const p = a + b - c;
  const pa = Math.abs(p - a);
  const pb = Math.abs(p - b);
  const pc = Math.abs(p - c);
  if (pa <= pb && pa <= pc) return a;
  return pb <= pc ? b : c;
}

/** Decode any 8-bit non-interlaced PNG (colour types 0/2/3/4/6) to RGBA bytes. */
function decodeToRgba(bytes) {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let width = 0;
  let height = 0;
  let colourType = 6;
  let plte = null;
  let trns = null;
  const idat = [];
  let at = 8;
  while (at + 8 <= bytes.length) {
    const len = view.getUint32(at);
    const type = String.fromCharCode(bytes[at + 4], bytes[at + 5], bytes[at + 6], bytes[at + 7]);
    const data = bytes.subarray(at + 8, at + 8 + len);
    if (type === 'IHDR') {
      width = view.getUint32(at + 8);
      height = view.getUint32(at + 12);
      colourType = bytes[at + 17];
    } else if (type === 'PLTE') plte = data;
    else if (type === 'tRNS') trns = data;
    else if (type === 'IDAT') idat.push(data);
    else if (type === 'IEND') break;
    at += 12 + len;
  }
  const total = idat.reduce((s, c) => s + c.length, 0);
  const joined = new Uint8Array(total);
  let off = 0;
  for (const c of idat) { joined.set(c, off); off += c.length; }
  const raw = inflateSync(joined);
  const ch = { 0: 1, 2: 3, 3: 1, 4: 2, 6: 4 }[colourType];
  const stride = width * ch;
  const samples = new Uint8Array(height * stride);
  let prev = new Uint8Array(stride);
  for (let y = 0; y < height; y++) {
    const ro = y * (stride + 1);
    const type = raw[ro];
    const row = samples.subarray(y * stride, (y + 1) * stride);
    for (let i = 0; i < stride; i++) {
      const x = raw[ro + 1 + i];
      const a = i >= ch ? row[i - ch] : 0;
      const b = prev[i];
      const c = i >= ch ? prev[i - ch] : 0;
      let v = x;
      if (type === 1) v = x + a;
      else if (type === 2) v = x + b;
      else if (type === 3) v = x + ((a + b) >> 1);
      else if (type === 4) v = x + paeth(a, b, c);
      row[i] = v & 0xff;
    }
    prev = row;
  }
  const rgba = new Uint8Array(width * height * 4);
  const n = width * height;
  if (colourType === 6) rgba.set(samples);
  else if (colourType === 2) {
    const key = trns && trns.length >= 6
      ? [trns[1], trns[3], trns[5]] : null;
    for (let i = 0; i < n; i++) {
      rgba[i * 4] = samples[i * 3];
      rgba[i * 4 + 1] = samples[i * 3 + 1];
      rgba[i * 4 + 2] = samples[i * 3 + 2];
      rgba[i * 4 + 3] = key && samples[i * 3] === key[0] && samples[i * 3 + 1] === key[1] && samples[i * 3 + 2] === key[2] ? 0 : 255;
    }
  } else if (colourType === 0) {
    const key = trns && trns.length >= 2 ? trns[1] : -1;
    for (let i = 0; i < n; i++) {
      const g = samples[i];
      rgba[i * 4] = g;
      rgba[i * 4 + 1] = g;
      rgba[i * 4 + 2] = g;
      rgba[i * 4 + 3] = g === key ? 0 : 255;
    }
  } else if (colourType === 4) {
    for (let i = 0; i < n; i++) {
      const g = samples[i * 2];
      rgba[i * 4] = g;
      rgba[i * 4 + 1] = g;
      rgba[i * 4 + 2] = g;
      rgba[i * 4 + 3] = samples[i * 2 + 1];
    }
  } else if (colourType === 3) {
    for (let i = 0; i < n; i++) {
      const idx = samples[i];
      rgba[i * 4] = plte[idx * 3];
      rgba[i * 4 + 1] = plte[idx * 3 + 1];
      rgba[i * 4 + 2] = plte[idx * 3 + 2];
      rgba[i * 4 + 3] = trns && idx < trns.length ? trns[idx] : 255;
    }
  }
  return { rgba, width, height };
}

// ---------------------------------------------------------------- filtering and forms

function filterRowInto(type, cur, prev, bpp, out) {
  const n = cur.length;
  if (type === 0) { out.set(cur); return; }
  if (type === 1) {
    for (let i = 0; i < n; i++) out[i] = (cur[i] - (i >= bpp ? cur[i - bpp] : 0)) & 0xff;
    return;
  }
  if (type === 2) {
    for (let i = 0; i < n; i++) out[i] = (cur[i] - (prev === null ? 0 : prev[i])) & 0xff;
    return;
  }
  if (type === 3) {
    for (let i = 0; i < n; i++) out[i] = (cur[i] - (((i >= bpp ? cur[i - bpp] : 0) + (prev === null ? 0 : prev[i])) >> 1)) & 0xff;
    return;
  }
  for (let i = 0; i < n; i++) {
    const a = i >= bpp ? cur[i - bpp] : 0;
    const b = prev === null ? 0 : prev[i];
    const c = prev !== null && i >= bpp ? prev[i - bpp] : 0;
    out[i] = (cur[i] - paeth(a, b, c)) & 0xff;
  }
}

function signedSum(row) {
  let s = 0;
  for (let i = 0; i < row.length; i++) {
    const v = row[i];
    s += v < 128 ? v : 256 - v;
  }
  return s;
}

const BRUTE_CONTEXT = 32768;

/** Filtered raw data of `samples` under `choice`: a fixed type, 'minsum', 'pairs' or 'brute'. */
function filtered(samples, width, height, bpp, choice) {
  const stride = width * bpp;
  const raw = new Uint8Array(height * (stride + 1));
  const trial = Array.from({ length: 5 }, (_, t) => {
    const row = new Uint8Array(stride + 1);
    row[0] = t;
    return row;
  });
  const seen = new Uint32Array(65536);
  let stamp = 0;
  for (let y = 0; y < height; y++) {
    const cur = samples.subarray(y * stride, (y + 1) * stride);
    const prev = y === 0 ? null : samples.subarray((y - 1) * stride, y * stride);
    const at = y * (stride + 1);
    if (typeof choice === 'number') {
      raw[at] = choice;
      filterRowInto(choice, cur, prev, bpp, raw.subarray(at + 1, at + 1 + stride));
      continue;
    }
    const before = raw.subarray(Math.max(0, at - BRUTE_CONTEXT), at);
    let type = 0;
    let best = Infinity;
    for (let t = 0; t < 5; t++) {
      filterRowInto(t, cur, prev, bpp, trial[t].subarray(1));
      let cost;
      if (choice === 'minsum') cost = signedSum(trial[t].subarray(1));
      else if (choice === 'pairs') {
        cost = 0;
        stamp++;
        const row = trial[t].subarray(1);
        for (let i = 1; i < row.length; i++) {
          const pair = (row[i - 1] << 8) | row[i];
          if (seen[pair] !== stamp) { seen[pair] = stamp; cost++; }
        }
      } else {
        cost = deflateSync(trial[t], before.length === 0
          ? { level: 4, memLevel: 9 }
          : { level: 4, memLevel: 9, dictionary: Buffer.from(before) }).length;
      }
      if (cost < best) { best = cost; type = t; }
    }
    raw.set(trial[type], at);
  }
  return raw;
}

/** Colour facts of an RGBA image: opacity, greyness, and its colours when there are at most 256. */
function analyse(rgba) {
  const n = rgba.length >>> 2;
  let opaque = true;
  let grey = true;
  const counts = new Map();
  let many = false;
  for (let i = 0, d = 0; i < n; i++, d += 4) {
    if (rgba[d + 3] !== 255) opaque = false;
    if (rgba[d] !== rgba[d + 1] || rgba[d] !== rgba[d + 2]) grey = false;
    if (!many) {
      const word = (rgba[d] | (rgba[d + 1] << 8) | (rgba[d + 2] << 16) | (rgba[d + 3] << 24)) >>> 0;
      const k = counts.get(word);
      if (k === undefined) {
        if (counts.size === 256) many = true;
        else counts.set(word, 1);
      } else counts.set(word, k + 1);
    }
  }
  const colours = many ? null : [...counts.entries()].map(([word, count]) => ({
    rgba: [word & 0xff, (word >>> 8) & 0xff, (word >>> 16) & 0xff, (word >>> 24) & 0xff],
    word,
    count,
  }));
  return { opaque, grey, colours };
}

/** The single fully transparent grey/RGB value usable as a tRNS key, or null. */
function transparentKey(rgba, grey) {
  let key = -1;
  for (let d = 0; d < rgba.length; d += 4) {
    const a = rgba[d + 3];
    if (a === 255) continue;
    if (a !== 0) return null;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (key === -1) key = v;
    else if (key !== v) return null;
  }
  if (key === -1) return null;
  for (let d = 0; d < rgba.length; d += 4) {
    if (rgba[d + 3] !== 255) continue;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (v === key) return null;
  }
  return key;
}

function samplesOf(rgba, ct) {
  const n = rgba.length >>> 2;
  if (ct === 6) return rgba;
  const ch = ct === 0 ? 1 : ct === 4 ? 2 : 3;
  const out = new Uint8Array(n * ch);
  for (let i = 0, d = 0, s = 0; i < n; i++, d += 4, s += ch) {
    if (ct === 0) out[s] = rgba[d];
    else if (ct === 4) { out[s] = rgba[d]; out[s + 1] = rgba[d + 3]; }
    else { out[s] = rgba[d]; out[s + 1] = rgba[d + 1]; out[s + 2] = rgba[d + 2]; }
  }
  return out;
}

/**
 * Palette orders: transparent entries first (by alpha), then by count, by luminance, or by
 * "chain": the most frequent opaque colour first, each next the unused colour nearest to the
 * previous one, so runs of similar indices filter and match well.
 */
function paletteEntries(colours, order) {
  const entries = [...colours];
  const keyOf = (c) => (c.rgba[3] === 255 ? 1 : 0);
  if (order === 'chain') {
    const transparent = entries.filter((c) => c.rgba[3] !== 255).sort((x, y) => x.rgba[3] - y.rgba[3] || x.word - y.word);
    const rest = entries.filter((c) => c.rgba[3] === 255);
    rest.sort((x, y) => y.count - x.count || x.word - y.word);
    const ordered = [...transparent];
    if (rest.length > 0) {
      let current = rest.shift();
      ordered.push(current);
      while (rest.length > 0) {
        let bi = 0;
        let bd = Infinity;
        for (let i = 0; i < rest.length; i++) {
          const c = rest[i];
          const dr = c.rgba[0] - current.rgba[0];
          const dg = c.rgba[1] - current.rgba[1];
          const db = c.rgba[2] - current.rgba[2];
          const d = dr * dr + dg * dg + db * db;
          if (d < bd || (d === bd && c.word < rest[bi].word)) { bd = d; bi = i; }
        }
        current = rest.splice(bi, 1)[0];
        ordered.push(current);
      }
    }
    return ordered;
  }
  const lum = (c) => 299 * c.rgba[0] + 587 * c.rgba[1] + 114 * c.rgba[2];
  return entries.sort((x, y) => {
    const ta = keyOf(x);
    const tb = keyOf(y);
    if (ta !== tb) return ta - tb;
    if (ta === 0 && x.rgba[3] !== y.rgba[3]) return x.rgba[3] - y.rgba[3];
    if (order === 'luminance') return lum(x) - lum(y) || x.word - y.word;
    return y.count - x.count || x.word - y.word;
  });
}

function paletteForm(rgba, colours, order) {
  const entries = paletteEntries(colours, order);
  const index = new Map(entries.map((c, i) => [c.word, i]));
  const plte = new Uint8Array(entries.length * 3);
  let transparent = 0;
  entries.forEach((c, i) => {
    plte[i * 3] = c.rgba[0];
    plte[i * 3 + 1] = c.rgba[1];
    plte[i * 3 + 2] = c.rgba[2];
    if (c.rgba[3] !== 255) transparent = i + 1;
  });
  const trns = transparent === 0 ? null : Uint8Array.from(entries.slice(0, transparent), (c) => c.rgba[3]);
  const n = rgba.length >>> 2;
  const indices = new Uint8Array(n);
  for (let i = 0, d = 0; i < n; i++, d += 4) {
    indices[i] = index.get((rgba[d] | (rgba[d + 1] << 8) | (rgba[d + 2] << 16) | (rgba[d + 3] << 24)) >>> 0);
  }
  return { plte, trns, indices };
}

/** The candidate forms for an image, each with the filter choices worth screening. */
function formsOf(rgba) {
  const { opaque, grey, colours } = analyse(rgba);
  const forms = [];
  if (colours !== null) {
    for (const [order, filters] of [
      ['count', [0]],
      ['luminance', [0, 'minsum', 'brute']],
      ['chain', [0, 'minsum', 'brute']],
    ]) {
      const p = paletteForm(rgba, colours, order);
      forms.push({ colourType: 3, bpp: 1, samples: p.indices, plte: p.plte, trns: p.trns, filters });
    }
    if (!grey) return forms;
  }
  const key = opaque ? null : transparentKey(rgba, grey);
  let ct;
  let trns = null;
  if (grey) {
    ct = opaque || key !== null ? 0 : 4;
    if (key !== null) trns = Uint8Array.of(0, key);
  } else {
    ct = opaque || key !== null ? 2 : 6;
    if (key !== null) trns = Uint8Array.of(0, key >>> 16, 0, (key >>> 8) & 0xff, 0, key & 0xff);
  }
  const bpp = { 0: 1, 2: 3, 4: 2, 6: 4 }[ct];
  forms.push({ colourType: ct, bpp, samples: samplesOf(rgba, ct), plte: null, trns, filters: [0, 1, 2, 4, 'minsum', 'pairs', 'brute'] });
  return forms;
}

const chunkBytesOf = (form) => (form.plte === null ? 0 : 12 + form.plte.length) + (form.trns === null ? 0 : 12 + form.trns.length);

function pngOfForm(width, height, form, idat) {
  const ihdr = new Uint8Array(13);
  const view = new DataView(ihdr.buffer);
  view.setUint32(0, width);
  view.setUint32(4, height);
  ihdr[8] = 8;
  ihdr[9] = form.colourType;
  const parts = [Uint8Array.of(137, 80, 78, 71, 13, 10, 26, 10), chunk('IHDR', ihdr)];
  if (form.plte !== null) parts.push(chunk('PLTE', form.plte));
  if (form.trns !== null) parts.push(chunk('tRNS', form.trns));
  parts.push(chunk('IDAT', idat));
  parts.push(chunk('IEND', new Uint8Array(0)));
  const total = parts.reduce((s, p) => s + p.length, 0);
  const out = new Uint8Array(total);
  let off = 0;
  for (const p of parts) { out.set(p, off); off += p.length; }
  return out;
}

// ---------------------------------------------------------------- the squeeze

const SCREEN_OPTS = { level: 6, memLevel: 8 };

/**
 * Squeeze one RGBA image: screen the forms (zlib level 6, brute-force rows for the leading
 * forms), then write the winner's data with the optimal deflate above whenever it is smaller.
 * The level-6 stream of the no-brute winner is always a candidate, so the result is never
 * larger than the plain scale compressor's file.
 */
function squeeze(rgba, width, height) {
  const forms = formsOf(rgba);
  // Stage 1: screen without brute force; the winner is the scale compressor's own file.
  let scaleBest = null; // {form, data, stream, bytes}
  const stage1 = [];
  for (const form of forms) {
    const chunks = chunkBytesOf(form);
    for (const choice of form.filters) {
      if (choice === 'brute') continue;
      const data = filtered(form.samples, width, height, form.bpp, choice);
      const stream = deflateSync(data, SCREEN_OPTS);
      const bytes = stream.length + chunks;
      stage1.push({ form, choice, data, bytes });
      if (scaleBest === null || bytes < scaleBest.bytes) scaleBest = { form, data, stream: new Uint8Array(stream), bytes };
    }
  }
  // Stage 2: brute-force rows for the leading form (and a second palette form when the two
  // leaders are both palettes, whose rows are cheap to brute-force).
  const byForm = new Map();
  for (const s of stage1) {
    const cur = byForm.get(s.form);
    if (cur === undefined || s.bytes < cur.bytes) byForm.set(s.form, s);
  }
  const leaders = [...byForm.values()].sort((a, b) => a.bytes - b.bytes);
  const bruteForms = [leaders[0].form];
  if (leaders.length > 1 && leaders[0].form.colourType === 3 && leaders[1].form.colourType === 3) {
    bruteForms.push(leaders[1].form);
  }
  // Final candidates for the optimal deflate: the screen winner once brute-force data is
  // weighed in (level 6, the reference's own criterion). Small images also encode the
  // runner-up data set; large ones encode only the winner, to bound the total work.
  const weighed = [{ form: scaleBest.form, data: scaleBest.data, bytes: scaleBest.bytes }];
  for (const form of bruteForms) {
    const bestOfForm = byForm.get(form);
    if (bestOfForm.data !== scaleBest.data) weighed.push({ form, data: bestOfForm.data, bytes: bestOfForm.bytes });
    if (form.filters.includes('brute')) {
      const data = filtered(form.samples, width, height, form.bpp, 'brute');
      const bytes = deflateSync(data, SCREEN_OPTS).length + chunkBytesOf(form);
      weighed.push({ form, data, bytes });
    }
  }
  weighed.sort((a, b) => a.bytes - b.bytes);
  const candData = [weighed[0]];
  if (weighed[0].data.length <= 1500000 && weighed.length > 1) candData.push(weighed[1]);
  let bestFile = pngOfForm(width, height, scaleBest.form, scaleBest.stream);
  for (const cand of candData) {
    const big = cand.data.length > 1500000;
    const stream = deflateOptimal(cand.data, big
      ? { iterations: 2, maxChain: 224, goodLen: 258, splitDepth: 2 }
      : { iterations: 3, maxChain: 224, goodLen: 258, splitDepth: 2 });
    const file = pngOfForm(width, height, cand.form, stream);
    if (file.length < bestFile.length) bestFile = file;
  }
  return bestFile;
}

// ---------------------------------------------------------------- main

const inputDir = process.argv[2] || '/input';
const outputDir = process.argv[3] || '/output';
mkdirSync(outputDir, { recursive: true });
const ids = readdirSync(inputDir, { withFileTypes: true })
  .filter((e) => e.isDirectory())
  .map((e) => e.name)
  .sort();
for (const id of ids) {
  const bytes = new Uint8Array(readFileSync(join(inputDir, id, 'image.png')));
  const { rgba, width, height } = decodeToRgba(bytes);
  const out = squeeze(rgba, width, height);
  mkdirSync(join(outputDir, id), { recursive: true });
  writeFileSync(join(outputDir, id, 'image.png'), out);
}
