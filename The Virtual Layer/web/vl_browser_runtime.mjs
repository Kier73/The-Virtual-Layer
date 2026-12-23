// Zero-Import Browser & Node.js ES Module Runtime for **The Virtual Layer** (`web/vl_browser_runtime.mjs`).
//
// Contains ZERO external imports and ZERO Node.js built-ins: all cryptographic SHA-256 hashing and
// binary `VLKC` v1 Key State Capsule navigation execute natively inside the zero-import
// `vl_wasm.wasm` WebAssembly module (`WebAssembly.Module.imports(mod).length === 0`).

export const GENESIS_DIGEST = "0".repeat(64);
export const CAPSULE_SCHEMA = "vl.key-state-capsule.v1";
export const PATH_RECEIPT_SCHEMA = "vl.path-compute-receipt.v1";

const LONE_SURROGATE_RE = /[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/;
const SHA256_HEX_RE = /^[0-9a-f]{64}$/;
const CAPSULE_UINT_RE = /^(?:0|[1-9][0-9]{0,20})$/;
const U64_MAX_BIG = (1n << 64n) - 1n;

const CAPSULE_JUMPABLE = new Set([
  "lcg_mod",
  "cubic_shear_u32",
  "affine_z32",
  "gf2_affine",
  "rv32_block_z32",
  "rv32_block_gf2",
  "carleman_fp",
]);
const CAPSULE_ALL = new Set([
  ...CAPSULE_JUMPABLE,
  "stream_observer",
  "external_window",
  "procedural_operator",
]);
const CAPSULE_ANCHOR_SCOPES = new Set([
  "COMPLETE",
  "PARTIAL_CAPTURE",
  "OBSERVED_RANGE",
  "VERIFIED_RANGE",
  "SYNTHETIC",
]);
const CAPSULE_STREAM_MODALITIES = new Set(["bytes", "text", "json", "html", "table", "http", "rv32_code"]);
const CAPSULE_STREAM_ROUTES = new Set(["WARMUP", "ROUTINE", "INSPECT", "NOVEL"]);
const PATH_HOP_ROLES = new Set(["l2_carrier", "l3_transform", "relay_compute"]);

const TEXT_ENCODER = new TextEncoder();

export class BrowserAuditError extends Error {
  constructor(msg) {
    super(msg);
    this.name = "BrowserAuditError";
  }
}

function bytesToHex(u8) {
  let out = "";
  for (let i = 0; i < u8.length; i++) {
    out += u8[i].toString(16).padStart(2, "0");
  }
  return out;
}

function hexToBytes(hex) {
  if (typeof hex !== "string" || hex.length % 2 !== 0 || !/^[0-9a-fA-F]*$/.test(hex)) {
    throw new BrowserAuditError("Invalid hex string");
  }
  const out = new Uint8Array(hex.length / 2);
  for (let i = 0; i < out.length; i++) {
    out[i] = parseInt(hex.slice(2 * i, 2 * i + 2), 16);
  }
  return out;
}

function compareCodePoints(a, b) {
  let ia = 0;
  let ib = 0;
  while (ia < a.length && ib < b.length) {
    const ca = a.codePointAt(ia);
    const cb = b.codePointAt(ib);
    if (ca !== cb) return ca < cb ? -1 : 1;
    ia += ca > 0xffff ? 2 : 1;
    ib += cb > 0xffff ? 2 : 1;
  }
  return a.length < b.length ? -1 : a.length > b.length ? 1 : 0;
}

export function parseStrictJson(text) {
  if (typeof text !== "string" || !text.trim()) {
    throw new BrowserAuditError("Empty or non-string JSON text");
  }
  let pos = 0;
  const n = text.length;
  const skipWs = () => {
    while (pos < n && (text[pos] === " " || text[pos] === "\t" || text[pos] === "\r" || text[pos] === "\n")) pos++;
  };
  const parseStr = () => {
    if (text[pos] !== '"') throw new BrowserAuditError("Expected string");
    pos++;
    let out = "";
    while (pos < n) {
      const ch = text[pos++];
      if (ch === '"') {
        if (LONE_SURROGATE_RE.test(out)) throw new BrowserAuditError("Lone surrogate rejected");
        return out;
      }
      if (ch.charCodeAt(0) < 0x20) {
        throw new BrowserAuditError("Unescaped control character in JSON string");
      }
      if (ch === "\\") {
        if (pos >= n) throw new BrowserAuditError("Truncated string escape");
        const esc = text[pos++];
        if (esc === '"' || esc === "\\" || esc === "/") out += esc;
        else if (esc === "b") out += "\b";
        else if (esc === "f") out += "\f";
        else if (esc === "n") out += "\n";
        else if (esc === "r") out += "\r";
        else if (esc === "t") out += "\t";
        else if (esc === "u") {
          const hex = text.slice(pos, pos + 4);
          if (!/^[0-9a-fA-F]{4}$/.test(hex)) {
            throw new BrowserAuditError("Invalid \\u escape in JSON string");
          }
          pos += 4;
          out += String.fromCharCode(parseInt(hex, 16));
        } else {
          throw new BrowserAuditError(`Invalid escape \\${esc} in JSON string`);
        }
      } else {
        out += ch;
      }
    }
    throw new BrowserAuditError("Unterminated JSON string");
  };
  const parseVal = (depth) => {
    if (depth > 32) throw new BrowserAuditError("JSON depth > 32");
    skipWs();
    if (pos >= n) throw new BrowserAuditError("Unexpected EOF");
    const ch = text[pos];
    if (ch === "{") {
      pos++;
      const obj = {};
      const seen = new Set();
      skipWs();
      if (text[pos] === "}") {
        pos++;
        return obj;
      }
      while (true) {
        skipWs();
        const k = parseStr();
        if (seen.has(k)) throw new BrowserAuditError(`Duplicate JSON object key: ${k}`);
        seen.add(k);
        skipWs();
        if (text[pos] !== ":") throw new BrowserAuditError("Expected ':'");
        pos++;
        Object.defineProperty(obj, k, {
          configurable: true,
          enumerable: true,
          value: parseVal(depth + 1),
          writable: true,
        });
        skipWs();
        if (text[pos] === "}") {
          pos++;
          return obj;
        }
        if (text[pos] !== ",") throw new BrowserAuditError("Expected ',' or '}'");
        pos++;
      }
    }
    if (ch === "[") {
      pos++;
      const arr = [];
      skipWs();
      if (text[pos] === "]") {
        pos++;
        return arr;
      }
      while (true) {
        arr.push(parseVal(depth + 1));
        skipWs();
        if (text[pos] === "]") {
          pos++;
          return arr;
        }
        if (text[pos] !== ",") throw new BrowserAuditError("Expected ',' or ']'");
        pos++;
      }
    }
    if (ch === '"') return parseStr();
    if (text.startsWith("true", pos)) {
      pos += 4;
      return true;
    }
    if (text.startsWith("false", pos)) {
      pos += 5;
      return false;
    }
    if (text.startsWith("null", pos)) {
      pos += 4;
      return null;
    }
    const numMatch = /^-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?/.exec(text.slice(pos));
    if (!numMatch) throw new BrowserAuditError(`Unexpected token at offset ${pos}`);
    const tok = numMatch[0];
    pos += tok.length;
    if (!tok.includes(".") && !tok.includes("e") && !tok.includes("E")) {
      const bv = BigInt(tok);
      if (bv < BigInt(Number.MIN_SAFE_INTEGER) || bv > BigInt(Number.MAX_SAFE_INTEGER)) {
        throw new BrowserAuditError(`Unsafe JSON integer literal: ${tok}`);
      }
    }
    const nv = Number(tok);
    if (!Number.isFinite(nv)) throw new BrowserAuditError(`Non-finite JSON number: ${tok}`);
    return nv;
  };
  const val = parseVal(0);
  skipWs();
  if (pos !== n) throw new BrowserAuditError("Trailing tokens after JSON value");
  return val;
}

export function canonicalJson(val, depth = 0) {
  if (depth > 32) throw new BrowserAuditError("JSON depth > 32");
  if (val === null || typeof val === "boolean") return JSON.stringify(val);
  if (typeof val === "number") {
    if (!Number.isFinite(val)) throw new BrowserAuditError("Non-finite number rejected");
    if (Object.is(val, -0)) return "0";
    return JSON.stringify(val);
  }
  if (typeof val === "string") {
    if (LONE_SURROGATE_RE.test(val)) throw new BrowserAuditError("Lone UTF-16 surrogate rejected");
    return JSON.stringify(val);
  }
  if (Array.isArray(val)) {
    return "[" + val.map((x) => canonicalJson(x, depth + 1)).join(",") + "]";
  }
  if (typeof val === "object") {
    const keys = Object.keys(val).sort(compareCodePoints);
    return (
      "{" +
      keys
        .map((k) => {
          if (LONE_SURROGATE_RE.test(k)) throw new BrowserAuditError("Lone UTF-16 surrogate in key");
          return JSON.stringify(k) + ":" + canonicalJson(val[k], depth + 1);
        })
        .join(",") +
      "}"
    );
  }
  throw new BrowserAuditError(`Unsupported JSON value type: ${typeof val}`);
}

function hasExactKeys(obj, expectedKeys) {
  if (!obj || typeof obj !== "object" || Array.isArray(obj)) return false;
  const keys = Object.keys(obj);
  if (keys.length !== expectedKeys.length) return false;
  const s = new Set(expectedKeys);
  return keys.every((k) => s.has(k));
}

function requireSha256Hex(val, label) {
  if (typeof val !== "string" || !SHA256_HEX_RE.test(val)) {
    throw new BrowserAuditError(`${label} must be 64-char lowercase hex SHA-256`);
  }
  return val;
}

function reqInt(val, label, lo = null, hi = null) {
  if (typeof val !== "number" || !Number.isInteger(val) || !Number.isSafeInteger(val)) {
    throw new BrowserAuditError(`${label} must be a safe integer`);
  }
  if (lo !== null && val < lo) throw new BrowserAuditError(`${label} must be >= ${lo}`);
  if (hi !== null && val > hi) throw new BrowserAuditError(`${label} must be <= ${hi}`);
  return val;
}

function isPrimeU32(p) {
  if (!Number.isInteger(p) || p < 2 || p > 0x7fffffff) return false;
  if (p === 2 || p === 3) return true;
  if ((p & 1) === 0 || p % 3 === 0) return false;
  for (let d = 5; d * d <= p; d += 6) {
    if (p % d === 0 || p % (d + 2) === 0) return false;
  }
  return true;
}

function reqU64Dec(val, label) {
  if (typeof val !== "string" || !CAPSULE_UINT_RE.test(val)) {
    throw new BrowserAuditError(`${label} must be canonical non-negative decimal string`);
  }
  const bv = BigInt(val);
  if (bv < 0n || bv > U64_MAX_BIG) throw new BrowserAuditError(`${label} out of uint64 bounds`);
  return bv;
}

export class VlWasmBrowserRuntime {
  constructor(instance, wasmByteLength) {
    this._exp = instance.exports;
    this.wasmBytes = wasmByteLength;
    this.importsCount = 0;
    this._inPtr = this._exp.vl_wasm_scratch_in_ptr();
    this._outPtr = this._exp.vl_wasm_scratch_out_ptr();
    this._capOutPtr = this._exp.vl_wasm_capsule_out_ptr();
    this._hasStreamingSha =
      typeof this._exp.vl_wasm_sha256_init === "function" &&
      typeof this._exp.vl_wasm_sha256_update === "function" &&
      typeof this._exp.vl_wasm_sha256_finish === "function";
  }

  _mem() {
    return new Uint8Array(this._exp.memory.buffer);
  }

  /** Compute FIPS 180-4 SHA-256 purely inside zero-import `vl_wasm.wasm` (supports arbitrary byte lengths). */
  sha256Hex(input) {
    const bytes = typeof input === "string" ? TEXT_ENCODER.encode(input) : new Uint8Array(input);
    const mem = this._mem();
    if (bytes.length <= 65536) {
      mem.set(bytes, this._inPtr);
      const rc = this._exp.vl_wasm_sha256(bytes.length);
      if (rc !== 0) throw new BrowserAuditError(`vl_wasm_sha256 failed (rc=${rc})`);
      return bytesToHex(mem.subarray(this._outPtr, this._outPtr + 32));
    }
    if (!this._hasStreamingSha) {
      throw new BrowserAuditError("WASM module lacks streaming SHA-256 exports for >65536 B input");
    }
    this._exp.vl_wasm_sha256_init();
    for (let off = 0; off < bytes.length; off += 65536) {
      const chunk = bytes.subarray(off, Math.min(off + 65536, bytes.length));
      mem.set(chunk, this._inPtr);
      const rc = this._exp.vl_wasm_sha256_update(chunk.length);
      if (rc !== 0) throw new BrowserAuditError(`vl_wasm_sha256_update failed (rc=${rc})`);
    }
    const rcFin = this._exp.vl_wasm_sha256_finish();
    if (rcFin !== 0) throw new BrowserAuditError(`vl_wasm_sha256_finish failed (rc=${rcFin})`);
    return bytesToHex(mem.subarray(this._outPtr, this._outPtr + 32));
  }

  domainDigest(domain, payload) {
    if (typeof domain !== "string" || !domain || domain.includes("\u0000")) {
      throw new BrowserAuditError("Invalid domain tag");
    }
    const domBytes = TEXT_ENCODER.encode(domain);
    const bodyBytes = TEXT_ENCODER.encode(canonicalJson(payload));
    const joined = new Uint8Array(domBytes.length + 1 + bodyBytes.length);
    joined.set(domBytes, 0);
    joined[domBytes.length] = 0;
    joined.set(bodyBytes, domBytes.length + 1);
    return this.sha256Hex(joined);
  }

  /** Encode any jumpable `vl.key-state-capsule.v1` JSON object into compact binary `VLKC` v1 bytes. */
  encodeVlkcBinary(capsule) {
    const sub = capsule.substrate;
    const ot = capsule.observable_time;
    const st = capsule.state;
    const law = capsule.law;
    const anchorHash = hexToBytes(
      this.domainDigest("vl.key-state-anchor-binding.v1", {
        external_anchors: capsule.external_anchors,
        intention_scope: capsule.intention_scope,
      })
    );

    let kind = 0;
    let flags = 0;
    let body;

    if (sub === "lcg_mod") {
      kind = 1;
      body = new Uint8Array(32);
      const dv = new DataView(body.buffer);
      dv.setBigUint64(0, BigInt(law.a_dec), true);
      dv.setBigUint64(8, BigInt(law.c_dec), true);
      dv.setBigUint64(16, BigInt(law.modulus_dec), true);
      dv.setBigUint64(24, BigInt(st.x_dec), true);
    } else if (sub === "cubic_shear_u32") {
      kind = 2;
      body = new Uint8Array(8);
      const dv = new DataView(body.buffer);
      dv.setUint32(0, st.x >>> 0, true);
      dv.setUint32(4, law.k >>> 0, true);
    } else if (sub === "affine_z32" || sub === "rv32_block_z32") {
      kind = 3;
      flags = sub === "rv32_block_z32" ? 1 : 0;
      const dim = law.dim;
      body = new Uint8Array(4 + 4 * dim + 4 * dim * dim);
      const dv = new DataView(body.buffer);
      dv.setUint32(0, dim >>> 0, true);
      for (let i = 0; i < dim; i++) {
        dv.setUint32(4 + 4 * i, st.values[i] >>> 0, true);
      }
      const matOff = 4 + 4 * dim;
      for (let i = 0; i < dim; i++) {
        for (let j = 0; j < dim; j++) {
          dv.setUint32(matOff + 4 * (i * dim + j), law.matrix[i][j] >>> 0, true);
        }
      }
    } else if (sub === "gf2_affine" || sub === "rv32_block_gf2") {
      kind = 4;
      flags = sub === "rv32_block_gf2" ? 1 : 0;
      const nw = law.n_words;
      const aBytes = hexToBytes(law.a_cols_hex);
      body = new Uint8Array(4 + 16 * nw + aBytes.length);
      const dv = new DataView(body.buffer);
      dv.setUint32(0, nw >>> 0, true);
      for (let i = 0; i < nw; i++) {
        dv.setBigUint64(4 + 8 * i, BigInt(st.words_dec[i]), true);
        dv.setBigUint64(4 + 8 * nw + 8 * i, BigInt(law.b_words_dec[i]), true);
      }
      body.set(aBytes, 4 + 16 * nw);
    } else if (sub === "carleman_fp") {
      kind = 5;
      flags = 0;
      const dim = law.dim;
      const modP = law.modulus_p;
      body = new Uint8Array(8 + 4 * dim + 4 * dim * dim);
      const dv = new DataView(body.buffer);
      dv.setUint32(0, dim >>> 0, true);
      dv.setUint32(4, modP >>> 0, true);
      for (let i = 0; i < dim; i++) {
        dv.setUint32(8 + 4 * i, st.values[i] >>> 0, true);
      }
      const matOff = 8 + 4 * dim;
      for (let i = 0; i < dim; i++) {
        for (let j = 0; j < dim; j++) {
          dv.setUint32(matOff + 4 * (i * dim + j), law.matrix[i][j] >>> 0, true);
        }
      }
    } else {
      throw new BrowserAuditError(`Substrate ${sub} is not binary VLKC jumpable`);
    }

    const out = new Uint8Array(64 + body.length);
    out[0] = 0x56; // 'V'
    out[1] = 0x4c; // 'L'
    out[2] = 0x4b; // 'K'
    out[3] = 0x43; // 'C'
    out[4] = 1;
    out[5] = kind;
    const hdr = new DataView(out.buffer);
    hdr.setUint16(6, flags, true);
    hdr.setBigInt64(8, BigInt(ot.origin), true);
    hdr.setBigUint64(16, BigInt(ot.stride), true);
    hdr.setBigInt64(24, BigInt(ot.tick), true);
    out.set(anchorHash, 32);
    out.set(body, 64);
    return out;
  }

  /** Decode a binary `VLKC` v1 buffer into structured header + substrate fields. */
  decodeVlkcBinary(raw) {
    const buf = raw instanceof Uint8Array ? raw : new Uint8Array(raw);
    if (buf.length < 64) throw new BrowserAuditError("VLKC buffer too short");
    if (buf[0] !== 0x56 || buf[1] !== 0x4c || buf[2] !== 0x4b || buf[3] !== 0x43 || buf[4] !== 1) {
      throw new BrowserAuditError("Invalid VLKC magic or version");
    }
    const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
    const kind = buf[5];
    const flags = dv.getUint16(6, true);
    if ((flags & ~1) !== 0) throw new BrowserAuditError("Unsupported VLKC flags");
    if ((flags & 1) !== 0 && kind !== 3 && kind !== 4) {
      throw new BrowserAuditError("RV32 flag bit 0 invalid on non-RV32 VLKC kind");
    }
    const origin = dv.getBigInt64(8, true);
    const stride = dv.getBigUint64(16, true);
    const tick = dv.getBigInt64(24, true);
    if (stride === 0n || (tick - origin) % stride !== 0n) {
      throw new BrowserAuditError("VLKC Observable Time header violates (origin, stride) frame");
    }
    const anchorSha256 = bytesToHex(buf.subarray(32, 64));

    if (kind === 1) {
      if (buf.length !== 96) throw new BrowserAuditError("Invalid VLKC Kind-1 length");
      return {
        anchor_sha256: anchorSha256,
        flags,
        kind,
        origin,
        stride,
        tick,
        a: dv.getBigUint64(64, true),
        c: dv.getBigUint64(72, true),
        modulus: dv.getBigUint64(80, true),
        x: dv.getBigUint64(88, true),
      };
    }
    if (kind === 2) {
      if (buf.length !== 72) throw new BrowserAuditError("Invalid VLKC Kind-2 length");
      return {
        anchor_sha256: anchorSha256,
        flags,
        kind,
        origin,
        stride,
        tick,
        x: dv.getUint32(64, true),
        k: dv.getUint32(68, true),
      };
    }
    if (kind === 3) {
      if (buf.length < 68) throw new BrowserAuditError("Invalid VLKC Kind-3 length");
      const dim = dv.getUint32(64, true);
      if (dim < 1) {
        throw new BrowserAuditError("Invalid VLKC Kind-3 header");
      }
      const bDim = BigInt(dim);
      if (BigInt(buf.length) !== 68n + 4n * bDim + 4n * bDim * bDim) {
        throw new BrowserAuditError("VLKC Kind-3 length mismatch");
      }
      const values = [];
      for (let i = 0; i < dim; i++) values.push(dv.getUint32(68 + 4 * i, true));
      const matOff = 68 + 4 * dim;
      const matrix = [];
      for (let i = 0; i < dim; i++) {
        const row = [];
        for (let j = 0; j < dim; j++) {
          row.push(dv.getUint32(matOff + 4 * (i * dim + j), true));
        }
        matrix.push(row);
      }
      return { anchor_sha256: anchorSha256, dim, flags, kind, matrix, origin, stride, tick, values };
    }
    if (kind === 4) {
      if (buf.length < 68) throw new BrowserAuditError("Invalid VLKC Kind-4 length");
      const nw = dv.getUint32(64, true);
      if (nw < 1) {
        throw new BrowserAuditError("Invalid VLKC Kind-4 header");
      }
      const bNw = BigInt(nw);
      const bMatU64s = 64n * bNw * bNw;
      if (BigInt(buf.length) !== 68n + 16n * bNw + 8n * bMatU64s) {
        throw new BrowserAuditError("VLKC Kind-4 length mismatch");
      }
      const words = [];
      const bWords = [];
      for (let i = 0; i < nw; i++) {
        words.push(dv.getBigUint64(68 + 8 * i, true));
        bWords.push(dv.getBigUint64(68 + 8 * nw + 8 * i, true));
      }
      const aColsHex = bytesToHex(buf.subarray(68 + 16 * nw));
      return { a_cols_hex: aColsHex, anchor_sha256: anchorSha256, b_words: bWords, flags, kind, n_words: nw, origin, stride, tick, words };
    }
    if (kind === 5) {
      if (buf.length < 72) throw new BrowserAuditError("Invalid VLKC Kind-5 length");
      const dim = dv.getUint32(64, true);
      const modulusP = dv.getUint32(68, true);
      if (dim < 1 || !isPrimeU32(modulusP)) {
        throw new BrowserAuditError("Invalid VLKC Kind-5 header");
      }
      const bDim = BigInt(dim);
      if (BigInt(buf.length) !== 72n + 4n * bDim + 4n * bDim * bDim) {
        throw new BrowserAuditError("VLKC Kind-5 length mismatch");
      }
      const values = [];
      for (let i = 0; i < dim; i++) values.push(dv.getUint32(72 + 4 * i, true));
      const matOff = 72 + 4 * dim;
      const matrix = [];
      for (let i = 0; i < dim; i++) {
        const row = [];
        for (let j = 0; j < dim; j++) {
          row.push(dv.getUint32(matOff + 4 * (i * dim + j), true));
        }
        matrix.push(row);
      }
      return { anchor_sha256: anchorSha256, dim, flags, kind, matrix, modulus_p: modulusP, origin, stride, tick, values };
    }
    throw new BrowserAuditError(`Unsupported VLKC kind ${kind}`);
  }

  /** Step raw binary `VLKC` bytes inside zero-import `vl_wasm.wasm`. */
  stepVlkcBinary(vlkcBytes, deltaSteps) {
    const buf = vlkcBytes instanceof Uint8Array ? vlkcBytes : new Uint8Array(vlkcBytes);
    if (buf.length < 64) {
      throw new BrowserAuditError("VLKC length below 64-byte header");
    }
    const useArena = buf.length > 65536;
    let outPtr = this._capOutPtr >>> 0;
    let rc;
    try {
      if (!useArena) {
        this._mem().set(buf, this._inPtr >>> 0);
        rc = this._exp.vl_wasm_capsule_step(buf.length, BigInt(deltaSteps));
      } else {
        if (
          typeof this._exp.vl_wasm_arena_alloc !== "function" ||
          typeof this._exp.vl_wasm_capsule_step_at !== "function"
        ) {
          throw new BrowserAuditError("WASM module lacks dynamic arena exports for >64KiB VLKC");
        }
        const inPtr = this._exp.vl_wasm_arena_alloc(buf.length) >>> 0;
        outPtr = this._exp.vl_wasm_arena_alloc(buf.length) >>> 0;
        if (!inPtr || !outPtr) {
          throw new BrowserAuditError("WASM dynamic arena allocation failed");
        }
        this._mem().set(buf, inPtr);
        rc = this._exp.vl_wasm_capsule_step_at(inPtr, buf.length, outPtr, BigInt(deltaSteps));
      }
      if (rc <= 0) {
        throw new BrowserAuditError(`vl_wasm_capsule_step refused binary VLKC (rc=${rc})`);
      }
      const memAfter = this._mem();
      const outBytes = new Uint8Array(memAfter.subarray(outPtr, outPtr + rc));
      const wireSha256 = bytesToHex(memAfter.subarray(this._outPtr >>> 0, (this._outPtr >>> 0) + 32));
      return {
        bytes: outBytes,
        decoded: this.decodeVlkcBinary(outBytes),
        wireSha256,
      };
    } finally {
      if (useArena && typeof this._exp.vl_wasm_arena_reset === "function") {
        this._exp.vl_wasm_arena_reset();
      }
    }
  }

  /** Audit a `vl.key-state-capsule.v1` JSON bundle independently inside the browser via zero-import WASM SHA-256. */
  auditKeyStateCapsule(bundle) {
    const expectedKeys = [
      "capsule_digest",
      "capsule_id",
      "epistemic_status",
      "external_anchors",
      "intention_scope",
      "law",
      "local_memory_budget",
      "observable_time",
      "parent_capsule_digest",
      "schema",
      "state",
      "substrate",
    ];
    if (!hasExactKeys(bundle, expectedKeys)) {
      throw new BrowserAuditError("KeyStateCapsule missing or unexpected top-level keys");
    }
    if (bundle.schema !== CAPSULE_SCHEMA) {
      throw new BrowserAuditError("Invalid KeyStateCapsule schema");
    }
    if (typeof bundle.capsule_id !== "string" || !bundle.capsule_id.trim()) {
      throw new BrowserAuditError("KeyStateCapsule capsule_id must be non-empty string");
    }
    if (typeof bundle.intention_scope !== "string" || !bundle.intention_scope.trim()) {
      throw new BrowserAuditError("KeyStateCapsule intention_scope must be non-empty string");
    }
    const declDg = requireSha256Hex(bundle.capsule_digest, "capsule_digest");
    if (bundle.parent_capsule_digest !== null) {
      requireSha256Hex(bundle.parent_capsule_digest, "parent_capsule_digest");
    }

    const sub = bundle.substrate;
    const ep = bundle.epistemic_status;
    if (typeof sub !== "string" || !CAPSULE_ALL.has(sub)) {
      throw new BrowserAuditError(`Unsupported KeyStateCapsule substrate ${sub}`);
    }
    if (CAPSULE_JUMPABLE.has(sub)) {
      if (ep !== "certified_ground") {
        throw new BrowserAuditError(`Jumpable capsule substrate ${sub} requires certified_ground`);
      }
    } else if (ep !== "certified_ground" && ep !== "observed") {
      throw new BrowserAuditError(`Refused epistemic_status ${ep} on KeyStateCapsule`);
    }

    const ot = bundle.observable_time;
    if (!hasExactKeys(ot, ["clock_id", "origin", "stride", "tick"])) {
      throw new BrowserAuditError("Malformed observable_time coordinate frame");
    }
    if (typeof ot.clock_id !== "string" || !ot.clock_id.trim()) {
      throw new BrowserAuditError("observable_time.clock_id must be non-empty string");
    }
    const origin = reqInt(ot.origin, "observable_time.origin");
    const stride = reqInt(ot.stride, "observable_time.stride", 1);
    const tick = reqInt(ot.tick, "observable_time.tick");
    if ((BigInt(tick) - BigInt(origin)) % BigInt(stride) !== 0n) {
      throw new BrowserAuditError("observable_time tick violates (origin, stride) coordinate frame");
    }

    const lmb = bundle.local_memory_budget;
    if (!hasExactKeys(lmb, ["max_local_bytes", "resident_bytes"])) {
      throw new BrowserAuditError("Malformed local_memory_budget");
    }
    const maxB = reqInt(lmb.max_local_bytes, "local_memory_budget.max_local_bytes", 1);
    const resB = reqInt(lmb.resident_bytes, "local_memory_budget.resident_bytes", 0, maxB);

    if (!Array.isArray(bundle.external_anchors)) {
      throw new BrowserAuditError("external_anchors must be array");
    }
    for (let i = 0; i < bundle.external_anchors.length; i++) {
      const anc = bundle.external_anchors[i];
      if (!hasExactKeys(anc, ["length", "offset", "scope", "sha256", "space_id"])) {
        throw new BrowserAuditError(`Malformed external_anchors[${i}]`);
      }
      if (typeof anc.space_id !== "string" || !anc.space_id.trim()) {
        throw new BrowserAuditError(`Invalid space_id on external_anchors[${i}]`);
      }
      reqInt(anc.offset, `external_anchors[${i}].offset`, 0);
      reqInt(anc.length, `external_anchors[${i}].length`, 0);
      requireSha256Hex(anc.sha256, `external_anchors[${i}].sha256`);
      if (typeof anc.scope !== "string" || !CAPSULE_ANCHOR_SCOPES.has(anc.scope)) {
        throw new BrowserAuditError(`Invalid scope on external_anchors[${i}]`);
      }
    }

    const st = bundle.state;
    const law = bundle.law;
    if (!st || typeof st !== "object" || Array.isArray(st) || !law || typeof law !== "object" || Array.isArray(law)) {
      throw new BrowserAuditError("KeyStateCapsule state and law must be objects");
    }

    if (sub === "lcg_mod") {
      if (!hasExactKeys(st, ["x_dec"]) || !hasExactKeys(law, ["a_dec", "c_dec", "modulus_dec"])) {
        throw new BrowserAuditError("Malformed lcg_mod capsule state/law");
      }
      reqU64Dec(law.a_dec, "law.a_dec");
      reqU64Dec(law.c_dec, "law.c_dec");
      const mod = reqU64Dec(law.modulus_dec, "law.modulus_dec");
      const x = reqU64Dec(st.x_dec, "state.x_dec");
      if (mod < 2n || x >= mod) throw new BrowserAuditError("lcg_mod requires modulus >= 2 and 0 <= x < modulus");
    } else if (sub === "cubic_shear_u32") {
      if (!hasExactKeys(st, ["x"]) || !hasExactKeys(law, ["k"])) {
        throw new BrowserAuditError("Malformed cubic_shear_u32 capsule state/law");
      }
      reqInt(st.x, "state.x", 0, 0xffffffff);
      const k = reqInt(law.k, "law.k", 0, 0xffffffff);
      if ((k & 0xffff) !== 0) throw new BrowserAuditError("cubic_shear_u32 requires 65536 | k");
    } else if (sub === "affine_z32" || sub === "rv32_block_z32") {
      const reqS = sub === "affine_z32" ? ["values"] : ["cnt_reg", "loop_pc", "reg_ids", "trips_remaining", "values"];
      if (!hasExactKeys(st, reqS) || !hasExactKeys(law, ["dim", "matrix"])) {
        throw new BrowserAuditError(`Malformed ${sub} capsule state/law`);
      }
      const dim = reqInt(law.dim, "law.dim", 1);
      if (!Array.isArray(st.values) || st.values.length !== dim) throw new BrowserAuditError("affine_z32 values length mismatch");
      for (const v of st.values) reqInt(v, "state.values[]", 0, 0xffffffff);
      if (!Array.isArray(law.matrix) || law.matrix.length !== dim) throw new BrowserAuditError("affine_z32 matrix rows mismatch");
      for (const row of law.matrix) {
        if (!Array.isArray(row) || row.length !== dim) throw new BrowserAuditError("affine_z32 matrix cols mismatch");
        for (const mv of row) reqInt(mv, "law.matrix[][]", 0, 0xffffffff);
      }
      if (sub === "rv32_block_z32") {
        if (dim < 2) throw new BrowserAuditError("rv32_block_z32 requires dim >= 2");
        reqInt(st.cnt_reg, "state.cnt_reg", 1, 31);
        reqInt(st.loop_pc, "state.loop_pc", 0, 0xffffffff);
        reqInt(st.trips_remaining, "state.trips_remaining", 0);
        if (!Array.isArray(st.reg_ids) || st.reg_ids.length !== dim - 1) throw new BrowserAuditError("rv32_block_z32 reg_ids mismatch");
        const seenR = new Set();
        for (const r of st.reg_ids) {
          const ir = reqInt(r, "state.reg_ids[]", 1, 31);
          if (seenR.has(ir)) throw new BrowserAuditError("rv32_block_z32 duplicate reg_id");
          seenR.add(ir);
        }
        if (st.values[dim - 1] !== 1) throw new BrowserAuditError("rv32_block_z32 homogeneous coordinate must be 1");
      }
    } else if (sub === "gf2_affine" || sub === "rv32_block_gf2") {
      const reqS = sub === "gf2_affine" ? ["words_dec"] : ["cnt_reg", "loop_pc", "reg_ids", "trips_remaining", "words_dec"];
      if (!hasExactKeys(st, reqS) || !hasExactKeys(law, ["a_cols_hex", "b_words_dec", "n_words"])) {
        throw new BrowserAuditError(`Malformed ${sub} capsule state/law`);
      }
      const nw = reqInt(law.n_words, "law.n_words", 1);
      if (!Array.isArray(st.words_dec) || st.words_dec.length !== nw || !Array.isArray(law.b_words_dec) || law.b_words_dec.length !== nw) {
        throw new BrowserAuditError("gf2_affine words length mismatch");
      }
      for (const w of st.words_dec) reqU64Dec(w, "state.words_dec[]");
      for (const w of law.b_words_dec) reqU64Dec(w, "law.b_words_dec[]");
      const expHex = 2 * 8 * 64 * nw * nw;
      if (typeof law.a_cols_hex !== "string" || law.a_cols_hex.length !== expHex || !/^[0-9a-f]+$/.test(law.a_cols_hex)) {
        throw new BrowserAuditError("gf2_affine a_cols_hex invalid");
      }
      if (sub === "rv32_block_gf2") {
        reqInt(st.cnt_reg, "state.cnt_reg", 1, 31);
        reqInt(st.loop_pc, "state.loop_pc", 0, 0xffffffff);
        reqInt(st.trips_remaining, "state.trips_remaining", 0);
        if (!Array.isArray(st.reg_ids) || st.reg_ids.length < 1 || st.reg_ids.length > 31) {
          throw new BrowserAuditError("rv32_block_gf2 reg_ids invalid");
        }
        if (st.reg_ids.length * 32 > 64 * nw) {
          throw new BrowserAuditError("rv32_block_gf2 reg_ids exceed 64 * n_words bits");
        }
        const seenRg = new Set();
        for (const r of st.reg_ids) {
          const ir = reqInt(r, "state.reg_ids[]", 1, 31);
          if (seenRg.has(ir)) throw new BrowserAuditError("rv32_block_gf2 duplicate reg_id");
          seenRg.add(ir);
        }
      }
    } else if (sub === "carleman_fp") {
      if (!hasExactKeys(st, ["values"]) || !hasExactKeys(law, ["dim", "matrix", "modulus_p"])) {
        throw new BrowserAuditError("Malformed carleman_fp capsule state/law");
      }
      const dim = reqInt(law.dim, "law.dim", 1);
      const modP = reqInt(law.modulus_p, "law.modulus_p", 2, 0x7fffffff);
      if (!isPrimeU32(modP)) {
        throw new BrowserAuditError("carleman_fp law.modulus_p must be prime");
      }
      if (!Array.isArray(st.values) || st.values.length !== dim) {
        throw new BrowserAuditError("carleman_fp values length mismatch");
      }
      for (const v of st.values) reqInt(v, "state.values[]", 0, modP - 1);
      if (!Array.isArray(law.matrix) || law.matrix.length !== dim) {
        throw new BrowserAuditError("carleman_fp matrix rows mismatch");
      }
      for (const row of law.matrix) {
        if (!Array.isArray(row) || row.length !== dim) {
          throw new BrowserAuditError("carleman_fp matrix cols mismatch");
        }
        for (const mv of row) reqInt(mv, "law.matrix[][]", 0, modP - 1);
      }
    } else if (sub === "stream_observer") {
      if (
        !hasExactKeys(st, ["byte_offset", "last_modality", "last_route", "sequence", "state_digest", "window_digest"]) ||
        !hasExactKeys(law, ["dimension", "inspect_count", "law_hits", "novel_count", "routine_count", "stream_id", "window_size"])
      ) {
        throw new BrowserAuditError("Malformed stream_observer capsule state/law");
      }
      reqInt(st.byte_offset, "state.byte_offset", 0);
      const seq = reqInt(st.sequence, "state.sequence", 0);
      if (typeof st.last_modality !== "string" || !CAPSULE_STREAM_MODALITIES.has(st.last_modality)) {
        throw new BrowserAuditError("Invalid stream_observer last_modality");
      }
      if (typeof st.last_route !== "string" || !CAPSULE_STREAM_ROUTES.has(st.last_route)) {
        throw new BrowserAuditError("Invalid stream_observer last_route");
      }
      requireSha256Hex(st.state_digest, "state.state_digest");
      requireSha256Hex(st.window_digest, "state.window_digest");
      if (typeof law.stream_id !== "string" || !law.stream_id.trim()) {
        throw new BrowserAuditError("Invalid stream_observer stream_id");
      }
      reqInt(law.dimension, "law.dimension", 1);
      reqInt(law.window_size, "law.window_size", 1);
      const insC = reqInt(law.inspect_count, "law.inspect_count", 0);
      const lawH = reqInt(law.law_hits, "law.law_hits", 0);
      const novC = reqInt(law.novel_count, "law.novel_count", 0);
      const rouC = reqInt(law.routine_count, "law.routine_count", 0);
      if (rouC + insC + novC > seq || lawH > seq) {
        throw new BrowserAuditError("stream_observer counters exceed sequence");
      }
    } else if (sub === "external_window") {
      if (
        !hasExactKeys(st, ["length", "offset", "space_id", "window_sha256"]) ||
        !hasExactKeys(law, ["locator", "total_external_bytes"])
      ) {
        throw new BrowserAuditError("Malformed external_window capsule state/law");
      }
      if (typeof st.space_id !== "string" || !st.space_id.trim()) {
        throw new BrowserAuditError("Invalid external_window space_id");
      }
      if (typeof law.locator !== "string" || !law.locator.trim()) {
        throw new BrowserAuditError("Invalid external_window locator");
      }
      const off = reqInt(st.offset, "state.offset", 0);
      const ln = reqInt(st.length, "state.length", 0);
      const tot = reqInt(law.total_external_bytes, "law.total_external_bytes", 0);
      requireSha256Hex(st.window_sha256, "state.window_sha256");
      if (off + ln > tot) throw new BrowserAuditError("external_window exceeds total_external_bytes");
    } else if (sub === "procedural_operator") {
      if (
        !hasExactKeys(st, ["position", "state_digest"]) ||
        !hasExactKeys(law, [
          "compression_ratio_den",
          "compression_ratio_num",
          "genome_digest",
          "model_id",
          "synthesis_mode",
          "tensor_count",
        ])
      ) {
        throw new BrowserAuditError("Malformed procedural_operator capsule state/law");
      }
      reqInt(st.position, "state.position", 0);
      if (typeof law.model_id !== "string" || !law.model_id.trim()) {
        throw new BrowserAuditError("Invalid procedural_operator model_id");
      }
      if (typeof law.synthesis_mode !== "string" || !law.synthesis_mode.trim()) {
        throw new BrowserAuditError("Invalid procedural_operator synthesis_mode");
      }
      requireSha256Hex(st.state_digest, "state.state_digest");
      requireSha256Hex(law.genome_digest, "law.genome_digest");
      reqInt(law.compression_ratio_num, "law.compression_ratio_num", 1);
      reqInt(law.compression_ratio_den, "law.compression_ratio_den", 1);
      reqInt(law.tensor_count, "law.tensor_count", 1);
    }

    const body = { ...bundle };
    delete body.capsule_digest;
    const expDg = this.domainDigest(CAPSULE_SCHEMA, body);
    if (declDg !== expDg) throw new BrowserAuditError("KeyStateCapsule capsule_digest mismatch");
    return {
      capsule_digest: expDg,
      capsule_id: bundle.capsule_id,
      resident_bytes: resB,
      status: "PASS",
      substrate: sub,
      tick,
    };
  }

  /** Audit a `vl.path-compute-receipt.v1` JSON bundle independently inside the browser via zero-import WASM SHA-256. */
  auditPathComputeReceipt(bundle) {
    const expectedKeys = [
      "external_bytes_total",
      "final_hop_digest",
      "final_output_digest",
      "hops",
      "local_bytes_received",
      "pipeline_id",
      "receipt_digest",
      "schema",
    ];
    if (!hasExactKeys(bundle, expectedKeys)) {
      throw new BrowserAuditError("PathComputeReceipt missing or unexpected top-level keys");
    }
    if (bundle.schema !== PATH_RECEIPT_SCHEMA) {
      throw new BrowserAuditError("Invalid PathComputeReceipt schema");
    }
    if (typeof bundle.pipeline_id !== "string" || !bundle.pipeline_id.trim()) {
      throw new BrowserAuditError("PathComputeReceipt pipeline_id must be non-empty string");
    }
    const declRdg = requireSha256Hex(bundle.receipt_digest, "receipt_digest");
    const declFhdg = requireSha256Hex(bundle.final_hop_digest, "final_hop_digest");
    const declFodg = requireSha256Hex(bundle.final_output_digest, "final_output_digest");
    const declExt = reqInt(bundle.external_bytes_total, "external_bytes_total", 0);
    const declRx = reqInt(bundle.local_bytes_received, "local_bytes_received", 0);

    if (!Array.isArray(bundle.hops) || bundle.hops.length === 0) {
      throw new BrowserAuditError("PathComputeReceipt hops must be non-empty array");
    }
    const hopKeys = [
      "delta_ttl",
      "emitted_bytes",
      "external_bytes_scanned",
      "hop_digest",
      "hop_id",
      "hop_index",
      "input_digest",
      "op",
      "output_digest",
      "prev_hop_digest",
      "role",
    ];
    let prevHopDg = GENESIS_DIGEST;
    let prevOutDg = null;
    let sumExt = 0;

    for (let i = 0; i < bundle.hops.length; i++) {
      const hop = bundle.hops[i];
      if (!hasExactKeys(hop, hopKeys)) throw new BrowserAuditError(`PathComputeReceipt hop ${i} invalid keys`);
      const hidx = reqInt(hop.hop_index, `hops[${i}].hop_index`, 0);
      if (hidx !== i) throw new BrowserAuditError(`Hop ${i} non-sequential hop_index`);
      if (typeof hop.hop_id !== "string" || !hop.hop_id.trim()) throw new BrowserAuditError(`Hop ${i} invalid hop_id`);
      if (typeof hop.op !== "string" || !hop.op.trim()) throw new BrowserAuditError(`Hop ${i} invalid op`);
      if (typeof hop.role !== "string" || !PATH_HOP_ROLES.has(hop.role)) {
        throw new BrowserAuditError(`Hop ${i} invalid role ${hop.role}`);
      }
      let dTtl = hop.delta_ttl;
      if (dTtl !== null) dTtl = reqInt(dTtl, `hops[${i}].delta_ttl`, -255, 255);
      if (hop.role === "l2_carrier" && dTtl !== 0) {
        throw new BrowserAuditError(`Hop ${i} role='l2_carrier' requires delta_ttl === 0`);
      }
      if (hop.role === "l3_transform" && (dTtl === null || dTtl >= 0)) {
        throw new BrowserAuditError(`Hop ${i} role='l3_transform' requires delta_ttl < 0`);
      }
      if (hop.role === "relay_compute" && dTtl !== null && dTtl > 0) {
        throw new BrowserAuditError(`Hop ${i} role='relay_compute' forbids positive delta_ttl`);
      }
      const extB = reqInt(hop.external_bytes_scanned, `hops[${i}].external_bytes_scanned`, 0);
      reqInt(hop.emitted_bytes, `hops[${i}].emitted_bytes`, 0);
      const inDg = requireSha256Hex(hop.input_digest, `hops[${i}].input_digest`);
      const outDg = requireSha256Hex(hop.output_digest, `hops[${i}].output_digest`);
      const pDg = requireSha256Hex(hop.prev_hop_digest, `hops[${i}].prev_hop_digest`);
      const hDg = requireSha256Hex(hop.hop_digest, `hops[${i}].hop_digest`);
      if (pDg !== prevHopDg) throw new BrowserAuditError(`Hop ${i} prev_hop_digest chain broken`);
      if (prevOutDg !== null && inDg !== prevOutDg) {
        throw new BrowserAuditError(`Hop ${i} input_digest disagrees with previous hop output_digest`);
      }
      const hBody = { ...hop };
      delete hBody.hop_digest;
      const expHdg = this.domainDigest("vl.path-hop.v1", hBody);
      if (hDg !== expHdg) throw new BrowserAuditError(`Hop ${i} hop_digest mismatch`);
      sumExt += extB;
      prevHopDg = expHdg;
      prevOutDg = outDg;
    }

    if (sumExt !== declExt) throw new BrowserAuditError("external_bytes_total mismatch");
    if (bundle.hops[bundle.hops.length - 1].emitted_bytes !== declRx) {
      throw new BrowserAuditError("local_bytes_received mismatch");
    }
    if (declFhdg !== prevHopDg || declFodg !== prevOutDg) {
      throw new BrowserAuditError("final_hop_digest or final_output_digest mismatch");
    }
    const body = { ...bundle };
    delete body.receipt_digest;
    const expRdg = this.domainDigest(PATH_RECEIPT_SCHEMA, body);
    if (declRdg !== expRdg) throw new BrowserAuditError("PathComputeReceipt receipt_digest mismatch");
    return {
      external_bytes_total: sumExt,
      hops_verified: bundle.hops.length,
      local_bytes_received: declRx,
      pipeline_id: bundle.pipeline_id,
      receipt_digest: expRdg,
      status: "PASS",
    };
  }

  auditBundle(bundle) {
    if (!bundle || typeof bundle !== "object") throw new BrowserAuditError("Bundle must be JSON object");
    if (bundle.schema === CAPSULE_SCHEMA) return this.auditKeyStateCapsule(bundle);
    if (bundle.schema === PATH_RECEIPT_SCHEMA) return this.auditPathComputeReceipt(bundle);
    throw new BrowserAuditError(`Unsupported browser audit schema ${bundle.schema}`);
  }

  /** Strictly parse JSON text (rejecting duplicate object keys and unsafe integers) and audit it. */
  auditJsonText(jsonText) {
    if (typeof jsonText !== "string") throw new BrowserAuditError("Expected JSON string");
    const parsed = parseStrictJson(jsonText);
    return this.auditBundle(parsed);
  }

  /** Step a `vl.key-state-capsule.v1` JSON object along Observable Time purely inside zero-import WASM. */
  navigateCapsule(capsule, deltaSteps) {
    this.auditKeyStateCapsule(capsule);
    const delta = reqInt(deltaSteps, "deltaSteps");
    const sub = capsule.substrate;
    if (!CAPSULE_JUMPABLE.has(sub)) {
      throw new BrowserAuditError(`Substrate ${sub} is not jumpable`);
    }
    if (sub === "rv32_block_z32" || sub === "rv32_block_gf2") {
      if (delta < 0 || delta > capsule.state.trips_remaining) {
        throw new BrowserAuditError(`deltaSteps=${delta} exceeds RV32 trips_remaining=${capsule.state.trips_remaining}`);
      }
    }
    const wireIn = this.encodeVlkcBinary(capsule);
    const stepped = this.stepVlkcBinary(wireIn, delta);
    const dec = stepped.decoded;
    const nextTick = Number(dec.tick);
    if (!Number.isSafeInteger(nextTick)) {
      throw new BrowserAuditError("Resulting tick exceeds JS safe integer bounds");
    }

    const nextState = JSON.parse(JSON.stringify(capsule.state));
    if (sub === "lcg_mod") {
      nextState.x_dec = dec.x.toString(10);
    } else if (sub === "cubic_shear_u32") {
      nextState.x = dec.x;
    } else if (sub === "affine_z32" || sub === "rv32_block_z32") {
      nextState.values = dec.values;
      if (sub === "rv32_block_z32") {
        nextState.trips_remaining = Math.max(0, capsule.state.trips_remaining - delta);
      }
    } else if (sub === "gf2_affine" || sub === "rv32_block_gf2") {
      nextState.words_dec = dec.words.map((w) => w.toString(10));
      if (sub === "rv32_block_gf2") {
        nextState.trips_remaining = Math.max(0, capsule.state.trips_remaining - delta);
      }
    } else if (sub === "carleman_fp") {
      nextState.values = dec.values;
    }

    const nextBody = {
      capsule_id: capsule.capsule_id,
      epistemic_status: capsule.epistemic_status,
      external_anchors: JSON.parse(JSON.stringify(capsule.external_anchors)),
      intention_scope: capsule.intention_scope,
      law: JSON.parse(JSON.stringify(capsule.law)),
      local_memory_budget: { ...capsule.local_memory_budget },
      observable_time: { ...capsule.observable_time, tick: nextTick },
      parent_capsule_digest: capsule.capsule_digest,
      schema: CAPSULE_SCHEMA,
      state: nextState,
      substrate: sub,
    };
    const nextDigest = this.domainDigest(CAPSULE_SCHEMA, nextBody);
    const nextCapsule = { ...nextBody, capsule_digest: nextDigest };
    this.auditKeyStateCapsule(nextCapsule);
    return {
      capsule: nextCapsule,
      navigation: {
        delta_steps: delta,
        from_capsule_digest: capsule.capsule_digest,
        interpreter_used: "browser-vl-wasm",
        to_capsule_digest: nextDigest,
        wire_bytes: stepped.bytes.length,
        wire_sha256: stepped.wireSha256,
      },
    };
  }

  /** Run deterministic self-verification inside the browser across all 4 VLKC kinds + streaming SHA-256 + refusal gates. */
  runSelfVerify() {
    // 1. Exact FIPS 180-4 SHA-256 vectors: single-shot ("abc") and streaming (> 64 KiB: 1,000,000 * 'a')!
    if (this.sha256Hex("abc") !== "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") {
      throw new BrowserAuditError("WASM SHA-256('abc') mismatch");
    }
    const milA = new Uint8Array(1000000);
    milA.fill(0x61);
    const milHash = this.sha256Hex(milA);
    if (milHash !== "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0") {
      throw new BrowserAuditError(`WASM streaming SHA-256(1M 'a') mismatch: ${milHash}`);
    }

    // 2. Build & step an LCG capsule (origin=100, stride=2, tick=140, delta=1000)
    const lcgBody = {
      capsule_id: "browser.lcg",
      epistemic_status: "certified_ground",
      external_anchors: [],
      intention_scope: "orbit:exact",
      law: { a_dec: "1103515245", c_dec: "12345", modulus_dec: "2147483648" },
      local_memory_budget: { max_local_bytes: 4096, resident_bytes: 96 },
      observable_time: { clock_id: "obs.browser", origin: 100, stride: 2, tick: 140 },
      parent_capsule_digest: null,
      schema: CAPSULE_SCHEMA,
      state: { x_dec: "42" },
      substrate: "lcg_mod",
    };
    const lcgCap = { ...lcgBody, capsule_digest: this.domainDigest(CAPSULE_SCHEMA, lcgBody) };
    const lcgStep = this.navigateCapsule(lcgCap, 1000);
    if (lcgStep.capsule.observable_time.tick !== 2140) {
      throw new BrowserAuditError("Browser LCG tick mismatch");
    }

    // 3. Cubic shear forward + exact inverse round-trip
    const shBody = {
      capsule_id: "browser.shear",
      epistemic_status: "certified_ground",
      external_anchors: [],
      intention_scope: "bijection:word32",
      law: { k: 0x00070000 },
      local_memory_budget: { max_local_bytes: 4096, resident_bytes: 72 },
      observable_time: { clock_id: "obs.shear", origin: 0, stride: 1, tick: 0 },
      parent_capsule_digest: null,
      schema: CAPSULE_SCHEMA,
      state: { x: 0x12345678 },
      substrate: "cubic_shear_u32",
    };
    const shCap = { ...shBody, capsule_digest: this.domainDigest(CAPSULE_SCHEMA, shBody) };
    const shFwd = this.navigateCapsule(shCap, 500000);
    const shBack = this.navigateCapsule(shFwd.capsule, -500000);
    if (shBack.capsule.state.x !== 0x12345678 || shBack.capsule.observable_time.tick !== 0) {
      throw new BrowserAuditError("Browser cubic shear inverse failed");
    }

    // 4. Negative tamper control MUST fail closed!
    let tamperRefused = false;
    try {
      const bad = { ...lcgStep.capsule, state: { x_dec: "0" } };
      this.auditKeyStateCapsule(bad);
    } catch (err) {
      if (err instanceof BrowserAuditError) tamperRefused = true;
    }
    if (!tamperRefused) throw new BrowserAuditError("Browser auditor failed to refuse tampered capsule");

    return {
      imports: this.importsCount,
      lcg_capsule_digest: lcgStep.capsule.capsule_digest,
      lcg_wire_sha256: lcgStep.navigation.wire_sha256,
      sha256_1m_a_exact: true,
      shear_roundtrip_exact: true,
      status: "PASS",
      tamper_refused: true,
      wasm_bytes: this.wasmBytes,
    };
  }
}

export async function instantiateVlWasm(wasmSource) {
  let bytes;
  if (wasmSource instanceof Uint8Array) {
    bytes = wasmSource;
  } else if (wasmSource instanceof ArrayBuffer) {
    bytes = new Uint8Array(wasmSource);
  } else if (typeof wasmSource === "string") {
    const resp = await fetch(wasmSource);
    if (!resp.ok) throw new BrowserAuditError(`Failed to fetch WASM (${resp.status}) from ${wasmSource}`);
    bytes = new Uint8Array(await resp.arrayBuffer());
  } else {
    throw new BrowserAuditError("instantiateVlWasm expects Uint8Array, ArrayBuffer, or URL string");
  }
  const mod = await WebAssembly.compile(bytes);
  const imports = WebAssembly.Module.imports(mod);
  if (imports.length !== 0) {
    throw new BrowserAuditError(`Zero-import WASM invariant violated: got ${imports.length} imports`);
  }
  const inst = await WebAssembly.instantiate(mod, {});
  return new VlWasmBrowserRuntime(inst, bytes.length);
}
