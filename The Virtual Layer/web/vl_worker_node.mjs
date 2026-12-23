// Zero-Import Browser & Node.js ES Module Compute-Node Worker for **The Virtual Layer** (`web/vl_worker_node.mjs`).
//
// Contains ZERO external imports and ZERO Node.js built-ins: all binary `VLKC` v1 Key State Capsule
// stepping and streaming FIPS 180-4 SHA-256 hashing execute natively inside the zero-import
// `vl_wasm.wasm` WebAssembly module (`WebAssembly.Module.imports(mod).length === 0`).

export const ADDRESS_SPACE_SIZE = 16_777_216; // 2^24 addressable virtual loci
export const MAX_LOCUS_ID = ADDRESS_SPACE_SIZE - 1;
export const MAX_VLKC_BYTES = 65536;
export const MIN_VLKC_BYTES = 64;

export const VALID_MESH_SUBSTRATES = new Set([
  "browser_wasm",
  "node_wasm",
  "rust_native",
  "python_exact",
  "wsl2_loopback",
  "gpu_cuda",
  "gcpu_drive",
  "remote_peer",
]);

const TEXT_ENCODER = new TextEncoder();
const B64_ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
const B64_LOOKUP = new Int16Array(128).fill(-1);
for (let i = 0; i < B64_ALPHABET.length; i++) {
  B64_LOOKUP[B64_ALPHABET.charCodeAt(i)] = i;
}

export class MeshWorkerError extends Error {
  constructor(msg, { status = null, details = null } = {}) {
    super(msg);
    this.name = "MeshWorkerError";
    this.status = status;
    this.details = details;
  }
}

function bytesToHex(u8) {
  let out = "";
  for (let i = 0; i < u8.length; i++) {
    out += u8[i].toString(16).padStart(2, "0");
  }
  return out;
}

/** Strict RFC 4648 base64 encoder working identically in Browser & Node without Node Buffer. */
export function bytesToBase64(input) {
  const u8 = input instanceof Uint8Array ? input : new Uint8Array(input);
  const len = u8.length;
  if (len === 0) return "";
  let out = "";
  let i = 0;
  for (; i + 2 < len; i += 3) {
    const n = (u8[i] << 16) | (u8[i + 1] << 8) | u8[i + 2];
    out +=
      B64_ALPHABET[(n >>> 18) & 63] +
      B64_ALPHABET[(n >>> 12) & 63] +
      B64_ALPHABET[(n >>> 6) & 63] +
      B64_ALPHABET[n & 63];
  }
  const rem = len - i;
  if (rem === 1) {
    const n = u8[i] << 16;
    out += B64_ALPHABET[(n >>> 18) & 63] + B64_ALPHABET[(n >>> 12) & 63] + "==";
  } else if (rem === 2) {
    const n = (u8[i] << 16) | (u8[i + 1] << 8);
    out +=
      B64_ALPHABET[(n >>> 18) & 63] +
      B64_ALPHABET[(n >>> 12) & 63] +
      B64_ALPHABET[(n >>> 6) & 63] +
      "=";
  }
  return out;
}

/** Strict RFC 4648 base64 decoder rejecting invalid characters, lengths, or non-zero padding bits. */
export function base64ToBytes(b64) {
  if (typeof b64 !== "string") {
    throw new MeshWorkerError("Base64 input must be a string");
  }
  const len = b64.length;
  if (len === 0) return new Uint8Array(0);
  if (len % 4 !== 0) {
    throw new MeshWorkerError("Invalid base64 length");
  }
  let pad = 0;
  if (b64[len - 1] === "=") pad++;
  if (b64[len - 2] === "=") pad++;
  const outLen = (len / 4) * 3 - pad;
  const out = new Uint8Array(outLen);
  let outOff = 0;

  for (let i = 0; i < len; i += 4) {
    const c0 = b64.charCodeAt(i);
    const c1 = b64.charCodeAt(i + 1);
    const c2 = b64.charCodeAt(i + 2);
    const c3 = b64.charCodeAt(i + 3);
    const isLast = i + 4 === len;

    const v0 = c0 < 128 ? B64_LOOKUP[c0] : -1;
    const v1 = c1 < 128 ? B64_LOOKUP[c1] : -1;
    if (v0 < 0 || v1 < 0) throw new MeshWorkerError("Invalid base64 character");

    if (isLast && pad === 2) {
      if (c2 !== 61 || c3 !== 61) throw new MeshWorkerError("Invalid base64 padding");
      if ((v1 & 0x0f) !== 0) throw new MeshWorkerError("Non-canonical base64 padding bits");
      out[outOff++] = (v0 << 2) | (v1 >>> 4);
    } else if (isLast && pad === 1) {
      const v2 = c2 < 128 ? B64_LOOKUP[c2] : -1;
      if (v2 < 0 || c3 !== 61) throw new MeshWorkerError("Invalid base64 padding");
      if ((v2 & 0x03) !== 0) throw new MeshWorkerError("Non-canonical base64 padding bits");
      const n = (v0 << 18) | (v1 << 12) | (v2 << 6);
      out[outOff++] = (n >>> 16) & 0xff;
      out[outOff++] = (n >>> 8) & 0xff;
    } else {
      const v2 = c2 < 128 ? B64_LOOKUP[c2] : -1;
      const v3 = c3 < 128 ? B64_LOOKUP[c3] : -1;
      if (v2 < 0 || v3 < 0) throw new MeshWorkerError("Invalid base64 character");
      const n = (v0 << 18) | (v1 << 12) | (v2 << 6) | v3;
      out[outOff++] = (n >>> 16) & 0xff;
      out[outOff++] = (n >>> 8) & 0xff;
      out[outOff++] = n & 0xff;
    }
  }
  return out;
}

/** Infer canonical VLKC substrate name from a validated binary `VLKC` v1 header. */
export function vlkcSubstrateFromHeader(buf) {
  if (!(buf instanceof Uint8Array) || buf.length < MIN_VLKC_BYTES) {
    throw new MeshWorkerError("VLKC buffer too short");
  }
  if (buf[0] !== 0x56 || buf[1] !== 0x4c || buf[2] !== 0x4b || buf[3] !== 0x43 || buf[4] !== 1) {
    throw new MeshWorkerError("Invalid VLKC v1 magic or version");
  }
  const kind = buf[5];
  const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  const flags = dv.getUint16(6, true);
  if ((flags & ~1) !== 0) {
    throw new MeshWorkerError(`Unsupported VLKC flags: ${flags}`);
  }
  if (kind === 1) return "lcg_mod";
  if (kind === 2) return "cubic_shear_u32";
  if (kind === 3) return (flags & 1) !== 0 ? "rv32_block_z32" : "affine_z32";
  if (kind === 4) return (flags & 1) !== 0 ? "rv32_block_gf2" : "gf2_affine";
  if (kind === 5) return "carleman_fp";
  throw new MeshWorkerError(`Unsupported VLKC kind: ${kind}`);
}

/**
 * Lightweight zero-import wrapper around `vl_wasm.wasm` exposing:
 * - streaming FIPS 180-4 SHA-256 (`sha256Hex`)
 * - native binary `VLKC` v1 stepping (`stepVlkcBinary`)
 */
export class VlWasmWorkerRuntime {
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
    this._hasNeuralFwht =
      typeof this._exp.vl_wasm_fwht_f32 === "function" &&
      typeof this._exp.vl_wasm_neural_f32_ptr === "function" &&
      typeof this._exp.vl_wasm_neural_f32_cap === "function";
    this._neuralF32Ptr = this._hasNeuralFwht ? this._exp.vl_wasm_neural_f32_ptr() : 0;
    this._neuralF32Cap = this._hasNeuralFwht ? this._exp.vl_wasm_neural_f32_cap() : 0;
    this._hasFlashMerge =
      typeof this._exp.vl_wasm_online_flash_merge_f64 === "function" &&
      typeof this._exp.vl_wasm_flash_m_a_ptr === "function" &&
      typeof this._exp.vl_wasm_flash_l_a_ptr === "function" &&
      typeof this._exp.vl_wasm_flash_o_a_ptr === "function" &&
      typeof this._exp.vl_wasm_flash_m_b_ptr === "function" &&
      typeof this._exp.vl_wasm_flash_l_b_ptr === "function" &&
      typeof this._exp.vl_wasm_flash_o_b_ptr === "function" &&
      typeof this._exp.vl_wasm_flash_max_queries === "function" &&
      typeof this._exp.vl_wasm_flash_max_o_elems === "function";
    this._flashMAPtr = this._hasFlashMerge ? this._exp.vl_wasm_flash_m_a_ptr() : 0;
    this._flashLAPtr = this._hasFlashMerge ? this._exp.vl_wasm_flash_l_a_ptr() : 0;
    this._flashOAPtr = this._hasFlashMerge ? this._exp.vl_wasm_flash_o_a_ptr() : 0;
    this._flashMBPtr = this._hasFlashMerge ? this._exp.vl_wasm_flash_m_b_ptr() : 0;
    this._flashLBPtr = this._hasFlashMerge ? this._exp.vl_wasm_flash_l_b_ptr() : 0;
    this._flashOBPtr = this._hasFlashMerge ? this._exp.vl_wasm_flash_o_b_ptr() : 0;
    this._flashMaxQueries = this._hasFlashMerge ? this._exp.vl_wasm_flash_max_queries() : 0;
    this._flashMaxOElems = this._hasFlashMerge ? this._exp.vl_wasm_flash_max_o_elems() : 0;
    this._hasFab16mHrw = typeof this._exp.vl_wasm_fab16m_hrw_select === "function";
  }

  _mem() {
    return new Uint8Array(this._exp.memory.buffer);
  }

  /** Compute FIPS 180-4 SHA-256 purely inside zero-import `vl_wasm.wasm` (streaming for arbitrary sizes). */
  sha256Hex(input) {
    const bytes = typeof input === "string" ? TEXT_ENCODER.encode(input) : new Uint8Array(input);
    const mem = this._mem();
    if (this._hasStreamingSha) {
      this._exp.vl_wasm_sha256_init();
      for (let off = 0; off < bytes.length; off += MAX_VLKC_BYTES) {
        const chunk = bytes.subarray(off, Math.min(off + MAX_VLKC_BYTES, bytes.length));
        mem.set(chunk, this._inPtr);
        const rc = this._exp.vl_wasm_sha256_update(chunk.length);
        if (rc !== 0) throw new MeshWorkerError(`vl_wasm_sha256_update failed (rc=${rc})`);
      }
      const rcFin = this._exp.vl_wasm_sha256_finish();
      if (rcFin !== 0) throw new MeshWorkerError(`vl_wasm_sha256_finish failed (rc=${rcFin})`);
      return bytesToHex(mem.subarray(this._outPtr, this._outPtr + 32));
    }
    if (bytes.length > MAX_VLKC_BYTES) {
      throw new MeshWorkerError("WASM module lacks streaming SHA-256 exports for >65536 B input");
    }
    mem.set(bytes, this._inPtr);
    const rc = this._exp.vl_wasm_sha256(bytes.length);
    if (rc !== 0) throw new MeshWorkerError(`vl_wasm_sha256 failed (rc=${rc})`);
    return bytesToHex(mem.subarray(this._outPtr, this._outPtr + 32));
  }

  /** Step raw binary `VLKC` v1 bytes `deltaSteps` natively inside zero-import `vl_wasm.wasm`. */
  stepVlkcBinary(vlkcBytes, deltaSteps) {
    const buf = vlkcBytes instanceof Uint8Array ? vlkcBytes : new Uint8Array(vlkcBytes);
    if (buf.length < MIN_VLKC_BYTES) {
      throw new MeshWorkerError(`VLKC length ${buf.length} below minimum ${MIN_VLKC_BYTES}`);
    }
    vlkcSubstrateFromHeader(buf);
    const useArena = buf.length > MAX_VLKC_BYTES;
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
          throw new MeshWorkerError("WASM module lacks dynamic arena exports for >64KiB VLKC");
        }
        const inPtr = this._exp.vl_wasm_arena_alloc(buf.length) >>> 0;
        outPtr = this._exp.vl_wasm_arena_alloc(buf.length) >>> 0;
        if (!inPtr || !outPtr) {
          throw new MeshWorkerError("WASM dynamic arena allocation failed");
        }
        this._mem().set(buf, inPtr);
        rc = this._exp.vl_wasm_capsule_step_at(inPtr, buf.length, outPtr, BigInt(deltaSteps));
      }
      if (rc <= 0) {
        throw new MeshWorkerError(`vl_wasm_capsule_step refused binary VLKC (rc=${rc})`);
      }
      const memAfter = this._mem();
      const outBytes = new Uint8Array(memAfter.subarray(outPtr, outPtr + rc));
      const stepWireSha256 = bytesToHex(memAfter.subarray(this._outPtr >>> 0, (this._outPtr >>> 0) + 32));
      return {
        bytes: outBytes,
        wireSha256: stepWireSha256,
      };
    } finally {
      if (useArena && typeof this._exp.vl_wasm_arena_reset === "function") {
        this._exp.vl_wasm_arena_reset();
      }
    }
  }

  /** Execute exact in-place O(d R log R) Sylvester FWHT along axis 0 inside zero-import vl_wasm.wasm. */
  fwhtF32(matrix, rows, cols, normalize = false) {
    if (!this._hasNeuralFwht) {
      throw new MeshWorkerError("WASM module lacks Stage 18 vl_wasm_fwht_f32 exports");
    }
    if (
      typeof rows !== "number" ||
      !Number.isInteger(rows) ||
      rows < 1 ||
      (rows & (rows - 1)) !== 0
    ) {
      throw new MeshWorkerError(`FWHT rows must be a power of 2 >= 1, got ${rows}`);
    }
    if (typeof cols !== "number" || !Number.isInteger(cols) || cols < 1) {
      throw new MeshWorkerError(`FWHT cols must be an integer >= 1, got ${cols}`);
    }
    const elems = rows * cols;
    if (!Number.isSafeInteger(elems) || elems > this._neuralF32Cap) {
      throw new MeshWorkerError(
        `FWHT matrix element count ${elems} exceeds WASM capacity ${this._neuralF32Cap}`
      );
    }
    let normFlag;
    if (typeof normalize === "boolean") {
      normFlag = normalize ? 1 : 0;
    } else if (normalize === 0 || normalize === 1) {
      normFlag = normalize;
    } else {
      throw new MeshWorkerError("FWHT normalize flag must be boolean or 0/1");
    }

    const flat = _flattenFloat32Matrix(matrix, rows, cols);
    const view = new Float32Array(this._exp.memory.buffer, this._neuralF32Ptr, elems);
    view.set(flat);
    const rc = this._exp.vl_wasm_fwht_f32(rows, cols, normFlag);
    if (rc !== 0) {
      throw new MeshWorkerError(`vl_wasm_fwht_f32 rejected matrix (rc=${rc})`);
    }
    return new Float32Array(this._exp.memory.buffer, this._neuralF32Ptr, elems).slice();
  }

  /** Execute exact associative FP64 OnlineFlashStreamState monoid merge inside zero-import vl_wasm.wasm. */
  onlineFlashMergeF64(stateA, stateB) {
    if (!this._hasFlashMerge) {
      throw new MeshWorkerError("WASM module lacks Stage 18 vl_wasm_online_flash_merge_f64 exports");
    }
    const a = _unpackFlashState(stateA, "stateA");
    const b = _unpackFlashState(stateB, "stateB");
    if (a.nQueries !== b.nQueries || a.dVal !== b.dVal) {
      throw new MeshWorkerError(
        `Mismatched flash state shapes: (${a.nQueries}, ${a.dVal}) vs (${b.nQueries}, ${b.dVal})`
      );
    }
    const nQ = a.nQueries;
    const dV = a.dVal;
    const oElems = nQ * dV;
    if (nQ > this._flashMaxQueries || oElems > this._flashMaxOElems) {
      throw new MeshWorkerError(
        `Flash merge dims (${nQ}, ${dV}) exceed WASM capacity (${this._flashMaxQueries}, ${this._flashMaxOElems})`
      );
    }
    if (nQ === 0) {
      return {
        n_queries: 0,
        d_val: dV,
        m: new Float64Array(0),
        l: new Float64Array(0),
        o: new Float64Array(0),
        normalized: new Float64Array(0),
      };
    }

    const buf = this._exp.memory.buffer;
    new Float64Array(buf, this._flashMAPtr, nQ).set(a.m);
    new Float64Array(buf, this._flashLAPtr, nQ).set(a.l);
    new Float64Array(buf, this._flashOAPtr, oElems).set(a.o);
    new Float64Array(buf, this._flashMBPtr, nQ).set(b.m);
    new Float64Array(buf, this._flashLBPtr, nQ).set(b.l);
    new Float64Array(buf, this._flashOBPtr, oElems).set(b.o);

    const rc = this._exp.vl_wasm_online_flash_merge_f64(nQ, dV);
    if (rc !== 0) {
      throw new MeshWorkerError(`vl_wasm_online_flash_merge_f64 rejected state (rc=${rc})`);
    }
    const outBuf = this._exp.memory.buffer;
    const outM = new Float64Array(outBuf, this._flashMAPtr, nQ).slice();
    const outL = new Float64Array(outBuf, this._flashLAPtr, nQ).slice();
    const outO = new Float64Array(outBuf, this._flashOAPtr, oElems).slice();
    const normalized = new Float64Array(oElems);
    for (let q = 0; q < nQ; q++) {
      const denom = outL[q];
      const base = q * dV;
      if (denom > 0.0) {
        const inv = 1.0 / denom;
        for (let j = 0; j < dV; j++) {
          normalized[base + j] = outO[base + j] * inv;
        }
      }
    }
    return {
      n_queries: nQ,
      d_val: dV,
      m: outM,
      l: outL,
      o: outO,
      normalized,
    };
  }

  /** Execute deterministic 24-bit FAB-16M HRW Rendezvous selection inside zero-import vl_wasm.wasm. */
  fab16mHrwSelect(locusId, peerHashes) {
    if (!this._hasFab16mHrw) {
      throw new MeshWorkerError("WASM module lacks Stage 18 vl_wasm_fab16m_hrw_select exports");
    }
    if (
      typeof locusId !== "number" ||
      !Number.isInteger(locusId) ||
      !Number.isSafeInteger(locusId) ||
      locusId < 0 ||
      locusId > MAX_LOCUS_ID
    ) {
      throw new MeshWorkerError(`locusId must be an integer in [0, ${MAX_LOCUS_ID}]`);
    }
    const packed = _packPeerHashes(peerHashes);
    const peerCount = packed.length / 32;
    if (packed.length > MAX_VLKC_BYTES) {
      throw new MeshWorkerError(`Packed peerHashes exceeds WASM scratch buffer (${MAX_VLKC_BYTES} B)`);
    }
    const mem = this._mem();
    mem.set(packed, this._inPtr);
    const idx = this._exp.vl_wasm_fab16m_hrw_select(locusId, peerCount);
    if (idx < 0) {
      throw new MeshWorkerError(`vl_wasm_fab16m_hrw_select rejected inputs (rc=${idx})`);
    }
    return idx;
  }
}

function _flattenFloat32Matrix(matrix, rows, cols) {
  const elems = rows * cols;
  if (matrix instanceof Float32Array) {
    if (matrix.length !== elems) {
      throw new MeshWorkerError(`Expected Float32Array of length ${elems}, got ${matrix.length}`);
    }
    return matrix;
  }
  if (Array.isArray(matrix) && matrix.length === rows && Array.isArray(matrix[0])) {
    const out = new Float32Array(elems);
    let off = 0;
    for (let r = 0; r < rows; r++) {
      const row = matrix[r];
      if (!Array.isArray(row) || row.length !== cols) {
        throw new MeshWorkerError(`Row ${r} length mismatch: expected ${cols}`);
      }
      for (let c = 0; c < cols; c++) {
        const v = row[c];
        if (typeof v !== "number") {
          throw new MeshWorkerError(`Non-numeric matrix entry at (${r}, ${c})`);
        }
        out[off++] = v;
      }
    }
    return out;
  }
  if (Array.isArray(matrix) || ArrayBuffer.isView(matrix)) {
    const len = matrix.length;
    if (len !== elems) {
      throw new MeshWorkerError(`Expected ${elems} matrix elements, got ${len}`);
    }
    const out = new Float32Array(elems);
    for (let i = 0; i < elems; i++) {
      const v = matrix[i];
      if (typeof v !== "number") {
        throw new MeshWorkerError(`Non-numeric matrix entry at index ${i}`);
      }
      out[i] = v;
    }
    return out;
  }
  throw new MeshWorkerError("matrix must be a Float32Array, flat Array, or 2D Array[rows][cols]");
}

function _toFloat64Vector(vec, label) {
  if (vec instanceof Float64Array) return vec;
  if (Array.isArray(vec) || ArrayBuffer.isView(vec)) {
    const out = new Float64Array(vec.length);
    for (let i = 0; i < vec.length; i++) {
      const v = vec[i];
      if (typeof v !== "number") {
        throw new MeshWorkerError(`${label}[${i}] must be a number`);
      }
      out[i] = v;
    }
    return out;
  }
  throw new MeshWorkerError(`${label} must be a Float64Array or numeric Array`);
}

function _unpackFlashState(state, label) {
  if (!state || typeof state !== "object" || Array.isArray(state)) {
    throw new MeshWorkerError(`${label} must be an object with { m, l, o }`);
  }
  const m = _toFloat64Vector(state.m, `${label}.m`);
  const l = _toFloat64Vector(state.l, `${label}.l`);
  const nQueries = m.length;
  if (l.length !== nQueries) {
    throw new MeshWorkerError(`${label}.l length (${l.length}) must match ${label}.m (${nQueries})`);
  }
  let o;
  let dVal;
  if (Array.isArray(state.o) && nQueries > 0 && Array.isArray(state.o[0])) {
    if (state.o.length !== nQueries) {
      throw new MeshWorkerError(`${label}.o row count (${state.o.length}) must match ${nQueries}`);
    }
    dVal = state.o[0].length;
    if (dVal < 1) {
      throw new MeshWorkerError(`${label}.o must have d_val >= 1`);
    }
    o = new Float64Array(nQueries * dVal);
    let off = 0;
    for (let q = 0; q < nQueries; q++) {
      const row = state.o[q];
      if (!Array.isArray(row) || row.length !== dVal) {
        throw new MeshWorkerError(`${label}.o[${q}] length mismatch: expected ${dVal}`);
      }
      for (let j = 0; j < dVal; j++) {
        const v = row[j];
        if (typeof v !== "number") {
          throw new MeshWorkerError(`${label}.o[${q}][${j}] must be a number`);
        }
        o[off++] = v;
      }
    }
  } else {
    o = _toFloat64Vector(state.o, `${label}.o`);
    if (nQueries === 0) {
      dVal = typeof state.d_val === "number" && Number.isInteger(state.d_val) && state.d_val >= 1 ? state.d_val : 1;
      if (o.length !== 0) {
        throw new MeshWorkerError(`${label}.o must be empty when n_queries === 0`);
      }
    } else {
      if (o.length === 0 || o.length % nQueries !== 0) {
        throw new MeshWorkerError(`${label}.o length (${o.length}) not divisible by n_queries (${nQueries})`);
      }
      dVal = o.length / nQueries;
    }
  }
  if (state.d_val !== undefined && state.d_val !== dVal) {
    throw new MeshWorkerError(`${label}.d_val (${state.d_val}) disagrees with inferred d_val (${dVal})`);
  }
  return { nQueries, dVal, m, l, o };
}

function _packPeerHashes(peerHashes) {
  if (peerHashes instanceof Uint8Array) {
    if (peerHashes.length === 0 || peerHashes.length % 32 !== 0) {
      throw new MeshWorkerError("Uint8Array peerHashes must be a non-empty multiple of 32 bytes");
    }
    return peerHashes;
  }
  if (Array.isArray(peerHashes)) {
    if (peerHashes.length === 0) {
      throw new MeshWorkerError("peerHashes array must be non-empty");
    }
    const out = new Uint8Array(peerHashes.length * 32);
    for (let i = 0; i < peerHashes.length; i++) {
      const item = peerHashes[i];
      if (!(item instanceof Uint8Array) || item.length !== 32) {
        throw new MeshWorkerError(`peerHashes[${i}] must be a 32-byte Uint8Array`);
      }
      out.set(item, i * 32);
    }
    return out;
  }
  throw new MeshWorkerError("peerHashes must be a 32*N Uint8Array or Array of 32-byte Uint8Arrays");
}

/**
 * Compile and instantiate zero-import `vl_wasm.wasm` from bytes or a URL.
 * Fails closed if `WebAssembly.Module.imports(mod).length !== 0`.
 */
export async function instantiateMeshWasm(wasmSource, fetchImpl = null) {
  let bytes;
  if (wasmSource instanceof Uint8Array) {
    bytes = wasmSource;
  } else if (wasmSource instanceof ArrayBuffer) {
    bytes = new Uint8Array(wasmSource);
  } else if (typeof wasmSource === "string") {
    const f = fetchImpl || (typeof globalThis.fetch === "function" ? (u, init) => globalThis.fetch(u, init) : null);
    if (typeof f !== "function") {
      throw new MeshWorkerError("No fetch implementation available to load vl_wasm.wasm");
    }
    const resp = await f(wasmSource);
    if (!resp.ok) {
      throw new MeshWorkerError(`Failed to fetch vl_wasm.wasm (${resp.status})`, { status: resp.status });
    }
    bytes = new Uint8Array(await resp.arrayBuffer());
  } else {
    throw new MeshWorkerError("instantiateMeshWasm expects Uint8Array, ArrayBuffer, or URL string");
  }
  const mod = await WebAssembly.compile(bytes);
  const imports = WebAssembly.Module.imports(mod);
  if (imports.length !== 0) {
    throw new MeshWorkerError(`Zero-import WASM invariant violated: got ${imports.length} imports`);
  }
  const inst = await WebAssembly.instantiate(mod, {});
  return new VlWasmWorkerRuntime(inst, bytes.length);
}

/**
 * Execute one claimed `FAB-16M` mesh slice natively inside zero-import `vl_wasm.wasm`.
 *
 * Accepts either a `VlWasmWorkerRuntime` (from `instantiateMeshWasm`) or a
 * `VlWasmBrowserRuntime` (from `vl_browser_runtime.mjs`).
 */
export function executeMeshSlice(wasmRuntime, slice) {
  if (!wasmRuntime || typeof wasmRuntime.stepVlkcBinary !== "function" || typeof wasmRuntime.sha256Hex !== "function") {
    throw new MeshWorkerError("executeMeshSlice requires a valid vl_wasm.wasm runtime");
  }
  if (!slice || typeof slice !== "object" || Array.isArray(slice)) {
    throw new MeshWorkerError("Mesh slice must be a non-null object");
  }
  const sliceId = slice.slice_id;
  if (typeof sliceId !== "string" || !sliceId.trim()) {
    throw new MeshWorkerError("slice.slice_id must be a non-empty string");
  }
  const locusId = slice.locus_id;
  if (
    typeof locusId !== "number" ||
    !Number.isInteger(locusId) ||
    !Number.isSafeInteger(locusId) ||
    locusId < 0 ||
    locusId > MAX_LOCUS_ID
  ) {
    throw new MeshWorkerError(`slice.locus_id must be an integer in [0, ${MAX_LOCUS_ID}]`);
  }
  const deltaSteps = slice.delta_steps;
  if (
    typeof deltaSteps !== "number" ||
    !Number.isInteger(deltaSteps) ||
    !Number.isSafeInteger(deltaSteps) ||
    deltaSteps < 1
  ) {
    throw new MeshWorkerError("slice.delta_steps must be a safe integer >= 1");
  }
  if (typeof slice.vlkc_wire_b64 !== "string" || !slice.vlkc_wire_b64) {
    throw new MeshWorkerError("slice.vlkc_wire_b64 must be a non-empty base64 string");
  }

  const inBytes = base64ToBytes(slice.vlkc_wire_b64);
  const vlkcSubstrate = vlkcSubstrateFromHeader(inBytes);
  const stepped = wasmRuntime.stepVlkcBinary(inBytes, deltaSteps);
  const outBytes = stepped.bytes instanceof Uint8Array ? stepped.bytes : new Uint8Array(stepped.bytes);

  // Independently compute streaming FIPS 180-4 SHA-256 inside vl_wasm.wasm and verify exact match!
  const streamSha256 = wasmRuntime.sha256Hex(outBytes);
  if (stepped.wireSha256 && stepped.wireSha256 !== streamSha256) {
    throw new MeshWorkerError(
      `Internal WASM SHA-256 mismatch: step=${stepped.wireSha256} vs stream=${streamSha256}`
    );
  }

  return {
    slice_id: sliceId,
    locus_id: locusId,
    output_wire_b64: bytesToBase64(outBytes),
    output_wire_sha256: streamSha256,
    steps_executed: deltaSteps,
    substrate: vlkcSubstrate,
  };
}

/**
 * Execute an exact O(d R log R) Sylvester Walsh-Hadamard transform along axis 0 natively
 * inside zero-import `vl_wasm.wasm`, returning the transformed Float32Array and its
 * streaming WASM SHA-256 digest.
 */
export function executeNeuralFwht(wasmRuntime, matrix, rows, cols, options = {}) {
  if (
    !wasmRuntime ||
    typeof wasmRuntime.fwhtF32 !== "function" ||
    typeof wasmRuntime.sha256Hex !== "function"
  ) {
    throw new MeshWorkerError("executeNeuralFwht requires a Stage 18 vl_wasm.wasm runtime");
  }
  const normalize =
    typeof options === "boolean"
      ? options
      : Boolean(options && typeof options === "object" && options.normalize);
  const outF32 = wasmRuntime.fwhtF32(matrix, rows, cols, normalize);
  const rawBytes = new Uint8Array(outF32.buffer, outF32.byteOffset, outF32.byteLength);
  const outputSha256 = wasmRuntime.sha256Hex(rawBytes);
  return {
    rows,
    cols,
    normalize,
    data: outF32,
    output_sha256: outputSha256,
  };
}

/**
 * Execute an exact associative FP64 OnlineFlashStreamState monoid merge
 * `(m_A, l_A, O_A) (x) (m_B, l_B, O_B)` natively inside zero-import `vl_wasm.wasm`.
 */
export function executeFlashMerge(wasmRuntime, stateA, stateB) {
  if (!wasmRuntime || typeof wasmRuntime.onlineFlashMergeF64 !== "function") {
    throw new MeshWorkerError("executeFlashMerge requires a Stage 18 vl_wasm.wasm runtime");
  }
  return wasmRuntime.onlineFlashMergeF64(stateA, stateB);
}

/**
 * Execute deterministic 24-bit `FAB-16M` Highest-Random-Weight (HRW) Rendezvous selection
 * natively inside zero-import `vl_wasm.wasm`.
 */
export function executeFab16mHrwSelect(wasmRuntime, locusId, peerHashes) {
  if (!wasmRuntime || typeof wasmRuntime.fab16mHrwSelect !== "function") {
    throw new MeshWorkerError("executeFab16mHrwSelect requires a Stage 18 vl_wasm.wasm runtime");
  }
  const packed = _packPeerHashes(peerHashes);
  const winningIndex = wasmRuntime.fab16mHrwSelect(locusId, packed);
  return {
    locus_id: locusId,
    peer_count: packed.length / 32,
    winning_index: winningIndex,
  };
}

function sleepMs(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

/**
 * HTTP compute-node client connecting a Browser or Node.js v25 `vl_wasm.wasm` worker
 * to a `VLDaemonHTTPServer` `/v1/mesh/*` broker.
 */
export class MeshWorkerClient {
  constructor({
    baseUrl,
    bearerToken = null,
    nodeId,
    substrate = "node_wasm",
    capabilities = null,
    wasmRuntime,
    fetchImpl = null,
  }) {
    if (typeof baseUrl !== "string" || !baseUrl.trim()) {
      throw new MeshWorkerError("baseUrl must be a non-empty string");
    }
    if (typeof nodeId !== "string" || !nodeId.trim()) {
      throw new MeshWorkerError("nodeId must be a non-empty string");
    }
    if (typeof substrate !== "string" || !VALID_MESH_SUBSTRATES.has(substrate)) {
      throw new MeshWorkerError(`Unsupported mesh substrate: ${substrate}`);
    }
    if (!wasmRuntime || typeof wasmRuntime.stepVlkcBinary !== "function") {
      throw new MeshWorkerError("wasmRuntime must be an instantiated vl_wasm.wasm runtime");
    }
    const f = fetchImpl || (typeof globalThis.fetch === "function" ? (u, init) => globalThis.fetch(u, init) : null);
    if (typeof f !== "function") {
      throw new MeshWorkerError("No fetch implementation available");
    }

    this.baseUrl = baseUrl.replace(/\/+$/, "");
    this._bearerToken = typeof bearerToken === "string" && bearerToken.length > 0 ? bearerToken : null;
    this.nodeId = nodeId.trim();
    this.substrate = substrate;
    this.capabilities = Array.isArray(capabilities)
      ? [...capabilities]
      : [
          "vlkc_v1",
          "sha256_streaming",
          "zero_import_wasm",
          "neural_fwht_f32",
          "online_flash_merge_f64",
          "fab16m_hrw_select",
        ];
    this.wasmRuntime = wasmRuntime;
    this._fetch = f;

    this.registered = false;
    this.running = false;
    this.slicesClaimed = 0;
    this.slicesExecuted = 0;
    this.slicesVerified = 0;
    this.slicesRefused = 0;
    this.lastSlice = null;
    this.lastError = null;
  }

  _headers(hasJsonBody) {
    const hdrs = { Accept: "application/json" };
    if (hasJsonBody) hdrs["Content-Type"] = "application/json";
    if (this._bearerToken !== null) {
      hdrs["Authorization"] = `Bearer ${this._bearerToken}`;
    }
    return hdrs;
  }

  async _requestJson(method, path, bodyObj = null) {
    const url = `${this.baseUrl}${path}`;
    const init = {
      method,
      headers: this._headers(bodyObj !== null),
    };
    if (bodyObj !== null) {
      init.body = JSON.stringify(bodyObj);
    }
    const resp = await this._fetch(url, init);
    const text = await resp.text();
    let parsed = null;
    try {
      parsed = text ? JSON.parse(text) : {};
    } catch (_e) {
      parsed = { raw: text };
    }
    return { ok: resp.ok, status: resp.status, body: parsed };
  }

  /** Register this compute node with `POST /v1/mesh/register`. */
  async register() {
    const res = await this._requestJson("POST", "/v1/mesh/register", {
      node_id: this.nodeId,
      substrate: this.substrate,
      capabilities: this.capabilities,
    });
    if (!res.ok) {
      const msg = (res.body && res.body.error) || `Register failed (HTTP ${res.status})`;
      this.lastError = msg;
      throw new MeshWorkerError(msg, { status: res.status, details: res.body });
    }
    this.registered = true;
    this.lastError = null;
    return res.body;
  }

  /** Query `GET /v1/mesh/status`. */
  async fetchMeshStatus() {
    const res = await this._requestJson("GET", "/v1/mesh/status", null);
    if (!res.ok) {
      const msg = (res.body && res.body.error) || `Status failed (HTTP ${res.status})`;
      this.lastError = msg;
      throw new MeshWorkerError(msg, { status: res.status, details: res.body });
    }
    return res.body;
  }

  /** Submit a raw result payload to `POST /v1/mesh/submit` (returns `{ok, status, body}`). */
  async submitRaw({ slice_id, output_wire_b64, output_wire_sha256 }) {
    return this._requestJson("POST", "/v1/mesh/submit", {
      node_id: this.nodeId,
      slice_id,
      output_wire_b64,
      output_wire_sha256,
    });
  }

  /**
   * Claim one pending slice (`POST /v1/mesh/claim`), execute it natively inside `vl_wasm.wasm`,
   * and submit the stepped binary capsule + SHA-256 (`POST /v1/mesh/submit`).
   */
  async claimAndExecuteOnce() {
    const claimRes = await this._requestJson("POST", "/v1/mesh/claim", {
      node_id: this.nodeId,
    });
    if (!claimRes.ok) {
      const msg = (claimRes.body && claimRes.body.error) || `Claim failed (HTTP ${claimRes.status})`;
      this.lastError = msg;
      throw new MeshWorkerError(msg, { status: claimRes.status, details: claimRes.body });
    }
    const slice = claimRes.body && claimRes.body.slice ? claimRes.body.slice : null;
    if (!slice) {
      return { claimed: false, slice: null };
    }
    this.slicesClaimed++;

    const executed = executeMeshSlice(this.wasmRuntime, slice);
    this.slicesExecuted++;

    const submitRes = await this.submitRaw({
      slice_id: executed.slice_id,
      output_wire_b64: executed.output_wire_b64,
      output_wire_sha256: executed.output_wire_sha256,
    });
    const verified = Boolean(submitRes.ok && submitRes.body && submitRes.body.verified === true);
    if (verified) {
      this.slicesVerified++;
      this.lastError = null;
    } else {
      this.slicesRefused++;
      this.lastError = (submitRes.body && submitRes.body.error) || `Submit refused (HTTP ${submitRes.status})`;
    }

    const summary = {
      claimed: true,
      executed,
      submit: submitRes.body,
      status: submitRes.status,
      verified,
    };
    this.lastSlice = summary;
    return summary;
  }

  /** Run a continuous claim -> execute -> submit loop up to `maxSlices` slices. */
  async runLoop(
    maxSlices = Infinity,
    { pollIntervalMs = 50, idleStopCount = null, onSlice = null, signal = null } = {}
  ) {
    if (!this.registered) {
      await this.register();
    }
    this.running = true;
    let processed = 0;
    let idleCount = 0;
    const results = [];

    try {
      while (this.running && processed < maxSlices) {
        if (signal && signal.aborted) break;
        const res = await this.claimAndExecuteOnce();
        if (res.claimed) {
          processed++;
          idleCount = 0;
          results.push(res);
          if (typeof onSlice === "function") onSlice(res);
        } else {
          idleCount++;
          if (idleStopCount !== null && idleCount >= idleStopCount) break;
          if (pollIntervalMs > 0) await sleepMs(pollIntervalMs);
        }
      }
    } finally {
      this.running = false;
    }

    return {
      processed,
      verified: results.filter((r) => r.verified).length,
      refused: results.filter((r) => !r.verified).length,
      results,
    };
  }

  stop() {
    this.running = false;
  }

  getStats() {
    return {
      nodeId: this.nodeId,
      substrate: this.substrate,
      registered: this.registered,
      running: this.running,
      importsCount: this.wasmRuntime.importsCount ?? 0,
      wasmBytes: this.wasmRuntime.wasmBytes ?? 0,
      slicesClaimed: this.slicesClaimed,
      slicesExecuted: this.slicesExecuted,
      slicesVerified: this.slicesVerified,
      slicesRefused: this.slicesRefused,
      lastSlice: this.lastSlice,
      lastError: this.lastError,
    };
  }
}
