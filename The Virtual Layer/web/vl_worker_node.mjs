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
    if (buf.length < MIN_VLKC_BYTES || buf.length > MAX_VLKC_BYTES) {
      throw new MeshWorkerError(`VLKC length ${buf.length} outside [${MIN_VLKC_BYTES}, ${MAX_VLKC_BYTES}]`);
    }
    vlkcSubstrateFromHeader(buf);
    const mem = this._mem();
    mem.set(buf, this._inPtr);
    const rc = this._exp.vl_wasm_capsule_step(buf.length, BigInt(deltaSteps));
    if (rc <= 0) {
      throw new MeshWorkerError(`vl_wasm_capsule_step refused binary VLKC (rc=${rc})`);
    }
    const outBytes = new Uint8Array(mem.subarray(this._capOutPtr, this._capOutPtr + rc));
    const stepWireSha256 = bytesToHex(mem.subarray(this._outPtr, this._outPtr + 32));
    return {
      bytes: outBytes,
      wireSha256: stepWireSha256,
    };
  }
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
      : ["vlkc_v1", "sha256_streaming", "zero_import_wasm"];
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
