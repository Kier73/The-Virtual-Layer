// Zero-External-Import Interactive Visual Workbench Controller for **The Virtual Layer** (`web/vl_workbench.mjs`).
//
// Security & Zero-Dependency Invariants:
// - ZERO external imports, ZERO CDNs, ZERO Node.js built-ins or CommonJS loaders.
// - Imports ONLY the local same-origin sibling `./vl_worker_node.mjs` and instantiates
//   zero-import `./vl_wasm.wasm` (`WebAssembly.Module.imports(mod).length === 0`).
// - Extracts `#token=...` from `window.location.hash` once, immediately scrubs the URL via
//   `history.replaceState`, and NEVER logs, prints, or serializes the Bearer token anywhere.

import {
  ADDRESS_SPACE_SIZE,
  MeshWorkerClient,
  bytesToBase64,
  executeMeshSlice,
  instantiateMeshWasm,
} from "./vl_worker_node.mjs";

const TEXT_ENCODER = new TextEncoder();
const LONE_SURROGATE_RE = /[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/;
const SHA256_HEX_RE = /^[0-9a-f]{64}$/;

export const SHA256_ABC_EXPECTED =
  "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
export const SHA256_1M_A_EXPECTED =
  "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0";

const ZERO_FLOAT_SCHEMAS = new Set([
  "vl.vllang-execution.v1",
  "vl.obstruction-route.v1",
  "vl.workbench-session.v1",
  "vl.internet-vi.v1",
  "vl.fab16m-mesh.v1",
  "vl.benchmark-scorecard.v1",
  "vl.causal-hologram.v1",
  "vl.cohomological-surgery.v1",
  "vl.key-state-capsule.v1",
  "vl.path-compute-receipt.v1",
]);

// ============================================================================
// 1. Strict JSON Parser, Canonical JSON Serializer & Zero-Import WASM Verifier
// ============================================================================

export class WorkbenchAuditError extends Error {
  constructor(msg) {
    super(msg);
    this.name = "WorkbenchAuditError";
  }
}

export class WorkbenchApiError extends Error {
  constructor(msg, { status = 0, body = null, path = "" } = {}) {
    super(msg);
    this.name = "WorkbenchApiError";
    this.status = status;
    this.body = body;
    this.path = path;
  }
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

/** Strict recursive-descent JSON parser rejecting duplicate keys, lone surrogates, and unsafe integers. */
export function parseStrictJson(text) {
  if (typeof text !== "string" || !text.trim()) {
    throw new WorkbenchAuditError("Empty or non-string JSON input");
  }
  let pos = 0;
  const n = text.length;
  const skipWs = () => {
    while (
      pos < n &&
      (text[pos] === " " || text[pos] === "\t" || text[pos] === "\r" || text[pos] === "\n")
    ) {
      pos++;
    }
  };
  const parseStr = () => {
    if (text[pos] !== '"') throw new WorkbenchAuditError("Expected string");
    pos++;
    let out = "";
    while (pos < n) {
      const ch = text[pos++];
      if (ch === '"') {
        if (LONE_SURROGATE_RE.test(out)) throw new WorkbenchAuditError("Lone UTF-16 surrogate rejected");
        return out;
      }
      if (ch.charCodeAt(0) < 0x20) {
        throw new WorkbenchAuditError("Unescaped control character in JSON string");
      }
      if (ch === "\\") {
        if (pos >= n) throw new WorkbenchAuditError("Truncated escape sequence");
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
            throw new WorkbenchAuditError("Invalid \\u escape in JSON string");
          }
          pos += 4;
          out += String.fromCharCode(parseInt(hex, 16));
        } else {
          throw new WorkbenchAuditError(`Invalid escape \\${esc}`);
        }
      } else {
        out += ch;
      }
    }
    throw new WorkbenchAuditError("Unterminated JSON string");
  };
  const parseVal = (depth) => {
    if (depth > 32) throw new WorkbenchAuditError("JSON nesting depth exceeds 32");
    skipWs();
    if (pos >= n) throw new WorkbenchAuditError("Unexpected end of JSON input");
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
        if (seen.has(k)) throw new WorkbenchAuditError(`Duplicate JSON object key: ${k}`);
        seen.add(k);
        skipWs();
        if (text[pos] !== ":") throw new WorkbenchAuditError("Expected ':'");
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
        if (text[pos] !== ",") throw new WorkbenchAuditError("Expected ',' or '}'");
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
        if (text[pos] !== ",") throw new WorkbenchAuditError("Expected ',' or ']'");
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
    const m = /^-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?/.exec(text.slice(pos));
    if (!m) throw new WorkbenchAuditError(`Unexpected token at offset ${pos}`);
    const tok = m[0];
    pos += tok.length;
    if (!tok.includes(".") && !tok.includes("e") && !tok.includes("E")) {
      const bv = BigInt(tok);
      if (bv < BigInt(Number.MIN_SAFE_INTEGER) || bv > BigInt(Number.MAX_SAFE_INTEGER)) {
        throw new WorkbenchAuditError(`Unsafe integer literal: ${tok}`);
      }
    }
    const nv = Number(tok);
    if (!Number.isFinite(nv)) throw new WorkbenchAuditError(`Non-finite JSON number: ${tok}`);
    return nv;
  };
  const val = parseVal(0);
  skipWs();
  if (pos !== n) throw new WorkbenchAuditError("Trailing tokens after JSON value");
  return val;
}

/** Deterministic canonical JSON matching `vl.canonical` and `verifiers/audit.{py,mjs}` bit-for-bit. */
export function canonicalJson(val, depth = 0) {
  if (depth > 32) throw new WorkbenchAuditError("JSON depth > 32");
  if (val === null || typeof val === "boolean") return JSON.stringify(val);
  if (typeof val === "number") {
    if (!Number.isFinite(val)) throw new WorkbenchAuditError("Non-finite number rejected");
    if (Object.is(val, -0)) return "0";
    return JSON.stringify(val);
  }
  if (typeof val === "string") {
    if (LONE_SURROGATE_RE.test(val)) throw new WorkbenchAuditError("Lone UTF-16 surrogate rejected");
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
          if (LONE_SURROGATE_RE.test(k)) throw new WorkbenchAuditError("Lone UTF-16 surrogate in key");
          return JSON.stringify(k) + ":" + canonicalJson(val[k], depth + 1);
        })
        .join(",") +
      "}"
    );
  }
  throw new WorkbenchAuditError(`Unsupported JSON value type: ${typeof val}`);
}

function hasAnyNonIntegerNumber(val) {
  if (typeof val === "number") return !Number.isInteger(val) || !Number.isSafeInteger(val);
  if (Array.isArray(val)) return val.some(hasAnyNonIntegerNumber);
  if (val && typeof val === "object") return Object.values(val).some(hasAnyNonIntegerNumber);
  return false;
}

function hexToBytes(hex) {
  const out = new Uint8Array(hex.length / 2);
  for (let i = 0; i < out.length; i++) {
    out[i] = parseInt(hex.slice(2 * i, 2 * i + 2), 16);
  }
  return out;
}

/** Compute domain-separated SHA-256 purely inside zero-import `vl_wasm.wasm`. */
export function wasmDomainDigest(wasmRuntime, domain, payload) {
  if (!wasmRuntime || typeof wasmRuntime.sha256Hex !== "function") {
    throw new WorkbenchAuditError("Zero-import WASM runtime is not initialized");
  }
  if (typeof domain !== "string" || !domain || domain.includes("\u0000")) {
    throw new WorkbenchAuditError("Invalid domain tag");
  }
  const domBytes = TEXT_ENCODER.encode(domain);
  const bodyBytes = TEXT_ENCODER.encode(canonicalJson(payload));
  const joined = new Uint8Array(domBytes.length + 1 + bodyBytes.length);
  joined.set(domBytes, 0);
  joined[domBytes.length] = 0;
  joined.set(bodyBytes, domBytes.length + 1);
  return wasmRuntime.sha256Hex(joined);
}

/** Run FIPS 180-4 single-shot + >64 KiB streaming SHA-256 self-test inside `vl_wasm.wasm`. */
export function runWasmShaSelfTest(wasmRuntime) {
  const importsCount = wasmRuntime.importsCount;
  const abcHash = wasmRuntime.sha256Hex("abc");
  const abcOk = abcHash === SHA256_ABC_EXPECTED;

  const oneMillionA = new Uint8Array(1_000_000);
  oneMillionA.fill(0x61);
  const streamHash = wasmRuntime.sha256Hex(oneMillionA);
  const streamOk = streamHash === SHA256_1M_A_EXPECTED;

  const passed = importsCount === 0 && abcOk && streamOk;
  return {
    passed,
    status: passed ? "PASS" : "REFUSED",
    importsCount,
    wasmBytes: wasmRuntime.wasmBytes,
    abcHash,
    abcOk,
    stream1mAHash: streamHash,
    stream1mAOk: streamOk,
  };
}

/** Independent client-side verification of any VL receipt using zero-import `vl_wasm.wasm` streaming SHA-256. */
export function inspectReceiptWithWasm(wasmRuntime, input) {
  const errors = [];
  const checks = [];
  let obj = input;

  if (typeof input === "string") {
    try {
      obj = parseStrictJson(input);
      checks.push("strict_json_parse:ok");
    } catch (err) {
      return {
        valid: false,
        status: "REFUSED",
        schema: null,
        digestField: null,
        declaredDigest: null,
        computedDigest: null,
        wasmImports: wasmRuntime ? wasmRuntime.importsCount : null,
        checks,
        errors: [String(err.message || err)],
      };
    }
  }

  if (!obj || typeof obj !== "object" || Array.isArray(obj)) {
    return {
      valid: false,
      status: "REFUSED",
      schema: null,
      digestField: null,
      declaredDigest: null,
      computedDigest: null,
      wasmImports: wasmRuntime ? wasmRuntime.importsCount : null,
      checks,
      errors: ["Receipt must be a non-null JSON object"],
    };
  }

  // Unwrap wrapper responses if caller passed `{ receipt: { schema: ... } }`
  if (
    typeof obj.schema !== "string" &&
    obj.receipt &&
    typeof obj.receipt === "object" &&
    typeof obj.receipt.schema === "string"
  ) {
    obj = obj.receipt;
    checks.push("unwrapped_envelope_receipt");
  }

  const schema = obj.schema;
  if (typeof schema !== "string" || !schema.trim()) {
    errors.push("Missing or invalid 'schema' string");
  } else {
    checks.push(`schema:${schema}`);
  }

  let digestField = null;
  for (const cand of ["receipt_digest", "capsule_digest", "claim_digest", "genome_digest"]) {
    if (Object.prototype.hasOwnProperty.call(obj, cand)) {
      digestField = cand;
      break;
    }
  }
  if (!digestField) {
    errors.push("Missing canonical digest field (receipt_digest / capsule_digest / claim_digest / genome_digest)");
  }

  const declaredDigest = digestField ? obj[digestField] : null;
  if (digestField && (typeof declaredDigest !== "string" || !SHA256_HEX_RE.test(declaredDigest))) {
    errors.push(`${digestField} must be a 64-char lowercase hex SHA-256`);
  }

  if (typeof schema === "string" && ZERO_FLOAT_SCHEMAS.has(schema)) {
    if (hasAnyNonIntegerNumber(obj)) {
      errors.push(`Zero-float schema ${schema} contains non-integer or unsafe numeric field`);
    } else {
      checks.push("zero_float_canonical:ok");
    }
  }

  let computedDigest = null;
  if (typeof schema === "string" && schema.trim() && digestField && wasmRuntime) {
    try {
      const body = { ...obj };
      delete body[digestField];
      computedDigest = wasmDomainDigest(wasmRuntime, schema, body);
      if (computedDigest === declaredDigest) {
        checks.push("wasm_domain_digest_match:ok");
      } else {
        errors.push(`Digest mismatch: declared=${declaredDigest} computed=${computedDigest}`);
      }
    } catch (err) {
      errors.push(`WASM domain digest failed: ${String(err.message || err)}`);
    }
  }

  // Schema-specific invariant checks
  if (schema === "vl.vllang-execution.v1") {
    if (obj.bit_identical !== true) errors.push("vl.vllang-execution.v1 requires bit_identical === true");
    if (typeof obj.statement_count !== "number" || obj.statement_count < 1) {
      errors.push("vl.vllang-execution.v1 requires statement_count >= 1");
    }
    if (
      typeof obj.sheaf_h1_before === "number" &&
      typeof obj.sheaf_h1_after === "number" &&
      obj.sheaf_h1_after > obj.sheaf_h1_before
    ) {
      errors.push("vl.vllang-execution.v1 sheaf_h1_after must not exceed sheaf_h1_before");
    }
    if (errors.length === 0) checks.push(`vllang_h1:${obj.sheaf_h1_before}->${obj.sheaf_h1_after}`);
  } else if (schema === "vl.obstruction-route.v1") {
    if (obj.independent_verified !== true) {
      errors.push("vl.obstruction-route.v1 requires independent_verified === true");
    }
    if (typeof obj.coupling_order_kappa !== "number" || obj.coupling_order_kappa < 1) {
      errors.push("vl.obstruction-route.v1 requires coupling_order_kappa >= 1");
    }
    if (errors.length === 0) {
      checks.push(`verdict:${obj.verdict}`);
      checks.push(`local_h1_blind:${String(obj.local_h1_blind)}`);
    }
  } else if (schema === "vl.workbench-session.v1") {
    if (
      typeof obj.operations_published === "number" &&
      typeof obj.operations_committed === "number" &&
      obj.operations_published > obj.operations_committed
    ) {
      errors.push("operations_published exceeds operations_committed");
    }
    if (
      typeof obj.strong_pin_count === "number" &&
      typeof obj.mounted_handle_count === "number" &&
      obj.strong_pin_count > obj.mounted_handle_count
    ) {
      errors.push("strong_pin_count exceeds mounted_handle_count");
    }
    if (errors.length === 0) {
      checks.push(`generation:${obj.lineage_generation}`);
      checks.push(`lineage_verified:${String(obj.lineage_verified)}`);
    }
  } else if (schema === "vl.internet-vi.v1") {
    if (
      typeof obj.peak_resident_bytes === "number" &&
      typeof obj.max_local_bytes === "number" &&
      obj.peak_resident_bytes > obj.max_local_bytes
    ) {
      errors.push("peak_resident_bytes exceeds max_local_bytes");
    }
    if (
      typeof obj.strong_pins_verified === "number" &&
      typeof obj.urls_observed === "number" &&
      obj.strong_pins_verified > obj.urls_observed
    ) {
      errors.push("strong_pins_verified exceeds urls_observed");
    }
    if (errors.length === 0) {
      checks.push(`ram:${obj.peak_resident_bytes}/${obj.max_local_bytes}`);
      checks.push(`surgery_h1_after:${obj.surgery_h1_after}`);
    }
  }

  if (wasmRuntime && wasmRuntime.importsCount !== 0) {
    errors.push(`Zero-import WASM invariant violated: imports=${wasmRuntime.importsCount}`);
  } else if (wasmRuntime) {
    checks.push("wasm_imports:0");
  }

  const valid = errors.length === 0;
  return {
    valid,
    status: valid ? "PASS" : "REFUSED",
    schema: typeof schema === "string" ? schema : null,
    digestField,
    declaredDigest,
    computedDigest,
    wasmImports: wasmRuntime ? wasmRuntime.importsCount : null,
    checks,
    errors,
  };
}

// ============================================================================
// 2. Built-In Engineering Presets (Zero External Resources)
// ============================================================================

export const PRESET_VLLANG_5STMT = [
  "// Stage 18 Unified Calculus 5-Statement End-to-End Program",
  'ground g := mount("hf://google/embeddinggemma-300m") \u2295 lora_online(rank: 4, mrl: [128, 256])',
  'locus  l := fab16m.route(g, query: "verify cohomological obstruction", mrl: 128 -> 256, top_k: 4)',
  "exec   e := l |> dispatch(python_exact | rust_native) |> fold(softmax_monoid)",
  "cert   c := sheaf.H1(e) == 0 ? commit(g) : expand_rank(g, witness: sheaf.fredholm(e))",
  "lower  h := intent(c, proj: parity) -> { vlkc, wasm, verilog_rtl }",
].join("\n");

/** Deterministic DIMACS CNF generator for Pigeonhole Principle PHP(m, n). */
export function buildPhpDimacs(pigeons = 5, holes = 4) {
  const nVars = pigeons * holes;
  const clauses = [];
  for (let p = 0; p < pigeons; p++) {
    const row = [];
    for (let h = 0; h < holes; h++) {
      row.push(p * holes + h + 1);
    }
    clauses.push(row);
  }
  for (let h = 0; h < holes; h++) {
    for (let p1 = 0; p1 < pigeons; p1++) {
      for (let p2 = p1 + 1; p2 < pigeons; p2++) {
        clauses.push([-(p1 * holes + h + 1), -(p2 * holes + h + 1)]);
      }
    }
  }
  const lines = [
    `c Pigeonhole Principle PHP(${pigeons},${holes}) UNSAT preset`,
    `p cnf ${nVars} ${clauses.length}`,
  ];
  for (const cl of clauses) {
    lines.push(`${cl.join(" ")} 0`);
  }
  return lines.join("\n") + "\n";
}

/** Exact 8-qubit Clifford+T brickwork circuit matching `make_brickwork_8q_circuit(8)`. */
export function buildBrickwork8qCircuit(layers = 8) {
  const n = 8;
  const gates = [];
  for (let q = 0; q < n; q++) gates.push(["H", q]);
  for (let layer = 0; layer < layers; layer++) {
    for (let q = 0; q < n; q++) gates.push(["T", q]);
    for (let q = layer % 2; q < n - 1; q += 2) gates.push(["CNOT", q, q + 1]);
    for (let q = 0; q < n; q++) gates.push(["H", q]);
  }
  return {
    name: "brickwork_8q_stage18",
    n_qubits: n,
    rank_budget: 8,
    gates,
  };
}

/** Exact 64-qubit interleaved Clifford+T circuit matching `make_interleaved_64q_clifford_t_circuit(64)`. */
export function buildInterleaved64qCircuit(nQubits = 64) {
  const gates = [];
  for (let q = 0; q < nQubits - 1; q += 2) {
    gates.push(
      ["H", q],
      ["H", q + 1],
      ["CNOT", q, q + 1],
      ["H", q],
      ["H", q + 1],
      ["T", q],
      ["T", q],
      ["CNOT", q + 1, q]
    );
  }
  return {
    name: "interleaved_64q_clifford_t",
    n_qubits: nQubits,
    gates,
  };
}

export const PRESET_INTERNET_VI_OFFLINE = {
  vi_session_id: "workbench-vi-offline",
  max_local_bytes: 4096,
  train: true,
  force_byte_fallback: true,
  seed: 1801,
  queries: [
    "exact rational coboundary Fredholm obstruction witness",
    "Clifford ZX Hadamard frame Hankel cut rank brickwork",
    "FileVisor RevisionPin FVJR journal SourcePinDriftError",
  ],
  offline_documents: {
    "vl-doc://virtual-layer":
      "The Virtual Layer treats external spaces as bounded virtual memory with zero-float canonical SHA-256 receipts, cellular sheaf cohomology over Q, and Fredholm obstruction witnesses.",
    "vl-doc://filevisor":
      "FileVisor provides resumable headless checkpoints via strong RevisionPin contracts, crash-safe FVJR binary journaling, SQLite lineage authority, and fail-closed SourcePinDriftError refusal.",
    "vl-doc://e-cpu":
      "E-CPU path-encoded transit computation executes associative log-sum-exp OnlineFlashStreamState monoids across heterogeneous network hops invariant to arrival order.",
    "vl-doc://structural-vision":
      "Structural Vision observes spreadsheets and structured records through inspectable latent geometry, weighted matroid greedy probes, and affine dual obstruction certificates.",
    "vl-doc://algosolve":
      "AlgoSolve refutes Pigeonhole CNF formulas via exact Delsarte-Krawtchouk dual certificates and profiles 8q Clifford plus T brickwork circuits via exact Q(sqrt(2)) Hankel cut-rank and ZX Hadamard-frame collapse.",
  },
};

/** Encode a valid 96-byte binary `VLKC` v1 Kind-1 (`lcg_mod`) capsule using zero-import WASM anchor SHA-256. */
export function buildDemoLcgVlkcBase64(wasmRuntime, { x0 = 42n, tick = 140n } = {}) {
  const anchorHex = wasmDomainDigest(wasmRuntime, "vl.key-state-anchor-binding.v1", {
    external_anchors: [],
    intention_scope: "orbit:exact",
  });
  const anchorBytes = hexToBytes(anchorHex);
  const out = new Uint8Array(96);
  out[0] = 0x56; // 'V'
  out[1] = 0x4c; // 'L'
  out[2] = 0x4b; // 'K'
  out[3] = 0x43; // 'C'
  out[4] = 1; // version 1
  out[5] = 1; // kind 1 = lcg_mod
  const dv = new DataView(out.buffer);
  dv.setUint16(6, 0, true); // flags
  dv.setBigInt64(8, 100n, true); // origin
  dv.setBigUint64(16, 2n, true); // stride
  dv.setBigInt64(24, BigInt(tick), true); // tick
  out.set(anchorBytes, 32);
  dv.setBigUint64(64, 1103515245n, true); // a
  dv.setBigUint64(72, 12345n, true); // c
  dv.setBigUint64(80, 2147483648n, true); // modulus
  dv.setBigUint64(88, BigInt(x0), true); // x
  return bytesToBase64(out);
}

// ============================================================================
// 3. Bearer-Authenticated `VLDaemonHTTPServer` API Client
// ============================================================================

export class VLWorkbenchClient {
  #token = null;

  constructor({ baseUrl = "", bearerToken = null, fetchImpl = null } = {}) {
    this.baseUrl = typeof baseUrl === "string" ? baseUrl.replace(/\/+$/, "") : "";
    this.setToken(bearerToken);
    const f = fetchImpl || (typeof globalThis.fetch === "function" ? (u, init) => globalThis.fetch(u, init) : null);
    if (typeof f !== "function") {
      throw new WorkbenchApiError("No fetch implementation available");
    }
    this._fetch = f;
  }

  setToken(token) {
    this.#token = typeof token === "string" && token.length > 0 ? token : null;
  }

  hasToken() {
    return this.#token !== null;
  }

  /** Internal helper strictly for constructing a same-origin MeshWorkerClient without logging the token. */
  createMeshWorker({ nodeId, wasmRuntime, capabilities = null }) {
    return new MeshWorkerClient({
      baseUrl: this.baseUrl || (typeof window !== "undefined" ? window.location.origin : ""),
      bearerToken: this.#token,
      nodeId,
      substrate: "browser_wasm",
      capabilities: capabilities || ["vlkc_v1", "sha256_streaming", "zero_import_wasm", "workbench_ui"],
      wasmRuntime,
      fetchImpl: this._fetch,
    });
  }

  _buildHeaders(hasBody) {
    const headers = { Accept: "application/json" };
    if (hasBody) headers["Content-Type"] = "application/json";
    if (this.#token !== null) {
      headers["Authorization"] = `Bearer ${this.#token}`;
    }
    return headers;
  }

  async request(method, path, body = null) {
    const t0 = typeof performance !== "undefined" ? performance.now() : Date.now();
    const url = `${this.baseUrl}${path}`;
    const init = {
      method,
      headers: this._buildHeaders(body !== null),
    };
    if (body !== null) {
      init.body = JSON.stringify(body);
    }
    const resp = await this._fetch(url, init);
    const rawText = await resp.text();
    const elapsedMs = Math.round(((typeof performance !== "undefined" ? performance.now() : Date.now()) - t0) * 10) / 10;
    let parsed = {};
    try {
      parsed = rawText ? JSON.parse(rawText) : {};
    } catch (_e) {
      parsed = { raw: rawText };
    }
    if (!resp.ok) {
      const msg = (parsed && parsed.error) || `HTTP ${resp.status} on ${method} ${path}`;
      throw new WorkbenchApiError(msg, { status: resp.status, body: parsed, path });
    }
    return { status: resp.status, body: parsed, elapsedMs };
  }

  getDaemonStatus() {
    return this.request("GET", "/v1/status");
  }

  getSessionStatus(sessionId = null) {
    const q = sessionId ? `?session_id=${encodeURIComponent(sessionId)}` : "";
    return this.request("GET", `/v1/sessions/status${q}`);
  }

  checkpointSession(sessionId = null) {
    const body = sessionId ? { session_id: sessionId } : {};
    return this.request("POST", "/v1/sessions/checkpoint", body);
  }

  mountHandle({ target, name = null, sessionId = null, retain = false }) {
    const body = { target, retain: Boolean(retain) };
    if (name && name.trim()) body.name = name.trim();
    if (sessionId && sessionId.trim()) body.session_id = sessionId.trim();
    return this.request("POST", "/v1/workbench/mount", body);
  }

  runVlLang({ source, seed = 42, injectH1Obstruction = true, sessionId = null, useSession = false }) {
    const body = {
      source,
      options: {
        seed,
        inject_h1_obstruction: Boolean(injectH1Obstruction),
      },
    };
    if (useSession && sessionId && sessionId.trim()) {
      body.session_id = sessionId.trim();
    }
    return this.request("POST", "/v1/vllang/run", body);
  }

  solveWorkbench(payload) {
    return this.request("POST", "/v1/workbench/solve", payload);
  }

  profileBqp(payload) {
    return this.request("POST", "/v1/workbench/bqp", payload);
  }

  runInternetVi(payload) {
    return this.request("POST", "/v1/vi/internet", payload);
  }

  getMeshStatus() {
    return this.request("GET", "/v1/mesh/status");
  }

  enqueueMeshSlice(payload) {
    return this.request("POST", "/v1/mesh/enqueue", payload);
  }

  auditBundleOnDaemon(bundle) {
    return this.request("POST", "/v1/audit", bundle);
  }
}

// ============================================================================
// 4. Browser UI Bootstrapping & Live Controller (`window.__VL_WORKBENCH__`)
// ============================================================================

function extractHashConfigAndScrubUrl() {
  const cfg = { token: null, sessionId: null, nodeId: null };
  if (typeof window === "undefined") return cfg;
  if (window.location.hash && window.location.hash.length > 1) {
    const params = new URLSearchParams(window.location.hash.slice(1));
    if (params.has("token") && params.get("token")) {
      cfg.token = params.get("token");
    }
    if (params.has("session_id") && params.get("session_id").trim()) {
      cfg.sessionId = params.get("session_id").trim();
    }
    if (params.has("node_id") && params.get("node_id").trim()) {
      cfg.nodeId = params.get("node_id").trim();
    }
    try {
      window.history.replaceState(null, "", window.location.pathname + window.location.search);
    } catch (_e) {
      // Ignore sandboxed origin history constraints
    }
  }
  return cfg;
}

function setPill(el, text, variant) {
  if (!el) return;
  el.textContent = text;
  el.classList.remove("pill-pass", "pill-refused", "pill-h1", "pill-blind", "pill-obstructed", "pill-neutral");
  el.classList.add(variant || "pill-neutral");
}

function setText(el, text) {
  if (el) el.textContent = String(text);
}

function shortHex(hex, len = 16) {
  if (typeof hex !== "string") return "-";
  return hex.length > len ? `${hex.slice(0, len)}...` : hex;
}

async function bootBrowserWorkbench() {
  if (typeof document === "undefined" || !document.getElementById("workbench-root")) {
    return null;
  }

  const hashCfg = extractHashConfigAndScrubUrl();
  const $ = (id) => document.getElementById(id);

  // Top bar elements
  const badgeWasmStatus = $("badge-wasm-status");
  const badgeWasmImports = $("badge-wasm-imports");
  const badgeWasmSize = $("badge-wasm-size");
  const badgeShaSelfTest = $("badge-sha-selftest");
  const badgeAuthMode = $("badge-auth-mode");
  const badgeDaemonStatus = $("badge-daemon-status");
  const sessionIdInput = $("session-id-input");
  const tokenInput = $("bearer-token-input");
  const btnRefreshAll = $("btn-refresh-all");

  if (hashCfg.sessionId && sessionIdInput) {
    sessionIdInput.value = hashCfg.sessionId;
  }
  const meshNodeIdInput = $("mesh-node-id");
  if (hashCfg.nodeId && meshNodeIdInput) {
    meshNodeIdInput.value = hashCfg.nodeId;
  }

  const client = new VLWorkbenchClient({
    baseUrl: window.location.origin,
    bearerToken: hashCfg.token,
  });

  function syncTokenFromInput() {
    const typed = tokenInput ? tokenInput.value : "";
    if (typed && typed.length > 0) {
      client.setToken(typed);
    } else if (hashCfg.token) {
      client.setToken(hashCfg.token);
    } else {
      client.setToken(null);
    }
    if (client.hasToken()) {
      setPill(badgeAuthMode, "Auth: Bearer Active", "pill-pass");
    } else {
      setPill(badgeAuthMode, "Auth: Loopback Open", "pill-neutral");
    }
  }
  syncTokenFromInput();
  if (tokenInput) {
    tokenInput.addEventListener("change", syncTokenFromInput);
    tokenInput.addEventListener("input", syncTokenFromInput);
  }

  function currentSessionId() {
    return (sessionIdInput && sessionIdInput.value.trim()) || "workbench";
  }

  const eventEntries = [];
  function appendEvent(panel, status, summary, elapsedMs = null) {
    const now = new Date().toISOString().slice(11, 23);
    const entry = {
      time: now,
      panel,
      status,
      summary,
      elapsedMs,
    };
    eventEntries.unshift(entry);
    if (eventEntries.length > 60) eventEntries.pop();
    const logEl = $("event-log");
    if (logEl) {
      logEl.textContent = "";
      for (const e of eventEntries) {
        const row = document.createElement("div");
        row.className = "log-row";

        const ts = document.createElement("span");
        ts.className = "log-ts";
        ts.textContent = e.time;

        const tag = document.createElement("span");
        tag.className = `pill ${e.status === "PASS" || e.status === "OK" ? "pill-pass" : e.status === "REFUSED" ? "pill-refused" : "pill-neutral"}`;
        tag.textContent = e.status;

        const pan = document.createElement("span");
        pan.className = "log-panel";
        pan.textContent = e.panel;

        const msg = document.createElement("span");
        msg.className = "log-msg";
        msg.textContent = e.elapsedMs !== null ? `${e.summary} (${e.elapsedMs} ms)` : e.summary;

        row.append(ts, tag, pan, msg);
        logEl.appendChild(row);
      }
    }
  }

  // State snapshot (never stores or returns Bearer token!)
  const state = {
    ready: false,
    wasmImports: null,
    wasmBytes: 0,
    shaSelfTest: null,
    daemonStatus: null,
    lastSessionStatus: null,
    lastCheckpoint: null,
    lastMount: null,
    lastVlLang: null,
    lastSolve: null,
    lastBqp: null,
    lastInternetVi: null,
    lastMeshStatus: null,
    lastWorkerRun: null,
    lastInspection: null,
    demoSliceSeq: 0,
  };

  let wasmRuntime = null;
  let meshWorker = null;

  // Populate default presets into editors
  const vllangSrcEl = $("vllang-source");
  if (vllangSrcEl && !vllangSrcEl.value.trim()) {
    vllangSrcEl.value = PRESET_VLLANG_5STMT;
  }
  const solverInEl = $("solver-input");
  if (solverInEl && !solverInEl.value.trim()) {
    solverInEl.value = JSON.stringify(buildBrickwork8qCircuit(8), null, 2);
  }
  const viQueryEl = $("vi-query-input");
  if (viQueryEl && !viQueryEl.value.trim()) {
    viQueryEl.value = PRESET_INTERNET_VI_OFFLINE.queries[0];
  }
  const viDocsEl = $("vi-docs-input");
  if (viDocsEl && !viDocsEl.value.trim()) {
    viDocsEl.value = JSON.stringify(PRESET_INTERNET_VI_OFFLINE.offline_documents, null, 2);
  }
  setText($("mesh-space"), ADDRESS_SPACE_SIZE.toLocaleString("en-US"));

  // ---- Receipt Inspector Renderer ----
  function renderInspection(receiptObjOrText, { updateTextarea = true } = {}) {
    const jsonEl = $("inspector-json");
    if (updateTextarea && jsonEl) {
      jsonEl.value =
        typeof receiptObjOrText === "string"
          ? receiptObjOrText
          : JSON.stringify(receiptObjOrText, null, 2);
    }
    const res = inspectReceiptWithWasm(wasmRuntime, receiptObjOrText);
    state.lastInspection = res;
    setPill($("inspector-status-pill"), res.status, res.valid ? "pill-pass" : "pill-refused");
    setText($("inspector-schema"), res.schema || "-");
    setText($("inspector-declared-digest"), shortHex(res.declaredDigest, 24));
    setText($("inspector-computed-digest"), shortHex(res.computedDigest, 24));
    setText($("inspector-output"), JSON.stringify(res, null, 2));
    return res;
  }

  // ---- Panel Renderers ----
  function renderSessionData(sessionStatusOrCp) {
    const rcpt = sessionStatusOrCp && sessionStatusOrCp.receipt ? sessionStatusOrCp.receipt : null;
    if (!rcpt) return null;
    setText($("sess-generation"), String(rcpt.lineage_generation));
    setPill(
      $("sess-lineage-verified"),
      `lineage_verified: ${String(rcpt.lineage_verified)}`,
      rcpt.lineage_verified ? "pill-pass" : "pill-neutral"
    );
    setText($("sess-handles"), String(rcpt.mounted_handle_count));
    setText($("sess-pins"), String(rcpt.strong_pin_count));
    setText($("sess-ops"), `${rcpt.operations_published}/${rcpt.operations_committed}`);
    setText($("sess-implications"), String(rcpt.implication_edges));
    setText($("sess-journal-frames"), String(rcpt.journal_frame_count));

    const listEl = $("sess-handles-list");
    if (listEl && Array.isArray(sessionStatusOrCp.handles)) {
      listEl.textContent = "";
      if (sessionStatusOrCp.handles.length === 0) {
        const empty = document.createElement("div");
        empty.className = "muted-note";
        empty.textContent = "No handles mounted in this session yet.";
        listEl.appendChild(empty);
      } else {
        for (const h of sessionStatusOrCp.handles) {
          const item = document.createElement("div");
          item.className = "list-item";
          const hid = h.handle_id || h.name || "handle";
          const pin = shortHex(h.pin_digest || "", 16);
          const bytes = h.total_bytes !== undefined ? `${h.total_bytes} B` : "";
          item.textContent = `${hid}  |  pin:${pin}  ${bytes}`;
          listEl.appendChild(item);
        }
      }
    }
    const ver = renderInspection(rcpt);
    setPill($("sess-verify-pill"), ver.valid ? "PASS" : "REFUSED", ver.valid ? "pill-pass" : "pill-refused");
    return ver;
  }

  function renderVlLangReceipt(rcpt) {
    setText($("vllang-schema"), rcpt.schema || "-");
    setText($("vllang-stmts"), String(rcpt.statement_count ?? "-"));
    const h1Before = rcpt.sheaf_h1_before;
    const h1After = rcpt.sheaf_h1_after;
    setPill(
      $("vllang-h1-badge"),
      `H1: ${h1Before} -> ${h1After}`,
      h1After === 0 ? "pill-h1" : "pill-obstructed"
    );
    setPill(
      $("vllang-h1-zero-pill"),
      h1After === 0 ? "H1=0" : `H1=${h1After}`,
      h1After === 0 ? "pill-h1" : "pill-obstructed"
    );
    setText($("vllang-rank"), rcpt.rank_expanded ? "expanded" : "stable");
    setText($("vllang-morph"), rcpt.morphogenesis_triggered ? "triggered" : "idle");
    setText(
      $("vllang-targets"),
      Array.isArray(rcpt.lowered_targets) ? rcpt.lowered_targets.join(", ") : "-"
    );
    setText($("vllang-output"), JSON.stringify(rcpt, null, 2));
    const ver = renderInspection(rcpt);
    setPill($("vllang-verify-pill"), ver.valid ? "PASS" : "REFUSED", ver.valid ? "pill-pass" : "pill-refused");
    return ver;
  }

  function renderSolverResult(res) {
    const rcpt = res && res.receipt ? res.receipt : null;
    if (!rcpt) return null;
    const verdict = String(rcpt.verdict || "UNKNOWN");
    const verdictVariant =
      verdict === "EXACT" || verdict === "SAT"
        ? "pill-pass"
        : verdict === "UNSAT"
        ? "pill-h1"
        : verdict === "OBSTRUCTED"
        ? "pill-obstructed"
        : "pill-refused";
    setPill($("solver-verdict-pill"), verdict, verdictVariant);

    const isBlind = rcpt.local_h1_blind === true;
    setPill(
      $("solver-blind-pill"),
      isBlind ? "BLIND (local_h1_blind: true)" : "local_h1_blind: false",
      isBlind ? "pill-blind" : "pill-h1"
    );
    setText($("solver-strat"), rcpt.stratification || "-");
    setText($("solver-kappa"), String(rcpt.coupling_order_kappa ?? "-"));
    setText($("solver-rank"), String(rcpt.global_rank_or_backdoor ?? "-"));
    setText($("solver-backend"), rcpt.solver_backend || "-");
    setText($("solver-output"), JSON.stringify(rcpt, null, 2));

    const ver = renderInspection(rcpt);
    setPill($("solver-verify-pill"), ver.valid ? "PASS" : "REFUSED", ver.valid ? "pill-pass" : "pill-refused");
    return ver;
  }

  function renderInternetViResult(res) {
    const rcpt = res && res.receipt ? res.receipt : null;
    if (!rcpt) return null;
    setText($("vi-docs"), String(rcpt.urls_observed ?? "-"));
    setText($("vi-pins"), `${rcpt.strong_pins_verified}/${rcpt.urls_observed}`);
    setText($("vi-304"), String(rcpt.conditional_304_hits ?? 0));
    setText($("vi-ram"), `${rcpt.peak_resident_bytes} / ${rcpt.max_local_bytes} B`);
    setText($("vi-mrr"), `${rcpt.mrr_before_ppm} -> ${rcpt.mrr_after_ppm}`);
    setPill(
      $("vi-h1-pill"),
      rcpt.surgery_h1_after === 0 ? "H1=0" : `H1=${rcpt.surgery_h1_after}`,
      rcpt.surgery_h1_after === 0 ? "pill-h1" : "pill-obstructed"
    );

    const hitsEl = $("vi-hits-list");
    if (hitsEl) {
      hitsEl.textContent = "";
      const hitsMap = res.hits_by_query || {};
      const qKeys = Object.keys(hitsMap);
      if (qKeys.length === 0) {
        const empty = document.createElement("div");
        empty.className = "muted-note";
        empty.textContent = "No query hits returned.";
        hitsEl.appendChild(empty);
      } else {
        for (const qk of qKeys) {
          const topHits = Array.isArray(hitsMap[qk]) ? hitsMap[qk].slice(0, 3) : [];
          for (const h of topHits) {
            const row = document.createElement("div");
            row.className = "list-item";
            const scoreStr = typeof h.score === "number" ? h.score.toFixed(4) : String(h.score ?? "");
            row.textContent = `[${scoreStr}] ${h.url || h.doc_id || "-"} — ${(h.snippet || "").slice(0, 96)}`;
            hitsEl.appendChild(row);
          }
        }
      }
    }
    const ver = renderInspection(rcpt);
    setPill($("vi-verify-pill"), ver.valid ? "PASS" : "REFUSED", ver.valid ? "pill-pass" : "pill-refused");
    return ver;
  }

  function renderMeshStatus(meshSt) {
    if (!meshSt) return;
    setText($("mesh-nodes"), String(meshSt.registered_nodes ?? 0));
    setText($("mesh-pending"), String(meshSt.pending_slices ?? 0));
    setText($("mesh-verified"), String(meshSt.verified_slices ?? 0));
    setText($("mesh-refused"), String(meshSt.refused_slices ?? 0));
    if (meshWorker) {
      const ws = meshWorker.getStats();
      setText($("mesh-local-verified"), String(ws.slicesVerified));
    }
    const listEl = $("mesh-nodes-list");
    if (listEl && Array.isArray(meshSt.nodes)) {
      listEl.textContent = "";
      if (meshSt.nodes.length === 0) {
        const empty = document.createElement("div");
        empty.className = "muted-note";
        empty.textContent = "No compute nodes registered yet. Click 'Run Browser WASM Worker' to join.";
        listEl.appendChild(empty);
      } else {
        for (const nd of meshSt.nodes) {
          const row = document.createElement("div");
          row.className = "list-item";
          row.textContent = `${nd.node_id}  [${nd.substrate}]  verified:${nd.slices_verified}  refused:${nd.slices_refused}`;
          listEl.appendChild(row);
        }
      }
    }
  }

  function ensureMeshWorker(nodeIdOverride = null) {
    syncTokenFromInput();
    const nid = (nodeIdOverride || (meshNodeIdInput && meshNodeIdInput.value.trim()) || "workbench-browser-wasm").trim();
    if (!meshWorker || meshWorker.nodeId !== nid) {
      meshWorker = client.createMeshWorker({
        nodeId: nid,
        wasmRuntime,
      });
    }
    return meshWorker;
  }

  // ---- High-Level Actions (shared by UI buttons & `window.__VL_WORKBENCH__`) ----
  const api = {
    ready: false,
    importsCount: null,
    wasmBytes: 0,
    shaSelfTest: null,
    wasmRuntime: null,
    client,
    presets: {
      vllang: PRESET_VLLANG_5STMT,
      php54: () => buildPhpDimacs(5, 4),
      brickwork8q: () => buildBrickwork8qCircuit(8),
      clifford64q: () => buildInterleaved64qCircuit(64),
      internetViOffline: PRESET_INTERNET_VI_OFFLINE,
    },

    async refreshDaemonStatus() {
      syncTokenFromInput();
      try {
        const res = await client.getDaemonStatus();
        state.daemonStatus = res.body;
        setPill(
          badgeDaemonStatus,
          `Daemon: ${res.body.status || "OK"} (${res.body.native_vl_core_loaded ? "Rust+Py" : "Py"})`,
          "pill-pass"
        );
        appendEvent("daemon", "OK", `Connected to VL-Daemon (${res.body.platform || "local"})`, res.elapsedMs);
        return res.body;
      } catch (err) {
        setPill(badgeDaemonStatus, `Daemon: REFUSED (${err.status || "ERR"})`, "pill-refused");
        appendEvent("daemon", "REFUSED", String(err.message || err));
        throw err;
      }
    },

    async refreshSessionStatus(sessionId = null) {
      syncTokenFromInput();
      const sid = sessionId || currentSessionId();
      try {
        const res = await client.getSessionStatus(sid);
        state.lastSessionStatus = res.body;
        const ver = renderSessionData(res.body);
        appendEvent(
          "session",
          ver && ver.valid ? "PASS" : "REFUSED",
          `status(${sid}) gen=${res.body.receipt.lineage_generation} handles=${res.body.receipt.mounted_handle_count}`,
          res.elapsedMs
        );
        return { response: res.body, inspection: ver };
      } catch (err) {
        setPill($("sess-verify-pill"), "REFUSED", "pill-refused");
        appendEvent("session", "REFUSED", String(err.message || err));
        throw err;
      }
    },

    async checkpointSession(sessionId = null) {
      syncTokenFromInput();
      const sid = sessionId || currentSessionId();
      try {
        const res = await client.checkpointSession(sid);
        state.lastCheckpoint = res.body;
        const ver = renderSessionData(res.body);
        appendEvent(
          "session",
          ver && ver.valid ? "PASS" : "REFUSED",
          `checkpoint(${sid}) gen=${res.body.generation} lineage_verified=${res.body.receipt.lineage_verified}`,
          res.elapsedMs
        );
        return { response: res.body, inspection: ver };
      } catch (err) {
        setPill($("sess-verify-pill"), "REFUSED", "pill-refused");
        appendEvent("session", "REFUSED", String(err.message || err));
        throw err;
      }
    },

    async mountHandle({ target, name = null, sessionId = null, retain = false } = {}) {
      syncTokenFromInput();
      const sid = sessionId || currentSessionId();
      const t = target !== undefined ? target : $("mount-target-input")?.value?.trim();
      const n = name !== null ? name : $("mount-name-input")?.value?.trim() || null;
      try {
        const res = await client.mountHandle({ target: t, name: n, sessionId: sid, retain });
        state.lastMount = res.body;
        await api.refreshSessionStatus(sid);
        appendEvent(
          "mount",
          "PASS",
          `mounted ${res.body.handle_id} pin=${shortHex(res.body.pin_digest, 12)}`,
          res.elapsedMs
        );
        return res.body;
      } catch (err) {
        setPill($("sess-verify-pill"), "REFUSED", "pill-refused");
        appendEvent("mount", "REFUSED", String(err.message || err));
        throw err;
      }
    },

    async runVlLang(opts = {}) {
      syncTokenFromInput();
      const source = opts.source !== undefined ? opts.source : vllangSrcEl ? vllangSrcEl.value : PRESET_VLLANG_5STMT;
      const seedRaw = opts.seed !== undefined ? opts.seed : Number($("vllang-seed")?.value ?? 42);
      const seed = Number.isInteger(seedRaw) ? seedRaw : 42;
      const injectH1Obstruction =
        opts.injectH1Obstruction !== undefined
          ? Boolean(opts.injectH1Obstruction)
          : Boolean($("vllang-inject-h1")?.checked ?? true);
      const useSession =
        opts.useSession !== undefined ? Boolean(opts.useSession) : Boolean($("vllang-bind-session")?.checked ?? false);
      const sid = opts.sessionId || currentSessionId();
      try {
        const res = await client.runVlLang({
          source,
          seed,
          injectH1Obstruction,
          sessionId: sid,
          useSession,
        });
        state.lastVlLang = res.body;
        const ver = renderVlLangReceipt(res.body);
        appendEvent(
          "vl-lang",
          ver.valid ? "PASS" : "REFUSED",
          `${res.body.schema} stmts=${res.body.statement_count} H1:${res.body.sheaf_h1_before}->${res.body.sheaf_h1_after}`,
          res.elapsedMs
        );
        return { receipt: res.body, inspection: ver };
      } catch (err) {
        setPill($("vllang-verify-pill"), "REFUSED", "pill-refused");
        setText($("vllang-output"), `REFUSED: ${String(err.message || err)}`);
        appendEvent("vl-lang", "REFUSED", String(err.message || err));
        throw err;
      }
    },

    async runSolve(opts = {}) {
      syncTokenFromInput();
      const sid = opts.sessionId || currentSessionId();
      let payload;
      if (opts.payload) {
        payload = { ...opts.payload, session_id: sid };
      } else {
        const raw = (opts.input !== undefined ? opts.input : solverInEl ? solverInEl.value : "").trim();
        if (raw.startsWith("{")) {
          const parsed = parseStrictJson(raw);
          payload = { ...parsed, session_id: sid };
        } else if (raw.startsWith("handle://") || (!raw.includes("\n") && !raw.startsWith("p cnf"))) {
          payload = { target: raw, kind: opts.kind || "auto", session_id: sid };
        } else {
          payload = { dimacs: raw, kind: opts.kind || "sat", session_id: sid };
        }
      }
      try {
        const res = await client.solveWorkbench(payload);
        state.lastSolve = res.body;
        const ver = renderSolverResult(res.body);
        appendEvent(
          "solver",
          ver && ver.valid ? "PASS" : "REFUSED",
          `solve verdict=${res.body.receipt.verdict} backend=${res.body.receipt.solver_backend}`,
          res.elapsedMs
        );
        return { response: res.body, inspection: ver };
      } catch (err) {
        setPill($("solver-verdict-pill"), "REFUSED", "pill-refused");
        setPill($("solver-verify-pill"), "REFUSED", "pill-refused");
        setText($("solver-output"), `REFUSED: ${String(err.message || err)}`);
        appendEvent("solver", "REFUSED", String(err.message || err));
        throw err;
      }
    },

    async runBqp(opts = {}) {
      syncTokenFromInput();
      const sid = opts.sessionId || currentSessionId();
      const rankBudgetRaw = opts.rankBudget !== undefined ? opts.rankBudget : Number($("solver-rank-budget")?.value ?? 8);
      const rankBudget = Number.isInteger(rankBudgetRaw) && rankBudgetRaw >= 1 ? rankBudgetRaw : 8;
      let payload;
      if (opts.circuit) {
        payload = { ...opts.circuit, rank_budget: rankBudget, session_id: sid };
      } else {
        const raw = (opts.input !== undefined ? opts.input : solverInEl ? solverInEl.value : "").trim();
        if (raw.startsWith("{")) {
          const parsed = parseStrictJson(raw);
          payload = { ...parsed, rank_budget: parsed.rank_budget ?? rankBudget, session_id: sid };
        } else {
          payload = { ...buildBrickwork8qCircuit(8), rank_budget: rankBudget, session_id: sid };
        }
      }
      try {
        const res = await client.profileBqp(payload);
        state.lastBqp = res.body;
        const ver = renderSolverResult(res.body);
        appendEvent(
          "bqp",
          ver && ver.valid ? "PASS" : "REFUSED",
          `bqp verdict=${res.body.receipt.verdict} blind=${res.body.receipt.local_h1_blind} kappa=${res.body.receipt.coupling_order_kappa}`,
          res.elapsedMs
        );
        return { response: res.body, inspection: ver };
      } catch (err) {
        setPill($("solver-verdict-pill"), "REFUSED", "pill-refused");
        setPill($("solver-verify-pill"), "REFUSED", "pill-refused");
        setText($("solver-output"), `REFUSED: ${String(err.message || err)}`);
        appendEvent("bqp", "REFUSED", String(err.message || err));
        throw err;
      }
    },

    async runInternetVi(opts = {}) {
      syncTokenFromInput();
      let payload = opts.payload ? { ...opts.payload } : null;
      if (!payload) {
        const mode = $("vi-mode-select")?.value || "offline_fixture";
        const query = ($("vi-query-input")?.value || PRESET_INTERNET_VI_OFFLINE.queries[0]).trim();
        const maxRamRaw = Number($("vi-max-ram")?.value ?? 4096);
        const maxLocalBytes = Number.isInteger(maxRamRaw) && maxRamRaw >= 512 ? maxRamRaw : 4096;
        if (mode === "live_urls") {
          const rawUrls = ($("vi-docs-input")?.value || "")
            .split(/\r?\n/)
            .map((s) => s.trim())
            .filter(Boolean);
          payload = {
            urls: rawUrls,
            queries: query ? [query] : [],
            train: true,
            revalidate: true,
            max_local_bytes: maxLocalBytes,
            vi_session_id: `wb-vi-live-${currentSessionId()}`,
            force_byte_fallback: true,
            seed: 1801,
          };
        } else {
          const docs = parseStrictJson($("vi-docs-input")?.value || JSON.stringify(PRESET_INTERNET_VI_OFFLINE.offline_documents));
          payload = {
            offline_documents: docs,
            queries: query ? [query] : PRESET_INTERNET_VI_OFFLINE.queries,
            train: true,
            max_local_bytes: maxLocalBytes,
            vi_session_id: `wb-vi-${currentSessionId()}`,
            force_byte_fallback: true,
            seed: 1801,
          };
        }
      }
      try {
        const res = await client.runInternetVi(payload);
        state.lastInternetVi = res.body;
        const ver = renderInternetViResult(res.body);
        appendEvent(
          "internet-vi",
          ver && ver.valid ? "PASS" : "REFUSED",
          `docs=${res.body.receipt.urls_observed} ram=${res.body.receipt.peak_resident_bytes}/${res.body.receipt.max_local_bytes}B H1=${res.body.receipt.surgery_h1_after}`,
          res.elapsedMs
        );
        return { response: res.body, inspection: ver };
      } catch (err) {
        setPill($("vi-verify-pill"), "REFUSED", "pill-refused");
        appendEvent("internet-vi", "REFUSED", String(err.message || err));
        throw err;
      }
    },

    async refreshMeshStatus() {
      syncTokenFromInput();
      try {
        const res = await client.getMeshStatus();
        state.lastMeshStatus = res.body;
        renderMeshStatus(res.body);
        return res.body;
      } catch (err) {
        appendEvent("mesh", "REFUSED", String(err.message || err));
        throw err;
      }
    },

    async enqueueDemoSlice({ locusId = null, deltaSteps = 1000 } = {}) {
      syncTokenFromInput();
      state.demoSliceSeq += 1;
      const seq = state.demoSliceSeq;
      const effLocus = locusId !== null ? locusId : (seq * 4099) % ADDRESS_SPACE_SIZE;
      const wireB64 = buildDemoLcgVlkcBase64(wasmRuntime, { x0: BigInt(42 + seq), tick: 140n });
      const res = await client.enqueueMeshSlice({
        slice_id: `wb-demo-lcg-${seq}`,
        locus_id: effLocus,
        delta_steps: deltaSteps,
        vlkc_wire_b64: wireB64,
      });
      await api.refreshMeshStatus();
      appendEvent("mesh", "PASS", `enqueued ${res.body.slice_id} locus=${effLocus} steps=${deltaSteps}`, res.elapsedMs);
      return res.body;
    },

    async stepOneMeshSlice({ nodeId = null } = {}) {
      const worker = ensureMeshWorker(nodeId);
      if (!worker.registered) {
        await worker.register();
      }
      const res = await worker.claimAndExecuteOnce();
      const meshSt = await api.refreshMeshStatus();
      setPill(
        $("mesh-worker-pill"),
        res.claimed ? (res.verified ? "PASS" : "REFUSED") : "IDLE",
        res.claimed ? (res.verified ? "pill-pass" : "pill-refused") : "pill-neutral"
      );
      appendEvent(
        "mesh-wasm",
        res.claimed ? (res.verified ? "PASS" : "REFUSED") : "OK",
        res.claimed
          ? `slice=${res.executed.slice_id} locus=${res.executed.locus_id} verified=${res.verified}`
          : "no pending slices to claim"
      );
      return { slice: res, meshStatus: meshSt, workerStats: worker.getStats() };
    },

    async runBrowserWasmWorker({ nodeId = null, maxSlices = 16, idleStopCount = 2, pollIntervalMs = 20 } = {}) {
      const worker = ensureMeshWorker(nodeId);
      const btnRun = $("btn-mesh-run-worker");
      const btnStop = $("btn-mesh-stop");
      if (btnRun) btnRun.disabled = true;
      if (btnStop) btnStop.disabled = false;
      try {
        if (!worker.registered) {
          await worker.register();
        }
        const loop = await worker.runLoop(maxSlices, {
          pollIntervalMs,
          idleStopCount,
          onSlice: () => {
            setText($("mesh-local-verified"), String(worker.getStats().slicesVerified));
          },
        });
        const meshSt = await api.refreshMeshStatus();
        state.lastWorkerRun = { loop, meshStatus: meshSt, workerStats: worker.getStats() };
        setPill(
          $("mesh-worker-pill"),
          loop.verified > 0 ? "PASS" : loop.refused > 0 ? "REFUSED" : "IDLE",
          loop.verified > 0 ? "pill-pass" : loop.refused > 0 ? "pill-refused" : "pill-neutral"
        );
        appendEvent(
          "mesh-wasm",
          loop.refused === 0 ? "PASS" : "REFUSED",
          `worker(${worker.nodeId}) processed=${loop.processed} verified=${loop.verified} daemon_verified=${meshSt.verified_slices}`
        );
        return state.lastWorkerRun;
      } finally {
        if (btnRun) btnRun.disabled = false;
        if (btnStop) btnStop.disabled = true;
      }
    },

    stopMeshWorker() {
      if (meshWorker) meshWorker.stop();
      appendEvent("mesh-wasm", "OK", "worker loop stopped");
    },

    inspectReceipt(objOrText = null) {
      const src = objOrText !== null ? objOrText : $("inspector-json")?.value || "";
      const res = renderInspection(src, { updateTextarea: objOrText !== null });
      appendEvent(
        "inspector",
        res.status,
        `wasm(imports=${res.wasmImports}) ${res.schema || "unknown"} -> ${res.status}`
      );
      return res;
    },

    async crossCheckDaemonAudit(objOrText = null) {
      syncTokenFromInput();
      const src = objOrText !== null ? objOrText : $("inspector-json")?.value || "";
      const parsed = typeof src === "string" ? parseStrictJson(src) : src;
      try {
        const res = await client.auditBundleOnDaemon(parsed);
        appendEvent("audit.py", "PASS", `daemon audit.py verified ${parsed.schema || "bundle"}`, res.elapsedMs);
        setText($("inspector-output"), JSON.stringify({ client_wasm: state.lastInspection, daemon_audit_py: res.body }, null, 2));
        return res.body;
      } catch (err) {
        appendEvent("audit.py", "REFUSED", String(err.message || err));
        throw err;
      }
    },

    async refreshAll() {
      const results = {};
      try {
        results.daemon = await api.refreshDaemonStatus();
      } catch (_e) {
        results.daemon = null;
      }
      try {
        results.session = await api.refreshSessionStatus();
      } catch (_e) {
        results.session = null;
      }
      try {
        results.mesh = await api.refreshMeshStatus();
      } catch (_e) {
        results.mesh = null;
      }
      return results;
    },

    executeMeshSlice: (slice) => executeMeshSlice(wasmRuntime, slice),

    getState() {
      return {
        ready: state.ready,
        importsCount: state.wasmImports,
        wasmBytes: state.wasmBytes,
        shaSelfTest: state.shaSelfTest,
        hasBearerToken: client.hasToken(),
        sessionId: currentSessionId(),
        daemonStatus: state.daemonStatus,
        lastSessionStatus: state.lastSessionStatus,
        lastCheckpoint: state.lastCheckpoint,
        lastVlLang: state.lastVlLang,
        lastSolve: state.lastSolve,
        lastBqp: state.lastBqp,
        lastInternetVi: state.lastInternetVi,
        lastMeshStatus: state.lastMeshStatus,
        lastWorkerRun: state.lastWorkerRun,
        lastInspection: state.lastInspection,
        workerStats: meshWorker ? meshWorker.getStats() : null,
      };
    },
  };

  // Safe DOM event binding (no inline onclick handlers — 100% strict CSP compliant!)
  const bindClick = (id, fn) => {
    const el = $(id);
    if (!el) return;
    el.addEventListener("click", async () => {
      try {
        await fn();
      } catch (_err) {
        // Error already surfaced cleanly in UI status pills and event log (zero console errors).
      }
    });
  };

  try {
    wasmRuntime = await instantiateMeshWasm("./vl_wasm.wasm");
    const selfTest = runWasmShaSelfTest(wasmRuntime);
    if (!selfTest.passed) {
      throw new WorkbenchAuditError("WASM zero-import or streaming SHA-256 self-test failed");
    }

    state.wasmImports = wasmRuntime.importsCount;
    state.wasmBytes = wasmRuntime.wasmBytes;
    state.shaSelfTest = selfTest;
    api.wasmRuntime = wasmRuntime;
    api.importsCount = wasmRuntime.importsCount;
    api.wasmBytes = wasmRuntime.wasmBytes;
    api.shaSelfTest = selfTest;

    setPill(badgeWasmStatus, "WASM Ready (0-import)", "pill-pass");
    setPill(badgeWasmImports, `Imports: ${wasmRuntime.importsCount}`, "pill-pass");
    setPill(badgeWasmSize, `Size: ${wasmRuntime.wasmBytes} B`, "pill-neutral");
    setPill(badgeShaSelfTest, "SHA-256 Stream: PASS", "pill-pass");
    setText($("inspector-wasm-meta"), `imports=${wasmRuntime.importsCount} | bytes=${wasmRuntime.wasmBytes} B | SHA-256('abc') & 1M*'a' streaming PASS`);

    // Wire all panel buttons
    bindClick("btn-refresh-all", () => api.refreshAll());
    bindClick("btn-session-status", () => api.refreshSessionStatus());
    bindClick("btn-session-checkpoint", () => api.checkpointSession());
    bindClick("btn-workbench-mount", () => api.mountHandle());

    bindClick("btn-vllang-preset", () => {
      if (vllangSrcEl) vllangSrcEl.value = PRESET_VLLANG_5STMT;
      const chk = $("vllang-inject-h1");
      if (chk) chk.checked = true;
      appendEvent("vl-lang", "OK", "Loaded 5-statement Unified Calculus preset");
    });
    bindClick("btn-vllang-run", () => api.runVlLang());

    bindClick("btn-preset-php", () => {
      if (solverInEl) solverInEl.value = buildPhpDimacs(5, 4);
      appendEvent("solver", "OK", "Loaded PHP(5,4) DIMACS UNSAT preset");
    });
    bindClick("btn-preset-bqp8", () => {
      if (solverInEl) solverInEl.value = JSON.stringify(buildBrickwork8qCircuit(8), null, 2);
      const rb = $("solver-rank-budget");
      if (rb) rb.value = "8";
      appendEvent("solver", "OK", "Loaded 8q Clifford+T brickwork preset");
    });
    bindClick("btn-preset-bqp64", () => {
      if (solverInEl) solverInEl.value = JSON.stringify(buildInterleaved64qCircuit(64), null, 2);
      appendEvent("solver", "OK", "Loaded 64q interleaved Clifford+T preset");
    });
    bindClick("btn-solve-sat", () => api.runSolve({ kind: "sat" }));
    bindClick("btn-solve-bqp", () => api.runBqp());

    bindClick("btn-vi-preset", () => {
      const sel = $("vi-mode-select");
      if (sel) sel.value = "offline_fixture";
      if (viQueryEl) viQueryEl.value = PRESET_INTERNET_VI_OFFLINE.queries[0];
      if (viDocsEl) viDocsEl.value = JSON.stringify(PRESET_INTERNET_VI_OFFLINE.offline_documents, null, 2);
      appendEvent("internet-vi", "OK", "Loaded 5-document offline VI fixture");
    });
    bindClick("btn-vi-run", () => api.runInternetVi());

    bindClick("btn-mesh-refresh", () => api.refreshMeshStatus());
    bindClick("btn-mesh-enqueue-demo", () => api.enqueueDemoSlice());
    bindClick("btn-mesh-step-one", () => api.stepOneMeshSlice());
    bindClick("btn-mesh-run-worker", () => api.runBrowserWasmWorker());
    bindClick("btn-mesh-stop", () => api.stopMeshWorker());

    bindClick("btn-inspect-verify", () => api.inspectReceipt());
    bindClick("btn-inspect-tamper", () => {
      const jsonEl = $("inspector-json");
      if (!jsonEl || !jsonEl.value.trim()) return;
      const obj = parseStrictJson(jsonEl.value);
      const tampered = { ...obj };
      if (typeof tampered.receipt_digest === "string") {
        tampered.receipt_digest = (tampered.receipt_digest[0] === "0" ? "f" : "0") + tampered.receipt_digest.slice(1);
      } else {
        tampered.tampered_field = true;
      }
      renderInspection(tampered, { updateTextarea: true });
      appendEvent("inspector", "REFUSED", "Tamper simulation verified fail-closed");
    });
    bindClick("btn-inspect-daemon-audit", () => api.crossCheckDaemonAudit());

    // Enable interactive buttons once WASM is ready
    for (const btn of document.querySelectorAll("button[data-requires-wasm]")) {
      btn.disabled = false;
    }

    // Perform initial non-fatal refresh against daemon
    await api.refreshAll();

    state.ready = true;
    api.ready = true;
    window.__VL_WORKBENCH__ = api;
    window.__VL_WORKBENCH_READY__ = true;
    appendEvent("boot", "PASS", `Workbench ready (vl_wasm.wasm ${wasmRuntime.wasmBytes} B, imports=0)`);
    return api;
  } catch (err) {
    window.__VL_WORKBENCH_ERROR__ = String(err);
    setPill(badgeWasmStatus, "WASM Init Failed", "pill-refused");
    appendEvent("boot", "REFUSED", String(err.message || err));
    return null;
  }
}

if (typeof document !== "undefined" && typeof window !== "undefined") {
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", () => {
      bootBrowserWorkbench();
    });
  } else {
    bootBrowserWorkbench();
  }
}
