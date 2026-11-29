// Zero-Import Standalone Node.js Cross-Language Auditor for **The Virtual Layer** (`verifiers/audit.mjs`).
//
// Uses ONLY Node.js built-ins (`node:crypto`, `node:fs`, `node:path`, `node:url`).
// Uses `fileURLToPath` cleanly on both Windows and POSIX (avoiding the `URL.pathname` `/C:/` defect).

import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

export const GENESIS_DIGEST = "0".repeat(64);
const ED25519_SPKI_PREFIX = Buffer.from("302a300506032b6570032100", "hex");
const ED25519_L = (1n << 252n) + 27742317777372353535851937790883648493n;

const LONE_SURROGATE_RE = /[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/;

export class AuditError extends Error {
  constructor(msg) {
    super(msg);
    this.name = "AuditError";
  }
}

export function canonicalJson(val, depth = 0) {
  if (depth > 32) throw new AuditError("JSON depth > 32");
  if (val === null || typeof val === "boolean") return JSON.stringify(val);
  if (typeof val === "number") {
    if (!Number.isFinite(val)) throw new AuditError("Non-finite number rejected");
    if (Object.is(val, -0)) return "0";
    return JSON.stringify(val);
  }
  if (typeof val === "string") {
    if (LONE_SURROGATE_RE.test(val)) throw new AuditError("Lone UTF-16 surrogate rejected");
    return JSON.stringify(val);
  }
  if (Array.isArray(val)) {
    return "[" + val.map((x) => canonicalJson(x, depth + 1)).join(",") + "]";
  }
  if (typeof val === "object") {
    const keys = Object.keys(val).sort();
    return (
      "{" +
      keys
        .map((k) => {
          if (LONE_SURROGATE_RE.test(k)) throw new AuditError("Lone UTF-16 surrogate in key");
          return JSON.stringify(k) + ":" + canonicalJson(val[k], depth + 1);
        })
        .join(",") +
      "}"
    );
  }
  throw new AuditError(`Unsupported value type: ${typeof val}`);
}

export function domainDigest(domain, payload) {
  if (!domain || domain.includes("\u0000")) throw new AuditError("Invalid domain tag");
  const h = crypto.createHash("sha256");
  h.update(Buffer.from(domain, "utf8"));
  h.update(Buffer.from([0x00]));
  h.update(Buffer.from(canonicalJson(payload), "utf8"));
  return h.digest("hex");
}

// Strict recursive JSON scanner catching duplicate keys & unsafe integers before/alongside JSON.parse
function scanStrictJsonTokens(text, v1Mode = false) {
  let pos = 0;
  const n = text.length;

  const skipWs = () => {
    while (pos < n && (text[pos] === " " || text[pos] === "\t" || text[pos] === "\r" || text[pos] === "\n")) pos++;
  };

  const parseString = () => {
    if (text[pos] !== '"') throw new AuditError("Expected '\"'");
    pos++;
    let out = "";
    while (pos < n) {
      const ch = text[pos++];
      if (ch === '"') {
        if (LONE_SURROGATE_RE.test(out)) throw new AuditError("Lone UTF-16 surrogate");
        return out;
      }
      if (ch.charCodeAt(0) < 0x20) throw new AuditError("Unescaped control char");
      if (ch === "\\") {
        if (pos >= n) throw new AuditError("Unterminated escape");
        const esc = text[pos++];
        if (esc === '"' || esc === "\\" || esc === "/") out += esc;
        else if (esc === "b") out += "\b";
        else if (esc === "f") out += "\f";
        else if (esc === "n") out += "\n";
        else if (esc === "r") out += "\r";
        else if (esc === "t") out += "\t";
        else if (esc === "u") {
          const hex = text.slice(pos, pos + 4);
          if (!/^[0-9a-fA-F]{4}$/.test(hex)) throw new AuditError("Invalid \\u escape");
          pos += 4;
          out += String.fromCharCode(parseInt(hex, 16));
        } else {
          throw new AuditError(`Invalid escape \\${esc}`);
        }
      } else {
        out += ch;
      }
    }
    throw new AuditError("Unterminated string");
  };

  const parseValue = (depth) => {
    if (depth > 32) throw new AuditError("Depth > 32");
    skipWs();
    if (pos >= n) throw new AuditError("Unexpected EOF");
    const c = text[pos];
    if (c === "{") {
      pos++;
      skipWs();
      const obj = {};
      const seen = new Set();
      if (pos < n && text[pos] === "}") {
        pos++;
        return obj;
      }
      while (true) {
        skipWs();
        const k = parseString();
        if (v1Mode && !/^[\x00-\x7F]*$/.test(k)) throw new AuditError("Non-ASCII key in canonical-metadata-v1");
        if (seen.has(k)) throw new AuditError(`Duplicate JSON key: ${k}`);
        seen.add(k);
        skipWs();
        if (text[pos] !== ":") throw new AuditError("Expected ':'");
        pos++;
        obj[k] = parseValue(depth + 1);
        skipWs();
        if (text[pos] === "}") {
          pos++;
          return obj;
        }
        if (text[pos] !== ",") throw new AuditError("Expected ',' or '}'");
        pos++;
      }
    }
    if (c === "[") {
      pos++;
      skipWs();
      const arr = [];
      if (pos < n && text[pos] === "]") {
        pos++;
        return arr;
      }
      while (true) {
        arr.push(parseValue(depth + 1));
        skipWs();
        if (text[pos] === "]") {
          pos++;
          return arr;
        }
        if (text[pos] !== ",") throw new AuditError("Expected ',' or ']'");
        pos++;
      }
    }
    if (c === '"') return parseString();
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
    if (!numMatch) throw new AuditError("Invalid JSON token");
    const tok = numMatch[0];
    pos += tok.length;
    if (v1Mode) {
      if (tok === "-0" || tok.includes(".") || tok.includes("e") || tok.includes("E")) {
        throw new AuditError(`Forbidden number token ${tok} in canonical-metadata-v1`);
      }
      const bi = BigInt(tok);
      const maxSafe = (1n << 53n) - 1n;
      if (bi > maxSafe || bi < -maxSafe) throw new AuditError("Unsafe integer in canonical-metadata-v1");
      return Number(bi);
    }
    const num = Number(tok);
    if (!Number.isFinite(num)) throw new AuditError("Non-finite number");
    return num;
  };

  const root = parseValue(0);
  skipWs();
  if (pos !== n) throw new AuditError("Trailing garbage after JSON value");
  return root;
}

export function auditCanonicalMetadataV1(rawBuf) {
  if (!Buffer.isBuffer(rawBuf)) throw new AuditError("Expected Buffer");
  if (rawBuf.length >= 3 && rawBuf[0] === 0xef && rawBuf[1] === 0xbb && rawBuf[2] === 0xbf) {
    throw new AuditError("UTF-8 BOM forbidden");
  }
  if (
    rawBuf.length === 0 ||
    rawBuf[rawBuf.length - 1] !== 0x0a ||
    (rawBuf.length >= 2 && (rawBuf[rawBuf.length - 2] === 0x0a || rawBuf[rawBuf.length - 2] === 0x0d))
  ) {
    throw new AuditError("Must end in single LF");
  }
  const bodyBuf = rawBuf.subarray(0, rawBuf.length - 1);
  // Strict UTF-8 check via TextDecoder fatal=true
  let text;
  try {
    text = new TextDecoder("utf-8", { fatal: true, ignoreBOM: true }).decode(bodyBuf);
  } catch {
    throw new AuditError("Invalid UTF-8 byte sequence");
  }
  const parsed = scanStrictJsonTokens(text, true);
  if (parsed === null || typeof parsed !== "object" || Array.isArray(parsed)) {
    throw new AuditError("Root must be JSON object");
  }
  const reencoded = Buffer.from(canonicalJson(parsed) + "\n", "utf8");
  if (!reencoded.equals(rawBuf)) {
    throw new AuditError("Non-canonical JSON byte encoding");
  }
  const sha = crypto.createHash("sha256").update(bodyBuf).digest("hex");
  return { doc: parsed, sha256: sha };
}

export function auditTemporalInt(token) {
  if (typeof token !== "string" || !/^(?:0|-?[1-9][0-9]*)$/.test(token)) {
    throw new AuditError(`Invalid temporal int token: ${token}`);
  }
  return BigInt(token);
}

export function auditTemporalBinary64(beHex) {
  if (typeof beHex !== "string" || !/^[0-9a-f]{16}$/.test(beHex)) {
    throw new AuditError(`Invalid binary64 hex: ${beHex}`);
  }
  const buf = Buffer.from(beHex, "hex");
  const v = buf.readDoubleBE(0);
  if (!Number.isFinite(v)) throw new AuditError("Non-finite IEEE-754 binary64");
  return v;
}

export function verifyEd25519Hex(pubKeyHex, messageBuf, sigHex) {
  if (!/^[0-9a-f]{64}$/.test(pubKeyHex) || !/^[0-9a-f]{128}$/.test(sigHex)) return false;
  const sigBuf = Buffer.from(sigHex, "hex");
  const sLittle = Buffer.from(sigBuf.subarray(32, 64)).reverse();
  const sVal = BigInt("0x" + sLittle.toString("hex"));
  if (sVal >= ED25519_L) return false;
  try {
    const spkiDer = Buffer.concat([ED25519_SPKI_PREFIX, Buffer.from(pubKeyHex, "hex")]);
    const pubObj = crypto.createPublicKey({ key: spkiDer, format: "der", type: "spki" });
    return crypto.verify(null, messageBuf, pubObj, sigBuf);
  } catch {
    return false;
  }
}

export function auditQuorumCertificate(cert, memberIds = null, memberPublicKeys = null) {
  const mem = cert.membership;
  const prop = cert.proposal;
  const rawMembers = memberIds !== null ? [...memberIds] : [...mem.member_ids];
  const membersSorted = [...new Set(rawMembers.map(String))].sort();
  if (membersSorted.length === 0 || membersSorted.length !== rawMembers.length) {
    throw new AuditError("Invalid or duplicate quorum member_ids");
  }
  const qMin = Math.floor(membersSorted.length / 2) + 1;
  const scheme = String(mem.signature_scheme ?? "ed25519-rfc8032");
  if (scheme !== "ed25519-rfc8032") {
    throw new AuditError(`Unsupported signature_scheme in Node verifier: ${scheme}`);
  }
  const rawPks = mem.member_public_keys;
  if (!rawPks || typeof rawPks !== "object") throw new AuditError("Missing member_public_keys");
  const pks = {};
  for (const m of membersSorted) {
    if (!(m in rawPks)) throw new AuditError(`Missing public key for ${m}`);
    pks[m] = String(rawPks[m]);
    if (memberPublicKeys && String(memberPublicKeys[m]) !== pks[m]) {
      throw new AuditError(`Pinned public key mismatch for ${m}`);
    }
  }
  const expMemDg = domainDigest("vl.quorum-membership.v1", {
    lineage_id: String(prop.lineage_id),
    member_ids: membersSorted,
    member_public_keys: pks,
    signature_scheme: "ed25519-rfc8032",
  });
  if (mem.membership_digest !== expMemDg || prop.membership_digest !== expMemDg) {
    throw new AuditError("membership_digest mismatch");
  }
  if (Number(mem.quorum_size) !== qMin) throw new AuditError("quorum_size mismatch");

  const propBody = {
    lineage_id: String(prop.lineage_id),
    membership_digest: expMemDg,
    operation_id: String(prop.operation_id),
    predecessor_manifest_digest: String(prop.predecessor_manifest_digest),
    proposer_id: String(prop.proposer_id),
    schema: "vl.quorum-proposal.v1",
    slot: Number(prop.slot),
    state_manifest_digest: String(prop.state_manifest_digest),
    term: Number(prop.term),
  };
  const propDg = domainDigest("vl.quorum-proposal.v1", propBody);
  if (prop.proposal_digest !== propDg) throw new AuditError("proposal_digest mismatch");

  const votes = cert.votes;
  if (!Array.isArray(votes) || votes.length < qMin) throw new AuditError("Insufficient quorum votes");
  const seen = new Set();
  const normVotes = [];
  for (const v of votes) {
    const vid = String(v.voter_id);
    if (!membersSorted.includes(vid) || seen.has(vid)) throw new AuditError(`Invalid/dup voter ${vid}`);
    seen.add(vid);
    if (
      v.proposal_digest !== propDg ||
      String(v.lineage_id) !== propBody.lineage_id ||
      Number(v.slot) !== propBody.slot ||
      Number(v.term) !== propBody.term
    ) {
      throw new AuditError("Vote coordinate mismatch");
    }
    const voteMsg = Buffer.from(
      canonicalJson({
        domain: "vl.quorum-vote.v1",
        lineage_id: propBody.lineage_id,
        proposal_digest: propDg,
        slot: propBody.slot,
        term: propBody.term,
        voter_id: vid,
      }),
      "utf8"
    );
    if (!verifyEd25519Hex(pks[vid], voteMsg, String(v.signature))) {
      throw new AuditError(`Ed25519 vote verification failed for ${vid}`);
    }
    normVotes.push({
      lineage_id: propBody.lineage_id,
      proposal_digest: propDg,
      signature: String(v.signature),
      signature_scheme: "ed25519-rfc8032",
      slot: propBody.slot,
      term: propBody.term,
      voter_id: vid,
    });
  }
  normVotes.sort((a, b) => (a.voter_id < b.voter_id ? -1 : a.voter_id > b.voter_id ? 1 : 0));
  const expCertDg = domainDigest("vl.quorum-certificate.v1", {
    proposal_digest: propDg,
    quorum_size: qMin,
    schema: "vl.quorum-certificate.v1",
    votes: normVotes,
  });
  if (cert.certificate_digest !== expCertDg) throw new AuditError("certificate_digest mismatch");
  return { certificate_digest: expCertDg, votes_verified: normVotes.length };
}

export function auditContinuityBundle(bundle) {
  if (bundle.schema !== "vl.continuity-bundle.v1") throw new AuditError("Invalid continuity bundle schema");
  const pipelineId = String(bundle.pipeline_id);
  const receipts = bundle.receipts;
  if (!Array.isArray(receipts) || receipts.length === 0) throw new AuditError("Empty receipts");

  let prevGroundFp = domainDigest("vl.pipeline-genesis.v1", {
    initial_input: bundle.initial_input,
    pipeline_id: pipelineId,
  });
  let prevContDg = GENESIS_DIGEST;
  let prevManifestDg = GENESIS_DIGEST;
  const expectedStages = bundle.expected_stages ?? null;

  for (let idx = 0; idx < receipts.length; idx++) {
    const rcpt = receipts[idx];
    if (rcpt.pipeline_id !== pipelineId || Number(rcpt.stage_index) !== idx) {
      throw new AuditError(`Stage ${idx} identity mismatch`);
    }
    if (rcpt.prev_continuity_digest !== prevContDg) throw new AuditError(`Stage ${idx} broken chain`);
    if (rcpt.source_ground_fingerprint !== prevGroundFp) throw new AuditError(`Stage ${idx} broken genesis lineage`);
    if (expectedStages !== null) {
      if (idx >= expectedStages.length) throw new AuditError("Receipt count exceeds expected_stages");
      const exp = expectedStages[idx];
      if (rcpt.stage_id !== exp.stage_id || rcpt.target_ground_fingerprint !== exp.target_ground_fingerprint) {
        throw new AuditError(`Stage ${idx} forged stage specification`);
      }
    }
    const qCert = rcpt.quorum_certificate;
    auditQuorumCertificate(qCert, bundle.quorum_member_ids, bundle.quorum_member_public_keys ?? null);
    const prop = qCert.proposal;
    if (Number(prop.slot) !== idx + 1 || prop.predecessor_manifest_digest !== prevManifestDg) {
      throw new AuditError(`Stage ${idx} slot/predecessor mismatch`);
    }
    const manifestDg = domainDigest("vl.stage-manifest.v1", {
      output_digest: String(rcpt.output_digest),
      pipeline_id: pipelineId,
      prev_continuity_digest: prevContDg,
      source_ground_fingerprint: prevGroundFp,
      stage_id: String(rcpt.stage_id),
      stage_index: idx,
      target_ground_fingerprint: String(rcpt.target_ground_fingerprint),
    });
    if (prop.state_manifest_digest !== manifestDg) throw new AuditError(`Stage ${idx} state_manifest_digest mismatch`);
    const contDg = domainDigest("vl.continuity-receipt.v1", {
      certificate_digest: String(qCert.certificate_digest),
      manifest_digest: manifestDg,
      pipeline_id: pipelineId,
      stage_index: idx,
    });
    if (rcpt.continuity_digest !== contDg) throw new AuditError(`Stage ${idx} continuity_digest mismatch`);
    prevGroundFp = String(rcpt.target_ground_fingerprint);
    prevContDg = contDg;
    prevManifestDg = manifestDg;
  }
  return {
    final_continuity_digest: prevContDg,
    final_ground_fingerprint: prevGroundFp,
    stages_verified: receipts.length,
    status: "PASS",
  };
}

function anfMulJs(left, right) {
  const prod = new Set();
  for (const a of left) {
    for (const b of right) {
      const m = BigInt(a) | BigInt(b);
      if (prod.has(m)) prod.delete(m);
      else prod.add(m);
    }
  }
  return Array.from(prod).sort((x, y) => (x < y ? -1 : x > y ? 1 : 0));
}

function anfPullbackJs(poly, opRows) {
  const res = new Set();
  for (const rawMask of poly) {
    let term = [0n];
    let bits = BigInt(rawMask);
    let idx = 0;
    while (bits > 0n) {
      if ((bits & 1n) === 1n) {
        term = anfMulJs(term, opRows[idx]);
        if (term.length === 0) break;
      }
      bits >>= 1n;
      idx++;
    }
    for (const t of term) {
      if (res.has(t)) res.delete(t);
      else res.add(t);
    }
  }
  return Array.from(res).sort((x, y) => (x < y ? -1 : x > y ? 1 : 0));
}

export function auditPfg001FlowBundle(bundle) {
  if (bundle.schema !== "vl.pfg001-flow.v1") throw new AuditError("Invalid PFG-001 schema");
  const body = {};
  for (const [k, v] of Object.entries(bundle)) {
    if (k !== "bundle_digest") body[k] = v;
  }
  const expDg = domainDigest("vl.pfg001-flow.v1", body);
  if (bundle.bundle_digest !== expDg) throw new AuditError("PFG-001 bundle_digest mismatch");

  const width = Number(bundle.width);
  const opRows = bundle.operator_anf.map((row) =>
    Array.from(new Set(row.map((m) => BigInt(m)))).sort((x, y) => (x < y ? -1 : x > y ? 1 : 0))
  );
  const hPoly = Array.from(new Set(bundle.observer_anf.map((m) => BigInt(m)))).sort((x, y) =>
    x < y ? -1 : x > y ? 1 : 0
  );
  const basis = bundle.krylov_basis_anf.map((p) =>
    Array.from(new Set(p.map((m) => BigInt(m)))).sort((x, y) => (x < y ? -1 : x > y ? 1 : 0))
  );
  const coeffs = bundle.minimal_poly_coeffs.map((c) => Number(c));
  const r = basis.length;
  if (opRows.length !== width || r < 1 || coeffs.length !== r) {
    throw new AuditError("Malformed PFG-001 dimensions");
  }
  const eqArr = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  if (hPoly.length === 0 || !eqArr(basis[0], hPoly)) {
    throw new AuditError("PFG-001 basis[0] mismatch");
  }
  const pivots = new Map();
  for (let k = 0; k < r; k++) {
    if (k > 0) {
      const expGk = anfPullbackJs(basis[k - 1], opRows);
      if (!eqArr(basis[k], expGk)) throw new AuditError(`PFG-001 Krylov mismatch at ${k}`);
    }
    const rem = new Set(basis[k]);
    while (rem.size > 0) {
      let lead = -1n;
      for (const m of rem) if (m > lead) lead = m;
      if (!pivots.has(lead)) break;
      for (const pm of pivots.get(lead)) {
        if (rem.has(pm)) rem.delete(pm);
        else rem.add(pm);
      }
    }
    if (rem.size === 0) throw new AuditError(`PFG-001 non-minimal basis at ${k}`);
    let maxLead = -1n;
    for (const m of rem) if (m > maxLead) maxLead = m;
    pivots.set(maxLead, rem);
  }
  const gr = anfPullbackJs(basis[r - 1], opRows);
  const rhs = new Set();
  for (let j = 0; j < r; j++) {
    if (coeffs[j] === 1) {
      for (const m of basis[j]) {
        if (rhs.has(m)) rhs.delete(m);
        else rhs.add(m);
      }
    }
  }
  const rhsSorted = Array.from(rhs).sort((x, y) => (x < y ? -1 : x > y ? 1 : 0));
  if (!eqArr(rhsSorted, gr)) throw new AuditError("PFG-001 minimal polynomial identity failed");
  return { rank: r, status: "PASS", width };
}

export async function auditWasmNucleus(wasmPath, numRandom = 1000) {
  const bytes = fs.readFileSync(wasmPath);
  const mod = new WebAssembly.Module(bytes);
  const imports = WebAssembly.Module.imports(mod);
  if (imports.length !== 0) {
    throw new AuditError(`WASM nucleus must have 0 imports, got ${imports.length}`);
  }
  const inst = new WebAssembly.Instance(mod, {});
  const exp = inst.exports;
  const mem = new Uint8Array(exp.memory.buffer);
  const inPtr = exp.vl_wasm_scratch_in_ptr();
  const outPtr = exp.vl_wasm_scratch_out_ptr();

  let rng = 0x9e3779b97f4a7c15n;
  const nextU64 = () => {
    rng ^= (rng << 13n) & ((1n << 64n) - 1n);
    rng ^= rng >> 7n;
    rng ^= (rng << 17n) & ((1n << 64n) - 1n);
    return rng;
  };

  for (let i = 0; i < numRandom; i++) {
    // 1. LCG jump parity
    const m = (nextU64() % ((1n << 61n) - 2n)) + 2n;
    const a = nextU64() % m;
    const c = nextU64() % m;
    const x0 = nextU64() % m;
    const steps = nextU64() & 0xffff_ffff_ffffn;

    let accA = 1n;
    let accB = 0n;
    let curA = a;
    let curB = c;
    let n = steps;
    while (n > 0n) {
      if ((n & 1n) === 1n) {
        accA = (curA * accA) % m;
        accB = (curA * accB + curB) % m;
      }
      curB = (curA * curB + curB) % m;
      curA = (curA * curA) % m;
      n >>= 1n;
    }
    const expectedLcg = (accA * x0 + accB) % m;
    const wasmLcg = BigInt.asUintN(64, exp.vl_wasm_lcg_jump_u64(a, c, m, x0, steps));
    if (wasmLcg !== expectedLcg) {
      throw new AuditError(`WASM LCG mismatch at iter ${i}: ${wasmLcg} != ${expectedLcg}`);
    }

    // 2. Reversible cubic shear round-trip
    const x32 = Number(nextU64() & 0xffff_ffffn);
    const k32 = Number((nextU64() & 0xffffn) << 16n);
    const shSteps = BigInt(i * 17 + 1);
    const shFwd = exp.vl_wasm_reversible_shear_u32(x32, k32, shSteps);
    if (shFwd < 0n) throw new AuditError("WASM shear failed");
    const shBack = exp.vl_wasm_reversible_shear_u32(Number(shFwd), k32, -shSteps);
    if (Number(shBack) !== x32) {
      throw new AuditError(`WASM reversible shear round-trip failed at iter ${i}`);
    }

    // 3. SHA-256 parity on variable-length buffers
    const msgLen = i % 193;
    const payload = Buffer.alloc(msgLen);
    for (let j = 0; j < msgLen; j++) payload[j] = (i * 31 + j * 17) & 0xff;
    mem.set(payload, inPtr);
    if (exp.vl_wasm_sha256(msgLen) !== 0) throw new AuditError("vl_wasm_sha256 failed");
    const wasmHex = Buffer.from(mem.subarray(outPtr, outPtr + 32)).toString("hex");
    const refHex = crypto.createHash("sha256").update(payload).digest("hex");
    if (wasmHex !== refHex) {
      throw new AuditError(`WASM SHA-256 mismatch at len ${msgLen}: ${wasmHex} != ${refHex}`);
    }
  }
  return { imports: 0, random_cases_verified: numRandom, status: "PASS", wasm_bytes: bytes.length };
}

export function runSelftest(vectorsPath = null) {
  let checks = 0;
  if (vectorsPath && fs.existsSync(vectorsPath)) {
    const spec = JSON.parse(fs.readFileSync(vectorsPath, "utf8"));
    for (const vec of spec.vectors) {
      const body = Buffer.from(vec.input_json, "utf8");
      const le = vec.line_ending;
      const suffix =
        le === "lf"
          ? Buffer.from("\n")
          : le === "double_lf"
          ? Buffer.from("\n\n")
          : le === "crlf"
          ? Buffer.from("\r\n")
          : Buffer.alloc(0);
      const prefix = vec.prefix_bom ? Buffer.from([0xef, 0xbb, 0xbf]) : Buffer.alloc(0);
      const raw = Buffer.concat([prefix, body, suffix]);
      if (vec.accept) {
        const { sha256 } = auditCanonicalMetadataV1(raw);
        if (sha256 !== vec.canonical_sha256) {
          throw new AuditError(`Vector ${vec.id} digest mismatch: ${sha256} != ${vec.canonical_sha256}`);
        }
      } else {
        let rejected = false;
        try {
          auditCanonicalMetadataV1(raw);
        } catch {
          rejected = true;
        }
        if (!rejected) throw new AuditError(`Negative vector ${vec.id} unexpectedly accepted!`);
      }
      checks++;
    }
  } else {
    const { sha256 } = auditCanonicalMetadataV1(Buffer.from("{}\n"));
    if (sha256 !== "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a") {
      throw new AuditError("Empty object digest mismatch");
    }
    checks++;
  }
  // RFC 8032 Vector 1
  const pk1 = "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a";
  const sig1 =
    "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155" +
    "5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b";
  if (!verifyEd25519Hex(pk1, Buffer.alloc(0), sig1)) throw new AuditError("RFC 8032 vector 1 failed");
  if (verifyEd25519Hex(pk1, Buffer.from("x"), sig1)) throw new AuditError("RFC 8032 tampered accepted");
  checks += 2;
  return { checks, script_dir_exists: fs.existsSync(__dirname), status: "PASS", verifier: "audit.mjs" };
}

const isMain = process.argv[1] && path.resolve(process.argv[1]) === __filename;
if (isMain) {
  const args = process.argv.slice(2);
  if (args.length === 0 || args[0] === "--selftest") {
    const res = runSelftest(args[1] ?? null);
    console.log(JSON.stringify(res));
  } else if (args[0] === "--verify-wasm") {
    const res = await auditWasmNucleus(args[1]);
    console.log(JSON.stringify(res));
  } else if (args[0] === "--bundle") {
    const raw = fs.readFileSync(args[1], "utf8");
    const bundle = scanStrictJsonTokens(raw, false);
    const res =
      bundle.schema === "vl.pfg001-flow.v1" ? auditPfg001FlowBundle(bundle) : auditContinuityBundle(bundle);
    console.log(JSON.stringify(res));
  } else {
    console.error("Usage: node audit.mjs [--selftest [vectors.json] | --verify-wasm <file.wasm> | --bundle <bundle.json>]");
    process.exit(2);
  }
}
