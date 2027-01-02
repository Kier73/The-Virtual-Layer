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
const SHA256_HEX_RE = /^[0-9a-f]{64}$/;
const LIFT_TIERS = new Map([
  [0, "TIER0_CAS_RESULT_PIN"],
  [1, "TIER1_FIBER_QUOTIENT"],
  [2, "TIER2_HANKEL_REALIZATION"],
  [3, "TIER3_SUBSPACE_OPERATOR"],
  [4, "TIER4_TEACHER_FALLBACK"],
]);
const STATE_KINDS = new Set([
  "recurrent",
  "kv-cache",
  "attention-cache",
  "convolution",
  "hidden-intermediate",
  "custom",
]);
const STATE_DTYPE_BITS = new Map([
  ["BOOL", 8],
  ["U8", 8],
  ["I8", 8],
  ["I16", 16],
  ["U16", 16],
  ["F16", 16],
  ["BF16", 16],
  ["F8_E4M3", 8],
  ["F8_E5M2", 8],
  ["F4", 4],
  ["I32", 32],
  ["U32", 32],
  ["F32", 32],
  ["I64", 64],
  ["U64", 64],
  ["F64", 64],
]);
const STATE_PAGE_BYTES = 4096;

export class AuditError extends Error {
  constructor(msg) {
    super(msg);
    this.name = "AuditError";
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
    const keys = Object.keys(val).sort(compareCodePoints);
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
        Object.defineProperty(obj, k, {
          configurable: true,
          enumerable: true,
          value: parseValue(depth + 1),
          writable: true,
        });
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
  if (expectedStages !== null && receipts.length !== expectedStages.length) {
    throw new AuditError(`Receipt count ${receipts.length} !== expected_stages ${expectedStages.length}`);
  }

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

function parseCanonicalAnfJs(rawPoly, width) {
  if (!Array.isArray(rawPoly)) throw new AuditError("ANF polynomial must be array");
  const limit = 1n << BigInt(width);
  const out = [];
  for (const item of rawPoly) {
    if (typeof item !== "number" || !Number.isInteger(item)) {
      throw new AuditError(`ANF monomial must be integer, got ${item}`);
    }
    const m = BigInt(item);
    if (m < 0n || m >= limit) throw new AuditError(`ANF monomial ${m} out of bounds for width=${width}`);
    if (out.length > 0 && m <= out[out.length - 1]) {
      throw new AuditError("ANF monomials must be strictly sorted without duplicates");
    }
    out.push(m);
  }
  return out;
}

function anfMulJs(left, right, maxTerms = null) {
  const totalPairs = left.length * right.length;
  if (maxTerms !== null && totalPairs > Math.max(maxTerms * 64, 262144)) {
    throw new AuditError("ANF product pair budget exceeded");
  }
  const prod = new Set();
  let rem = totalPairs;
  for (const a of left) {
    for (const b of right) {
      rem--;
      const m = BigInt(a) | BigInt(b);
      if (prod.has(m)) prod.delete(m);
      else {
        prod.add(m);
        if (maxTerms !== null && prod.size - rem > maxTerms) throw new AuditError("ANF product term budget exceeded");
      }
    }
  }
  if (maxTerms !== null && prod.size > maxTerms) throw new AuditError("ANF product term budget exceeded");
  return Array.from(prod).sort((x, y) => (x < y ? -1 : x > y ? 1 : 0));
}

function anfPullbackJs(poly, opRows) {
  const limit = 1n << BigInt(opRows.length);
  const res = new Set();
  for (const rawMask of poly) {
    let bits = BigInt(rawMask);
    if (bits < 0n || bits >= limit) throw new AuditError("Monomial mask out of bounds in pullback");
    let term = [0n];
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

export function auditKoopmanBundle(bundle) {
  if (bundle.schema !== "vl.koopman-bundle.v1") throw new AuditError("Invalid Koopman schema");
  const body = {};
  for (const [k, v] of Object.entries(bundle)) {
    if (k !== "bundle_digest") body[k] = v;
  }
  const expDg = domainDigest("vl.koopman-bundle.v1", body);
  if (bundle.bundle_digest !== expDg) throw new AuditError("Koopman bundle_digest mismatch");
  const width = Number(bundle.width);
  if (!Number.isInteger(width) || width < 2) throw new AuditError("Invalid Koopman width");
  const basis = bundle.basis_anf.map((p) => parseCanonicalAnfJs(p, width));
  const operators = bundle.operators_anf.map((op) => op.map((r) => parseCanonicalAnfJs(r, width)));
  const matrices = bundle.koopman_matrices;
  if (!Array.isArray(matrices) || operators.length !== matrices.length) {
    throw new AuditError("Koopman operator/matrix count mismatch");
  }
  const mDim = basis.length;
  const eqArr = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let opIdx = 0; opIdx < operators.length; opIdx++) {
    const opRows = operators[opIdx];
    const mat = matrices[opIdx];
    if (opRows.length !== width || !Array.isArray(mat) || mat.length !== mDim) {
      throw new AuditError("Koopman dimension mismatch");
    }
    for (let i = 0; i < mDim; i++) {
      const actualPb = anfPullbackJs(basis[i], opRows);
      const comb = new Set();
      const rowBits = mat[i];
      if (!Array.isArray(rowBits) || rowBits.length !== mDim) throw new AuditError("Invalid matrix row");
      for (let j = 0; j < mDim; j++) {
        const bit = Number(rowBits[j]);
        if (bit !== 0 && bit !== 1) throw new AuditError("Matrix entries must be 0 or 1");
        if (bit === 1) {
          for (const m of basis[j]) {
            if (comb.has(m)) comb.delete(m);
            else comb.add(m);
          }
        }
      }
      const combSorted = Array.from(comb).sort((x, y) => (x < y ? -1 : x > y ? 1 : 0));
      if (!eqArr(combSorted, actualPb)) throw new AuditError(`Koopman pullback failed at op ${opIdx}, basis ${i}`);
    }
  }
  return { basis_dim: mDim, operators_verified: operators.length, status: "PASS" };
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
  if (!Number.isInteger(width) || width < 2) throw new AuditError("Invalid PFG-001 width");
  const opRows = bundle.operator_anf.map((row) => parseCanonicalAnfJs(row, width));
  const hPoly = parseCanonicalAnfJs(bundle.observer_anf, width);
  const basis = bundle.krylov_basis_anf.map((p) => parseCanonicalAnfJs(p, width));
  const coeffs = bundle.minimal_poly_coeffs.map((c) => Number(c));
  const r = basis.length;
  if (opRows.length !== width || r < 1 || coeffs.length !== r || coeffs.some((c) => c !== 0 && c !== 1)) {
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

  // 4. Universal Key State Capsule (`VLKC` v1) cross-substrate WASM verification
  if (typeof exp.vl_wasm_capsule_out_ptr !== "function" || typeof exp.vl_wasm_capsule_step !== "function") {
    throw new AuditError("WASM nucleus missing vl_wasm_capsule_step / vl_wasm_capsule_out_ptr exports");
  }
  const capOutPtr = exp.vl_wasm_capsule_out_ptr();
  const runVlkc = (buf, delta) => {
    new Uint8Array(exp.memory.buffer).set(buf, inPtr);
    const rc = exp.vl_wasm_capsule_step(buf.length, BigInt(delta));
    const viewAfter = new Uint8Array(exp.memory.buffer);
    return {
      rc,
      out: rc > 0 ? Buffer.from(viewAfter.subarray(capOutPtr, capOutPtr + rc)) : null,
      dg: rc > 0 ? Buffer.from(viewAfter.subarray(outPtr, outPtr + 32)).toString("hex") : null,
    };
  };

  // Kind 1: lcg_mod (origin=100, stride=2, tick=140, 1000 steps)
  const capLcg = Buffer.alloc(96);
  capLcg.write("VLKC", 0, "ascii");
  capLcg[4] = 1;
  capLcg[5] = 1;
  capLcg.writeBigInt64LE(100n, 8);
  capLcg.writeBigUInt64LE(2n, 16);
  capLcg.writeBigInt64LE(140n, 24);
  capLcg.writeBigUInt64LE(1103515245n, 64);
  capLcg.writeBigUInt64LE(12345n, 72);
  capLcg.writeBigUInt64LE(1n << 31n, 80);
  capLcg.writeBigUInt64LE(42n, 88);
  const resLcg = runVlkc(capLcg, 1000);
  if (resLcg.rc !== 96 || resLcg.out.readBigInt64LE(24) !== 2140n) {
    throw new AuditError("WASM VLKC Kind-1 lcg_mod step failed");
  }
  const expLcgX = BigInt.asUintN(64, exp.vl_wasm_lcg_jump_u64(1103515245n, 12345n, 1n << 31n, 42n, 1000n));
  if (resLcg.out.readBigUInt64LE(88) !== expLcgX) {
    throw new AuditError("WASM VLKC Kind-1 lcg_mod state mismatch");
  }
  if (crypto.createHash("sha256").update(resLcg.out).digest("hex") !== resLcg.dg) {
    throw new AuditError("WASM VLKC Kind-1 wire SHA-256 mismatch");
  }
  // Negative controls: off-stride tick and RV32 flag on non-RV32 kind must be refused
  const badLcg = Buffer.from(capLcg);
  badLcg.writeBigInt64LE(141n, 24);
  if (runVlkc(badLcg, 1).rc >= 0) throw new AuditError("WASM VLKC failed to refuse off-stride tick");
  const badFlagLcg = Buffer.from(capLcg);
  badFlagLcg.writeUInt16LE(1, 6);
  if (runVlkc(badFlagLcg, 1).rc >= 0) throw new AuditError("WASM VLKC failed to refuse RV32 flag on Kind-1 lcg_mod");

  // Kind 2: cubic_shear_u32 forward + exact inverse round-trip
  const capSh = Buffer.alloc(72);
  capSh.write("VLKC", 0, "ascii");
  capSh[4] = 1;
  capSh[5] = 2;
  capSh.writeBigUInt64LE(1n, 16);
  capSh.writeUInt32LE(0x12345678, 64);
  capSh.writeUInt32LE(0x00070000, 68);
  const shF = runVlkc(capSh, 777777);
  if (shF.rc !== 72) throw new AuditError("WASM VLKC Kind-2 forward failed");
  const shB = runVlkc(shF.out, -777777);
  if (shB.rc !== 72 || !shB.out.equals(capSh)) {
    throw new AuditError("WASM VLKC Kind-2 inverse round-trip failed");
  }

  // Kind 3: affine_z32 3x3 homogeneous matrix jump
  const capZ32 = Buffer.alloc(68 + 12 + 36);
  capZ32.write("VLKC", 0, "ascii");
  capZ32[4] = 1;
  capZ32[5] = 3;
  capZ32.writeBigUInt64LE(1n, 16);
  capZ32[64] = 3;
  capZ32.writeUInt32LE(5, 68);
  capZ32.writeUInt32LE(7, 72);
  capZ32.writeUInt32LE(1, 76);
  [1, 1, 1, 0, 1, 3, 0, 0, 1].forEach((v, idx) => capZ32.writeUInt32LE(v, 80 + 4 * idx));
  const resZ32 = runVlkc(capZ32, 100);
  let rx = 5 >>> 0;
  let ry = 7 >>> 0;
  for (let k = 0; k < 100; k++) {
    rx = (rx + ry + 1) >>> 0;
    ry = (ry + 3) >>> 0;
  }
  if (resZ32.rc !== capZ32.length || resZ32.out.readUInt32LE(68) !== rx || resZ32.out.readUInt32LE(72) !== ry) {
    throw new AuditError("WASM VLKC Kind-3 affine_z32 jump mismatch");
  }

  // Kind 4: gf2_affine (xorshift32 embedded in 64-bit word)
  const capGf2 = Buffer.alloc(68 + 16 + 8 * 64);
  capGf2.write("VLKC", 0, "ascii");
  capGf2[4] = 1;
  capGf2[5] = 4;
  capGf2.writeBigUInt64LE(1n, 16);
  capGf2[64] = 1;
  const x0Xs = 0xdeadbeef >>> 0;
  capGf2.writeBigUInt64LE(BigInt(x0Xs), 68);
  const xs32 = (v) => {
    let z = v >>> 0;
    z = (z ^ ((z << 13) >>> 0)) >>> 0;
    z = (z ^ (z >>> 17)) >>> 0;
    z = (z ^ ((z << 5) >>> 0)) >>> 0;
    return z >>> 0;
  };
  for (let j = 0; j < 32; j++) {
    capGf2.writeBigUInt64LE(BigInt(xs32((1 << j) >>> 0)), 84 + 8 * j);
  }
  const resGf2 = runVlkc(capGf2, 250);
  let expXs = x0Xs;
  for (let k = 0; k < 250; k++) expXs = xs32(expXs);
  if (resGf2.rc !== capGf2.length || Number(resGf2.out.readBigUInt64LE(68) & 0xffffffffn) !== expXs) {
    throw new AuditError("WASM VLKC Kind-4 gf2_affine jump mismatch");
  }

  return {
    capsule_kinds_verified: 4,
    imports: 0,
    random_cases_verified: numRandom,
    status: "PASS",
    wasm_bytes: bytes.length,
  };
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

  // Stage 5/6 selftest: vl.lift-receipt.v1 positive + negative forgery controls
  let stage56Checks = 0;
  const liftBody = {
    input_digest: "a".repeat(64),
    intention_id: "selftest-intent",
    lifted: true,
    model_id: "selftest-model",
    output_digest: "b".repeat(64),
    refusal_reason: null,
    schema: "vl.lift-receipt.v1",
    teacher_called: false,
    tier_name: "TIER3_SUBSPACE_OPERATOR",
    tier_used: 3,
  };
  const liftOk = { ...liftBody, receipt_digest: domainDigest("vl.lift-receipt.v1", liftBody) };
  if (auditLiftReceipt(liftOk).status !== "PASS") throw new AuditError("Selftest lift receipt failed");
  stage56Checks++;
  for (const badLift of [
    { ...liftOk, receipt_digest: "0".repeat(64) },
    { ...liftOk, tier_used: true },
    { ...liftOk, tier_name: "TIER0_CAS_RESULT_PIN" },
    { ...liftOk, tier_used: 4, tier_name: "TIER4_TEACHER_FALLBACK", lifted: false, teacher_called: true, refusal_reason: null },
  ]) {
    let rejected = false;
    try {
      auditLiftReceipt(badLift);
    } catch {
      rejected = true;
    }
    if (!rejected) throw new AuditError("Forged vl.lift-receipt.v1 unexpectedly accepted");
    stage56Checks++;
  }

  // Stage 5/6 selftest: vl.model-state-snapshot.v2 positive + negative forgery controls
  const t0 = {
    byte_length: 16,
    content_sha256: "c".repeat(64),
    dtype: "F32",
    name: "layer.0.gdn_state",
    page_digests: ["d".repeat(64)],
    shape: [2, 2],
  };
  const pDg = domainDigest("vl.model-state-payload.v2", { tensors: [t0] });
  const snapDg = domainDigest("vl.model-state-snapshot.v2", {
    input_prefix_digest: "e".repeat(64),
    model_ground_digest: "f".repeat(64),
    parent_snapshot_digest: null,
    payload_digest: pDg,
    position: 0,
    realizer_id: "vl.selftest.v2",
    runtime_cursor: { step: 0 },
    sequence_id: "seq-selftest",
    state_kind: "recurrent",
  });
  const snapOk = {
    input_prefix_digest: "e".repeat(64),
    model_ground_digest: "f".repeat(64),
    parent_snapshot_digest: null,
    position: 0,
    realizer_id: "vl.selftest.v2",
    runtime_cursor: { step: 0 },
    schema: "vl.model-state-snapshot.v2",
    sequence_id: "seq-selftest",
    snapshot_digest: snapDg,
    state_kind: "recurrent",
    tensors: [t0],
  };
  if (auditModelStateSnapshotV2(snapOk).status !== "PASS") throw new AuditError("Selftest snapshot v2 failed");
  stage56Checks++;
  for (const badSnap of [
    { ...snapOk, snapshot_digest: "0".repeat(64) },
    { ...snapOk, parent_snapshot_digest: "1".repeat(64) },
    { ...snapOk, position: 1 },
    { ...snapOk, position: false },
    { ...snapOk, tensors: [t0, t0] },
    { ...snapOk, tensors: [{ ...t0, byte_length: 12 }] },
  ]) {
    let rejected = false;
    try {
      auditModelStateSnapshotV2(badSnap);
    } catch {
      rejected = true;
    }
    if (!rejected) throw new AuditError("Forged vl.model-state-snapshot.v2 unexpectedly accepted");
    stage56Checks++;
  }

  // Stage 7 selftest: vl.procedural-model-genome.v1 positive + negative forgery controls
  let stage7Checks = 0;
  const pt0 = {
    dense_bytes: 1024,
    factor_digest: "a".repeat(64),
    frob_err_den: 1000,
    frob_err_num: 1,
    has_diag: true,
    kind: "structural_2d",
    name: "model.layers.0.q_proj",
    orbit_len: 4,
    procedural_bytes: 64 + 16 + 256 + 24,
    rank: 2,
    rel_frob_err_den: 1000,
    rel_frob_err_num: 2,
    shape: [16, 16],
    sparse_nnz: 2,
  };
  const genBody = {
    architecture: { hidden_size: 16, num_hidden_layers: 1 },
    compression_ratio_den: 360,
    compression_ratio_num: 1024,
    dense_bytes_total: 1024,
    max_rel_frob_error_den: 500,
    max_rel_frob_error_num: 1,
    model_id: "selftest-proc",
    procedural_bytes_total: 360,
    schema: "vl.procedural-model-genome.v1",
    seed_digest: null,
    synthesis_mode: "compiled_from_teacher",
    tensors: [pt0],
  };
  const genOk = { ...genBody, genome_digest: domainDigest("vl.procedural-model-genome.v1", genBody) };
  if (auditProceduralModelGenome(genOk).status !== "PASS") throw new AuditError("Selftest procedural genome failed");
  stage7Checks++;
  for (const badGen of [
    { ...genOk, genome_digest: "0".repeat(64) },
    { ...genOk, procedural_bytes_total: 359, compression_ratio_den: 359 },
    { ...genOk, max_rel_frob_error_num: 0 },
    { ...genOk, tensors: [{ ...pt0, procedural_bytes: 356 }] },
    { ...genOk, synthesis_mode: "procedural_seed", seed_digest: "b".repeat(64) },
  ]) {
    let rejected = false;
    try {
      auditProceduralModelGenome(badGen);
    } catch {
      rejected = true;
    }
    if (!rejected) throw new AuditError("Forged vl.procedural-model-genome.v1 unexpectedly accepted");
    stage7Checks++;
  }

  // Stage 9 selftest: vl.key-state-capsule.v1 positive + negative forgery controls
  let stage9Checks = 0;
  const capBody = {
    capsule_id: "selftest-lcg",
    epistemic_status: "certified_ground",
    external_anchors: [
      {
        length: 64,
        offset: 0,
        scope: "OBSERVED_RANGE",
        sha256: "a".repeat(64),
        space_id: "ext:selftest",
      },
    ],
    intention_scope: "orbit:exact",
    law: { a_dec: "1103515245", c_dec: "12345", modulus_dec: "2147483648" },
    local_memory_budget: { max_local_bytes: 4096, resident_bytes: 96 },
    observable_time: { clock_id: "obs.selftest", origin: 100, stride: 2, tick: 140 },
    parent_capsule_digest: null,
    schema: "vl.key-state-capsule.v1",
    state: { x_dec: "42" },
    substrate: "lcg_mod",
  };
  const capOk = { ...capBody, capsule_digest: domainDigest("vl.key-state-capsule.v1", capBody) };
  if (auditKeyStateCapsule(capOk).status !== "PASS") throw new AuditError("Selftest key-state capsule failed");
  stage9Checks++;
  const badSoBody = {
    capsule_id: "selftest-bad-so",
    epistemic_status: "observed",
    external_anchors: [],
    intention_scope: "stream:selftest",
    law: {
      dimension: 64,
      inspect_count: "HACKED",
      law_hits: 0,
      novel_count: 0,
      routine_count: 0,
      stream_id: "s",
      window_size: 512,
    },
    local_memory_budget: { max_local_bytes: 4096, resident_bytes: 128 },
    observable_time: { clock_id: "obs.s", origin: 0, stride: 1, tick: 0 },
    parent_capsule_digest: null,
    schema: "vl.key-state-capsule.v1",
    state: {
      byte_offset: 0,
      last_modality: "bytes",
      last_route: "WARMUP",
      sequence: 0,
      state_digest: "a".repeat(64),
      window_digest: "b".repeat(64),
    },
    substrate: "stream_observer",
  };
  const badSo = { ...badSoBody, capsule_digest: domainDigest("vl.key-state-capsule.v1", badSoBody) };
  for (const badCap of [
    { ...capOk, capsule_digest: "0".repeat(64) },
    { ...capOk, epistemic_status: "fitted" },
    { ...capOk, observable_time: { clock_id: "obs.selftest", origin: 100, stride: 2, tick: 141 } },
    { ...capOk, local_memory_budget: { max_local_bytes: 64, resident_bytes: 96 } },
    { ...capOk, state: { x_dec: "2147483648" } },
    badSo,
  ]) {
    let rejected = false;
    try {
      auditKeyStateCapsule(badCap);
    } catch {
      rejected = true;
    }
    if (!rejected) throw new AuditError("Forged vl.key-state-capsule.v1 unexpectedly accepted");
    stage9Checks++;
  }

  // Stage 9 M9.3 selftest: vl.path-compute-receipt.v1 positive + negative tamper/spoof controls
  const h0Body = {
    delta_ttl: -1,
    emitted_bytes: 128,
    external_bytes_scanned: 65536,
    hop_id: "hop-l3-router",
    hop_index: 0,
    input_digest: "a".repeat(64),
    op: "kernel_l3_ttl_hop",
    output_digest: "b".repeat(64),
    prev_hop_digest: GENESIS_DIGEST,
    role: "l3_transform",
  };
  const h0 = { ...h0Body, hop_digest: domainDigest("vl.path-hop.v1", h0Body) };
  const prBody = {
    external_bytes_total: 65536,
    final_hop_digest: h0.hop_digest,
    final_output_digest: "b".repeat(64),
    hops: [h0],
    local_bytes_received: 128,
    pipeline_id: "selftest-path",
    schema: "vl.path-compute-receipt.v1",
  };
  const prOk = { ...prBody, receipt_digest: domainDigest("vl.path-compute-receipt.v1", prBody) };
  if (auditPathComputeReceipt(prOk).status !== "PASS") throw new AuditError("Selftest path receipt failed");
  stage9Checks++;
  const spoofH0Body = { ...h0Body, delta_ttl: 0 };
  const spoofH0 = { ...spoofH0Body, hop_digest: domainDigest("vl.path-hop.v1", spoofH0Body) };
  const spoofPrBody = { ...prBody, final_hop_digest: spoofH0.hop_digest, hops: [spoofH0] };
  const spoofPr = { ...spoofPrBody, receipt_digest: domainDigest("vl.path-compute-receipt.v1", spoofPrBody) };
  for (const badPr of [
    { ...prOk, receipt_digest: "0".repeat(64) },
    { ...prOk, external_bytes_total: 999999 },
    spoofPr,
  ]) {
    let rejected = false;
    try {
      auditPathComputeReceipt(badPr);
    } catch {
      rejected = true;
    }
    if (!rejected) throw new AuditError("Forged vl.path-compute-receipt.v1 unexpectedly accepted");
    stage9Checks++;
  }

  // Stage 11 selftest: vl.gcpu-relay.v1, vl.workspace-coherence.v1, vl.hardware-realizer.v1
  let stage11Checks = 0;
  const gcpuBody = {
    delta_steps: 100,
    direction: "vl1_step_roundtrip",
    hop_count: 2,
    input_vl1_digest: "a".repeat(64),
    input_vlkc_digest: "b".repeat(64),
    interpreter_used: "rust-vl-core",
    max_local_bytes: 4096,
    output_vl1_digest: "c".repeat(64),
    output_vlkc_digest: "d".repeat(64),
    peak_resident_bytes: 512,
    relay_id: "selftest-gcpu-relay",
    schema: "vl.gcpu-relay.v1",
    signed_verified: true,
    vlkc_wire_sha256: "e".repeat(64),
    workspace_anchors: [
      {
        length: 128,
        locator: "gdrive://file/selftest",
        offset: 0,
        sha256: "f".repeat(64),
        space_id: "gcpu:selftest",
      },
    ],
  };
  const gcpuOk = { ...gcpuBody, receipt_digest: domainDigest("vl.gcpu-relay.v1", gcpuBody) };
  if (auditGcpuRelayReceipt(gcpuOk).status !== "PASS") throw new AuditError("Selftest gcpu relay failed");
  stage11Checks++;
  for (const badGcpu of [
    { ...gcpuOk, receipt_digest: "0".repeat(64) },
    { ...gcpuOk, peak_resident_bytes: 8192 },
  ]) {
    let rejected = false;
    try {
      auditGcpuRelayReceipt(badGcpu);
    } catch {
      rejected = true;
    }
    if (!rejected) throw new AuditError("Forged vl.gcpu-relay.v1 unexpectedly accepted");
    stage11Checks++;
  }

  const sheafBodyS11 = {
    cochain_c: ["0"],
    consistent: true,
    delta0: [
      [0, 0, "-1"],
      [0, 1, "1"],
    ],
    global_section: ["20", "20"],
    modulus: null,
    n0_dim: 2,
    n1_dim: 1,
    obstruction_y: null,
    schema: "vl.sheaf-bundle.v1",
  };
  const sheafS11 = { ...sheafBodyS11, bundle_digest: domainDigest("vl.sheaf-bundle.v1", sheafBodyS11) };
  const cohBody = {
    coalesce_plan: {
      missing_registry_tabs: [],
      requires_ed25519_signing: false,
      step_count: 0,
      steps: [],
      target_generation: 25,
      unsealed_proposal_count: 0,
      unsealed_proposals: [],
    },
    coherent: true,
    constraint_count: 1,
    h1_obstruction_count: 0,
    integrity_alu_verdict: "ALL_INVARIANTS_GREEN",
    local_git_heads: { "VL-E": "a236518" },
    missing_registry_tabs: [],
    obstructions: [],
    quarantined_surfaces: [],
    registry_tab_count: 14,
    schema: "vl.workspace-coherence.v1",
    sheaf_bundle: sheafS11,
    source_mode: "offline_fixture",
    stale_clock_actor_count: 0,
    surface_count: 2,
    surfaces: [
      {
        detail: "ok",
        generation: 20,
        lamport_tick: 100,
        plane: "registry",
        state_digest: "a".repeat(64),
        status: "OK",
        surface_id: "s0",
      },
      {
        detail: "ok",
        generation: 20,
        lamport_tick: 100,
        plane: "manifest",
        state_digest: "a".repeat(64),
        status: "OK",
        surface_id: "s1",
      },
    ],
  };
  const cohOk = { ...cohBody, receipt_digest: domainDigest("vl.workspace-coherence.v1", cohBody) };
  if (auditWorkspaceCoherenceReceipt(cohOk).status !== "PASS") {
    throw new AuditError("Selftest workspace coherence failed");
  }
  stage11Checks++;
  for (const badCoh of [
    { ...cohOk, receipt_digest: "0".repeat(64) },
    { ...cohOk, coherent: false },
  ]) {
    let rejected = false;
    try {
      auditWorkspaceCoherenceReceipt(badCoh);
    } catch {
      rejected = true;
    }
    if (!rejected) throw new AuditError("Forged vl.workspace-coherence.v1 unexpectedly accepted");
    stage11Checks++;
  }

  const hwBody = {
    artifact_kind: "moore_quotient",
    backend_mode: "wsl",
    bit_identical: true,
    compression_ratio: "4",
    cycles_verified: 9,
    epistemic_status: "certified_ground",
    interpreters_verified: ["python_quotient", "python_source", "verilog_iverilog"],
    module_name: "vl_moore_parity",
    quotient_fingerprint: "a".repeat(64),
    quotient_states: 2,
    register_bits: 1,
    rtl_sha256: "b".repeat(64),
    schema: "vl.hardware-realizer.v1",
    source_fingerprint: "c".repeat(64),
    source_states: 8,
    substrate: "moore_quotient",
    tb_sha256: "d".repeat(64),
    trace_digest: "e".repeat(64),
    verified_pairs: 28,
  };
  const hwOk = { ...hwBody, receipt_digest: domainDigest("vl.hardware-realizer.v1", hwBody) };
  if (auditHardwareRealizerReceipt(hwOk).status !== "PASS") {
    throw new AuditError("Selftest hardware realizer failed");
  }
  stage11Checks++;
  for (const badHw of [
    { ...hwOk, receipt_digest: "0".repeat(64) },
    { ...hwOk, interpreters_verified: "verilog_iverilog" },
    { ...hwOk, compression_ratio: 4.0 },
  ]) {
    let rejected = false;
    try {
      auditHardwareRealizerReceipt(badHw);
    } catch {
      rejected = true;
    }
    if (!rejected) throw new AuditError("Forged vl.hardware-realizer.v1 unexpectedly accepted");
    stage11Checks++;
  }

  // Stage 12 selftest: `vl.fleet-dispatch.v1` positive + negative forgery controls
  let stage12Checks = 0;
  const fdBody = {
    fleet_id: "selftest-fleet",
    schema: "vl.fleet-dispatch.v1",
    sink_channels: ["local_status"],
    sink_receipts: [
      {
        content_sha256: "a".repeat(64),
        sink_channel: "local_status",
        status: "SYNCED",
        target_ref: "fleet_status.json",
      },
    ],
    source_channels: ["http_daemon", "local_file"],
    task_results: [
      {
        kind: "status_sync",
        output_digest: "b".repeat(64),
        source_channel: "http_daemon",
        status: "EXECUTED",
        task_id: "t-001",
      },
      {
        kind: "status_sync",
        output_digest: "b".repeat(64),
        source_channel: "http_daemon",
        status: "DEDUPLICATED",
        task_id: "t-002",
      },
    ],
    tasks_deduplicated: 1,
    tasks_executed: 1,
    tasks_ingested: 2,
    tasks_refused: 0,
    tick_seq: 1,
    wal_entry_count: 1,
    wal_head_digest: "c".repeat(64),
  };
  const fdOk = { ...fdBody, receipt_digest: domainDigest("vl.fleet-dispatch.v1", fdBody) };
  if (auditFleetDispatchReceipt(fdOk).status !== "PASS") {
    throw new AuditError("Selftest fleet dispatch failed");
  }
  stage12Checks++;
  for (const badFd of [
    { ...fdOk, receipt_digest: "0".repeat(64) },
    { ...fdOk, tasks_executed: 2 },
    { ...fdOk, tasks_ingested: 1 },
    { ...fdOk, wal_head_digest: "not-a-hex64" },
    { ...fdOk, source_channels: ["local_file", "http_daemon"] },
    { ...fdOk, task_results: [{ ...fdBody.task_results[0], status: "BOGUS" }, fdBody.task_results[1]] },
    { ...fdOk, sink_receipts: [{ ...fdBody.sink_receipts[0], status: "BOGUS" }] },
  ]) {
    let rejected = false;
    try {
      auditFleetDispatchReceipt(badFd);
    } catch {
      rejected = true;
    }
    if (!rejected) throw new AuditError("Forged vl.fleet-dispatch.v1 unexpectedly accepted");
    stage12Checks++;
  }

  // Stage 13 selftest: `vl.eg2-fleet-expansion.v1` positive + negative forgery controls
  let stage13Checks = 0;
  const eg2Body = {
    base_header_sha256: "a".repeat(64),
    expansion_kind: "rank_growth",
    fleet_id: "selftest-eg2-fleet",
    loss_after_ppm: 240000,
    loss_before_ppm: 680000,
    mrl_dims: [128, 256],
    rank_after: 12,
    rank_before: 8,
    safetensors_bytes: 4560,
    safetensors_sha256: "b".repeat(64),
    schema: "vl.eg2-fleet-expansion.v1",
    specialist_count_after: 4,
    specialist_count_before: 2,
    tensor_count: 4,
    wh_min_cosine_ppm: 999950,
  };
  const eg2Ok = { ...eg2Body, receipt_digest: domainDigest("vl.eg2-fleet-expansion.v1", eg2Body) };
  if (auditEg2FleetExpansionReceipt(eg2Ok).status !== "PASS") {
    throw new AuditError("Selftest eg2 fleet expansion failed");
  }
  stage13Checks++;
  const forgedEg2 = (overrides) => {
    const b = { ...eg2Body, ...overrides };
    return { ...b, receipt_digest: domainDigest("vl.eg2-fleet-expansion.v1", b) };
  };
  for (const badEg2 of [
    { ...eg2Ok, receipt_digest: "0".repeat(64) },
    forgedEg2({ rank_after: 4 }),
    forgedEg2({ specialist_count_after: 1 }),
    forgedEg2({ wh_min_cosine_ppm: 1000001 }),
    forgedEg2({ loss_after_ppm: 240000.5 }),
    forgedEg2({ expansion_kind: "bogus_kind" }),
    forgedEg2({ mrl_dims: [256, 128] }),
    forgedEg2({ safetensors_bytes: 15 }),
    forgedEg2({ tensor_count: 0 }),
  ]) {
    let rejected = false;
    try {
      auditEg2FleetExpansionReceipt(badEg2);
    } catch {
      rejected = true;
    }
    if (!rejected) throw new AuditError("Forged vl.eg2-fleet-expansion.v1 unexpectedly accepted");
    stage13Checks++;
  }

  // Stage 14 selftest: `vl.fab16m-mesh.v1` positive + negative forgery controls
  let stage14Checks = 0;
  const fabBody = {
    address_space_size: 16777216,
    answer_digest: "b".repeat(64),
    bit_identical: true,
    hot_vm_count: 4,
    max_hot_vms: 64,
    merge_order_err_ppm: 0,
    mesh_id: "selftest-fab16m-mesh",
    mrl_coarse_dim: 128,
    mrl_fine_dim: 256,
    online_delta_applied: true,
    query_digest: "a".repeat(64),
    realizers_used: ["browser_wasm", "rust_native"],
    routed_loci: [42, 1024, 16777215],
    schema: "vl.fab16m-mesh.v1",
    vm_steps_verified: 4000,
  };
  const fabOk = { ...fabBody, receipt_digest: domainDigest("vl.fab16m-mesh.v1", fabBody) };
  if (auditFab16mMeshReceipt(fabOk).status !== "PASS") {
    throw new AuditError("Valid vl.fab16m-mesh.v1 failed selftest");
  }
  stage14Checks++;
  const forgedFab = (overrides) => {
    const b = { ...fabBody, ...overrides };
    return { ...b, receipt_digest: domainDigest("vl.fab16m-mesh.v1", b) };
  };
  for (const badFab of [
    { ...fabOk, receipt_digest: "0".repeat(64) },
    forgedFab({ address_space_size: 65536 }),
    forgedFab({ routed_loci: [] }),
    forgedFab({ routed_loci: [1024, 42] }),
    forgedFab({ routed_loci: [16777216] }),
    forgedFab({ hot_vm_count: 65, max_hot_vms: 64 }),
    forgedFab({ realizers_used: ["bogus_substrate"] }),
    forgedFab({ realizers_used: ["rust_native", "browser_wasm"] }),
    forgedFab({ bit_identical: false }),
    forgedFab({ mrl_coarse_dim: 256, mrl_fine_dim: 128 }),
    forgedFab({ merge_order_err_ppm: 1001 }),
    forgedFab({ merge_order_err_ppm: 0.5 }),
    forgedFab({ online_delta_applied: "yes" }),
  ]) {
    let rejected = false;
    try {
      auditFab16mMeshReceipt(badFab);
    } catch {
      rejected = true;
    }
    if (!rejected) throw new AuditError("Forged vl.fab16m-mesh.v1 unexpectedly accepted");
    stage14Checks++;
  }

  // Stage 15 selftest: `vl.vllang-execution.v1` positive + negative forgery controls
  let stage15Checks = 0;
  const vlBody = {
    bit_identical: true,
    causal_ticks: 12,
    energy_ratio_ppm: 250000,
    idle_wakes_avoided: 48,
    lowered_targets: ["verilog_rtl", "vlkc", "wasm"],
    morphogenesis_triggered: true,
    output_digest: "b".repeat(64),
    program_sha256: "a".repeat(64),
    rank_expanded: true,
    routed_locus_count: 4,
    schema: "vl.vllang-execution.v1",
    sheaf_h1_after: 0,
    sheaf_h1_before: 1,
    stages_executed: ["ground", "locus", "exec", "cert", "lower"],
    statement_count: 5,
  };
  const vlOk = { ...vlBody, receipt_digest: domainDigest("vl.vllang-execution.v1", vlBody) };
  if (auditVllangExecutionReceipt(vlOk).status !== "PASS") {
    throw new AuditError("Valid vl.vllang-execution.v1 failed selftest");
  }
  stage15Checks++;
  const forgedVl = (overrides) => {
    const b = { ...vlBody, ...overrides };
    return { ...b, receipt_digest: domainDigest("vl.vllang-execution.v1", b) };
  };
  for (const badVl of [
    { ...vlOk, receipt_digest: "0".repeat(64) },
    forgedVl({ statement_count: 0 }),
    forgedVl({ stages_executed: [] }),
    forgedVl({ stages_executed: ["ground", "bogus_stage"] }),
    forgedVl({ routed_locus_count: -1 }),
    forgedVl({ sheaf_h1_before: -1 }),
    forgedVl({ sheaf_h1_after: -1 }),
    forgedVl({ rank_expanded: "yes" }),
    forgedVl({ morphogenesis_triggered: 1 }),
    forgedVl({ lowered_targets: ["vlkc", "verilog_rtl"] }),
    forgedVl({ lowered_targets: ["bogus_target"] }),
    forgedVl({ bit_identical: false }),
    forgedVl({ causal_ticks: -1 }),
    forgedVl({ idle_wakes_avoided: -1 }),
    forgedVl({ energy_ratio_ppm: 1000001 }),
    forgedVl({ energy_ratio_ppm: 0.5 }),
    forgedVl({ program_sha256: "not-hex" }),
    forgedVl({ output_digest: "not-hex" }),
  ]) {
    let rejected = false;
    try {
      auditVllangExecutionReceipt(badVl);
    } catch {
      rejected = true;
    }
    if (!rejected) throw new AuditError("Forged vl.vllang-execution.v1 unexpectedly accepted");
    stage15Checks++;
  }

  // Stage 16 selftest: `vl.workbench-session.v1` + `vl.obstruction-route.v1` positive & negative controls
  let stage16Checks = 0;
  const wsBody = {
    admission_mode: "transition_congruent",
    calibrator_observations: 5,
    freshness_policy: "current",
    implication_edges: 3,
    journal_frame_count: 12,
    journal_head_digest: "a".repeat(64),
    lineage_generation: 2,
    lineage_verified: true,
    mounted_handle_count: 3,
    operations_committed: 4,
    operations_published: 4,
    schema: "vl.workbench-session.v1",
    session_id: "selftest-session",
    strong_pin_count: 2,
  };
  const wsOk = { ...wsBody, receipt_digest: domainDigest("vl.workbench-session.v1", wsBody) };
  if (auditWorkbenchSessionReceipt(wsOk).status !== "PASS") {
    throw new AuditError("Valid vl.workbench-session.v1 failed selftest");
  }
  stage16Checks++;

  const wsZeroBody = {
    admission_mode: "refused",
    calibrator_observations: 0,
    freshness_policy: "snapshot",
    implication_edges: 0,
    journal_frame_count: 0,
    journal_head_digest: GENESIS_DIGEST,
    lineage_generation: 0,
    lineage_verified: false,
    mounted_handle_count: 0,
    operations_committed: 0,
    operations_published: 0,
    schema: "vl.workbench-session.v1",
    session_id: "selftest-session-zero",
    strong_pin_count: 0,
  };
  const wsZeroOk = { ...wsZeroBody, receipt_digest: domainDigest("vl.workbench-session.v1", wsZeroBody) };
  if (auditWorkbenchSessionReceipt(wsZeroOk).status !== "PASS") {
    throw new AuditError("Valid zero vl.workbench-session.v1 failed selftest");
  }
  stage16Checks++;

  const forgedWs = (overrides) => {
    const b = { ...wsBody, ...overrides };
    return { ...b, receipt_digest: domainDigest("vl.workbench-session.v1", b) };
  };
  for (const badWs of [
    { ...wsOk, receipt_digest: "0".repeat(64) },
    forgedWs({ session_id: "   " }),
    forgedWs({ lineage_generation: -1 }),
    forgedWs({ journal_frame_count: -1 }),
    forgedWs({ journal_head_digest: "not-hex" }),
    forgedWs({ mounted_handle_count: 2, strong_pin_count: 3 }),
    forgedWs({ operations_committed: 3, operations_published: 4 }),
    forgedWs({ admission_mode: "bogus_mode" }),
    forgedWs({ freshness_policy: "stale" }),
    forgedWs({ calibrator_observations: -1 }),
    forgedWs({ implication_edges: -1 }),
    forgedWs({ lineage_verified: 1 }),
    forgedWs({ calibrator_observations: 1.5 }),
    forgedWs({ mounted_handle_count: true }),
    { ...wsOk, extra: 1 },
  ]) {
    let rejected = false;
    try {
      auditWorkbenchSessionReceipt(badWs);
    } catch {
      rejected = true;
    }
    if (!rejected) throw new AuditError("Forged vl.workbench-session.v1 unexpectedly accepted");
    stage16Checks++;
  }

  const orBody = {
    calibrator_score_ppm: 1250000,
    coupling_order_kappa: 2,
    domain_kind: "sat_cnf",
    global_rank_or_backdoor: 4,
    independent_verified: true,
    local_h1_blind: true,
    problem_digest: "b".repeat(64),
    qstar_promoted: true,
    route_id: "selftest-route-01",
    schema: "vl.obstruction-route.v1",
    solver_backend: "delsarte_krawtchouk",
    source_pin_digest: "a".repeat(64),
    stratification: "obstruction_certified",
    verdict: "UNSAT",
    witness_digest: "c".repeat(64),
  };
  const orOk = { ...orBody, receipt_digest: domainDigest("vl.obstruction-route.v1", orBody) };
  if (auditObstructionRouteReceipt(orOk).status !== "PASS") {
    throw new AuditError("Valid vl.obstruction-route.v1 failed selftest");
  }
  stage16Checks++;

  const orUnkBody = {
    calibrator_score_ppm: 0,
    coupling_order_kappa: 1,
    domain_kind: "bqp_circuit",
    global_rank_or_backdoor: 0,
    independent_verified: false,
    local_h1_blind: false,
    problem_digest: "d".repeat(64),
    qstar_promoted: false,
    route_id: "selftest-route-unknown",
    schema: "vl.obstruction-route.v1",
    solver_backend: "hankel_profiler",
    source_pin_digest: "e".repeat(64),
    stratification: "indeterminate",
    verdict: "UNKNOWN",
    witness_digest: "f".repeat(64),
  };
  const orUnkOk = { ...orUnkBody, receipt_digest: domainDigest("vl.obstruction-route.v1", orUnkBody) };
  if (auditObstructionRouteReceipt(orUnkOk).status !== "PASS") {
    throw new AuditError("Valid UNKNOWN vl.obstruction-route.v1 failed selftest");
  }
  stage16Checks++;

  const forgedOr = (overrides) => {
    const b = { ...orBody, ...overrides };
    return { ...b, receipt_digest: domainDigest("vl.obstruction-route.v1", b) };
  };
  for (const badOr of [
    { ...orOk, receipt_digest: "0".repeat(64) },
    forgedOr({ route_id: "" }),
    forgedOr({ domain_kind: "quantum_magic" }),
    forgedOr({ stratification: "bogus_strat" }),
    forgedOr({ verdict: "MAYBE" }),
    forgedOr({ solver_backend: "  " }),
    forgedOr({ verdict: "UNSAT", independent_verified: false }),
    forgedOr({ verdict: "SAT", independent_verified: false }),
    forgedOr({ verdict: "EXACT", independent_verified: false }),
    forgedOr({ verdict: "OBSTRUCTED", independent_verified: false }),
    forgedOr({ independent_verified: 1 }),
    forgedOr({ qstar_promoted: "yes" }),
    forgedOr({ coupling_order_kappa: 0 }),
    forgedOr({ local_h1_blind: 0 }),
    forgedOr({ global_rank_or_backdoor: -1 }),
    forgedOr({ calibrator_score_ppm: -1 }),
    forgedOr({ calibrator_score_ppm: 12.5 }),
    forgedOr({ source_pin_digest: "bad" }),
    forgedOr({ problem_digest: "bad" }),
    forgedOr({ witness_digest: "bad" }),
    { ...orOk, extra: 1 },
  ]) {
    let rejected = false;
    try {
      auditObstructionRouteReceipt(badOr);
    } catch {
      rejected = true;
    }
    if (!rejected) throw new AuditError("Forged vl.obstruction-route.v1 unexpectedly accepted");
    stage16Checks++;
  }

  // Stage 17 selftest: `vl.internet-vi.v1` positive & negative controls
  let stage17Checks = 0;
  const iviBody = {
    bytes_fetched: 16384,
    conditional_304_hits: 2,
    corpus_digest: "a".repeat(64),
    max_local_bytes: 65536,
    mrr_after_ppm: 925000,
    mrr_before_ppm: 650000,
    peak_resident_bytes: 12288,
    schema: "vl.internet-vi.v1",
    source_mode: "live_internet",
    strong_pins_verified: 3,
    surgery_h1_after: 0,
    tokenizer_kind: "sentencepiece_eg2",
    tokens_indexed: 1024,
    urls_observed: 3,
    vi_session_id: "selftest-internet-vi",
  };
  const iviOk = { ...iviBody, receipt_digest: domainDigest("vl.internet-vi.v1", iviBody) };
  if (auditInternetViReceipt(iviOk).status !== "PASS") {
    throw new AuditError("Valid vl.internet-vi.v1 failed selftest");
  }
  stage17Checks++;

  const iviOffBody = {
    bytes_fetched: 0,
    conditional_304_hits: 0,
    corpus_digest: "b".repeat(64),
    max_local_bytes: 1,
    mrr_after_ppm: 1000000,
    mrr_before_ppm: 0,
    peak_resident_bytes: 0,
    schema: "vl.internet-vi.v1",
    source_mode: "offline_fixture",
    strong_pins_verified: 0,
    surgery_h1_after: 1,
    tokenizer_kind: "byte_fallback",
    tokens_indexed: 1,
    urls_observed: 1,
    vi_session_id: "selftest-internet-vi-offline",
  };
  const iviOffOk = { ...iviOffBody, receipt_digest: domainDigest("vl.internet-vi.v1", iviOffBody) };
  if (auditInternetViReceipt(iviOffOk).status !== "PASS") {
    throw new AuditError("Valid offline vl.internet-vi.v1 failed selftest");
  }
  stage17Checks++;

  const forgedIvi = (overrides) => {
    const b = { ...iviBody, ...overrides };
    return { ...b, receipt_digest: domainDigest("vl.internet-vi.v1", b) };
  };
  const missingCorpusIvi = { ...iviOk };
  delete missingCorpusIvi.corpus_digest;
  for (const badIvi of [
    { ...iviOk, receipt_digest: "0".repeat(64) },
    { ...iviOk, extra: 1 },
    missingCorpusIvi,
    forgedIvi({ vi_session_id: "" }),
    forgedIvi({ vi_session_id: "   " }),
    forgedIvi({ source_mode: "cached_proxy" }),
    forgedIvi({ urls_observed: 0 }),
    forgedIvi({ urls_observed: true }),
    forgedIvi({ strong_pins_verified: -1 }),
    forgedIvi({ urls_observed: 2, strong_pins_verified: 3 }),
    forgedIvi({ conditional_304_hits: -1 }),
    forgedIvi({ bytes_fetched: -1 }),
    forgedIvi({ bytes_fetched: 9007199254740992 }),
    forgedIvi({ max_local_bytes: 0 }),
    forgedIvi({ peak_resident_bytes: -1 }),
    forgedIvi({ max_local_bytes: 4096, peak_resident_bytes: 4097 }),
    forgedIvi({ tokenizer_kind: "gpt4_tiktoken" }),
    forgedIvi({ tokens_indexed: 0 }),
    forgedIvi({ mrr_before_ppm: -1 }),
    forgedIvi({ mrr_before_ppm: 1000001 }),
    forgedIvi({ mrr_after_ppm: 1000001 }),
    forgedIvi({ mrr_after_ppm: 925000.5 }),
    forgedIvi({ surgery_h1_after: -1 }),
    forgedIvi({ corpus_digest: "not-hex" }),
  ]) {
    let rejected = false;
    try {
      auditInternetViReceipt(badIvi);
    } catch {
      rejected = true;
    }
    if (!rejected) throw new AuditError("Forged vl.internet-vi.v1 unexpectedly accepted");
    stage17Checks++;
  }

  // Stage 18 selftest: `vl.benchmark-scorecard.v1` positive & negative controls
  let stage18Checks = 0;
  const bsBody = {
    all_checks_passed: true,
    bqp64_collapse_ms: 5,
    bqp8_hankel_ms: 63,
    fwht_rust_speedup_milli: 2067,
    internet_vi_mrr_gain_ppm: 125000,
    php21_unsat_ms: 84,
    platform: "win32-amd64",
    rust_native_loaded: true,
    schema: "vl.benchmark-scorecard.v1",
    scorecard_id: "selftest-bench-01",
    vlkc_jump_us: 7,
    wan_relay_refused_tampered: 1,
    wan_relay_verified_slices: 2,
    wasm_zero_import_verified: true,
  };
  const bsOk = { ...bsBody, receipt_digest: domainDigest("vl.benchmark-scorecard.v1", bsBody) };
  if (auditBenchmarkScorecardReceipt(bsOk).status !== "PASS") {
    throw new AuditError("Valid vl.benchmark-scorecard.v1 failed selftest");
  }
  stage18Checks++;

  const bsFailBody = {
    all_checks_passed: false,
    bqp64_collapse_ms: 0,
    bqp8_hankel_ms: 0,
    fwht_rust_speedup_milli: 0,
    internet_vi_mrr_gain_ppm: -50000,
    php21_unsat_ms: 0,
    platform: "linux-x86_64",
    rust_native_loaded: false,
    schema: "vl.benchmark-scorecard.v1",
    scorecard_id: "selftest-bench-partial",
    vlkc_jump_us: 0,
    wan_relay_refused_tampered: 0,
    wan_relay_verified_slices: 0,
    wasm_zero_import_verified: false,
  };
  const bsFailOk = {
    ...bsFailBody,
    receipt_digest: domainDigest("vl.benchmark-scorecard.v1", bsFailBody),
  };
  if (auditBenchmarkScorecardReceipt(bsFailOk).status !== "PASS") {
    throw new AuditError("Valid partial vl.benchmark-scorecard.v1 failed selftest");
  }
  stage18Checks++;

  const forgedBs = (overrides) => {
    const b = { ...bsBody, ...overrides };
    return { ...b, receipt_digest: domainDigest("vl.benchmark-scorecard.v1", b) };
  };
  const missingScorecardId = { ...bsOk };
  delete missingScorecardId.scorecard_id;
  for (const badBs of [
    { ...bsOk, receipt_digest: "0".repeat(64) },
    { ...bsOk, extra: 1 },
    missingScorecardId,
    forgedBs({ schema: "vl.benchmark-scorecard.v2" }),
    forgedBs({ scorecard_id: "" }),
    forgedBs({ scorecard_id: "   " }),
    forgedBs({ platform: "" }),
    forgedBs({ rust_native_loaded: 1 }),
    forgedBs({ wasm_zero_import_verified: "true" }),
    forgedBs({ all_checks_passed: 0 }),
    forgedBs({ vlkc_jump_us: -1 }),
    forgedBs({ vlkc_jump_us: true }),
    forgedBs({ vlkc_jump_us: 7.5 }),
    forgedBs({ vlkc_jump_us: 9007199254740992 }),
    forgedBs({ fwht_rust_speedup_milli: -1 }),
    forgedBs({ rust_native_loaded: false, fwht_rust_speedup_milli: 1500 }),
    forgedBs({ php21_unsat_ms: -1 }),
    forgedBs({ bqp64_collapse_ms: -1 }),
    forgedBs({ bqp8_hankel_ms: -1 }),
    forgedBs({ internet_vi_mrr_gain_ppm: 1000001 }),
    forgedBs({ internet_vi_mrr_gain_ppm: -1000001 }),
    forgedBs({ all_checks_passed: true, wan_relay_verified_slices: 0 }),
    forgedBs({ all_checks_passed: true, wan_relay_refused_tampered: 0 }),
    forgedBs({ all_checks_passed: true, internet_vi_mrr_gain_ppm: -1 }),
  ]) {
    let rejected = false;
    try {
      auditBenchmarkScorecardReceipt(badBs);
    } catch {
      rejected = true;
    }
    if (!rejected) throw new AuditError("Forged vl.benchmark-scorecard.v1 unexpectedly accepted");
    stage18Checks++;
  }

  // Stage 19 selftest: vl.bootstrap-manifest.v1 & vl.chat-turn.v1
  let stage19Checks = 0;
  const zero64s19 = "0".repeat(64);
  const bmBody = {
    active_nucleus: "rust_native",
    boot_epoch: 1,
    boot_id: "vl-boot-selftest0001",
    chat_turns_count: 0,
    daemon_url: "http://127.0.0.1:7331",
    external_spaces_count: 0,
    fleet_wal_entries: 0,
    memory_grounds_count: 0,
    mesh_registered_nodes: 1,
    registered_hooks: { genomic: "none", observer: "builtin.observer.v1", ribosome: "none" },
    resumed: false,
    schema: "vl.bootstrap-manifest.v1",
    substrates_available: ["rust_native", "python_exact"],
    wasm_sha256: zero64s19,
  };
  const bmOk = { ...bmBody, receipt_digest: domainDigest("vl.bootstrap-manifest.v1", bmBody) };
  if (auditBootstrapManifestReceipt(bmOk).status !== "PASS") {
    throw new AuditError("Valid vl.bootstrap-manifest.v1 failed selftest");
  }
  stage19Checks++;
  for (const badBm of [
    { ...bmOk, boot_epoch: 2 },
    { ...bmBody, boot_epoch: 1.5, receipt_digest: bmOk.receipt_digest },
    { ...bmBody, active_nucleus: "unknown_cpu", receipt_digest: bmOk.receipt_digest },
  ]) {
    let rejected = false;
    try {
      auditBootstrapManifestReceipt(badBm);
    } catch {
      rejected = true;
    }
    if (!rejected) throw new AuditError("Forged vl.bootstrap-manifest.v1 unexpectedly accepted");
    stage19Checks++;
  }

  const ctBody = {
    epistemic_status: "certified_ground",
    execution_receipt_digest: zero64s19,
    genomic_bucket_5adic: 17,
    genomic_hook: "vld-genomic.gtn-v2.2",
    intent_kind: "sequence_navigate",
    observer_hook: "vl-observer.v0.5",
    prev_digest: zero64s19,
    prompt_sha256: zero64s19,
    response_sha256: zero64s19,
    ribosome_hook: "vdna-lang.ribosome-v0.4",
    schema: "vl.chat-turn.v1",
    session_id: "selftest",
    target_engine: "vl.ir.VLRouter",
    turn_seq: 1,
  };
  const ctOk = { ...ctBody, receipt_digest: domainDigest("vl.chat-turn.v1", ctBody) };
  if (auditChatTurnReceipt(ctOk).status !== "PASS") {
    throw new AuditError("Valid vl.chat-turn.v1 failed selftest");
  }
  stage19Checks++;
  for (const badCt of [
    { ...ctOk, turn_seq: 2 },
    { ...ctBody, genomic_bucket_5adic: 25, receipt_digest: ctOk.receipt_digest },
    { ...ctBody, genomic_bucket_5adic: 1.5, receipt_digest: ctOk.receipt_digest },
    { ...ctBody, epistemic_status: "fitted", receipt_digest: ctOk.receipt_digest },
  ]) {
    let rejected = false;
    try {
      auditChatTurnReceipt(badCt);
    } catch {
      rejected = true;
    }
    if (!rejected) throw new AuditError("Forged vl.chat-turn.v1 unexpectedly accepted");
    stage19Checks++;
  }

  // Stage 20 selftest: vl.cross-wave-evidence.v1 & vl.compounding-loop.v1
  let stage20Checks = 0;
  const cwBody = {
    admitted: true,
    contains_float: false,
    ecpu_qualification: { admission_status: "WINDOW_VERIFIED_ONLY" },
    filevisor_constraints: { consistent: true },
    ifs_structural_evidence: { prefix_ranks: [0, 1] },
    repos_composed: ["In-Formation-Space", "FileVisor", "E-CPU", "temp", "Intelligent-Emulation", "The-Virtual-Layer"],
    schema: "vl.cross-wave-evidence.v1",
    source_binding: { revision_sha256: zero64s19 },
    status: "ADMITTED_AND_PARITY_VERIFIED",
    temp_model_graph: { gate_verdict: { admitted: true } },
    vl_capsule_parity: { ie_vlkc_bit_exact_match: true, lifted: true },
  };
  const cwOk = { ...cwBody, receipt_digest: domainDigest("vl.cross-wave-evidence.v1", cwBody) };
  if (auditCrossWaveEvidenceReceipt(cwOk).status !== "PASS") {
    throw new AuditError("Valid vl.cross-wave-evidence.v1 failed selftest");
  }
  stage20Checks++;
  for (const badCwBody of [
    { ...cwBody, admitted: false },
    { ...cwBody, contains_float: true },
    { ...cwBody, status: "REFUSED_OBSTRUCTION" },
    { ...cwBody, ecpu_qualification: { admission_status: "BLOCKED_INCONSISTENT" } },
    { ...cwBody, vl_capsule_parity: { ie_vlkc_bit_exact_match: false, lifted: true } },
    { ...cwBody, source_binding: null },
  ]) {
    const badCw = { ...badCwBody, receipt_digest: domainDigest("vl.cross-wave-evidence.v1", badCwBody) };
    let rejected = false;
    try {
      auditCrossWaveEvidenceReceipt(badCw);
    } catch {
      rejected = true;
    }
    if (!rejected) throw new AuditError("Forged vl.cross-wave-evidence.v1 unexpectedly accepted");
    stage20Checks++;
  }

  const clBody = {
    admissible_domains: 1,
    adversarial_injected: 1,
    adversarial_refused: 1,
    cold_start_solve_rate_ppm: 0,
    cold_start_solved: 0,
    cold_start_total_evals: 30,
    compounding_gain_ppm: 1000000,
    compounding_solve_rate_ppm: 1000000,
    compounding_solved: 1,
    compounding_total_evals: 25,
    contains_float: false,
    cycles: [{ cycle_index: 1 }, { cycle_index: 2 }],
    final_gtnd_bytes: 2048,
    final_gtnd_sha256: zero64s19,
    final_library_digest: zero64s19,
    forgetting_checks_total: 50,
    forgetting_regressions: 0,
    lean_contracts_verified: true,
    lean_modules_sha256: { CrossWaveCompanion: zero64s19 },
    library_digest_preserved_on_refusals: true,
    nonlinear_koopman_lifted_count: 1,
    repos_composed: ["Structural-Vision", "FileVisor", "In-Formation-Space", "temp", "V.I.P", "The-Virtual-Layer"],
    schema: "vl.compounding-loop.v1",
    total_cycles: 2,
  };
  const clOk = { ...clBody, receipt_digest: domainDigest("vl.compounding-loop.v1", clBody) };
  if (auditCompoundingLoopReceipt(clOk).status !== "PASS") {
    throw new AuditError("Valid vl.compounding-loop.v1 failed selftest");
  }
  stage20Checks++;
  for (const badClBody of [
    { ...clBody, total_cycles: 3 },
    { ...clBody, compounding_gain_ppm: 500000 },
    { ...clBody, forgetting_regressions: 1 },
    { ...clBody, adversarial_refused: 0 },
    { ...clBody, lean_contracts_verified: false },
    { ...clBody, cycles: [123, { cycle_index: 2 }] },
  ]) {
    const badCl = { ...badClBody, receipt_digest: domainDigest("vl.compounding-loop.v1", badClBody) };
    let rejected = false;
    try {
      auditCompoundingLoopReceipt(badCl);
    } catch {
      rejected = true;
    }
    if (!rejected) throw new AuditError("Forged vl.compounding-loop.v1 unexpectedly accepted");
    stage20Checks++;
  }

  // Stage 21 selftest: `vl.factored-koopman.v1` (#30) & `vl.carleman-fp-capsule.v1` (#31)
  let stage21Checks = 0;
  const fkBody = {
    admitted: true,
    combinator_anf: [3],
    contains_float: false,
    decomposition_kind: "invariant_closure_product",
    factor_count: 2,
    factor_dims: [24, 24],
    flat_wall_exceeded: true,
    horizon_steps: 1000000000,
    interpreters_verified: ["python", "rust", "wasm"],
    lean_module_sha256: zero64s19,
    max_capsule_dim: 512,
    parity_verified: true,
    predicted_bit: 1,
    schema: "vl.factored-koopman.v1",
    state_width: 12,
    status: "ADMITTED_FACTORED_KOOPMAN",
    total_factored_dim: 48,
  };
  const fkOk = { ...fkBody, receipt_digest: domainDigest("vl.factored-koopman.v1", fkBody) };
  if (auditFactoredKoopmanReceipt(fkOk).status !== "PASS") {
    throw new AuditError("Valid vl.factored-koopman.v1 failed selftest");
  }
  stage21Checks++;
  const fkRefBody = {
    admitted: false,
    combinator_anf: [],
    contains_float: false,
    decomposition_kind: "refused_irreducible",
    factor_count: 0,
    factor_dims: [],
    flat_wall_exceeded: true,
    horizon_steps: 1000,
    interpreters_verified: [],
    lean_module_sha256: zero64s19,
    max_capsule_dim: 512,
    parity_verified: false,
    predicted_bit: -1,
    schema: "vl.factored-koopman.v1",
    state_width: 10,
    status: "REFUSED_IRREDUCIBLE_KOOPMAN_WALL",
    total_factored_dim: 0,
  };
  const fkRefOk = { ...fkRefBody, receipt_digest: domainDigest("vl.factored-koopman.v1", fkRefBody) };
  if (auditFactoredKoopmanReceipt(fkRefOk).status !== "PASS") {
    throw new AuditError("Valid refused vl.factored-koopman.v1 failed selftest");
  }
  stage21Checks++;
  for (const badFkBody of [
    { ...fkBody, admitted: false },
    { ...fkBody, contains_float: true },
    { ...fkBody, factor_dims: [513, 24], total_factored_dim: 537 },
    { ...fkBody, total_factored_dim: 47 },
    { ...fkBody, parity_verified: false },
    { ...fkBody, predicted_bit: -1 },
  ]) {
    const badFk = { ...badFkBody, receipt_digest: domainDigest("vl.factored-koopman.v1", badFkBody) };
    let rejected = false;
    try {
      auditFactoredKoopmanReceipt(badFk);
    } catch {
      rejected = true;
    }
    if (!rejected) throw new AuditError("Forged vl.factored-koopman.v1 unexpectedly accepted");
    stage21Checks++;
  }

  const cfpBody = {
    admitted: true,
    carleman_dim: 5,
    contains_float: false,
    degree: 3,
    discovery_method: "observed_unique_fit",
    horizon_steps: 1000000000,
    initial_capsule_digest: zero64s19,
    interpreters_verified: ["python", "rust", "wasm"],
    jumped_capsule_digest: zero64s19,
    lean_module_sha256: zero64s19,
    modulus_p: 257,
    predicted_state: [12, 34],
    schema: "vl.carleman-fp-capsule.v1",
    status: "ADMITTED_CARLEMAN_FP",
    three_way_parity_verified: true,
    variety_verified: true,
  };
  const cfpOk = { ...cfpBody, receipt_digest: domainDigest("vl.carleman-fp-capsule.v1", cfpBody) };
  if (auditCarlemanFpCapsuleReceipt(cfpOk).status !== "PASS") {
    throw new AuditError("Valid vl.carleman-fp-capsule.v1 failed selftest");
  }
  stage21Checks++;
  for (const badCfpBody of [
    { ...cfpBody, modulus_p: 9 },
    { ...cfpBody, degree: 1 },
    { ...cfpBody, predicted_state: [257, 0] },
    { ...cfpBody, interpreters_verified: ["python", "rust"], three_way_parity_verified: true },
    { ...cfpBody, variety_verified: false },
    { ...cfpBody, carleman_dim: 0 },
  ]) {
    const badCfp = { ...badCfpBody, receipt_digest: domainDigest("vl.carleman-fp-capsule.v1", badCfpBody) };
    let rejected = false;
    try {
      auditCarlemanFpCapsuleReceipt(badCfp);
    } catch {
      rejected = true;
    }
    if (!rejected) throw new AuditError("Forged vl.carleman-fp-capsule.v1 unexpectedly accepted");
    stage21Checks++;
  }

  // Stage 22 selftest: `vl.silicon-skill-receipt.v1` (#32)
  let stage22Checks = 0;
  const ssBody = {
    activations: ["pwl_tanh", "hard_tanh", "relu", "step", "linear"],
    contains_float: false,
    four_way_parity: {
      all_four_substrates_bit_identical: true,
      extreme_i32_vectors_included: true,
      mismatches_py_vs_vdna_py: 0,
      mismatches_py_vs_verilog_rtl: 0,
      mismatches_py_vs_wasm0: 0,
      output_trace_digest: zero64s19,
      vectors_tested: 24,
    },
    input_size: 3,
    layer_count: 5,
    lean_soundness: {
      lean_file_sha256: zero64s19,
      module: "VDNA.Q16LoweringSoundness",
      theorem: "VDNA.Q16LoweringSoundness.emitNetwork_sound",
      zero_sorry_verified: true,
    },
    module_name: "vl_q16_skill_tile",
    network_digest: zero64s19,
    output_size: 1,
    schema: "vl.silicon-skill-receipt.v1",
    skill_name: "five_act_stress",
    status: "VERIFIED_FOUR_WAY_SILICON_PARITY",
    total_macs: 19,
    vdna_wasm: {
      vdna_strand_sha256: zero64s19,
      wasm_imports: 0,
      wasm_sha256: zero64s19,
    },
    verilog_rtl: {
      iverilog_compiled: true,
      iverilog_zero_warnings: true,
      verilog_bytes: 4096,
      verilog_sha256: zero64s19,
      yosys_available: false,
      yosys_status: "NOT_INSTALLED_STATIC_AST_AUDITED",
      zero_float_audit: {
        contains_float: false,
        fp_violation_count: 0,
        status: "PASS",
      },
    },
  };
  const ssOk = { ...ssBody, receipt_digest: domainDigest("vl.silicon-skill-receipt.v1", ssBody) };
  if (auditSiliconSkillReceipt(ssOk).status !== "PASS") {
    throw new AuditError("Valid vl.silicon-skill-receipt.v1 failed selftest");
  }
  stage22Checks++;
  const ssRefBody = {
    ...ssBody,
    status: "REFUSED_PARITY_MISMATCH",
    four_way_parity: {
      ...ssBody.four_way_parity,
      all_four_substrates_bit_identical: false,
      mismatches_py_vs_verilog_rtl: 1,
    },
  };
  const ssRefOk = { ...ssRefBody, receipt_digest: domainDigest("vl.silicon-skill-receipt.v1", ssRefBody) };
  if (auditSiliconSkillReceipt(ssRefOk).status !== "PASS") {
    throw new AuditError("Valid refused vl.silicon-skill-receipt.v1 failed selftest");
  }
  stage22Checks++;
  for (const badSsBody of [
    { ...ssBody, contains_float: true },
    { ...ssBody, vdna_wasm: { ...ssBody.vdna_wasm, wasm_imports: 1 } },
    { ...ssBody, lean_soundness: { ...ssBody.lean_soundness, zero_sorry_verified: false } },
    { ...ssBody, four_way_parity: { ...ssBody.four_way_parity, mismatches_py_vs_verilog_rtl: 1 } },
    { ...ssBody, verilog_rtl: { ...ssBody.verilog_rtl, iverilog_compiled: false } },
    {
      ...ssBody,
      verilog_rtl: {
        ...ssBody.verilog_rtl,
        zero_float_audit: { contains_float: true, fp_violation_count: 1, status: "FAIL_FLOAT_LEAK" },
      },
    },
  ]) {
    const badSs = { ...badSsBody, receipt_digest: domainDigest("vl.silicon-skill-receipt.v1", badSsBody) };
    let rejected = false;
    try {
      auditSiliconSkillReceipt(badSs);
    } catch {
      rejected = true;
    }
    if (!rejected) throw new AuditError("Forged vl.silicon-skill-receipt.v1 unexpectedly accepted");
    stage22Checks++;
  }

  // Stage 23 selftest: `vl.online-compounding.v1` (#33)
  let stage23Checks = 0;
  const ocBody = {
    cell0_federation: {
      atlas_digest: zero64s19,
      capabilities_published: 4,
      public_safe: true,
    },
    cold_start_continuity: {
      cold_start_distinct_pid: true,
      holonomy_chain_verified_on_resume: true,
      lineage_generation_after: 2,
      reorder_tamper_refused: true,
      rollback_tamper_refused: true,
      torn_tail_detected_and_truncated: true,
      total_epochs_committed: 4,
    },
    contains_float: false,
    eg2_gtnd_compounding: {
      avg_margin_gain_ppm: 350000,
      domains_compounded: 4,
      final_gtnd_bytes: 1856,
      final_gtnd_sha256: zero64s19,
      max_base_lsb_drift: 0,
      max_prior_domain_lsb_drift: 0,
      recall_after_ppm: 1000000,
      recall_before_ppm: 0,
      sheaf_h1_ppm: 0,
    },
    http206_virtualization: {
      external_total_bytes: 1488915288,
      http_206_requests: 27,
      http_412_drift_refused: true,
      http_412_server_responses: 1,
      library_uncorrupted_on_412: true,
      local_bytes_transferred: 982312,
      matroid_selected_sensor_count: 3,
      matroid_total_cost: 8,
      virtualization_ratio_x: 1515,
    },
    schema: "vl.online-compounding.v1",
    status: "VERIFIED_ONLINE_COMPOUNDING",
  };
  const ocOk = { ...ocBody, receipt_digest: domainDigest("vl.online-compounding.v1", ocBody) };
  if (auditOnlineCompoundingReceipt(ocOk).status !== "PASS") {
    throw new AuditError("Valid vl.online-compounding.v1 failed selftest");
  }
  stage23Checks++;
  for (const badOcBody of [
    { ...ocBody, contains_float: true },
    { ...ocBody, http206_virtualization: { ...ocBody.http206_virtualization, virtualization_ratio_x: 999 } },
    { ...ocBody, http206_virtualization: { ...ocBody.http206_virtualization, http_412_drift_refused: false } },
    { ...ocBody, eg2_gtnd_compounding: { ...ocBody.eg2_gtnd_compounding, max_prior_domain_lsb_drift: 1 } },
    { ...ocBody, eg2_gtnd_compounding: { ...ocBody.eg2_gtnd_compounding, recall_after_ppm: 0 } },
    { ...ocBody, cold_start_continuity: { ...ocBody.cold_start_continuity, reorder_tamper_refused: false } },
    { ...ocBody, cold_start_continuity: { ...ocBody.cold_start_continuity, torn_tail_detected_and_truncated: false } },
  ]) {
    const badOc = { ...badOcBody, receipt_digest: domainDigest("vl.online-compounding.v1", badOcBody) };
    let rejected = false;
    try {
      auditOnlineCompoundingReceipt(badOc);
    } catch {
      rejected = true;
    }
    if (!rejected) throw new AuditError("Forged vl.online-compounding.v1 unexpectedly accepted");
    stage23Checks++;
  }

  // Stage 24 selftest: `vl.ontology-extension.v1` (#34)
  let stage24Checks = 0;
  const oeBody = {
    contains_float: false,
    irreducible_control: {
      contradiction_refused: true,
      lifted_consistent: false,
      status: "IRREDUCIBLE_CONTRADICTION",
    },
    lean_proof: {
      lean_file_sha256: zero64s19,
      module: "VLMath.Core.ObstructionCoveringExtension",
      zero_sorry_verified: true,
    },
    linear_covering_extension: {
      base_augmented_rank: 4,
      base_rank: 3,
      extended_rank: 4,
      extension_dims_added: 1,
      flat_consistent: false,
      lam_dot_latent_col_nonzero: true,
      lifted_consistent: true,
      prior_subsystem_max_drift: 0,
      q16_network_digest: zero64s19,
      q16_regime_mismatches: 0,
      status: "COVERING_EXTENSION_SYNTHESIZED",
      vlkc_capsule_digest: zero64s19,
    },
    schema: "vl.ontology-extension.v1",
    sheaf_covering_extensions: {
      additive_cycle_p5: {
        base_patch_max_drift: 0,
        cover_sheets: 5,
        flat_h1_nonzero: true,
        lifted_h1_zero: true,
        monodromy_flat: 3,
        monodromy_lifted: 0,
        status: "COVERING_EXTENSION_SYNTHESIZED",
      },
      mobius_cycle_p7: {
        base_patch_max_drift: 0,
        cover_sheets: 2,
        flat_h1_nonzero: true,
        lifted_h1_zero: true,
        monodromy_flat: 6,
        monodromy_lifted: 1,
        status: "COVERING_EXTENSION_SYNTHESIZED",
      },
    },
    status: "COVERING_EXTENSION_SYNTHESIZED",
  };
  const oeOk = { ...oeBody, receipt_digest: domainDigest("vl.ontology-extension.v1", oeBody) };
  if (auditOntologyExtensionReceipt(oeOk).status !== "PASS") {
    throw new AuditError("Valid vl.ontology-extension.v1 failed selftest");
  }
  stage24Checks++;
  for (const badOeBody of [
    { ...oeBody, contains_float: true },
    { ...oeBody, irreducible_control: { ...oeBody.irreducible_control, contradiction_refused: false } },
    { ...oeBody, lean_proof: { ...oeBody.lean_proof, zero_sorry_verified: false } },
    { ...oeBody, linear_covering_extension: { ...oeBody.linear_covering_extension, prior_subsystem_max_drift: 1 } },
    { ...oeBody, linear_covering_extension: { ...oeBody.linear_covering_extension, lam_dot_latent_col_nonzero: false } },
    {
      ...oeBody,
      sheaf_covering_extensions: {
        ...oeBody.sheaf_covering_extensions,
        mobius_cycle_p7: { ...oeBody.sheaf_covering_extensions.mobius_cycle_p7, monodromy_lifted: 6 },
      },
    },
  ]) {
    const badOe = { ...badOeBody, receipt_digest: domainDigest("vl.ontology-extension.v1", badOeBody) };
    let rejected = false;
    try {
      auditOntologyExtensionReceipt(badOe);
    } catch {
      rejected = true;
    }
    if (!rejected) throw new AuditError("Forged vl.ontology-extension.v1 unexpectedly accepted");
    stage24Checks++;
  }

  // Stage 25 selftest: `vl.intention-navigation.v1` (#35)
  let stage25Checks = 0;
  const inBody = {
    contains_float: false,
    family1_entangled_nfsr: {
      anf_monomials_after: 11,
      anf_monomials_before: 58,
      core_subspace_dim: 3,
      external_checker_verified: true,
      horizon_predicted_bit: 1,
      horizon_steps: 1000000000,
      koopman_dim_after: 6,
      koopman_dim_before_cap: 33,
      naive_hit_koopman_wall: true,
      state_width: 8,
      status: "ADMITTED_ACTION_SUFFICIENT_REFRAMING",
      transform: "invertible_GF2_basis",
    },
    family2_xor_sat_krawtchouk: {
      dual_polar_external_verified: true,
      dual_polar_naive_nodes: 263,
      dual_polar_naive_status: "BUDGET_EXHAUSTED",
      dual_polar_pivot_steps: 15,
      dual_polar_vars: 16,
      krawtchouk_naive_states: 4096,
      krawtchouk_orbits_checked: 13,
      krawtchouk_unsat_certified: true,
      status: "ADMITTED_ACTION_SUFFICIENT_REFRAMING",
      transforms: ["dual_polar_reframe", "Krawtchouk_symmetrization"],
    },
    family3_temp_cofactor_quotient: {
      cofactor_slice_cardinality: 4,
      dropped_irrelevant_dims: [3],
      external_checker_verified: true,
      lifted_mismatches: 0,
      lossy_collision_witness: [1, 3],
      lossy_reframing_refused: true,
      naive_best_correct_of_16: 14,
      naive_monolithic_solved: false,
      navigable_compute_fibre_states: 8,
      original_domain_cardinality: 16,
      q16_network_digest: zero64s19,
      quotient_cardinality: 8,
      status: "ADMITTED_ACTION_SUFFICIENT_REFRAMING",
      transforms: ["fiber_quotient", "cofactor_split"],
    },
    lean_proof: {
      lean_file_sha256: zero64s19,
      module: "VLMath.Core.IntentionReframingSoundness",
      zero_sorry_verified: true,
    },
    lossy_reframing_refused: true,
    schema: "vl.intention-navigation.v1",
    status: "ADMITTED_ACTION_SUFFICIENT_REFRAMING",
    transforms_verified: [
      "Krawtchouk_symmetrization",
      "cofactor_split",
      "dual_polar_reframe",
      "fiber_quotient",
      "invertible_GF2_basis",
    ],
  };
  const inOk = { ...inBody, receipt_digest: domainDigest("vl.intention-navigation.v1", inBody) };
  if (auditIntentionNavigationReceipt(inOk).status !== "PASS") {
    throw new AuditError("Valid vl.intention-navigation.v1 failed selftest");
  }
  stage25Checks++;
  for (const badInBody of [
    { ...inBody, contains_float: true },
    { ...inBody, lossy_reframing_refused: false },
    { ...inBody, lean_proof: { ...inBody.lean_proof, zero_sorry_verified: false } },
    { ...inBody, family1_entangled_nfsr: { ...inBody.family1_entangled_nfsr, koopman_dim_after: 33 } },
    { ...inBody, family2_xor_sat_krawtchouk: { ...inBody.family2_xor_sat_krawtchouk, dual_polar_external_verified: false } },
    { ...inBody, family3_temp_cofactor_quotient: { ...inBody.family3_temp_cofactor_quotient, lifted_mismatches: 1 } },
  ]) {
    const badIn = { ...badInBody, receipt_digest: domainDigest("vl.intention-navigation.v1", badInBody) };
    let rejected = false;
    try {
      auditIntentionNavigationReceipt(badIn);
    } catch {
      rejected = true;
    }
    if (!rejected) throw new AuditError("Forged vl.intention-navigation.v1 unexpectedly accepted");
    stage25Checks++;
  }

  // Stage 26 selftest: `vl.polyphonic-bridge.v1` (#36)
  let stage26Checks = 0;
  const k5BodySt = {
    accused_mind_id: "vi_byzantine_corruptor",
    contradiction_refused: true,
    gtnd_collision_refused: true,
    gtnd_h1_obstruction_ppm: 1000000,
    k5_2i_class: "CLASS_4_ICOSAHEDRAL_PENTAGON_ORDER5_10",
    k5_2i_monodromy_elem: 37,
    k5_twist_refused: true,
    schema: "savce.k5-conflict-receipt.v1",
  };
  const k5OkSt = { ...k5BodySt, conflict_digest: domainDigest("savce.k5-conflict-receipt.v1", k5BodySt) };
  const pbBody = {
    byzantine_defense: {
      attacks_injected: 3,
      attacks_refused: 3,
      commons_gtnd_uncorrupted: true,
      k5_conflict_receipt: k5OkSt,
    },
    commons_merge: {
      base_lsb_drift: 0,
      commons_gtnd_bytes: 1472,
      commons_gtnd_sha256: zero64s19,
      distinct_worker_pids: true,
      honest_minds_count: 3,
      honest_sheaf_h1_ppm: 0,
      max_honest_local_forgetting_lsb: 0,
    },
    contains_float: false,
    holonomy_sealing: {
      encounters_sealed: 3,
      holonomy_reorder_refused: true,
      istar8_seal_digest: zero64s19,
    },
    perspective_bridge: {
      best_single_mind_accuracy_ppm: 500000,
      bridge_accuracy_gain_ppm: 500000,
      bridge_joint_accuracy_ppm: 1000000,
      extension_dims_added: 1,
      flat_consistent: false,
      lifted_consistent: true,
      prior_projection_max_drift: 0,
    },
    schema: "vl.polyphonic-bridge.v1",
    status: "VERIFIED_POLYPHONIC_COMMONS",
  };
  const pbOk = { ...pbBody, receipt_digest: domainDigest("vl.polyphonic-bridge.v1", pbBody) };
  if (auditPolyphonicBridgeReceipt(pbOk).status !== "PASS") {
    throw new AuditError("Valid vl.polyphonic-bridge.v1 failed selftest");
  }
  stage26Checks++;
  for (const badPbBody of [
    { ...pbBody, contains_float: true },
    { ...pbBody, commons_merge: { ...pbBody.commons_merge, max_honest_local_forgetting_lsb: 1 } },
    { ...pbBody, holonomy_sealing: { ...pbBody.holonomy_sealing, holonomy_reorder_refused: false } },
    { ...pbBody, byzantine_defense: { ...pbBody.byzantine_defense, attacks_refused: 2 } },
    { ...pbBody, perspective_bridge: { ...pbBody.perspective_bridge, bridge_accuracy_gain_ppm: 0, bridge_joint_accuracy_ppm: 500000 } },
    { ...pbBody, byzantine_defense: { ...pbBody.byzantine_defense, commons_gtnd_uncorrupted: false } },
  ]) {
    const badPb = { ...badPbBody, receipt_digest: domainDigest("vl.polyphonic-bridge.v1", badPbBody) };
    let rejected = false;
    try {
      auditPolyphonicBridgeReceipt(badPb);
    } catch {
      rejected = true;
    }
    if (!rejected) throw new AuditError("Forged vl.polyphonic-bridge.v1 unexpectedly accepted");
    stage26Checks++;
  }

  // Stage 27 selftest: `vl.epistemic-physics.v1` (#37)
  let stage27Checks = 0;
  const epBody = {
    contains_float: false,
    obstruction_and_u2_lift: {
      compensated_q16_decoded_exact: true,
      flat_gate_naive_admitted: 0,
      flat_gate_obstructed: true,
      q16_compensator_digest: zero64s19,
      stage24_covering_status: "COVERING_EXTENSION_SYNTHESIZED",
      stage24_prior_drift: 0,
      stage25_reframing_status: "ADMITTED_ACTION_SUFFICIENT_REFRAMING",
    },
    schema: "vl.epistemic-physics.v1",
    status: "VERIFIED_FIVE_SUBSTRATE_EPISTEMIC_PHYSICS",
    substrate1_lean4_spine: {
      all_four_modules_zero_sorry_zero_axiom: true,
      modules_sha256: {
        CrossWaveCompanion: zero64s19,
        IntentionReframingSoundness: zero64s19,
        ObstructionCoveringExtension: zero64s19,
        Q16LoweringSoundness: zero64s19,
      },
    },
    substrate2_wasm0_nuclei: {
      vdna_wasm0_imports: 0,
      vdna_wasm0_mismatches: 0,
      vdna_wasm0_sha256: zero64s19,
      vl_wasm0_imports: 0,
      vl_wasm0_verified: true,
    },
    substrate3_verilog_rtl: {
      iverilog_compiled: true,
      iverilog_zero_warnings: true,
      mismatches_py_vs_verilog_rtl: 0,
      silicon_receipt_digest: zero64s19,
      vectors_tested: 28,
      verilog_sha256: zero64s19,
      zero_float_audit_pass: true,
    },
    substrate4_acoustic_wav_qpsk: {
      empirical_18khz_wav_decoded_4_of_4: true,
      high_noise_low_snr_admitted: 0,
      high_noise_rayleigh_refused_4_of_4: true,
      synthetic_qpsk_wav_decoded_4_of_4: true,
    },
    substrate5_vdna_crn_wgsl: {
      base_wgsl_sha256: zero64s19,
      emitted_wgsl_bytes: 768,
      emitted_wgsl_sha256: zero64s19,
      vdnat_length_chars: 1279,
      vdnat_sha256: zero64s19,
      wgsl_zero_float: true,
    },
    substrates_verified_count: 5,
  };
  const epOk = { ...epBody, receipt_digest: domainDigest("vl.epistemic-physics.v1", epBody) };
  if (auditEpistemicPhysicsReceipt(epOk).status !== "PASS") {
    throw new AuditError("Valid vl.epistemic-physics.v1 failed selftest");
  }
  stage27Checks++;
  for (const badEpBody of [
    { ...epBody, contains_float: true },
    { ...epBody, substrate1_lean4_spine: { ...epBody.substrate1_lean4_spine, all_four_modules_zero_sorry_zero_axiom: false } },
    { ...epBody, substrate2_wasm0_nuclei: { ...epBody.substrate2_wasm0_nuclei, vl_wasm0_imports: 1 } },
    { ...epBody, substrate3_verilog_rtl: { ...epBody.substrate3_verilog_rtl, mismatches_py_vs_verilog_rtl: 1 } },
    { ...epBody, substrate4_acoustic_wav_qpsk: { ...epBody.substrate4_acoustic_wav_qpsk, high_noise_low_snr_admitted: 1 } },
    { ...epBody, substrate5_vdna_crn_wgsl: { ...epBody.substrate5_vdna_crn_wgsl, wgsl_zero_float: false } },
  ]) {
    const badEp = { ...badEpBody, receipt_digest: domainDigest("vl.epistemic-physics.v1", badEpBody) };
    let rejected = false;
    try {
      auditEpistemicPhysicsReceipt(badEp);
    } catch {
      rejected = true;
    }
    if (!rejected) throw new AuditError("Forged vl.epistemic-physics.v1 unexpectedly accepted");
    stage27Checks++;
  }

  // Stage 30 selftest: `vl.rup-certificate.v1` (#38) & `vl.handwritten-ai.v1` (#39)
  let stage30Checks = 0;
  const rupFL0 = [[-1], [-2], [1, 3, 4], [1, 3, -4], [2, -3, 5], [2, -3, -5]];
  const rupPL0 = [[1, 3], []];
  const rupFSha = sha256DimacsStreamJs(5, rupFL0, "selftest_f");
  const rupPSha = sha256DimacsStreamJs(5, rupPL0, "selftest_p");
  const rupBody = {
    contains_float: false,
    core_formula_clauses: 6,
    formula_sha256: rupFSha,
    inline_witness: {
      formula_clauses: rupFL0,
      model: null,
      proof_clauses: rupPL0,
    },
    lean_soundness: {
      lean_file_sha256: zero64s19,
      module: "VLMath.Core.Stage30WitnessBridge",
      theorem: "VLMath.Stage30WitnessBridge.checkTreeRUP_unsat_sound",
      zero_sorry_verified: true,
    },
    n_clauses: 6,
    n_vars: 5,
    problem_id: "selftest_l0_2wl_unsat",
    proof_mode: "INLINE_WITNESS",
    proof_sha256: rupPSha,
    raw_proof_steps: 2,
    schema: "vl.rup-certificate.v1",
    status: "CERTIFIED_UNSAT_RUP",
    trimmed_proof_steps: 2,
    verifiers_passed: ["lean4", "python", "rust", "wasm0"],
    wasm_imports: 0,
  };
  const rupOk = { ...rupBody, receipt_digest: domainDigest("vl.rup-certificate.v1", rupBody) };
  if (auditRupCertificateReceipt(rupOk).status !== "PASS") {
    throw new AuditError("Valid vl.rup-certificate.v1 (UNSAT) failed selftest");
  }
  stage30Checks++;

  // Sparse max-i32 n_vars (2^31-1) inline replay MUST verify in O(|clauses|) without OOM/overflow
  const rupHiF = [[0x7fffffff], [-0x7fffffff]];
  const rupHiP = [[]];
  const rupHiBody = {
    ...rupBody,
    core_formula_clauses: 2,
    formula_sha256: sha256DimacsStreamJs(0x7fffffff, rupHiF, "selftest_hi_f"),
    inline_witness: { formula_clauses: rupHiF, model: null, proof_clauses: rupHiP },
    n_clauses: 2,
    n_vars: 0x7fffffff,
    problem_id: "selftest_sparse_i32max_unsat",
    proof_sha256: sha256DimacsStreamJs(0x7fffffff, rupHiP, "selftest_hi_p"),
    raw_proof_steps: 1,
    trimmed_proof_steps: 1,
  };
  const rupHiOk = { ...rupHiBody, receipt_digest: domainDigest("vl.rup-certificate.v1", rupHiBody) };
  if (auditRupCertificateReceipt(rupHiOk).status !== "PASS") {
    throw new AuditError("Valid sparse max-i32 vl.rup-certificate.v1 failed selftest");
  }
  stage30Checks++;

  const rupSatF = [[1, 2], [-1, 3], [-2, -3]];
  const rupSatM = [1, 0, 1];
  const rupSatBody = {
    contains_float: false,
    core_formula_clauses: 0,
    formula_sha256: sha256DimacsStreamJs(3, rupSatF, "selftest_sat_f"),
    inline_witness: {
      formula_clauses: rupSatF,
      model: rupSatM,
      proof_clauses: null,
    },
    lean_soundness: {
      lean_file_sha256: zero64s19,
      module: "VLMath.Core.Stage30ComputationSoundness",
      theorem: "VLMath.Stage30ComputationSoundness.rup_proof_unsat_sound",
      zero_sorry_verified: true,
    },
    n_clauses: 3,
    n_vars: 3,
    problem_id: "selftest_sat_3cnf",
    proof_mode: "INLINE_WITNESS",
    proof_sha256: crypto.createHash("sha256").update(Buffer.from(rupSatM)).digest("hex"),
    raw_proof_steps: 0,
    schema: "vl.rup-certificate.v1",
    status: "CERTIFIED_SAT_MODEL",
    trimmed_proof_steps: 0,
    verifiers_passed: ["python", "rust"],
    wasm_imports: -1,
  };
  const rupSatOk = { ...rupSatBody, receipt_digest: domainDigest("vl.rup-certificate.v1", rupSatBody) };
  if (auditRupCertificateReceipt(rupSatOk).status !== "PASS") {
    throw new AuditError("Valid vl.rup-certificate.v1 (SAT) failed selftest");
  }
  stage30Checks++;

  const rupExtBody = {
    ...rupBody,
    inline_witness: null,
    lean_soundness: {
      lean_file_sha256: zero64s19,
      module: "VLMath.Core.Stage30ComputationSoundness",
      theorem: "VLMath.Stage30ComputationSoundness.rup_proof_unsat_sound",
      zero_sorry_verified: true,
    },
    problem_id: "selftest_external_deep_unsat",
    proof_mode: "EXTERNAL_DIGEST_3WAY",
    raw_proof_steps: 100780,
    trimmed_proof_steps: 96850,
    verifiers_passed: ["python", "rust", "wasm0"],
  };
  const rupExtOk = { ...rupExtBody, receipt_digest: domainDigest("vl.rup-certificate.v1", rupExtBody) };
  if (auditRupCertificateReceipt(rupExtOk).status !== "PASS") {
    throw new AuditError("Valid vl.rup-certificate.v1 (EXTERNAL) failed selftest");
  }
  stage30Checks++;

  const rupRefP = [[]];
  const rupRefBody = {
    ...rupBody,
    core_formula_clauses: 0,
    inline_witness: {
      formula_clauses: rupFL0,
      model: null,
      proof_clauses: rupRefP,
    },
    lean_soundness: {
      lean_file_sha256: zero64s19,
      module: "VLMath.Core.Stage30ComputationSoundness",
      theorem: "VLMath.Stage30ComputationSoundness.rup_proof_unsat_sound",
      zero_sorry_verified: true,
    },
    problem_id: "selftest_refused_bogus_empty",
    proof_sha256: sha256DimacsStreamJs(5, rupRefP, "selftest_ref_p"),
    raw_proof_steps: 1,
    status: "REFUSED_INVALID_PROOF",
    trimmed_proof_steps: 1,
    verifiers_passed: [],
    wasm_imports: 0,
  };
  const rupRefOk = { ...rupRefBody, receipt_digest: domainDigest("vl.rup-certificate.v1", rupRefBody) };
  if (auditRupCertificateReceipt(rupRefOk).status !== "PASS") {
    throw new AuditError("Valid vl.rup-certificate.v1 (REFUSED) failed selftest");
  }
  stage30Checks++;

  const badRupTrail = [[1, 3], [], [1]];
  const badRupMissingEmpty = [[1, 3]];
  const badRupBogus = [[]];
  const badSatM = [0, 0, 1];
  for (const badRupB of [
    { ...rupBody, contains_float: true },
    { ...rupBody, wasm_imports: 1 },
    { ...rupBody, problem_id: "\u0085" },
    { ...rupBody, problem_id: "\ufeff" },
    { ...rupBody, lean_soundness: { ...rupBody.lean_soundness, zero_sorry_verified: false } },
    {
      ...rupBody,
      lean_soundness: {
        lean_file_sha256: zero64s19,
        module: "VLMath.Core.Stage30ComputationSoundness",
        theorem: "VLMath.Stage30WitnessBridge.checkHintedRUP_unsat_sound",
        zero_sorry_verified: true,
      },
    },
    {
      ...rupBody,
      inline_witness: { ...rupBody.inline_witness, proof_clauses: badRupBogus },
      proof_sha256: sha256DimacsStreamJs(5, badRupBogus, "bad_bogus"),
      trimmed_proof_steps: 1,
    },
    {
      ...rupBody,
      inline_witness: { ...rupBody.inline_witness, proof_clauses: badRupTrail },
      proof_sha256: sha256DimacsStreamJs(5, badRupTrail, "bad_trail"),
      raw_proof_steps: 3,
      trimmed_proof_steps: 3,
    },
    {
      ...rupBody,
      inline_witness: { ...rupBody.inline_witness, proof_clauses: badRupMissingEmpty },
      proof_sha256: sha256DimacsStreamJs(5, badRupMissingEmpty, "bad_no_empty"),
      trimmed_proof_steps: 1,
    },
    {
      ...rupSatBody,
      inline_witness: { ...rupSatBody.inline_witness, model: badSatM },
      proof_sha256: crypto.createHash("sha256").update(Buffer.from(badSatM)).digest("hex"),
    },
    { ...rupSatBody, verifiers_passed: ["wasm0"], wasm_imports: 0 },
    { ...rupExtBody, verifiers_passed: ["python", "rust"], wasm_imports: -1 },
    { ...rupBody, core_formula_clauses: 0, status: "REFUSED_INVALID_PROOF", verifiers_passed: [] },
    {
      ...rupRefBody,
      inline_witness: { formula_clauses: rupFL0, model: "bad", proof_clauses: null },
    },
  ]) {
    const badRup = { ...badRupB, receipt_digest: domainDigest("vl.rup-certificate.v1", badRupB) };
    let rejected = false;
    try {
      auditRupCertificateReceipt(badRup);
    } catch {
      rejected = true;
    }
    if (!rejected) throw new AuditError("Forged vl.rup-certificate.v1 unexpectedly accepted");
    stage30Checks++;
  }

  const haiAut = {
    actions: ["key", "go", "reset"],
    distinguishing_suffixes: [[], ["go"], ["key", "go"]],
    initial_state: 0,
    observations: [[0, 0], [0, 0], [1, 0], [0, 0]],
    state_count: 4,
    state_prefixes: [[], ["key"], ["key", "go"], ["go"]],
    transitions: [[1, 3, 0], [1, 2, 0], [2, 2, 0], [3, 3, 0]],
  };
  const haiNetName = "self-improving-q16-ai-v2";
  const haiNetDg = domainDigest(
    "tempsynth.q16-network.v1",
    reconstructHandwrittenQ16ManifestJs(haiNetName, 4, 3, 2, haiAut.observations, haiAut.transitions)
  );
  const haiArtDg = domainDigest("tempsynth.handwritten-q16-automaton.v1", {
    automaton: haiAut,
    network_digest: haiNetDg,
    schema: "tempsynth.handwritten-q16-automaton.v1",
  });
  const haiBody = {
    automaton: haiAut,
    contains_float: false,
    drift_adaptation: {
      drift_witness: ["go", "key", "go"],
      monotone_suffix_retention: true,
      v1_predicted_obs: [1, 0],
      v1_state_count: 3,
      v1_suffix_count: 3,
      v2_actual_obs: [0, 0],
      v2_state_count: 4,
      v2_suffix_count: 4,
    },
    handwritten_artifact_digest: haiArtDg,
    lean_soundness: {
      lean_file_sha256: zero64s19,
      module: "VLMath.Core.Stage30ComputationSoundness",
      theorem: "VLMath.Stage30ComputationSoundness.q16_handwritten_automaton_readout_exact",
      zero_sorry_verified: true,
    },
    network_digest: haiNetDg,
    network_input_size: 7,
    network_name: haiNetName,
    network_nonzero_weights: 39,
    network_output_size: 6,
    schema: "vl.handwritten-ai.v1",
    status: "VERIFIED_HANDWRITTEN_SILICON_AI",
    vdna_lowering: {
      all_transitions_exact: true,
      ecc: "rs32_28",
      tile_count: 18,
      transitions_verified_0_lsb: 12,
    },
    verilog_rtl: {
      iverilog_0_lsb_exact: true,
      iverilog_simulated: true,
      module_name: "vl_handwritten_ai_v2_tile",
      verilog_bytes: 12602,
      verilog_sha256: zero64s19,
      zero_float_audit_pass: true,
    },
    vlmath_crosscheck: {
      agrees_with_active_lstar: true,
      vlmath_class_count: 4,
      vlmath_refinement_rounds: 2,
      witness_moore_bounded: true,
    },
  };
  const haiOk = { ...haiBody, receipt_digest: domainDigest("vl.handwritten-ai.v1", haiBody) };
  if (auditHandwrittenAiReceipt(haiOk).status !== "PASS") {
    throw new AuditError("Valid vl.handwritten-ai.v1 failed selftest");
  }
  stage30Checks++;

  // Valid REFUSED_HANDWRITTEN_AI when RTL simulation failed
  const haiRefBody = {
    ...haiBody,
    status: "REFUSED_HANDWRITTEN_AI",
    verilog_rtl: { ...haiBody.verilog_rtl, iverilog_0_lsb_exact: false },
  };
  const haiRefOk = { ...haiRefBody, receipt_digest: domainDigest("vl.handwritten-ai.v1", haiRefBody) };
  if (auditHandwrittenAiReceipt(haiRefOk).status !== "PASS") {
    throw new AuditError("Valid REFUSED vl.handwritten-ai.v1 failed selftest");
  }
  stage30Checks++;

  const nonMinAut = { ...haiAut, distinguishing_suffixes: [[]] };
  const nonMinDg = domainDigest("tempsynth.handwritten-q16-automaton.v1", {
    automaton: nonMinAut,
    network_digest: haiNetDg,
    schema: "tempsynth.handwritten-q16-automaton.v1",
  });
  const badPrefAut = { ...haiAut, state_prefixes: [[], [], [], []] };
  const badPrefDg = domainDigest("tempsynth.handwritten-q16-automaton.v1", {
    automaton: badPrefAut,
    network_digest: haiNetDg,
    schema: "tempsynth.handwritten-q16-automaton.v1",
  });
  const badNetArtDg = domainDigest("tempsynth.handwritten-q16-automaton.v1", {
    automaton: haiAut,
    network_digest: zero64s19,
    schema: "tempsynth.handwritten-q16-automaton.v1",
  });
  for (const badHwB of [
    { ...haiBody, contains_float: true },
    { ...haiBody, status: "REFUSED_HANDWRITTEN_AI" },
    { ...haiBody, network_digest: zero64s19, handwritten_artifact_digest: badNetArtDg },
    { ...haiBody, automaton: badPrefAut, handwritten_artifact_digest: badPrefDg },
    { ...haiBody, automaton: nonMinAut, handwritten_artifact_digest: nonMinDg },
    { ...haiBody, network_nonzero_weights: 38 },
    { ...haiBody, drift_adaptation: { ...haiBody.drift_adaptation, v1_predicted_obs: [0, 0] } },
    { ...haiBody, drift_adaptation: { ...haiBody.drift_adaptation, v2_actual_obs: [1, 0] } },
    { ...haiBody, drift_adaptation: { ...haiBody.drift_adaptation, v2_suffix_count: 2 } },
    { ...haiBody, vdna_lowering: { ...haiBody.vdna_lowering, transitions_verified_0_lsb: 11 } },
    { ...haiBody, verilog_rtl: { ...haiBody.verilog_rtl, iverilog_0_lsb_exact: false } },
    { ...haiBody, verilog_rtl: { ...haiBody.verilog_rtl, module_name: "\u0085" } },
    { ...haiBody, lean_soundness: { ...haiBody.lean_soundness, zero_sorry_verified: false } },
  ]) {
    const badHw = { ...badHwB, receipt_digest: domainDigest("vl.handwritten-ai.v1", badHwB) };
    let rejected = false;
    try {
      auditHandwrittenAiReceipt(badHw);
    } catch {
      rejected = true;
    }
    if (!rejected) throw new AuditError("Forged vl.handwritten-ai.v1 unexpectedly accepted");
    stage30Checks++;
  }

  // In-Motion PSLM selftest (`vl.pslm-motion.v1`)
  const pslmBody = {
    axiom_bytes: 1000,
    axiom_count_admitted: 42,
    axiom_count_blocked_poison: 2,
    axiom_count_in: 49,
    axiom_count_pruned_mdl: 5,
    conditional_304_hits: 1,
    crawl_pages_blocked: 1,
    crawl_pages_fetched: 3,
    drift_rejections: 1,
    entailed_prop_count: 88,
    external_bytes_fetched: 4096,
    hallucination_ppm: 0,
    injection_sanitized_count: 1,
    manifold_bytes: 912,
    manifold_dim: 12,
    max_local_bytes: 65536,
    mdl_ratio_ppm: 244140,
    peak_resident_bytes: 1912,
    prev_receipt_sha256: "0".repeat(64),
    receipt_version: 1,
    schema: "vl.pslm-motion.v1",
    seq: 1,
    ssrf_blocks: 1,
    status: "OK",
    total_state_bytes: 1912,
  };
  const pslmOk = { ...pslmBody, receipt_digest: domainDigest("vl.pslm-motion.v1", pslmBody) };
  if (auditPslmMotionReceipt(pslmOk).status !== "PASS") {
    throw new AuditError("Valid vl.pslm-motion.v1 failed selftest");
  }
  stage30Checks++;
  for (const badPb of [
    { ...pslmBody, total_state_bytes: 1913 },
    { ...pslmBody, peak_resident_bytes: 70000 },
    { ...pslmBody, hallucination_ppm: 1 },
    { ...pslmBody, manifold_dim: 0 },
  ]) {
    const badP = { ...badPb, receipt_digest: domainDigest("vl.pslm-motion.v1", badPb) };
    let rejected = false;
    try {
      auditPslmMotionReceipt(badP);
    } catch {
      rejected = true;
    }
    if (!rejected) throw new AuditError("Forged vl.pslm-motion.v1 unexpectedly accepted");
    stage30Checks++;
  }

  // Lifted Constraint Engine selftest (`vl.constraint-motion.v1`)
  const cmSatBody = {
    assignment_sha256: "1".repeat(64),
    certificate_sha256: "2".repeat(64),
    certified_automorphisms: 0,
    clauses: 6,
    decided_by_stage: "1_F2_RREF",
    dpll_nodes: 0,
    f2_xors_extracted: 3,
    receipt_version: 1,
    schema: "vl.constraint-motion.v1",
    source_digest: "3".repeat(64),
    status: "SAT",
    unsatisfied: 0,
    variables: 4,
    verified_flips: 0,
    weight_events: 0,
    z_adders_lifted: 0,
  };
  const cmSatOk = { ...cmSatBody, receipt_digest: domainDigest("vl.constraint-motion.v1", cmSatBody) };
  if (auditConstraintMotionReceipt(cmSatOk).status !== "PASS") {
    throw new AuditError("Valid SAT vl.constraint-motion.v1 failed selftest");
  }
  stage30Checks++;
  const cmUnsatBody = {
    ...cmSatBody,
    assignment_sha256: "0".repeat(64),
    status: "UNSAT",
    unsatisfied: 1,
  };
  const cmUnsatOk = { ...cmUnsatBody, receipt_digest: domainDigest("vl.constraint-motion.v1", cmUnsatBody) };
  if (auditConstraintMotionReceipt(cmUnsatOk).status !== "PASS") {
    throw new AuditError("Valid UNSAT vl.constraint-motion.v1 failed selftest");
  }
  stage30Checks++;
  const cmUnresBody = {
    ...cmSatBody,
    decided_by_stage: "4_DPLL",
    status: "UNRESOLVED",
    unsatisfied: 2,
  };
  const cmUnresOk = { ...cmUnresBody, receipt_digest: domainDigest("vl.constraint-motion.v1", cmUnresBody) };
  if (auditConstraintMotionReceipt(cmUnresOk).status !== "PASS") {
    throw new AuditError("Valid UNRESOLVED vl.constraint-motion.v1 failed selftest");
  }
  stage30Checks++;
  for (const badCb of [
    { ...cmSatBody, unsatisfied: 1 },
    { ...cmSatBody, assignment_sha256: "0".repeat(64) },
    { ...cmSatBody, certificate_sha256: "0".repeat(64) },
    { ...cmSatBody, decided_by_stage: "\u0085" },
    { ...cmUnsatBody, assignment_sha256: "1".repeat(64) },
    { ...cmUnsatBody, certificate_sha256: "0".repeat(64) },
    { ...cmUnsatBody, unsatisfied: 0 },
    { ...cmUnsatBody, unsatisfied: 99 },
    { ...cmUnresBody, unsatisfied: 0 },
  ]) {
    const badC = { ...badCb, receipt_digest: domainDigest("vl.constraint-motion.v1", badCb) };
    let rejected = false;
    try {
      auditConstraintMotionReceipt(badC);
    } catch {
      rejected = true;
    }
    if (!rejected) throw new AuditError("Forged vl.constraint-motion.v1 unexpectedly accepted");
    stage30Checks++;
  }

  return {
    checks,
    script_dir_exists: fs.existsSync(__dirname),
    stage11_checks: stage11Checks,
    stage12_checks: stage12Checks,
    stage13_checks: stage13Checks,
    stage14_checks: stage14Checks,
    stage15_checks: stage15Checks,
    stage16_checks: stage16Checks,
    stage17_checks: stage17Checks,
    stage18_checks: stage18Checks,
    stage19_checks: stage19Checks,
    stage20_checks: stage20Checks,
    stage21_checks: stage21Checks,
    stage22_checks: stage22Checks,
    stage23_checks: stage23Checks,
    stage24_checks: stage24Checks,
    stage25_checks: stage25Checks,
    stage26_checks: stage26Checks,
    stage27_checks: stage27Checks,
    stage30_checks: stage30Checks,
    stage56_checks: stage56Checks,
    stage7_checks: stage7Checks,
    stage9_checks: stage9Checks,
    status: "PASS",
    verifier: "audit.mjs",
  };
}

// ============================================================================
// Rewrite Proof, Cellular Sheaf & SNC-001 Capsule Auditors (Full 6-Schema Parity)
// ============================================================================

function collectPatVarsJs(pat, out) {
  if (typeof pat === "string" && pat.startsWith("?")) out.add(pat);
  else if (Array.isArray(pat)) {
    if (pat.length === 0 || typeof pat[0] !== "string") throw new AuditError("Malformed AST pattern list");
    for (let i = 1; i < pat.length; i++) collectPatVarsJs(pat[i], out);
  }
}

function evalWord32RulePatJs(expr, env) {
  const mask = 0xffff_ffffn;
  if (typeof expr === "number" && Number.isInteger(expr)) return BigInt(expr) & mask;
  if (typeof expr === "string") {
    if (!(expr in env)) throw new AuditError(`Unexpected free symbol ${expr}`);
    return BigInt(env[expr]) & mask;
  }
  if (Array.isArray(expr) && expr.length > 0) {
    const op = expr[0];
    if (op === "add" && expr.length === 3) return (evalWord32RulePatJs(expr[1], env) + evalWord32RulePatJs(expr[2], env)) & mask;
    if (op === "sub" && expr.length === 3) return (evalWord32RulePatJs(expr[1], env) - evalWord32RulePatJs(expr[2], env)) & mask;
    if (op === "mul" && expr.length === 3) return (evalWord32RulePatJs(expr[1], env) * evalWord32RulePatJs(expr[2], env)) & mask;
    if (op === "xor" && expr.length === 3) return evalWord32RulePatJs(expr[1], env) ^ evalWord32RulePatJs(expr[2], env);
    if (op === "and" && expr.length === 3) return evalWord32RulePatJs(expr[1], env) & evalWord32RulePatJs(expr[2], env);
    if (op === "shl1" && expr.length === 2) return (evalWord32RulePatJs(expr[1], env) << 1n) & mask;
  }
  throw new AuditError("Unsupported word32 rule pattern node");
}

function auditRuleSoundnessJs(rule) {
  const vars = new Set();
  collectPatVarsJs(rule.lhs, vars);
  collectPatVarsJs(rule.rhs, vars);
  const varList = Array.from(vars).sort();
  if (varList.length > 3) throw new AuditError("Admitted rewrite rule exceeds 3 variables");
  const samples = [0n, 1n, 2n, 7n, 0xffffn, 0x8000_0000n, 0xdead_beefn, 0xffff_ffffn];
  const checkRec = (idx, env) => {
    if (idx === varList.length) {
      if (evalWord32RulePatJs(rule.lhs, env) !== evalWord32RulePatJs(rule.rhs, env)) {
        throw new AuditError(`Unsound admitted rewrite rule ${rule.rule_id}`);
      }
      return;
    }
    for (const s of samples) {
      env[varList[idx]] = s;
      checkRec(idx + 1, env);
    }
  };
  checkRec(0, {});
}

function deepEqualJson(a, b) {
  return canonicalJson(a) === canonicalJson(b);
}

function matchPatJs(pat, expr, bindings) {
  if (typeof pat === "string" && pat.startsWith("?")) {
    if (pat in bindings) return deepEqualJson(bindings[pat], expr);
    bindings[pat] = expr;
    return true;
  }
  if (pat === null || expr === null) return pat === expr;
  if (Array.isArray(pat) !== Array.isArray(expr)) return false;
  if (typeof pat !== typeof expr) return false;
  if (Array.isArray(pat)) {
    if (pat.length !== expr.length) return false;
    return pat.every((p, i) => matchPatJs(p, expr[i], bindings));
  }
  return pat === expr;
}

function instPatJs(pat, bindings) {
  if (typeof pat === "string" && pat.startsWith("?")) {
    if (!(pat in bindings)) throw new AuditError(`Unbound RHS pattern variable ${pat}`);
    return bindings[pat];
  }
  if (Array.isArray(pat)) return pat.map((p) => instPatJs(p, bindings));
  return pat;
}

function replaceAtPathJs(expr, pathArr, newSub) {
  if (pathArr.length === 0) return [expr, newSub];
  if (!Array.isArray(expr) || pathArr[0] < 0 || pathArr[0] >= expr.length) {
    throw new AuditError("Invalid AST path in rewrite step");
  }
  const idx = pathArr[0];
  const [oldSub, child] = replaceAtPathJs(expr[idx], pathArr.slice(1), newSub);
  const out = [...expr];
  out[idx] = child;
  return [oldSub, out];
}

export function auditRewriteProof(bundle) {
  if (bundle.schema !== "vl.rewrite-proof.v1") throw new AuditError("Invalid rewrite proof schema");
  const rules = new Map();
  for (const r of bundle.admitted_rules) {
    const rid = String(r.rule_id);
    if (rules.has(rid)) throw new AuditError(`Duplicate rule_id ${rid}`);
    auditRuleSoundnessJs(r);
    rules.set(rid, r);
  }
  let cur = bundle.source_expr;
  const steps = bundle.steps;
  for (let idx = 0; idx < steps.length; idx++) {
    const st = steps[idx];
    const rid = String(st.rule_id);
    if (!rules.has(rid)) throw new AuditError(`Unadmitted rule ${rid}`);
    const rule = rules.get(rid);
    const dir = String(st.direction ?? "ltr");
    if (dir !== "ltr" && dir !== "rtl") throw new AuditError(`Invalid direction ${dir}`);
    const lhsPat = dir === "ltr" ? rule.lhs : rule.rhs;
    const rhsPat = dir === "ltr" ? rule.rhs : rule.lhs;
    const pArr = st.path.map(Number);
    const [oldSub] = replaceAtPathJs(cur, pArr, null);
    const bindings = {};
    if (!matchPatJs(lhsPat, oldSub, bindings)) throw new AuditError(`Pattern match failed at step ${idx}`);
    const newSub = instPatJs(rhsPat, bindings);
    const [, nextExpr] = replaceAtPathJs(cur, pArr, newSub);
    if (!deepEqualJson(nextExpr, st.after_expr)) throw new AuditError(`after_expr mismatch at step ${idx}`);
    cur = nextExpr;
  }
  if (!deepEqualJson(cur, bundle.target_expr)) throw new AuditError("target_expr mismatch");
  const expDg = domainDigest("vl.rewrite-proof.v1", {
    admitted_rules: bundle.admitted_rules,
    source_expr: bundle.source_expr,
    steps,
    target_expr: bundle.target_expr,
  });
  if (bundle.proof_digest !== expDg) throw new AuditError("proof_digest mismatch");
  return { proof_digest: expDg, status: "PASS", steps_verified: steps.length };
}

function gcdBig(a, b) {
  let x = a < 0n ? -a : a;
  let y = b < 0n ? -b : b;
  while (y !== 0n) {
    const t = x % y;
    x = y;
    y = t;
  }
  return x;
}

function normRat(n, d) {
  if (d === 0n) throw new AuditError("Zero denominator");
  if (d < 0n) {
    n = -n;
    d = -d;
  }
  const g = gcdBig(n, d);
  return [n / g, d / g];
}

function parseRatJs(tok) {
  if (typeof tok === "number" && Number.isInteger(tok)) return [BigInt(tok), 1n];
  if (typeof tok !== "string" || !/^(?:0|-?[1-9][0-9]*)(?:\/[1-9][0-9]*)?$/.test(tok)) {
    throw new AuditError(`Invalid rational token ${tok}`);
  }
  const parts = tok.split("/");
  const n = BigInt(parts[0]);
  const d = parts.length === 2 ? BigInt(parts[1]) : 1n;
  const [rn, rd] = normRat(n, d);
  const canon = rd === 1n ? rn.toString() : `${rn}/${rd}`;
  if (canon !== tok) throw new AuditError(`Unreduced rational token ${tok}`);
  return [rn, rd];
}

const ratAdd = (a, b) => normRat(a[0] * b[1] + b[0] * a[1], a[1] * b[1]);
const ratSub = (a, b) => normRat(a[0] * b[1] - b[0] * a[1], a[1] * b[1]);
const ratMul = (a, b) => normRat(a[0] * b[0], a[1] * b[1]);
const ratDiv = (a, b) => normRat(a[0] * b[1], a[1] * b[0]);
const ratCmp = (a, b) => {
  const diff = a[0] * b[1] - b[0] * a[1];
  return diff < 0n ? -1 : diff > 0n ? 1 : 0;
};

function isPrimeJs(n) {
  if (!Number.isInteger(n) || n < 2) return false;
  if (n === 2 || n === 3) return true;
  if (n % 2 === 0) return false;
  for (let d = 3; d * d <= n; d += 2) if (n % d === 0) return false;
  return true;
}

function modInvBig(a, p) {
  let t = 0n, newT = 1n;
  let r = p, newR = ((a % p) + p) % p;
  while (newR !== 0n) {
    const q = r / newR;
    [t, newT] = [newT, t - q * newT];
    [r, newR] = [newR, r - q * newR];
  }
  if (r > 1n) throw new AuditError("Non-invertible denominator mod p");
  return t < 0n ? t + p : t;
}

function ratModP(rat, pBig) {
  if (rat[1] % pBig === 0n) throw new AuditError("Denominator divisible by modulus p");
  const num = ((rat[0] % pBig) + pBig) % pBig;
  return (num * modInvBig(rat[1], pBig)) % pBig;
}

export function auditSheafBundle(bundle) {
  if (bundle.schema !== "vl.sheaf-bundle.v1") throw new AuditError("Invalid sheaf bundle schema");
  const body = {};
  for (const [k, v] of Object.entries(bundle)) if (k !== "bundle_digest") body[k] = v;
  if (bundle.bundle_digest !== domainDigest("vl.sheaf-bundle.v1", body)) {
    throw new AuditError("Sheaf bundle_digest mismatch");
  }
  const n0 = Number(bundle.n0_dim);
  const n1 = Number(bundle.n1_dim);
  if (!Number.isInteger(n0) || n0 <= 0 || !Number.isInteger(n1) || n1 < 0) throw new AuditError("Invalid sheaf dims");
  let pBig = null;
  if (bundle.modulus !== null && bundle.modulus !== undefined) {
    if (!isPrimeJs(bundle.modulus)) throw new AuditError("Sheaf modulus must be prime >= 2");
    pBig = BigInt(bundle.modulus);
  }
  const cVec = bundle.cochain_c.map(parseRatJs);
  if (cVec.length !== n1) throw new AuditError("cochain_c length mismatch");
  const entries = bundle.delta0.map(([r, c, v]) => {
    const ri = Number(r), ci = Number(c);
    if (ri < 0 || ri >= n1 || ci < 0 || ci >= n0) throw new AuditError("delta0 out of bounds");
    return [ri, ci, parseRatJs(v)];
  });
  if (typeof bundle.consistent !== "boolean") throw new AuditError("Sheaf consistent must be a boolean");
  if (bundle.consistent) {
    const sec = bundle.global_section.map(parseRatJs);
    if (sec.length !== n0) throw new AuditError("global_section length mismatch");
    if (pBig !== null) {
      const secP = sec.map((x) => ratModP(x, pBig));
      const cP = cVec.map((x) => ratModP(x, pBig));
      const lhs = new Array(n1).fill(0n);
      for (const [ri, ci, v] of entries) lhs[ri] = (lhs[ri] + ratModP(v, pBig) * secP[ci]) % pBig;
      for (let ri = 0; ri < n1; ri++) if (lhs[ri] !== cP[ri]) throw new AuditError("Sheaf section fails mod p");
    } else {
      const lhs = Array.from({ length: n1 }, () => [0n, 1n]);
      for (const [ri, ci, v] of entries) lhs[ri] = ratAdd(lhs[ri], ratMul(v, sec[ci]));
      for (let ri = 0; ri < n1; ri++) if (ratCmp(lhs[ri], cVec[ri]) !== 0) throw new AuditError("Sheaf section fails over Q");
    }
    return { consistent: true, status: "PASS" };
  }
  const wy = bundle.obstruction_witness_y.map(parseRatJs);
  if (wy.length !== n1) throw new AuditError("obstruction_witness_y length mismatch");
  if (pBig !== null) {
    const yP = wy.map((x) => ratModP(x, pBig));
    const cP = cVec.map((x) => ratModP(x, pBig));
    const dtY = new Array(n0).fill(0n);
    for (const [ri, ci, v] of entries) dtY[ci] = (dtY[ci] + ratModP(v, pBig) * yP[ri]) % pBig;
    let dot = 0n;
    for (let i = 0; i < n1; i++) dot = (dot + yP[i] * cP[i]) % pBig;
    if (dtY.some((v) => v !== 0n) || dot === 0n) throw new AuditError("Fredholm witness fails mod p");
    return { consistent: false, status: "PASS", support_size: yP.filter((v) => v !== 0n).length };
  }
  const dtY = Array.from({ length: n0 }, () => [0n, 1n]);
  for (const [ri, ci, v] of entries) dtY[ci] = ratAdd(dtY[ci], ratMul(v, wy[ri]));
  let dot = [0n, 1n];
  for (let i = 0; i < n1; i++) dot = ratAdd(dot, ratMul(wy[i], cVec[i]));
  if (dtY.some((v) => v[0] !== 0n) || dot[0] === 0n) throw new AuditError("Fredholm witness fails over Q");
  return { consistent: false, status: "PASS", support_size: wy.filter((v) => v[0] !== 0n).length };
}

export function auditSncCapsule(capsule) {
  if (capsule.schema !== "vl.snc-capsule.v1") throw new AuditError("Invalid SNC capsule schema");
  const atlas = capsule.semantic_atlas;
  if (!Array.isArray(atlas) || atlas.length === 0) throw new AuditError("Empty atlas");
  const w1 = capsule.hidden_weights.map((r) => r.map(parseRatJs));
  const b1 = capsule.hidden_biases.map(parseRatJs);
  const w2 = capsule.output_weights.map((r) => r.map(parseRatJs));
  const b2 = capsule.output_biases.map(parseRatJs);
  const nHid = b1.length;
  const nOut = b2.length;
  if (w1.length !== nHid || w1.some((r) => r.length !== 1)) throw new AuditError("Invalid hidden layer");
  if (w2.length !== nOut || w2.some((r) => r.length !== nHid)) throw new AuditError("Invalid output layer");

  const hingeMap = new Map();
  const addHinge = (q) => hingeMap.set(`${q[0]}/${q[1]}`, q);
  for (let j = 0; j < nHid; j++) {
    if (w1[j][0][0] !== 0n) addHinge(ratDiv([-b1[j][0], b1[j][1]], w1[j][0]));
  }
  let prevRight = null;
  for (let idx = 0; idx < atlas.length; idx++) {
    const lTok = String(atlas[idx].left);
    const rTok = String(atlas[idx].right);
    const lo = lTok === "-inf" ? null : parseRatJs(lTok);
    const hi = rTok === "+inf" ? null : parseRatJs(rTok);
    if ((lo === null) !== (idx === 0) || (hi === null) !== (idx === atlas.length - 1)) {
      throw new AuditError("Atlas must span (-inf, +inf)");
    }
    if (lo !== null && hi !== null && ratCmp(lo, hi) >= 0) throw new AuditError("Inverted atlas cell");
    if (idx > 0 && ratCmp(lo, prevRight) !== 0) throw new AuditError("Gap/overlap in atlas");
    if (lo !== null) addHinge(lo);
    prevRight = hi;
  }
  const pts = Array.from(hingeMap.values()).sort(ratCmp);
  const testSamples = [];
  if (pts.length === 0) testSamples.push([0n, 1n]);
  else {
    testSamples.push(ratSub(pts[0], [1n, 1n]));
    for (let i = 0; i < pts.length - 1; i++) testSamples.push(ratDiv(ratAdd(pts[i], pts[i + 1]), [2n, 1n]));
    testSamples.push(ratAdd(pts[pts.length - 1], [1n, 1n]));
  }
  const findAff = (x) => {
    for (const cell of atlas) {
      const lo = String(cell.left) === "-inf" ? null : parseRatJs(String(cell.left));
      const hi = String(cell.right) === "+inf" ? null : parseRatJs(String(cell.right));
      if ((lo === null || ratCmp(x, lo) >= 0) && (hi === null || ratCmp(x, hi) <= 0)) {
        return cell.affines.map((p) => [parseRatJs(p[0]), parseRatJs(p[1])]);
      }
    }
    throw new AuditError("Uncovered sample");
  };
  for (const sx of testSamples) {
    const active = Array.from({ length: nHid }, (_, j) => ratCmp(ratAdd(ratMul(w1[j][0], sx), b1[j]), [0n, 1n]) > 0);
    const expAff = findAff(sx);
    if (expAff.length !== nOut) throw new AuditError("Arity mismatch");
    for (let ch = 0; ch < nOut; ch++) {
      let slope = [0n, 1n];
      let off = b2[ch];
      for (let j = 0; j < nHid; j++) {
        if (active[j]) {
          slope = ratAdd(slope, ratMul(w2[ch][j], w1[j][0]));
          off = ratAdd(off, ratMul(w2[ch][j], b1[j]));
        }
      }
      if (ratCmp(slope, expAff[ch][0]) !== 0 || ratCmp(off, expAff[ch][1]) !== 0) {
        throw new AuditError("Capsule affine mismatch");
      }
    }
  }
  for (let idx = 1; idx < atlas.length; idx++) {
    const bp = parseRatJs(String(atlas[idx].left));
    const lAff = atlas[idx - 1].affines.map((p) => [parseRatJs(p[0]), parseRatJs(p[1])]);
    const rAff = atlas[idx].affines.map((p) => [parseRatJs(p[0]), parseRatJs(p[1])]);
    for (let ch = 0; ch < nOut; ch++) {
      const lv = ratAdd(ratMul(lAff[ch][0], bp), lAff[ch][1]);
      const rv = ratAdd(ratMul(rAff[ch][0], bp), rAff[ch][1]);
      if (ratCmp(lv, rv) !== 0) throw new AuditError("Discontinuous atlas");
    }
  }
  const expDg = domainDigest("vl.snc-capsule.v1", {
    hidden_biases: capsule.hidden_biases,
    hidden_weights: capsule.hidden_weights,
    output_biases: capsule.output_biases,
    output_weights: capsule.output_weights,
    semantic_atlas: capsule.semantic_atlas,
  });
  if (capsule.capsule_digest !== expDg) throw new AuditError("capsule_digest mismatch");
  return { capsule_digest: expDg, elementary_cells_verified: testSamples.length, status: "PASS" };
}

export function auditViConsensusBundle(bundle, validatorPublicKeys = null) {
  if (bundle.schema !== "vl.vi-consensus.v1") throw new AuditError("Invalid VI consensus schema");
  if (bundle.decision === "REFUSED_NO_QUORUM") {
    throw new AuditError("Refused consensus round (REFUSED_NO_QUORUM) is not a certified consensus bundle");
  }
  const body = {};
  for (const [k, v] of Object.entries(bundle)) if (k !== "bundle_digest") body[k] = v;
  const expDg = domainDigest("vl.vi-consensus.v1", body);
  if (bundle.bundle_digest !== expDg) throw new AuditError("VI consensus bundle_digest mismatch");

  if (!Array.isArray(bundle.active_agents) || !Array.isArray(bundle.honest_agents) || !Array.isArray(bundle.quarantined_agents)) {
    throw new AuditError("Agent lists must be JSON arrays");
  }
  for (const arr of [bundle.active_agents, bundle.honest_agents, bundle.quarantined_agents]) {
    if (arr.some((x) => typeof x !== "string")) throw new AuditError("Agent IDs must be strings");
  }
  const active = [...bundle.active_agents];
  const honest = [...bundle.honest_agents];
  const quarantined = [...bundle.quarantined_agents];
  if (active.includes("__consensus_ref__")) throw new AuditError("Reserved agent_id '__consensus_ref__' forbidden");
  const isStrictlySortedUnique = (arr) => {
    for (let i = 1; i < arr.length; i++) {
      if (compareCodePoints(arr[i - 1], arr[i]) >= 0) return false;
    }
    return true;
  };
  if (!isStrictlySortedUnique(active)) throw new AuditError("active_agents must be strictly sorted and unique");
  if (!isStrictlySortedUnique(honest)) throw new AuditError("honest_agents must be strictly sorted and unique");
  if (!isStrictlySortedUnique(quarantined)) throw new AuditError("quarantined_agents must be strictly sorted and unique");
  if (active.length < 2 || honest.length * 2 <= active.length) {
    throw new AuditError("VI consensus lacks strict majority (2q > N) of honest agents");
  }
  const honestSet = new Set(honest);
  const quarSet = new Set(quarantined);
  for (const h of honestSet) if (quarSet.has(h)) throw new AuditError("Honest/quarantined overlap");
  const unionSorted = Array.from(new Set([...honest, ...quarantined])).sort(compareCodePoints);
  if (JSON.stringify(unionSorted) !== JSON.stringify(active)) {
    throw new AuditError("Honest and quarantined do not partition active_agents");
  }

  const pks = bundle.agent_public_keys;
  if (!pks || typeof pks !== "object" || Array.isArray(pks)) throw new AuditError("agent_public_keys must be an object");
  const pkKeysSorted = Object.keys(pks).sort(compareCodePoints);
  if (JSON.stringify(pkKeysSorted) !== JSON.stringify(active)) {
    throw new AuditError("agent_public_keys must exactly match active_agents");
  }

  const claims = bundle.claims;
  if (!Array.isArray(claims) || claims.length !== active.length) {
    throw new AuditError("Claims count mismatch");
  }
  const seen = new Set();
  const claimValKeys = new Map();
  for (const cl of claims) {
    if (!cl || typeof cl !== "object" || cl.schema !== "vl.vi-claim.v1") {
      throw new AuditError("Invalid embedded VI claim schema");
    }
    const aid = cl.agent_id;
    if (typeof aid !== "string" || !(aid in pks) || seen.has(aid)) throw new AuditError(`Unknown/dup agent ${aid}`);
    seen.add(aid);
    if (cl.topic !== bundle.topic) throw new AuditError("Claim topic mismatch");
    const clBody = {
      agent_id: aid,
      claim_id: String(cl.claim_id),
      epistemic_status: String(cl.epistemic_status),
      ground_fingerprint: String(cl.ground_fingerprint ?? ""),
      page_refs: (cl.page_refs ?? []).map(String),
      parent_claim_digests: (cl.parent_claim_digests ?? []).map(String),
      receipt_digest: String(cl.receipt_digest ?? ""),
      schema: "vl.vi-claim.v1",
      topic: String(cl.topic),
      value: cl.value,
    };
    const expClDg = domainDigest("vl.vi-claim.v1", clBody);
    if (cl.claim_digest !== expClDg) throw new AuditError(`Tampered claim_digest for ${aid}`);
    if (String(cl.public_key_hex) !== String(pks[aid])) throw new AuditError(`Public key mismatch for ${aid}`);
    const sigMsg = Buffer.from(
      canonicalJson({ agent_id: aid, claim_digest: expClDg, domain: "vl.vi-claim-sig.v1" }),
      "utf8"
    );
    if (!verifyEd25519Hex(String(pks[aid]), sigMsg, String(cl.signature_hex))) {
      throw new AuditError(`Invalid Ed25519 claim signature for ${aid}`);
    }
    claimValKeys.set(aid, domainDigest("vl.vi-val.v1", cl.value));
  }
  if (seen.size !== active.length) throw new AuditError("Claims do not cover exact active_agents set");

  // Verify honest/quarantined sets match actual signed claim values against consensus_value
  const consensusValKey = domainDigest("vl.vi-val.v1", bundle.consensus_value);
  for (const aid of honest) {
    if (claimValKeys.get(aid) !== consensusValKey) {
      throw new AuditError(`Honest agent ${aid} signed claim disagrees with consensus_value`);
    }
  }
  for (const aid of quarantined) {
    if (claimValKeys.get(aid) === consensusValKey) {
      throw new AuditError(`Quarantined agent ${aid} actually agreed with consensus_value`);
    }
  }

  // Verify embedded CellularSheaf matches exact claim equivalence-class discrepancies over Q
  const sheafB = bundle.sheaf_bundle;
  const sheafRes = auditSheafBundle(sheafB);
  if (sheafB.modulus !== null && sheafB.modulus !== undefined) {
    throw new AuditError("VI consensus sheaf must be over exact Q (modulus=null)");
  }
  const expConsistent = quarantined.length === 0;
  if (Boolean(sheafRes.consistent) !== expConsistent) {
    throw new AuditError("Sheaf consistency disagrees with quarantined_agents emptiness");
  }
  const expDecision = expConsistent ? "CONSENSUS_CERTIFIED" : "CONSENSUS_CERTIFIED_WITH_QUARANTINE";
  if (bundle.decision !== expDecision) {
    throw new AuditError("VI consensus decision disagrees with sheaf consistency");
  }

  const uniqueValKeys = Array.from(new Set(claimValKeys.values())).sort(compareCodePoints);
  const keyToCode = new Map(uniqueValKeys.map((k, idx) => [k, idx]));
  const majCode = keyToCode.get(consensusValKey);
  const stalkOrder = ["__consensus_ref__", ...active].sort(compareCodePoints);
  const refCol = stalkOrder.indexOf("__consensus_ref__");
  if (Number(sheafB.n0_dim) !== stalkOrder.length || Number(sheafB.n1_dim) !== 2 * active.length) {
    throw new AuditError("Sheaf dimensions do not match active_agents graph");
  }
  const expDelta0 = [];
  const expC = [];
  for (let i = 0; i < active.length; i++) {
    const u = active[i];
    const uCol = stalkOrder.indexOf(u);
    const pairCols = [
      [refCol, "-1"],
      [uCol, "1"],
    ].sort((a, b) => a[0] - b[0]);
    for (const [colIdx, coeff] of pairCols) expDelta0.push([2 * i, colIdx, coeff]);
    expC.push("0");
    for (const [colIdx, coeff] of pairCols) expDelta0.push([2 * i + 1, colIdx, coeff]);
    expC.push(String(keyToCode.get(claimValKeys.get(u)) - majCode));
  }
  if (!deepEqualJson(sheafB.delta0, expDelta0) || !deepEqualJson(sheafB.cochain_c, expC)) {
    throw new AuditError("Embedded sheaf_bundle delta0/cochain_c does not encode verified VI claims");
  }

  const expManifestDg = domainDigest("vl.vi-consensus-manifest.v1", {
    active_agents: active,
    consensus_value: bundle.consensus_value,
    honest_agents: honest,
    prev_state_digest: String(bundle.prev_state_digest),
    quarantined_agents: quarantined,
    sheaf_consistent: expConsistent,
    topic: String(bundle.topic),
  });
  if (bundle.consensus_manifest_digest !== expManifestDg) {
    throw new AuditError("consensus_manifest_digest mismatch");
  }
  if (typeof bundle.cas_epoch !== "number" || !Number.isInteger(bundle.cas_epoch) || bundle.cas_epoch < 1) {
    throw new AuditError("cas_epoch must be a positive integer");
  }
  const qCert = bundle.quorum_certificate;
  if (!qCert?.membership || qCert.membership.signature_scheme !== "ed25519-rfc8032") {
    throw new AuditError("VI consensus quorum_certificate must use ed25519-rfc8032");
  }
  if (!Array.isArray(qCert.membership.member_ids) || qCert.membership.member_ids.length < 2) {
    throw new AuditError("VI consensus quorum_certificate requires >= 2 distinct Ed25519 validators");
  }
  const qRes = auditQuorumCertificate(
    qCert,
    validatorPublicKeys ? Object.keys(validatorPublicKeys) : null,
    validatorPublicKeys
  );
  if (qCert.proposal.state_manifest_digest !== expManifestDg) {
    throw new AuditError("Quorum state_manifest_digest does not bind consensus manifest");
  }
  if (qCert.proposal.predecessor_manifest_digest !== String(bundle.prev_state_digest)) {
    throw new AuditError("Quorum predecessor_manifest_digest mismatch");
  }
  if (Number(qCert.proposal.slot) !== bundle.cas_epoch) {
    throw new AuditError("Quorum proposal slot disagrees with cas_epoch");
  }
  return {
    agents_verified: claims.length,
    bundle_digest: expDg,
    quorum_votes_verified: qRes.votes_verified,
    sheaf_consistent: sheafRes.consistent,
    status: "PASS",
  };
}

export function auditPrecisionEnclosureBundle(bundle) {
  if (bundle.schema !== "vl.precision-enclosure.v1") throw new AuditError("Invalid precision enclosure schema");
  const body = {};
  for (const [k, v] of Object.entries(bundle)) if (k !== "bundle_digest") body[k] = v;
  const expDg = domainDigest("vl.precision-enclosure.v1", body);
  if (bundle.bundle_digest !== expDg) throw new AuditError("Precision enclosure bundle_digest mismatch");

  let eps = parseRatJs(bundle.initial_error_radius);
  if (ratCmp(eps, [0n, 1n]) < 0) throw new AuditError("Negative initial_error_radius");
  if (!Array.isArray(bundle.steps)) throw new AuditError("Precision enclosure steps must be an array");
  for (const st of bundle.steps) {
    const lip = parseRatJs(st.lipschitz_upper);
    const eta = parseRatJs(st.local_error_radius);
    if (ratCmp(lip, [0n, 1n]) < 0 || ratCmp(eta, [0n, 1n]) < 0) {
      throw new AuditError("Negative Lipschitz or local error");
    }
    eps = ratAdd(ratMul(lip, eps), eta);
  }
  const termEps = parseRatJs(bundle.terminal_error_radius);
  if (ratCmp(termEps, eps) < 0) throw new AuditError("terminal_error_radius under-approximates propagated bound");

  const obsGap = parseRatJs(bundle.observed_gap);
  const diffN = parseRatJs(bundle.rival_diff_norm_upper);
  const headP = parseRatJs(bundle.rival_head_perturbation_upper);
  if (ratCmp(obsGap, [0n, 1n]) < 0 || ratCmp(diffN, [0n, 1n]) < 0 || ratCmp(headP, [0n, 1n]) < 0) {
    throw new AuditError("Negative observed_gap, norm, or head perturbation");
  }
  const expMargin = ratSub(ratSub(obsGap, ratMul(diffN, termEps)), headP);
  const declMargin = parseRatJs(bundle.certified_lower_margin);
  if (ratCmp(declMargin, expMargin) !== 0) throw new AuditError("certified_lower_margin mismatch");
  const expInv = ratCmp(expMargin, [0n, 1n]) > 0;
  if (typeof bundle.certified_invariant !== "boolean") throw new AuditError("certified_invariant must be a boolean");
  if (bundle.certified_invariant !== expInv) throw new AuditError("certified_invariant mismatch");
  const expDec = expInv ? "CERTIFIED_TOP1_INVARIANT" : "AMBIGUOUS_MARGIN_ESCALATE";
  if (bundle.decision !== expDec) throw new AuditError("decision mismatch");
  return { bundle_digest: expDg, certified_invariant: expInv, decision: expDec, status: "PASS" };
}

function sl2MulMod(m1, m2, p) {
  return [
    [(m1[0][0] * m2[0][0] + m1[0][1] * m2[1][0]) % p, (m1[0][0] * m2[0][1] + m1[0][1] * m2[1][1]) % p],
    [(m1[1][0] * m2[0][0] + m1[1][1] * m2[1][0]) % p, (m1[1][0] * m2[0][1] + m1[1][1] * m2[1][1]) % p],
  ];
}

export function auditSymplecticRayBundle(bundle) {
  if (bundle.schema !== "vl.symplectic-ray.v1") throw new AuditError("Invalid symplectic ray schema");
  const body = {};
  for (const [k, v] of Object.entries(bundle)) if (k !== "receipt_digest") body[k] = v;
  const expDg = domainDigest("vl.symplectic-ray.v1", body);
  if (bundle.receipt_digest !== expDg) throw new AuditError("Symplectic receipt_digest mismatch");
  const pNum = bundle.field_modulus;
  if (typeof pNum !== "number" || !isPrimeJs(pNum) || pNum < 3) throw new AuditError("field_modulus must be odd prime");
  const p = BigInt(pNum);
  const rawSteps = bundle.steps_decimal;
  if (typeof rawSteps !== "string" || !/^(?:0|[1-9][0-9]{0,999})$/.test(rawSteps)) {
    throw new AuditError("Invalid canonical steps_decimal");
  }
  const steps = BigInt(rawSteps);
  if (!Array.isArray(bundle.pattern) || bundle.pattern.length === 0 || bundle.pattern.length > 256) {
    throw new AuditError("Invalid pattern");
  }
  if (bundle.pattern.some((x) => typeof x !== "number" || !Number.isInteger(x))) {
    throw new AuditError("Pattern entries must be integers");
  }
  const pattern = bundle.pattern.map((x) => ((BigInt(x) % p) + p) % p);

  const stepM = (a) => [
    [0n, p - 1n],
    [1n, ((-2n * a) % p + p) % p],
  ];
  const plen = BigInt(pattern.length);
  const q = steps / plen;
  const r = Number(steps % plen);
  const ident = [
    [1n, 0n],
    [0n, 1n],
  ];
  let cyc = ident;
  for (const a of pattern) cyc = sl2MulMod(stepM(a), cyc, p);
  let power = ident;
  let base = cyc;
  let e = q;
  while (e > 0n) {
    if ((e & 1n) === 1n) power = sl2MulMod(base, power, p);
    base = sl2MulMod(base, base, p);
    e >>= 1n;
  }
  for (let i = 0; i < r; i++) power = sl2MulMod(stepM(pattern[i]), power, p);

  const decl = bundle.matrix;
  if (
    BigInt(decl[0][0]) !== power[0][0] ||
    BigInt(decl[0][1]) !== power[0][1] ||
    BigInt(decl[1][0]) !== power[1][0] ||
    BigInt(decl[1][1]) !== power[1][1]
  ) {
    throw new AuditError("SL(2, F_p) matrix mismatch");
  }
  const det = ((power[0][0] * power[1][1] - power[0][1] * power[1][0]) % p + p) % p;
  if (det !== 1n) throw new AuditError("Matrix determinant !== 1 mod p");

  if (typeof bundle.source !== "number" || !Number.isInteger(bundle.source)) {
    throw new AuditError("Symplectic source must be an integer");
  }
  const src = ((BigInt(bundle.source) % p) + p) % p;
  const ray = bundle.ray;
  if (power[0][1] === 0n) {
    const expSite = Number((power[0][0] * src) % p);
    if (ray.kind !== "delta" || Number(ray.site) !== expSite || ray.a !== null || ray.b !== null || Number(ray.p) !== pNum) {
      throw new AuditError("Delta symplectic ray mismatch");
    }
  } else {
    const invB = modInvBig(power[0][1], p);
    const inv2 = modInvBig(2n, p);
    const expA = Number((power[1][1] * invB * inv2) % p);
    const expB = Number((((-src * invB) % p) + p) % p);
    if (ray.kind !== "flat" || Number(ray.a) !== expA || Number(ray.b) !== expB || ray.site !== null || Number(ray.p) !== pNum) {
      throw new AuditError("Flat symplectic ray mismatch");
    }
  }
  return { field_modulus: pNum, ray_kind: ray.kind, receipt_digest: expDg, status: "PASS" };
}

function requireSha256HexJs(val, label) {
  if (typeof val !== "string" || !SHA256_HEX_RE.test(val)) {
    throw new AuditError(`${label} must be a 64-char lowercase hex digest`);
  }
  return val;
}

function hasExactKeysJs(obj, expectedKeys) {
  if (!obj || typeof obj !== "object" || Array.isArray(obj)) return false;
  const ks = Object.keys(obj);
  if (ks.length !== expectedKeys.length) return false;
  const set = new Set(expectedKeys);
  return ks.every((k) => set.has(k));
}

export function auditLiftReceipt(bundle) {
  const expectedKeys = [
    "input_digest",
    "intention_id",
    "lifted",
    "model_id",
    "output_digest",
    "receipt_digest",
    "refusal_reason",
    "schema",
    "teacher_called",
    "tier_name",
    "tier_used",
  ];
  if (!hasExactKeysJs(bundle, expectedKeys)) throw new AuditError("Lift receipt missing or unexpected fields");
  if (bundle.schema !== "vl.lift-receipt.v1") throw new AuditError("Invalid lift receipt schema");
  if (typeof bundle.model_id !== "string" || !bundle.model_id.trim()) {
    throw new AuditError("Lift receipt model_id must be non-empty string");
  }
  if (typeof bundle.intention_id !== "string" || !bundle.intention_id.trim()) {
    throw new AuditError("Lift receipt intention_id must be non-empty string");
  }
  requireSha256HexJs(bundle.input_digest, "input_digest");
  requireSha256HexJs(bundle.output_digest, "output_digest");
  const declDg = requireSha256HexJs(bundle.receipt_digest, "receipt_digest");

  const tierUsed = bundle.tier_used;
  if (typeof tierUsed !== "number" || !Number.isInteger(tierUsed) || !LIFT_TIERS.has(tierUsed)) {
    throw new AuditError(`Invalid tier_used: ${tierUsed}`);
  }
  if (typeof bundle.tier_name !== "string" || bundle.tier_name !== LIFT_TIERS.get(tierUsed)) {
    throw new AuditError(`tier_name ${bundle.tier_name} disagrees with tier_used ${tierUsed}`);
  }
  if (typeof bundle.lifted !== "boolean" || typeof bundle.teacher_called !== "boolean") {
    throw new AuditError("lifted and teacher_called must be booleans");
  }
  if (tierUsed < 4) {
    if (!bundle.lifted || bundle.teacher_called || bundle.refusal_reason !== null) {
      throw new AuditError("Tiers 0..3 receipt must have lifted=true, teacher_called=false, refusal_reason=null");
    }
  } else {
    if (
      bundle.lifted ||
      !bundle.teacher_called ||
      typeof bundle.refusal_reason !== "string" ||
      !bundle.refusal_reason.trim()
    ) {
      throw new AuditError("Tier 4 receipt must have lifted=false, teacher_called=true, non-empty refusal_reason");
    }
  }
  const body = {};
  for (const [k, v] of Object.entries(bundle)) if (k !== "receipt_digest") body[k] = v;
  const expDg = domainDigest("vl.lift-receipt.v1", body);
  if (declDg !== expDg) throw new AuditError("Lift receipt receipt_digest mismatch");
  return { lifted: bundle.lifted, receipt_digest: expDg, status: "PASS", tier_used: tierUsed };
}

export function auditModelStateSnapshotV2(bundle) {
  const expectedKeys = [
    "input_prefix_digest",
    "model_ground_digest",
    "parent_snapshot_digest",
    "position",
    "realizer_id",
    "runtime_cursor",
    "schema",
    "sequence_id",
    "snapshot_digest",
    "state_kind",
    "tensors",
  ];
  if (!hasExactKeysJs(bundle, expectedKeys)) throw new AuditError("ModelStateSnapshotV2 missing or unexpected fields");
  if (bundle.schema !== "vl.model-state-snapshot.v2") throw new AuditError("Invalid ModelStateSnapshotV2 schema");
  const modelGroundDg = requireSha256HexJs(bundle.model_ground_digest, "model_ground_digest");
  const inputPrefixDg = requireSha256HexJs(bundle.input_prefix_digest, "input_prefix_digest");
  const declDg = requireSha256HexJs(bundle.snapshot_digest, "snapshot_digest");

  if (typeof bundle.sequence_id !== "string" || !bundle.sequence_id.trim()) {
    throw new AuditError("ModelStateSnapshotV2 sequence_id must be non-empty string");
  }
  if (typeof bundle.realizer_id !== "string" || !bundle.realizer_id.trim()) {
    throw new AuditError("ModelStateSnapshotV2 realizer_id must be non-empty string");
  }
  if (typeof bundle.state_kind !== "string" || !STATE_KINDS.has(bundle.state_kind)) {
    throw new AuditError(`Unsupported state_kind ${bundle.state_kind}`);
  }
  const pos = bundle.position;
  if (typeof pos !== "number" || !Number.isInteger(pos) || !Number.isSafeInteger(pos) || pos < 0) {
    throw new AuditError("ModelStateSnapshotV2 position must be a non-negative integer");
  }
  const parentDg = bundle.parent_snapshot_digest;
  if (pos === 0) {
    if (parentDg !== null) throw new AuditError("Genesis snapshot (position=0) must have parent_snapshot_digest=null");
  } else {
    requireSha256HexJs(parentDg, "parent_snapshot_digest");
  }
  if (!bundle.runtime_cursor || typeof bundle.runtime_cursor !== "object" || Array.isArray(bundle.runtime_cursor)) {
    throw new AuditError("runtime_cursor must be a JSON object");
  }
  if (!Array.isArray(bundle.tensors)) throw new AuditError("tensors must be a JSON array");

  const tensorKeys = ["byte_length", "content_sha256", "dtype", "name", "page_digests", "shape"];
  const seenNames = new Set();
  for (const t of bundle.tensors) {
    if (!hasExactKeysJs(t, tensorKeys)) throw new AuditError("Malformed tensor entry in ModelStateSnapshotV2");
    if (typeof t.name !== "string" || !t.name.trim()) throw new AuditError("Tensor name must be non-empty string");
    if (seenNames.has(t.name)) throw new AuditError(`Duplicate tensor name ${t.name}`);
    seenNames.add(t.name);

    if (typeof t.dtype !== "string" || !STATE_DTYPE_BITS.has(t.dtype)) {
      throw new AuditError(`Unsupported state tensor dtype ${t.dtype}`);
    }
    if (!Array.isArray(t.shape)) throw new AuditError("Tensor shape must be array");
    let totalBits = BigInt(STATE_DTYPE_BITS.get(t.dtype));
    for (const d of t.shape) {
      if (typeof d !== "number" || !Number.isInteger(d) || !Number.isSafeInteger(d) || d < 0) {
        throw new AuditError(`Invalid shape dim ${d} for tensor ${t.name}`);
      }
      totalBits *= BigInt(d);
    }
    if (
      typeof t.byte_length !== "number" ||
      !Number.isInteger(t.byte_length) ||
      !Number.isSafeInteger(t.byte_length) ||
      t.byte_length < 0
    ) {
      throw new AuditError(`Invalid byte_length for tensor ${t.name}`);
    }
    if (totalBits % 8n !== 0n || totalBits / 8n !== BigInt(t.byte_length)) {
      throw new AuditError(`Tensor ${t.name} byte_length mismatches dtype/shape`);
    }
    requireSha256HexJs(t.content_sha256, `tensors[${t.name}].content_sha256`);
    const expPages = t.byte_length === 0 ? 1 : Math.floor((t.byte_length + STATE_PAGE_BYTES - 1) / STATE_PAGE_BYTES);
    if (!Array.isArray(t.page_digests) || t.page_digests.length !== expPages) {
      throw new AuditError(`Tensor ${t.name} page_digests length must equal ${expPages}`);
    }
    for (const pDg of t.page_digests) requireSha256HexJs(pDg, `tensors[${t.name}].page_digests[]`);
  }

  const sortedTensors = [...bundle.tensors].sort((a, b) => compareCodePoints(a.name, b.name));
  const payloadDg = domainDigest("vl.model-state-payload.v2", { tensors: sortedTensors });
  const expDg = domainDigest("vl.model-state-snapshot.v2", {
    input_prefix_digest: inputPrefixDg,
    model_ground_digest: modelGroundDg,
    parent_snapshot_digest: parentDg,
    payload_digest: payloadDg,
    position: pos,
    realizer_id: bundle.realizer_id,
    runtime_cursor: bundle.runtime_cursor,
    sequence_id: bundle.sequence_id,
    state_kind: bundle.state_kind,
  });
  if (declDg !== expDg) throw new AuditError("ModelStateSnapshotV2 snapshot_digest mismatch");
  return {
    position: pos,
    snapshot_digest: expDg,
    state_kind: bundle.state_kind,
    status: "PASS",
    tensor_count: bundle.tensors.length,
  };
}

export function auditProceduralModelGenome(bundle) {
  const reqKeys = [
    "architecture",
    "compression_ratio_den",
    "compression_ratio_num",
    "dense_bytes_total",
    "genome_digest",
    "max_rel_frob_error_den",
    "max_rel_frob_error_num",
    "model_id",
    "procedural_bytes_total",
    "schema",
    "seed_digest",
    "synthesis_mode",
    "tensors",
  ];
  if (!hasExactKeysJs(bundle, reqKeys)) throw new AuditError("Malformed vl.procedural-model-genome.v1 key set");
  if (bundle.schema !== "vl.procedural-model-genome.v1") {
    throw new AuditError(`Expected schema vl.procedural-model-genome.v1, got ${bundle.schema}`);
  }
  if (typeof bundle.model_id !== "string" || !bundle.model_id.trim()) {
    throw new AuditError("model_id must be a non-empty string");
  }
  const mode = bundle.synthesis_mode;
  if (mode !== "compiled_from_teacher" && mode !== "procedural_seed") {
    throw new AuditError(`Unsupported synthesis_mode ${mode}`);
  }
  if (mode === "procedural_seed") {
    requireSha256HexJs(bundle.seed_digest, "seed_digest");
  } else if (bundle.seed_digest !== null) {
    throw new AuditError("compiled_from_teacher genome must have seed_digest=null");
  }
  if (!bundle.architecture || typeof bundle.architecture !== "object" || Array.isArray(bundle.architecture)) {
    throw new AuditError("architecture must be a JSON object");
  }

  const reqInt = (v, field, lo = 0) => {
    if (typeof v !== "number" || !Number.isInteger(v) || !Number.isSafeInteger(v) || v < lo) {
      throw new AuditError(`Field ${field} must be integer >= ${lo}`);
    }
    return BigInt(v);
  };

  const declDense = reqInt(bundle.dense_bytes_total, "dense_bytes_total", 1);
  const declProc = reqInt(bundle.procedural_bytes_total, "procedural_bytes_total", 1);
  const compNum = reqInt(bundle.compression_ratio_num, "compression_ratio_num", 1);
  const compDen = reqInt(bundle.compression_ratio_den, "compression_ratio_den", 1);
  if (compNum !== declDense || compDen !== declProc) {
    throw new AuditError("compression_ratio_(num/den) must equal (dense_bytes_total, procedural_bytes_total)");
  }
  const declMaxNum = reqInt(bundle.max_rel_frob_error_num, "max_rel_frob_error_num", 0);
  const declMaxDen = reqInt(bundle.max_rel_frob_error_den, "max_rel_frob_error_den", 1);
  const declDg = requireSha256HexJs(bundle.genome_digest, "genome_digest");

  if (!Array.isArray(bundle.tensors) || bundle.tensors.length === 0) {
    throw new AuditError("tensors must be a non-empty array");
  }
  const tKeys = [
    "dense_bytes",
    "factor_digest",
    "frob_err_den",
    "frob_err_num",
    "has_diag",
    "kind",
    "name",
    "orbit_len",
    "procedural_bytes",
    "rank",
    "rel_frob_err_den",
    "rel_frob_err_num",
    "shape",
    "sparse_nnz",
  ];
  let prevName = null;
  let sumDense = 0n;
  let sumProc = 0n;
  let maxRelNum = 0n;
  let maxRelDen = 1n;

  for (let i = 0; i < bundle.tensors.length; i++) {
    const t = bundle.tensors[i];
    if (!hasExactKeysJs(t, tKeys)) throw new AuditError(`Malformed tensor record at index ${i}`);
    if (typeof t.name !== "string" || !t.name.trim()) throw new AuditError(`Invalid tensor name at index ${i}`);
    if (prevName !== null && compareCodePoints(prevName, t.name) >= 0) {
      throw new AuditError("tensors must be strictly sorted by unique name");
    }
    prevName = t.name;
    if (t.kind !== "structural_2d" && t.kind !== "dense_vector") {
      throw new AuditError(`Unsupported tensor kind ${t.kind} for ${t.name}`);
    }
    if (!Array.isArray(t.shape) || t.shape.length === 0) {
      throw new AuditError(`shape must be non-empty array for ${t.name}`);
    }
    let prod = 1n;
    const shapeBi = [];
    for (const d of t.shape) {
      const db = reqInt(d, `tensors[${t.name}].shape[]`, 1);
      shapeBi.push(db);
      prod *= db;
    }
    if (typeof t.has_diag !== "boolean") throw new AuditError(`has_diag must be boolean for ${t.name}`);
    const orbitLen = reqInt(t.orbit_len, `tensors[${t.name}].orbit_len`, 0);
    const rank = reqInt(t.rank, `tensors[${t.name}].rank`, 0);
    const sparseNnz = reqInt(t.sparse_nnz, `tensors[${t.name}].sparse_nnz`, 0);
    const tDense = reqInt(t.dense_bytes, `tensors[${t.name}].dense_bytes`, 1);
    const tProc = reqInt(t.procedural_bytes, `tensors[${t.name}].procedural_bytes`, 0);
    const fNum = reqInt(t.frob_err_num, `tensors[${t.name}].frob_err_num`, 0);
    reqInt(t.frob_err_den, `tensors[${t.name}].frob_err_den`, 1);
    const rNum = reqInt(t.rel_frob_err_num, `tensors[${t.name}].rel_frob_err_num`, 0);
    const rDen = reqInt(t.rel_frob_err_den, `tensors[${t.name}].rel_frob_err_den`, 1);
    requireSha256HexJs(t.factor_digest, `tensors[${t.name}].factor_digest`);

    if (tDense !== 4n * prod) throw new AuditError(`dense_bytes mismatch for ${t.name}`);
    if (t.kind === "structural_2d") {
      if (shapeBi.length !== 2) throw new AuditError(`structural_2d tensor ${t.name} must have 2D shape`);
      const [rows, cols] = shapeBi;
      const minDim = rows < cols ? rows : cols;
      if (rank > minDim || sparseNnz > rows * cols) {
        throw new AuditError(`Invalid rank/sparse_nnz bounds for ${t.name}`);
      }
      const expProc = (t.has_diag ? 4n * minDim : 0n) + 4n * orbitLen + 4n * rank * (rows + cols) + 12n * sparseNnz;
      if (tProc !== expProc) throw new AuditError(`procedural_bytes mismatch for ${t.name}`);
    } else {
      if (t.has_diag || orbitLen !== 0n || rank !== 0n || sparseNnz !== 0n || fNum !== 0n || rNum !== 0n) {
        throw new AuditError(`dense_vector tensor ${t.name} must have zero structural/error params`);
      }
      if (tProc !== tDense) throw new AuditError(`dense_vector procedural_bytes must equal dense_bytes for ${t.name}`);
    }
    if (mode === "procedural_seed" && (fNum !== 0n || rNum !== 0n)) {
      throw new AuditError(`procedural_seed genome tensor ${t.name} must have exact 0 error`);
    }
    if ((fNum === 0n) !== (rNum === 0n)) {
      throw new AuditError(
        `Inconsistent Frobenius error for ${t.name}: frob_err_num===0 iff rel_frob_err_num===0`
      );
    }
    if (rNum * maxRelDen > maxRelNum * rDen) {
      maxRelNum = rNum;
      maxRelDen = rDen;
    }
    sumDense += tDense;
    sumProc += tProc;
  }

  if (sumDense !== declDense || sumProc !== declProc) {
    throw new AuditError("Total dense/procedural byte sums do not match tensor records");
  }
  if (declMaxNum * maxRelDen !== maxRelNum * declMaxDen) {
    throw new AuditError("max_rel_frob_error exact rational does not equal max across tensors");
  }

  const body = { ...bundle };
  delete body.genome_digest;
  const expDg = domainDigest("vl.procedural-model-genome.v1", body);
  if (declDg !== expDg) throw new AuditError("ProceduralModelGenome genome_digest mismatch");
  const dNum = BigInt(declDense) * 10000n;
  const dDen = BigInt(declProc);
  let qRatio = dNum / dDen;
  const remRatio = dNum % dDen;
  const twiceRem = remRatio * 2n;
  if (twiceRem > dDen || (twiceRem === dDen && (qRatio & 1n) === 1n)) {
    qRatio += 1n;
  }
  return {
    compression_ratio: Number(qRatio) / 10000,
    genome_digest: expDg,
    model_id: bundle.model_id,
    status: "PASS",
    synthesis_mode: mode,
    tensor_count: bundle.tensors.length,
  };
}

const CAPSULE_ANCHOR_SCOPES = new Set([
  "COMPLETE",
  "PARTIAL_CAPTURE",
  "OBSERVED_RANGE",
  "VERIFIED_RANGE",
  "SYNTHETIC",
]);
const CAPSULE_STREAM_MODALITIES = new Set([
  "bytes",
  "text",
  "json",
  "html",
  "table",
  "http",
  "rv32_code",
]);
const CAPSULE_STREAM_ROUTES = new Set(["WARMUP", "ROUTINE", "INSPECT", "NOVEL"]);
const CAPSULE_JUMPABLE = new Set([
  "lcg_mod",
  "cubic_shear_u32",
  "affine_z32",
  "gf2_affine",
  "carleman_fp",
  "rv32_block_z32",
  "rv32_block_gf2",
]);
const CAPSULE_ALL = new Set([
  ...CAPSULE_JUMPABLE,
  "stream_observer",
  "external_window",
  "procedural_operator",
  "gtns_container",
  "vdnat_strand",
]);
const CAPSULE_VALID_SEAL_TAGS = new Set([
  "istar8_2i_u64",
  "sl2_z32_lane8",
  "arx_involution_u32x8",
  "vl_holonomy_envelope_v1",
]);
const CAPSULE_UINT_RE = /^(?:0|[1-9][0-9]{0,20})$/;
const U64_MAX_BIG = (1n << 64n) - 1n;

export function auditKeyStateCapsule(bundle) {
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
  if (!hasExactKeysJs(bundle, expectedKeys)) {
    throw new AuditError("KeyStateCapsule missing or unexpected top-level keys");
  }
  if (bundle.schema !== "vl.key-state-capsule.v1") {
    throw new AuditError("Invalid KeyStateCapsule schema");
  }
  if (typeof bundle.capsule_id !== "string" || !bundle.capsule_id.trim()) {
    throw new AuditError("KeyStateCapsule capsule_id must be non-empty string");
  }
  if (typeof bundle.intention_scope !== "string" || !bundle.intention_scope.trim()) {
    throw new AuditError("KeyStateCapsule intention_scope must be non-empty string");
  }
  const declDg = requireSha256HexJs(bundle.capsule_digest, "capsule_digest");
  if (bundle.parent_capsule_digest !== null) {
    requireSha256HexJs(bundle.parent_capsule_digest, "parent_capsule_digest");
  }

  const sub = bundle.substrate;
  const ep = bundle.epistemic_status;
  if (typeof sub !== "string" || !CAPSULE_ALL.has(sub)) {
    throw new AuditError(`Unsupported KeyStateCapsule substrate ${sub}`);
  }
  if (CAPSULE_JUMPABLE.has(sub)) {
    if (ep !== "certified_ground") {
      throw new AuditError(`Jumpable capsule substrate ${sub} requires certified_ground`);
    }
  } else if (ep !== "certified_ground" && ep !== "observed") {
    throw new AuditError(`Refused epistemic_status ${ep} on KeyStateCapsule`);
  }

  const reqInt = (val, label, lo = null, hi = null) => {
    if (typeof val !== "number" || !Number.isInteger(val) || !Number.isSafeInteger(val)) {
      throw new AuditError(`${label} must be a safe integer`);
    }
    if (lo !== null && val < lo) throw new AuditError(`${label} must be >= ${lo}`);
    if (hi !== null && val > hi) throw new AuditError(`${label} must be <= ${hi}`);
    return val;
  };
  const reqU64Dec = (val, label) => {
    if (typeof val !== "string" || !CAPSULE_UINT_RE.test(val)) {
      throw new AuditError(`${label} must be canonical non-negative decimal string`);
    }
    const bv = BigInt(val);
    if (bv < 0n || bv > U64_MAX_BIG) throw new AuditError(`${label} out of uint64 bounds`);
    return bv;
  };

  const ot = bundle.observable_time;
  if (!hasExactKeysJs(ot, ["clock_id", "origin", "stride", "tick"])) {
    throw new AuditError("Malformed observable_time coordinate frame");
  }
  if (typeof ot.clock_id !== "string" || !ot.clock_id.trim()) {
    throw new AuditError("observable_time.clock_id must be non-empty string");
  }
  const origin = reqInt(ot.origin, "observable_time.origin");
  const stride = reqInt(ot.stride, "observable_time.stride", 1);
  const tick = reqInt(ot.tick, "observable_time.tick");
  if ((BigInt(tick) - BigInt(origin)) % BigInt(stride) !== 0n) {
    throw new AuditError("observable_time tick violates (origin, stride) coordinate frame");
  }

  const lmb = bundle.local_memory_budget;
  if (!hasExactKeysJs(lmb, ["max_local_bytes", "resident_bytes"])) {
    throw new AuditError("Malformed local_memory_budget");
  }
  const maxB = reqInt(lmb.max_local_bytes, "local_memory_budget.max_local_bytes", 1);
  const resB = reqInt(lmb.resident_bytes, "local_memory_budget.resident_bytes", 0, maxB);

  if (!Array.isArray(bundle.external_anchors)) {
    throw new AuditError("external_anchors must be array");
  }
  for (let i = 0; i < bundle.external_anchors.length; i++) {
    const anc = bundle.external_anchors[i];
    if (!hasExactKeysJs(anc, ["length", "offset", "scope", "sha256", "space_id"])) {
      throw new AuditError(`Malformed external_anchors[${i}]`);
    }
    if (typeof anc.space_id !== "string" || !anc.space_id.trim()) {
      throw new AuditError(`Invalid space_id on external_anchors[${i}]`);
    }
    reqInt(anc.offset, `external_anchors[${i}].offset`, 0);
    reqInt(anc.length, `external_anchors[${i}].length`, 0);
    requireSha256HexJs(anc.sha256, `external_anchors[${i}].sha256`);
    if (typeof anc.scope !== "string" || !CAPSULE_ANCHOR_SCOPES.has(anc.scope)) {
      throw new AuditError(`Invalid scope on external_anchors[${i}]`);
    }
  }

  const st = bundle.state;
  const law = bundle.law;
  if (!st || typeof st !== "object" || Array.isArray(st) || !law || typeof law !== "object" || Array.isArray(law)) {
    throw new AuditError("KeyStateCapsule state and law must be objects");
  }

  if (sub === "lcg_mod") {
    if (!hasExactKeysJs(st, ["x_dec"]) || !hasExactKeysJs(law, ["a_dec", "c_dec", "modulus_dec"])) {
      throw new AuditError("Malformed lcg_mod capsule state/law");
    }
    reqU64Dec(law.a_dec, "law.a_dec");
    reqU64Dec(law.c_dec, "law.c_dec");
    const mod = reqU64Dec(law.modulus_dec, "law.modulus_dec");
    const x = reqU64Dec(st.x_dec, "state.x_dec");
    if (mod < 2n || x >= mod) throw new AuditError("lcg_mod requires modulus >= 2 and 0 <= x < modulus");
  } else if (sub === "cubic_shear_u32") {
    if (!hasExactKeysJs(st, ["x"]) || !hasExactKeysJs(law, ["k"])) {
      throw new AuditError("Malformed cubic_shear_u32 capsule state/law");
    }
    reqInt(st.x, "state.x", 0, 0xffffffff);
    const k = reqInt(law.k, "law.k", 0, 0xffffffff);
    if ((k & 0xffff) !== 0) throw new AuditError("cubic_shear_u32 requires 65536 | k");
  } else if (sub === "affine_z32" || sub === "rv32_block_z32") {
    const reqS = sub === "affine_z32" ? ["values"] : ["cnt_reg", "loop_pc", "reg_ids", "trips_remaining", "values"];
    if (!hasExactKeysJs(st, reqS) || !hasExactKeysJs(law, ["dim", "matrix"])) {
      throw new AuditError(`Malformed ${sub} capsule state/law`);
    }
    const dim = reqInt(law.dim, "law.dim", 1);
    if (!Array.isArray(st.values) || st.values.length !== dim) throw new AuditError("affine_z32 values length mismatch");
    for (const v of st.values) reqInt(v, "state.values[]", 0, 0xffffffff);
    if (!Array.isArray(law.matrix) || law.matrix.length !== dim) throw new AuditError("affine_z32 matrix rows mismatch");
    for (const row of law.matrix) {
      if (!Array.isArray(row) || row.length !== dim) throw new AuditError("affine_z32 matrix cols mismatch");
      for (const mv of row) reqInt(mv, "law.matrix[][]", 0, 0xffffffff);
    }
    if (sub === "rv32_block_z32") {
      if (dim < 2) throw new AuditError("rv32_block_z32 requires dim >= 2");
      reqInt(st.cnt_reg, "state.cnt_reg", 1, 31);
      reqInt(st.loop_pc, "state.loop_pc", 0, 0xffffffff);
      reqInt(st.trips_remaining, "state.trips_remaining", 0);
      if (!Array.isArray(st.reg_ids) || st.reg_ids.length !== dim - 1) throw new AuditError("rv32_block_z32 reg_ids mismatch");
      const seenR = new Set();
      for (const r of st.reg_ids) {
        const ir = reqInt(r, "state.reg_ids[]", 1, 31);
        if (seenR.has(ir)) throw new AuditError("rv32_block_z32 duplicate reg_id");
        seenR.add(ir);
      }
      if (st.values[dim - 1] !== 1) throw new AuditError("rv32_block_z32 homogeneous coordinate must be 1");
    }
  } else if (sub === "gf2_affine" || sub === "rv32_block_gf2") {
    const reqS = sub === "gf2_affine" ? ["words_dec"] : ["cnt_reg", "loop_pc", "reg_ids", "trips_remaining", "words_dec"];
    if (!hasExactKeysJs(st, reqS) || !hasExactKeysJs(law, ["a_cols_hex", "b_words_dec", "n_words"])) {
      throw new AuditError(`Malformed ${sub} capsule state/law`);
    }
    const nw = reqInt(law.n_words, "law.n_words", 1);
    if (!Array.isArray(st.words_dec) || st.words_dec.length !== nw || !Array.isArray(law.b_words_dec) || law.b_words_dec.length !== nw) {
      throw new AuditError("gf2_affine words length mismatch");
    }
    for (const w of st.words_dec) reqU64Dec(w, "state.words_dec[]");
    for (const w of law.b_words_dec) reqU64Dec(w, "law.b_words_dec[]");
    const expHex = 2 * 8 * 64 * nw * nw;
    if (typeof law.a_cols_hex !== "string" || law.a_cols_hex.length !== expHex || !/^[0-9a-f]+$/.test(law.a_cols_hex)) {
      throw new AuditError("gf2_affine a_cols_hex invalid");
    }
    if (sub === "rv32_block_gf2") {
      reqInt(st.cnt_reg, "state.cnt_reg", 1, 31);
      reqInt(st.loop_pc, "state.loop_pc", 0, 0xffffffff);
      reqInt(st.trips_remaining, "state.trips_remaining", 0);
      if (!Array.isArray(st.reg_ids) || st.reg_ids.length < 1 || st.reg_ids.length > 31) {
        throw new AuditError("rv32_block_gf2 reg_ids invalid");
      }
      if (st.reg_ids.length * 32 > 64 * nw) {
        throw new AuditError("rv32_block_gf2 reg_ids exceed 64 * n_words bits");
      }
      const seenRg = new Set();
      for (const r of st.reg_ids) {
        const ir = reqInt(r, "state.reg_ids[]", 1, 31);
        if (seenRg.has(ir)) throw new AuditError("rv32_block_gf2 duplicate reg_id");
        seenRg.add(ir);
      }
    }
  } else if (sub === "carleman_fp") {
    if (!hasExactKeysJs(st, ["values"]) || !hasExactKeysJs(law, ["dim", "matrix", "modulus_p"])) {
      throw new AuditError("Malformed carleman_fp capsule state/law");
    }
    const dim = reqInt(law.dim, "law.dim", 1);
    const modP = reqInt(law.modulus_p, "law.modulus_p", 2, 0x7fffffff);
    if (!isPrimeJs(modP)) throw new AuditError("carleman_fp law.modulus_p must be prime");
    if (!Array.isArray(st.values) || st.values.length !== dim) {
      throw new AuditError("carleman_fp values length mismatch");
    }
    for (const v of st.values) reqInt(v, "state.values[]", 0, modP - 1);
    if (!Array.isArray(law.matrix) || law.matrix.length !== dim) {
      throw new AuditError("carleman_fp matrix rows mismatch");
    }
    for (const row of law.matrix) {
      if (!Array.isArray(row) || row.length !== dim) {
        throw new AuditError("carleman_fp matrix cols mismatch");
      }
      for (const mv of row) reqInt(mv, "law.matrix[][]", 0, modP - 1);
    }
  } else if (sub === "stream_observer") {
    if (
      !hasExactKeysJs(st, ["byte_offset", "last_modality", "last_route", "sequence", "state_digest", "window_digest"]) ||
      !hasExactKeysJs(law, ["dimension", "inspect_count", "law_hits", "novel_count", "routine_count", "stream_id", "window_size"])
    ) {
      throw new AuditError("Malformed stream_observer capsule state/law");
    }
    reqInt(st.byte_offset, "state.byte_offset", 0);
    const seq = reqInt(st.sequence, "state.sequence", 0);
    if (typeof st.last_modality !== "string" || !CAPSULE_STREAM_MODALITIES.has(st.last_modality)) {
      throw new AuditError("Invalid stream_observer last_modality");
    }
    if (typeof st.last_route !== "string" || !CAPSULE_STREAM_ROUTES.has(st.last_route)) {
      throw new AuditError("Invalid stream_observer last_route");
    }
    requireSha256HexJs(st.state_digest, "state.state_digest");
    requireSha256HexJs(st.window_digest, "state.window_digest");
    if (typeof law.stream_id !== "string" || !law.stream_id.trim()) {
      throw new AuditError("Invalid stream_observer stream_id");
    }
    reqInt(law.dimension, "law.dimension", 1);
    reqInt(law.window_size, "law.window_size", 1);
    const insC = reqInt(law.inspect_count, "law.inspect_count", 0);
    const lawH = reqInt(law.law_hits, "law.law_hits", 0);
    const novC = reqInt(law.novel_count, "law.novel_count", 0);
    const rouC = reqInt(law.routine_count, "law.routine_count", 0);
    if (rouC + insC + novC > seq || lawH > seq) {
      throw new AuditError("stream_observer counters exceed sequence");
    }
  } else if (sub === "external_window") {
    if (
      !hasExactKeysJs(st, ["length", "offset", "space_id", "window_sha256"]) ||
      !hasExactKeysJs(law, ["locator", "total_external_bytes"])
    ) {
      throw new AuditError("Malformed external_window capsule state/law");
    }
    if (typeof st.space_id !== "string" || !st.space_id.trim()) {
      throw new AuditError("Invalid external_window space_id");
    }
    if (typeof law.locator !== "string" || !law.locator.trim()) {
      throw new AuditError("Invalid external_window locator");
    }
    const off = reqInt(st.offset, "state.offset", 0);
    const ln = reqInt(st.length, "state.length", 0);
    const tot = reqInt(law.total_external_bytes, "law.total_external_bytes", 0);
    requireSha256HexJs(st.window_sha256, "state.window_sha256");
    if (off + ln > tot) throw new AuditError("external_window exceeds total_external_bytes");
  } else if (sub === "procedural_operator") {
    if (
      !hasExactKeysJs(st, ["position", "state_digest"]) ||
      !hasExactKeysJs(law, [
        "compression_ratio_den",
        "compression_ratio_num",
        "genome_digest",
        "model_id",
        "synthesis_mode",
        "tensor_count",
      ])
    ) {
      throw new AuditError("Malformed procedural_operator capsule state/law");
    }
    reqInt(st.position, "state.position", 0);
    if (typeof law.model_id !== "string" || !law.model_id.trim()) {
      throw new AuditError("Invalid procedural_operator model_id");
    }
    if (typeof law.synthesis_mode !== "string" || !law.synthesis_mode.trim()) {
      throw new AuditError("Invalid procedural_operator synthesis_mode");
    }
    requireSha256HexJs(st.state_digest, "state.state_digest");
    requireSha256HexJs(law.genome_digest, "law.genome_digest");
    reqInt(law.compression_ratio_num, "law.compression_ratio_num", 1);
    reqInt(law.compression_ratio_den, "law.compression_ratio_den", 1);
    reqInt(law.tensor_count, "law.tensor_count", 1);
  } else if (sub === "vdnat_strand") {
    if (
      !hasExactKeysJs(st, ["atp_used", "conflict_h1", "k3_status", "lineage_hi32", "lineage_lo32", "state_digest"]) ||
      !hasExactKeysJs(law, ["profile", "seal_tag", "strand_length", "strand_sha256"])
    ) {
      throw new AuditError("Malformed vdnat_strand capsule state/law");
    }
    reqInt(st.atp_used, "state.atp_used", 0);
    reqInt(st.lineage_hi32, "state.lineage_hi32", 0, 0xffffffff);
    reqInt(st.lineage_lo32, "state.lineage_lo32", 0, 0xffffffff);
    if (typeof st.conflict_h1 !== "boolean") throw new AuditError("vdnat_strand state.conflict_h1 must be boolean");
    if (st.k3_status !== "false" && st.k3_status !== "unknown" && st.k3_status !== "true") {
      throw new AuditError("vdnat_strand state.k3_status invalid");
    }
    if (st.conflict_h1 && st.k3_status !== "unknown") {
      throw new AuditError("vdnat_strand conflict_h1=true requires k3_status='unknown'");
    }
    requireSha256HexJs(st.state_digest, "state.state_digest");
    if (law.profile !== "A" && law.profile !== "B" && law.profile !== "C") {
      throw new AuditError("vdnat_strand law.profile must be A|B|C");
    }
    if (typeof law.seal_tag !== "string" || !CAPSULE_VALID_SEAL_TAGS.has(law.seal_tag)) {
      throw new AuditError(`vdnat_strand invalid seal_tag ${law.seal_tag}`);
    }
    reqInt(law.strand_length, "law.strand_length", 1);
    requireSha256HexJs(law.strand_sha256, "law.strand_sha256");
  } else if (sub === "gtns_container") {
    if (
      !hasExactKeysJs(st, ["conflict_h1", "k3_status", "rho_ppm", "state_digest"]) ||
      !hasExactKeysJs(law, ["codec_profile", "container_version", "five_adic_bucket", "seal_tag", "triple_seal_digest"])
    ) {
      throw new AuditError("Malformed gtns_container capsule state/law");
    }
    reqInt(st.rho_ppm, "state.rho_ppm", 0);
    if (typeof st.conflict_h1 !== "boolean") throw new AuditError("gtns_container state.conflict_h1 must be boolean");
    if (st.k3_status !== "false" && st.k3_status !== "unknown" && st.k3_status !== "true") {
      throw new AuditError("gtns_container state.k3_status invalid");
    }
    if (st.conflict_h1 && st.k3_status !== "unknown") {
      throw new AuditError("gtns_container conflict_h1=true requires k3_status='unknown'");
    }
    requireSha256HexJs(st.state_digest, "state.state_digest");
    if (typeof law.codec_profile !== "string" || !law.codec_profile.trim()) {
      throw new AuditError("Invalid gtns_container codec_profile");
    }
    if (typeof law.container_version !== "string" || !law.container_version.trim()) {
      throw new AuditError("Invalid gtns_container container_version");
    }
    reqInt(law.five_adic_bucket, "law.five_adic_bucket", 0, 24);
    if (typeof law.seal_tag !== "string" || !CAPSULE_VALID_SEAL_TAGS.has(law.seal_tag)) {
      throw new AuditError(`gtns_container invalid seal_tag ${law.seal_tag}`);
    }
    requireSha256HexJs(law.triple_seal_digest, "law.triple_seal_digest");
  }

  const body = { ...bundle };
  delete body.capsule_digest;
  const expDg = domainDigest("vl.key-state-capsule.v1", body);
  if (declDg !== expDg) throw new AuditError("KeyStateCapsule capsule_digest mismatch");
  return {
    capsule_digest: expDg,
    capsule_id: bundle.capsule_id,
    resident_bytes: resB,
    status: "PASS",
    substrate: sub,
    tick,
  };
}

const PATH_HOP_ROLES = new Set(["l2_carrier", "l3_transform", "relay_compute"]);

export function auditPathComputeReceipt(bundle) {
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
  if (!hasExactKeysJs(bundle, expectedKeys)) {
    throw new AuditError("PathComputeReceipt missing or unexpected top-level keys");
  }
  if (bundle.schema !== "vl.path-compute-receipt.v1") {
    throw new AuditError("Invalid PathComputeReceipt schema");
  }
  if (typeof bundle.pipeline_id !== "string" || !bundle.pipeline_id.trim()) {
    throw new AuditError("PathComputeReceipt pipeline_id must be non-empty string");
  }
  const declRdg = requireSha256HexJs(bundle.receipt_digest, "receipt_digest");
  const declFhdg = requireSha256HexJs(bundle.final_hop_digest, "final_hop_digest");
  const declFodg = requireSha256HexJs(bundle.final_output_digest, "final_output_digest");

  const reqInt = (val, label, lo = null, hi = null) => {
    if (typeof val !== "number" || !Number.isInteger(val) || !Number.isSafeInteger(val)) {
      throw new AuditError(`${label} must be safe integer`);
    }
    if (lo !== null && val < lo) throw new AuditError(`${label} must be >= ${lo}`);
    if (hi !== null && val > hi) throw new AuditError(`${label} must be <= ${hi}`);
    return val;
  };
  const declExt = reqInt(bundle.external_bytes_total, "external_bytes_total", 0);
  const declRx = reqInt(bundle.local_bytes_received, "local_bytes_received", 0);

  if (!Array.isArray(bundle.hops) || bundle.hops.length === 0) {
    throw new AuditError("PathComputeReceipt hops must be non-empty array");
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
    if (!hasExactKeysJs(hop, hopKeys)) throw new AuditError(`PathComputeReceipt hop ${i} invalid keys`);
    const hidx = reqInt(hop.hop_index, `hops[${i}].hop_index`, 0);
    if (hidx !== i) throw new AuditError(`Hop ${i} non-sequential hop_index`);
    if (typeof hop.hop_id !== "string" || !hop.hop_id.trim()) throw new AuditError(`Hop ${i} invalid hop_id`);
    if (typeof hop.op !== "string" || !hop.op.trim()) throw new AuditError(`Hop ${i} invalid op`);
    if (typeof hop.role !== "string" || !PATH_HOP_ROLES.has(hop.role)) {
      throw new AuditError(`Hop ${i} invalid role ${hop.role}`);
    }
    let dTtl = hop.delta_ttl;
    if (dTtl !== null) dTtl = reqInt(dTtl, `hops[${i}].delta_ttl`, -255, 255);
    if (hop.role === "l2_carrier" && dTtl !== 0) {
      throw new AuditError(`Hop ${i} role='l2_carrier' requires delta_ttl === 0`);
    }
    if (hop.role === "l3_transform" && (dTtl === null || dTtl >= 0)) {
      throw new AuditError(`Hop ${i} role='l3_transform' requires delta_ttl < 0`);
    }
    if (hop.role === "relay_compute" && dTtl !== null && dTtl > 0) {
      throw new AuditError(`Hop ${i} role='relay_compute' forbids positive delta_ttl`);
    }
    const extB = reqInt(hop.external_bytes_scanned, `hops[${i}].external_bytes_scanned`, 0);
    reqInt(hop.emitted_bytes, `hops[${i}].emitted_bytes`, 0);
    const inDg = requireSha256HexJs(hop.input_digest, `hops[${i}].input_digest`);
    const outDg = requireSha256HexJs(hop.output_digest, `hops[${i}].output_digest`);
    const pDg = requireSha256HexJs(hop.prev_hop_digest, `hops[${i}].prev_hop_digest`);
    const hDg = requireSha256HexJs(hop.hop_digest, `hops[${i}].hop_digest`);
    if (pDg !== prevHopDg) throw new AuditError(`Hop ${i} prev_hop_digest chain broken`);
    if (prevOutDg !== null && inDg !== prevOutDg) {
      throw new AuditError(`Hop ${i} input_digest disagrees with previous hop output_digest`);
    }
    const hBody = { ...hop };
    delete hBody.hop_digest;
    const expHdg = domainDigest("vl.path-hop.v1", hBody);
    if (hDg !== expHdg) throw new AuditError(`Hop ${i} hop_digest mismatch`);
    sumExt += extB;
    prevHopDg = expHdg;
    prevOutDg = outDg;
  }

  if (sumExt !== declExt) throw new AuditError("external_bytes_total mismatch");
  if (bundle.hops[bundle.hops.length - 1].emitted_bytes !== declRx) {
    throw new AuditError("local_bytes_received mismatch");
  }
  if (declFhdg !== prevHopDg || declFodg !== prevOutDg) {
    throw new AuditError("final_hop_digest or final_output_digest mismatch");
  }
  const body = { ...bundle };
  delete body.receipt_digest;
  const expRdg = domainDigest("vl.path-compute-receipt.v1", body);
  if (declRdg !== expRdg) throw new AuditError("PathComputeReceipt receipt_digest mismatch");
  return {
    external_bytes_total: sumExt,
    hops_verified: bundle.hops.length,
    local_bytes_received: declRx,
    pipeline_id: bundle.pipeline_id,
    receipt_digest: expRdg,
    status: "PASS",
  };
}

const GCPU_RELAY_DIRECTIONS = new Set([
  "vlkc_to_vl1",
  "vl1_to_vlkc",
  "vl1_step_roundtrip",
  "workspace_path_hop",
]);
const COHERENCE_SOURCE_MODES = new Set(["live_readonly", "offline_fixture"]);
const HARDWARE_BACKEND_MODES = new Set(["wsl", "native"]);
const EXACT_POS_RAT_RE = /^[1-9][0-9]*(?:\/[1-9][0-9]*)?$/;

function reqStage11IntJs(val, label, lo = null, hi = null) {
  if (typeof val !== "number" || !Number.isInteger(val) || !Number.isSafeInteger(val)) {
    throw new AuditError(`${label} must be a safe integer`);
  }
  if (lo !== null && val < lo) throw new AuditError(`${label} must be >= ${lo}`);
  if (hi !== null && val > hi) throw new AuditError(`${label} must be <= ${hi}`);
  return val;
}

export function auditGcpuRelayReceipt(bundle) {
  const expectedKeys = [
    "delta_steps",
    "direction",
    "hop_count",
    "input_vl1_digest",
    "input_vlkc_digest",
    "interpreter_used",
    "max_local_bytes",
    "output_vl1_digest",
    "output_vlkc_digest",
    "peak_resident_bytes",
    "receipt_digest",
    "relay_id",
    "schema",
    "signed_verified",
    "vlkc_wire_sha256",
    "workspace_anchors",
  ];
  if (!hasExactKeysJs(bundle, expectedKeys)) {
    throw new AuditError("GcpuRelayReceipt missing or unexpected top-level keys");
  }
  if (bundle.schema !== "vl.gcpu-relay.v1") throw new AuditError("Invalid GcpuRelayReceipt schema");
  if (typeof bundle.relay_id !== "string" || !bundle.relay_id.trim()) {
    throw new AuditError("GcpuRelayReceipt relay_id must be non-empty string");
  }
  if (typeof bundle.direction !== "string" || !GCPU_RELAY_DIRECTIONS.has(bundle.direction)) {
    throw new AuditError(`GcpuRelayReceipt unsupported direction ${bundle.direction}`);
  }
  if (typeof bundle.interpreter_used !== "string" || !bundle.interpreter_used.trim()) {
    throw new AuditError("GcpuRelayReceipt interpreter_used must be non-empty string");
  }
  if (typeof bundle.signed_verified !== "boolean") {
    throw new AuditError("GcpuRelayReceipt signed_verified must be boolean");
  }
  reqStage11IntJs(bundle.delta_steps, "delta_steps");
  const hopCount = reqStage11IntJs(bundle.hop_count, "hop_count", 1);
  const maxLocal = reqStage11IntJs(bundle.max_local_bytes, "max_local_bytes", 1);
  const peakRes = reqStage11IntJs(bundle.peak_resident_bytes, "peak_resident_bytes", 0, maxLocal);

  for (const df of ["input_vl1_digest", "output_vl1_digest", "input_vlkc_digest", "output_vlkc_digest"]) {
    requireSha256HexJs(bundle[df], df);
  }
  if (bundle.vlkc_wire_sha256 !== null) {
    requireSha256HexJs(bundle.vlkc_wire_sha256, "vlkc_wire_sha256");
  }
  const declRdg = requireSha256HexJs(bundle.receipt_digest, "receipt_digest");

  if (!Array.isArray(bundle.workspace_anchors)) {
    throw new AuditError("GcpuRelayReceipt workspace_anchors must be array");
  }
  const anchorKeys = ["length", "locator", "offset", "sha256", "space_id"];
  for (let i = 0; i < bundle.workspace_anchors.length; i++) {
    const anc = bundle.workspace_anchors[i];
    if (!hasExactKeysJs(anc, anchorKeys)) {
      throw new AuditError(`GcpuRelayReceipt workspace_anchors[${i}] invalid keys`);
    }
    if (typeof anc.space_id !== "string" || !anc.space_id.trim()) {
      throw new AuditError(`workspace_anchors[${i}].space_id invalid`);
    }
    if (typeof anc.locator !== "string" || !anc.locator.trim()) {
      throw new AuditError(`workspace_anchors[${i}].locator invalid`);
    }
    reqStage11IntJs(anc.offset, `workspace_anchors[${i}].offset`, 0);
    reqStage11IntJs(anc.length, `workspace_anchors[${i}].length`, 0);
    requireSha256HexJs(anc.sha256, `workspace_anchors[${i}].sha256`);
  }

  const body = { ...bundle };
  delete body.receipt_digest;
  const expRdg = domainDigest("vl.gcpu-relay.v1", body);
  if (declRdg !== expRdg) throw new AuditError("GcpuRelayReceipt receipt_digest mismatch");
  return {
    direction: bundle.direction,
    hop_count: hopCount,
    peak_resident_bytes: peakRes,
    receipt_digest: expRdg,
    relay_id: bundle.relay_id,
    status: "PASS",
  };
}

export function auditWorkspaceCoherenceReceipt(bundle) {
  const expectedKeys = [
    "coalesce_plan",
    "coherent",
    "constraint_count",
    "h1_obstruction_count",
    "integrity_alu_verdict",
    "local_git_heads",
    "missing_registry_tabs",
    "obstructions",
    "quarantined_surfaces",
    "receipt_digest",
    "registry_tab_count",
    "schema",
    "sheaf_bundle",
    "source_mode",
    "stale_clock_actor_count",
    "surface_count",
    "surfaces",
  ];
  if (!hasExactKeysJs(bundle, expectedKeys)) {
    throw new AuditError("WorkspaceCoherenceReceipt missing or unexpected top-level keys");
  }
  if (bundle.schema !== "vl.workspace-coherence.v1") {
    throw new AuditError("Invalid WorkspaceCoherenceReceipt schema");
  }
  if (typeof bundle.source_mode !== "string" || !COHERENCE_SOURCE_MODES.has(bundle.source_mode)) {
    throw new AuditError(`Unsupported source_mode ${bundle.source_mode}`);
  }
  if (typeof bundle.coherent !== "boolean") throw new AuditError("coherent must be boolean");
  if (typeof bundle.integrity_alu_verdict !== "string") {
    throw new AuditError("integrity_alu_verdict must be string");
  }
  const surfaceCount = reqStage11IntJs(bundle.surface_count, "surface_count", 0);
  const constraintCount = reqStage11IntJs(bundle.constraint_count, "constraint_count", 0);
  const h1Count = reqStage11IntJs(bundle.h1_obstruction_count, "h1_obstruction_count", 0);
  reqStage11IntJs(bundle.registry_tab_count, "registry_tab_count", 0);
  reqStage11IntJs(bundle.stale_clock_actor_count, "stale_clock_actor_count", 0);
  const declRdg = requireSha256HexJs(bundle.receipt_digest, "receipt_digest");

  for (const lf of ["missing_registry_tabs", "quarantined_surfaces"]) {
    if (!Array.isArray(bundle[lf]) || !bundle[lf].every((x) => typeof x === "string")) {
      throw new AuditError(`${lf} must be array of strings`);
    }
  }
  if (
    !bundle.local_git_heads ||
    typeof bundle.local_git_heads !== "object" ||
    Array.isArray(bundle.local_git_heads) ||
    !Object.values(bundle.local_git_heads).every((v) => typeof v === "string")
  ) {
    throw new AuditError("local_git_heads must be object of string -> string");
  }

  if (!Array.isArray(bundle.surfaces) || bundle.surfaces.length !== surfaceCount) {
    throw new AuditError("surfaces length must equal surface_count");
  }
  const surfKeys = ["detail", "generation", "lamport_tick", "plane", "state_digest", "status", "surface_id"];
  for (let i = 0; i < bundle.surfaces.length; i++) {
    const s = bundle.surfaces[i];
    if (!hasExactKeysJs(s, surfKeys)) throw new AuditError(`surfaces[${i}] invalid keys`);
    if (typeof s.surface_id !== "string" || !s.surface_id.trim()) {
      throw new AuditError(`surfaces[${i}].surface_id invalid`);
    }
    reqStage11IntJs(s.generation, `surfaces[${i}].generation`, 0);
    reqStage11IntJs(s.lamport_tick, `surfaces[${i}].lamport_tick`, 0);
    if (typeof s.state_digest !== "string") throw new AuditError(`surfaces[${i}].state_digest invalid`);
  }

  if (!Array.isArray(bundle.obstructions) || bundle.obstructions.length !== h1Count) {
    throw new AuditError("obstructions length must equal h1_obstruction_count");
  }
  const obsKeys = [
    "description",
    "dst_generation",
    "dst_state_digest",
    "dst_surface",
    "edge_id",
    "enforce_digest",
    "fredholm_pairing",
    "generation_delta",
    "obstruction_witness_y",
    "src_generation",
    "src_state_digest",
    "src_surface",
  ];
  for (let i = 0; i < bundle.obstructions.length; i++) {
    const ob = bundle.obstructions[i];
    if (!hasExactKeysJs(ob, obsKeys)) throw new AuditError(`obstructions[${i}] invalid keys`);
    if (typeof ob.enforce_digest !== "boolean") throw new AuditError(`obstructions[${i}].enforce_digest invalid`);
    if (!Array.isArray(ob.obstruction_witness_y)) {
      throw new AuditError(`obstructions[${i}].obstruction_witness_y must be array`);
    }
  }

  const plan = bundle.coalesce_plan;
  const planKeys = [
    "missing_registry_tabs",
    "requires_ed25519_signing",
    "step_count",
    "steps",
    "target_generation",
    "unsealed_proposal_count",
    "unsealed_proposals",
  ];
  if (!hasExactKeysJs(plan, planKeys)) throw new AuditError("coalesce_plan invalid keys");
  if (typeof plan.requires_ed25519_signing !== "boolean") {
    throw new AuditError("coalesce_plan.requires_ed25519_signing must be boolean");
  }
  const stepCount = reqStage11IntJs(plan.step_count, "coalesce_plan.step_count", 0);
  reqStage11IntJs(plan.target_generation, "coalesce_plan.target_generation", 0);
  const unsealedCnt = reqStage11IntJs(plan.unsealed_proposal_count, "coalesce_plan.unsealed_proposal_count", 0);
  if (!Array.isArray(plan.steps) || plan.steps.length !== stepCount) {
    throw new AuditError("coalesce_plan.steps length mismatch");
  }
  if (!Array.isArray(plan.unsealed_proposals) || plan.unsealed_proposals.length !== unsealedCnt) {
    throw new AuditError("coalesce_plan.unsealed_proposals length mismatch");
  }

  // Exact-Q CellularSheaf verification
  if (!bundle.sheaf_bundle || typeof bundle.sheaf_bundle !== "object" || Array.isArray(bundle.sheaf_bundle)) {
    throw new AuditError("sheaf_bundle must be object");
  }
  if (bundle.sheaf_bundle.modulus !== null) {
    throw new AuditError("WorkspaceCoherenceReceipt sheaf_bundle must be over exact Q (modulus=null)");
  }
  const sheafRes = auditSheafBundle(bundle.sheaf_bundle);
  if (Boolean(sheafRes.consistent) !== bundle.coherent) {
    throw new AuditError("WorkspaceCoherenceReceipt coherent disagrees with exact-Q sheaf_bundle");
  }
  if (bundle.coherent && h1Count !== 0) {
    throw new AuditError("Coherent receipt cannot declare non-zero h1_obstruction_count");
  }
  if (!bundle.coherent && h1Count < 1) {
    throw new AuditError("Incoherent receipt must declare at least one h1 obstruction");
  }

  const body = { ...bundle };
  delete body.receipt_digest;
  const expRdg = domainDigest("vl.workspace-coherence.v1", body);
  if (declRdg !== expRdg) throw new AuditError("WorkspaceCoherenceReceipt receipt_digest mismatch");
  return {
    coherent: bundle.coherent,
    constraint_count: constraintCount,
    h1_obstruction_count: h1Count,
    receipt_digest: expRdg,
    status: "PASS",
    surface_count: surfaceCount,
  };
}

export function auditHardwareRealizerReceipt(bundle) {
  if (!bundle || typeof bundle !== "object" || Array.isArray(bundle)) {
    throw new AuditError("HardwareRealizerReceipt must be object");
  }
  if (bundle.schema !== "vl.hardware-realizer.v1") {
    throw new AuditError("Invalid HardwareRealizerReceipt schema");
  }
  const kind = bundle.artifact_kind;
  let expectedKeys;
  let digestFields;
  if (kind === "moore_quotient") {
    expectedKeys = [
      "artifact_kind",
      "backend_mode",
      "bit_identical",
      "compression_ratio",
      "cycles_verified",
      "epistemic_status",
      "interpreters_verified",
      "module_name",
      "quotient_fingerprint",
      "quotient_states",
      "receipt_digest",
      "register_bits",
      "rtl_sha256",
      "schema",
      "source_fingerprint",
      "source_states",
      "substrate",
      "tb_sha256",
      "trace_digest",
      "verified_pairs",
    ];
    digestFields = [
      "quotient_fingerprint",
      "receipt_digest",
      "rtl_sha256",
      "source_fingerprint",
      "tb_sha256",
      "trace_digest",
    ];
  } else if (kind === "vlkc_capsule") {
    expectedKeys = [
      "artifact_kind",
      "backend_mode",
      "bit_identical",
      "capsule_digest_in",
      "capsule_digest_out",
      "cycles_verified",
      "epistemic_status",
      "interpreters_verified",
      "module_name",
      "receipt_digest",
      "rtl_sha256",
      "schema",
      "steps",
      "substrate",
      "tb_sha256",
      "trace_digest",
      "wire_sha256_out",
    ];
    digestFields = [
      "capsule_digest_in",
      "capsule_digest_out",
      "receipt_digest",
      "rtl_sha256",
      "tb_sha256",
      "trace_digest",
      "wire_sha256_out",
    ];
  } else {
    throw new AuditError(`Unsupported HardwareRealizerReceipt artifact_kind ${kind}`);
  }

  if (!hasExactKeysJs(bundle, expectedKeys)) {
    throw new AuditError("HardwareRealizerReceipt missing or unexpected top-level keys");
  }
  if (typeof bundle.backend_mode !== "string" || !HARDWARE_BACKEND_MODES.has(bundle.backend_mode)) {
    throw new AuditError(`Invalid backend_mode ${bundle.backend_mode}`);
  }
  if (bundle.bit_identical !== true) {
    throw new AuditError("HardwareRealizerReceipt bit_identical must be true");
  }
  if (bundle.epistemic_status !== "certified_ground") {
    throw new AuditError("HardwareRealizerReceipt epistemic_status must be 'certified_ground'");
  }
  if (typeof bundle.module_name !== "string" || !bundle.module_name.trim()) {
    throw new AuditError("HardwareRealizerReceipt module_name invalid");
  }
  if (typeof bundle.substrate !== "string" || !bundle.substrate.trim()) {
    throw new AuditError("HardwareRealizerReceipt substrate invalid");
  }
  const interps = bundle.interpreters_verified;
  if (!Array.isArray(interps) || !interps.every((x) => typeof x === "string")) {
    throw new AuditError("HardwareRealizerReceipt interpreters_verified must be array of strings");
  }
  if (!interps.includes("verilog_iverilog")) {
    throw new AuditError("HardwareRealizerReceipt interpreters_verified must include 'verilog_iverilog'");
  }

  const cycles = reqStage11IntJs(bundle.cycles_verified, "cycles_verified", 1);
  for (const df of digestFields) {
    requireSha256HexJs(bundle[df], df);
  }

  if (kind === "moore_quotient") {
    const srcS = reqStage11IntJs(bundle.source_states, "source_states", 1);
    const quotS = reqStage11IntJs(bundle.quotient_states, "quotient_states", 1);
    reqStage11IntJs(bundle.register_bits, "register_bits", 1);
    reqStage11IntJs(bundle.verified_pairs, "verified_pairs", 0);
    const cr = bundle.compression_ratio;
    if (typeof cr !== "string" || !EXACT_POS_RAT_RE.test(cr)) {
      throw new AuditError("HardwareRealizerReceipt compression_ratio must be exact rational string");
    }
    const parts = cr.split("/");
    const num = BigInt(parts[0]);
    const den = parts.length === 2 ? BigInt(parts[1]) : 1n;
    if (num * BigInt(quotS) !== BigInt(srcS) * den) {
      throw new AuditError("HardwareRealizerReceipt compression_ratio disagrees with source_states/quotient_states");
    }
  } else {
    const steps = reqStage11IntJs(bundle.steps, "steps", 0);
    if (cycles !== steps + 1) {
      throw new AuditError("HardwareRealizerReceipt cycles_verified must equal steps + 1");
    }
  }

  const body = { ...bundle };
  delete body.receipt_digest;
  const expRdg = domainDigest("vl.hardware-realizer.v1", body);
  if (bundle.receipt_digest !== expRdg) {
    throw new AuditError("HardwareRealizerReceipt receipt_digest mismatch");
  }
  return {
    artifact_kind: kind,
    cycles_verified: cycles,
    interpreters_verified: [...interps],
    receipt_digest: expRdg,
    status: "PASS",
    substrate: bundle.substrate,
  };
}

const FLEET_SOURCE_CHANNELS = new Set([
  "gdrive_mailbox",
  "gsheets_queue",
  "gcalendar_event",
  "gdocs_directive",
  "gmail_inbox",
  "http_daemon",
  "local_file",
]);
const FLEET_TASK_KINDS = new Set([
  "vlkc_step",
  "sheaf_audit",
  "verilog_synth",
  "gcpu_hop",
  "agent_build",
  "status_sync",
  "custom_directive",
  "eg2_online_expand",
]);
const FLEET_TASK_STATUSES = new Set(["EXECUTED", "DEDUPLICATED", "REFUSED"]);
const FLEET_SINK_STATUSES = new Set(["SYNCED", "SKIPPED", "FAILED"]);

export function auditFleetDispatchReceipt(bundle) {
  const expectedKeys = [
    "fleet_id",
    "receipt_digest",
    "schema",
    "sink_channels",
    "sink_receipts",
    "source_channels",
    "task_results",
    "tasks_deduplicated",
    "tasks_executed",
    "tasks_ingested",
    "tasks_refused",
    "tick_seq",
    "wal_entry_count",
    "wal_head_digest",
  ];
  if (!hasExactKeysJs(bundle, expectedKeys)) {
    throw new AuditError("FleetDispatchReceipt missing or unexpected top-level keys");
  }
  if (bundle.schema !== "vl.fleet-dispatch.v1") {
    throw new AuditError("Invalid FleetDispatchReceipt schema");
  }
  if (typeof bundle.fleet_id !== "string" || !bundle.fleet_id.trim()) {
    throw new AuditError("FleetDispatchReceipt fleet_id must be non-empty string");
  }

  const tickSeq = reqStage11IntJs(bundle.tick_seq, "tick_seq", 0);
  const tasksIngested = reqStage11IntJs(bundle.tasks_ingested, "tasks_ingested", 0);
  const tasksDeduplicated = reqStage11IntJs(bundle.tasks_deduplicated, "tasks_deduplicated", 0);
  const tasksExecuted = reqStage11IntJs(bundle.tasks_executed, "tasks_executed", 0);
  const tasksRefused = reqStage11IntJs(bundle.tasks_refused, "tasks_refused", 0);
  const walEntryCount = reqStage11IntJs(bundle.wal_entry_count, "wal_entry_count", 0);

  requireSha256HexJs(bundle.wal_head_digest, "wal_head_digest");
  const declRdg = requireSha256HexJs(bundle.receipt_digest, "receipt_digest");

  for (const chField of ["source_channels", "sink_channels"]) {
    const chList = bundle[chField];
    if (!Array.isArray(chList) || !chList.every((x) => typeof x === "string" && x.trim())) {
      throw new AuditError(`FleetDispatchReceipt ${chField} must be array of non-empty strings`);
    }
    const sorted = [...chList].sort(compareCodePoints);
    if (!chList.every((v, i) => v === sorted[i])) {
      throw new AuditError(`FleetDispatchReceipt ${chField} must be sorted`);
    }
  }

  const taskResults = bundle.task_results;
  if (!Array.isArray(taskResults)) {
    throw new AuditError("FleetDispatchReceipt task_results must be array");
  }
  const trKeys = ["kind", "output_digest", "source_channel", "status", "task_id"];
  let cntExec = 0;
  let cntDedup = 0;
  let cntRef = 0;
  for (let i = 0; i < taskResults.length; i++) {
    const tr = taskResults[i];
    if (!hasExactKeysJs(tr, trKeys)) {
      throw new AuditError(`FleetDispatchReceipt task_results[${i}] invalid keys`);
    }
    if (typeof tr.task_id !== "string" || !tr.task_id.trim()) {
      throw new AuditError(`task_results[${i}].task_id must be non-empty string`);
    }
    if (typeof tr.source_channel !== "string" || !FLEET_SOURCE_CHANNELS.has(tr.source_channel)) {
      throw new AuditError(`task_results[${i}].source_channel invalid: ${tr.source_channel}`);
    }
    if (typeof tr.kind !== "string" || !FLEET_TASK_KINDS.has(tr.kind)) {
      throw new AuditError(`task_results[${i}].kind invalid: ${tr.kind}`);
    }
    if (typeof tr.status !== "string" || !FLEET_TASK_STATUSES.has(tr.status)) {
      throw new AuditError(`task_results[${i}].status invalid: ${tr.status}`);
    }
    requireSha256HexJs(tr.output_digest, `task_results[${i}].output_digest`);
    if (tr.status === "EXECUTED") cntExec++;
    else if (tr.status === "DEDUPLICATED") cntDedup++;
    else cntRef++;
  }

  if (cntExec !== tasksExecuted) {
    throw new AuditError(`tasks_executed mismatch: declared ${tasksExecuted} !== counted ${cntExec}`);
  }
  if (cntDedup !== tasksDeduplicated) {
    throw new AuditError(`tasks_deduplicated mismatch: declared ${tasksDeduplicated} !== counted ${cntDedup}`);
  }
  if (cntRef !== tasksRefused) {
    throw new AuditError(`tasks_refused mismatch: declared ${tasksRefused} !== counted ${cntRef}`);
  }
  if (tasksIngested !== taskResults.length) {
    throw new AuditError(`tasks_ingested mismatch: declared ${tasksIngested} !== task_results.length ${taskResults.length}`);
  }

  const sinkReceipts = bundle.sink_receipts;
  if (!Array.isArray(sinkReceipts)) {
    throw new AuditError("FleetDispatchReceipt sink_receipts must be array");
  }
  const srKeys = ["content_sha256", "sink_channel", "status", "target_ref"];
  for (let i = 0; i < sinkReceipts.length; i++) {
    const sr = sinkReceipts[i];
    if (!hasExactKeysJs(sr, srKeys)) {
      throw new AuditError(`FleetDispatchReceipt sink_receipts[${i}] invalid keys`);
    }
    if (typeof sr.sink_channel !== "string" || !sr.sink_channel.trim()) {
      throw new AuditError(`sink_receipts[${i}].sink_channel must be non-empty string`);
    }
    if (typeof sr.target_ref !== "string") {
      throw new AuditError(`sink_receipts[${i}].target_ref must be string`);
    }
    if (typeof sr.status !== "string" || !FLEET_SINK_STATUSES.has(sr.status)) {
      throw new AuditError(`sink_receipts[${i}].status invalid: ${sr.status}`);
    }
    requireSha256HexJs(sr.content_sha256, `sink_receipts[${i}].content_sha256`);
  }

  const body = { ...bundle };
  delete body.receipt_digest;
  const expRdg = domainDigest("vl.fleet-dispatch.v1", body);
  if (declRdg !== expRdg) {
    throw new AuditError("FleetDispatchReceipt receipt_digest mismatch");
  }
  return {
    fleet_id: bundle.fleet_id,
    receipt_digest: expRdg,
    sink_receipts_count: sinkReceipts.length,
    status: "PASS",
    tasks_deduplicated: tasksDeduplicated,
    tasks_executed: tasksExecuted,
    tasks_ingested: tasksIngested,
    tasks_refused: tasksRefused,
    tick_seq: tickSeq,
    wal_entry_count: walEntryCount,
  };
}

const EG2_EXPANSION_KINDS = new Set([
  "rank_growth",
  "mrl_lift",
  "specialist_spawn",
  "wh_superpose",
  "online_lora_train",
]);

export function auditEg2FleetExpansionReceipt(bundle) {
  const expectedKeys = [
    "base_header_sha256",
    "expansion_kind",
    "fleet_id",
    "loss_after_ppm",
    "loss_before_ppm",
    "mrl_dims",
    "rank_after",
    "rank_before",
    "receipt_digest",
    "safetensors_bytes",
    "safetensors_sha256",
    "schema",
    "specialist_count_after",
    "specialist_count_before",
    "tensor_count",
    "wh_min_cosine_ppm",
  ];
  if (!hasExactKeysJs(bundle, expectedKeys)) {
    throw new AuditError("Eg2FleetExpansionReceipt missing or unexpected top-level keys");
  }
  if (bundle.schema !== "vl.eg2-fleet-expansion.v1") {
    throw new AuditError("Invalid Eg2FleetExpansionReceipt schema");
  }
  if (typeof bundle.fleet_id !== "string" || !bundle.fleet_id.trim()) {
    throw new AuditError("Eg2FleetExpansionReceipt fleet_id must be non-empty string");
  }

  requireSha256HexJs(bundle.base_header_sha256, "base_header_sha256");
  const expansionKind = bundle.expansion_kind;
  if (typeof expansionKind !== "string" || !EG2_EXPANSION_KINDS.has(expansionKind)) {
    throw new AuditError(`Eg2FleetExpansionReceipt invalid expansion_kind: ${expansionKind}`);
  }

  const specBefore = reqStage11IntJs(bundle.specialist_count_before, "specialist_count_before", 1);
  const specAfter = reqStage11IntJs(bundle.specialist_count_after, "specialist_count_after", specBefore);
  const rankBefore = reqStage11IntJs(bundle.rank_before, "rank_before", 1);
  const rankAfter = reqStage11IntJs(bundle.rank_after, "rank_after", rankBefore);

  const mrlDims = bundle.mrl_dims;
  if (!Array.isArray(mrlDims) || mrlDims.length === 0) {
    throw new AuditError("Eg2FleetExpansionReceipt mrl_dims must be non-empty array of positive integers");
  }
  const checkedDims = [];
  for (let i = 0; i < mrlDims.length; i++) {
    checkedDims.push(reqStage11IntJs(mrlDims[i], `mrl_dims[${i}]`, 1));
  }
  for (let i = 1; i < checkedDims.length; i++) {
    if (checkedDims[i - 1] > checkedDims[i]) {
      throw new AuditError("Eg2FleetExpansionReceipt mrl_dims must be sorted");
    }
  }

  const lossBeforePpm = reqStage11IntJs(bundle.loss_before_ppm, "loss_before_ppm", 0);
  const lossAfterPpm = reqStage11IntJs(bundle.loss_after_ppm, "loss_after_ppm", 0);
  const whMinCosinePpm = reqStage11IntJs(bundle.wh_min_cosine_ppm, "wh_min_cosine_ppm", 0, 1000000);

  const stSha256 = requireSha256HexJs(bundle.safetensors_sha256, "safetensors_sha256");
  const stBytes = reqStage11IntJs(bundle.safetensors_bytes, "safetensors_bytes", 16);
  const tensorCount = reqStage11IntJs(bundle.tensor_count, "tensor_count", 1);
  const declRdg = requireSha256HexJs(bundle.receipt_digest, "receipt_digest");

  const body = { ...bundle };
  delete body.receipt_digest;
  const expRdg = domainDigest("vl.eg2-fleet-expansion.v1", body);
  if (declRdg !== expRdg) {
    throw new AuditError("Eg2FleetExpansionReceipt receipt_digest mismatch");
  }
  return {
    expansion_kind: expansionKind,
    fleet_id: bundle.fleet_id,
    loss_after_ppm: lossAfterPpm,
    loss_before_ppm: lossBeforePpm,
    rank_after: rankAfter,
    rank_before: rankBefore,
    receipt_digest: expRdg,
    safetensors_bytes: stBytes,
    safetensors_sha256: stSha256,
    specialist_count_after: specAfter,
    specialist_count_before: specBefore,
    status: "PASS",
    tensor_count: tensorCount,
    wh_min_cosine_ppm: whMinCosinePpm,
  };
}

const FAB16M_ADDRESS_SPACE_SIZE = 16777216;
const FAB16M_ALLOWED_REALIZERS = new Set([
  "browser_wasm",
  "node_wasm",
  "rust_native",
  "python_exact",
  "wsl2_loopback",
  "gpu_cuda",
  "gcpu_drive",
  "remote_peer",
]);

export function auditFab16mMeshReceipt(bundle) {
  const expectedKeys = [
    "address_space_size",
    "answer_digest",
    "bit_identical",
    "hot_vm_count",
    "max_hot_vms",
    "merge_order_err_ppm",
    "mesh_id",
    "mrl_coarse_dim",
    "mrl_fine_dim",
    "online_delta_applied",
    "query_digest",
    "realizers_used",
    "receipt_digest",
    "routed_loci",
    "schema",
    "vm_steps_verified",
  ];
  if (!hasExactKeysJs(bundle, expectedKeys)) {
    throw new AuditError("Fab16mMeshReceipt missing or unexpected top-level keys");
  }
  if (bundle.schema !== "vl.fab16m-mesh.v1") {
    throw new AuditError("Invalid Fab16mMeshReceipt schema");
  }
  if (typeof bundle.mesh_id !== "string" || !bundle.mesh_id.trim()) {
    throw new AuditError("Fab16mMeshReceipt mesh_id must be non-empty string");
  }

  const addrSpace = reqStage11IntJs(
    bundle.address_space_size,
    "address_space_size",
    FAB16M_ADDRESS_SPACE_SIZE,
    FAB16M_ADDRESS_SPACE_SIZE
  );

  const routedLoci = bundle.routed_loci;
  if (!Array.isArray(routedLoci) || routedLoci.length === 0) {
    throw new AuditError("Fab16mMeshReceipt routed_loci must be non-empty array of integers");
  }
  const checkedLoci = [];
  for (let i = 0; i < routedLoci.length; i++) {
    checkedLoci.push(reqStage11IntJs(routedLoci[i], `routed_loci[${i}]`, 0, FAB16M_ADDRESS_SPACE_SIZE - 1));
  }
  for (let i = 1; i < checkedLoci.length; i++) {
    if (checkedLoci[i - 1] > checkedLoci[i]) {
      throw new AuditError("Fab16mMeshReceipt routed_loci must be sorted");
    }
  }

  const hotVmCount = reqStage11IntJs(bundle.hot_vm_count, "hot_vm_count", 1);
  const maxHotVms = reqStage11IntJs(bundle.max_hot_vms, "max_hot_vms", hotVmCount);

  const realizersUsed = bundle.realizers_used;
  if (!Array.isArray(realizersUsed) || realizersUsed.length === 0) {
    throw new AuditError("Fab16mMeshReceipt realizers_used must be non-empty array of strings");
  }
  for (let i = 0; i < realizersUsed.length; i++) {
    const r = realizersUsed[i];
    if (typeof r !== "string" || !FAB16M_ALLOWED_REALIZERS.has(r)) {
      throw new AuditError(`Fab16mMeshReceipt realizers_used[${i}] invalid: ${r}`);
    }
  }
  const sortedRealizers = [...realizersUsed].sort(compareCodePoints);
  if (!realizersUsed.every((v, i) => v === sortedRealizers[i])) {
    throw new AuditError("Fab16mMeshReceipt realizers_used must be sorted");
  }

  const vmStepsVerified = reqStage11IntJs(bundle.vm_steps_verified, "vm_steps_verified", 1);

  if (bundle.bit_identical !== true) {
    throw new AuditError("Fab16mMeshReceipt bit_identical must be true");
  }

  const mrlCoarseDim = reqStage11IntJs(bundle.mrl_coarse_dim, "mrl_coarse_dim", 1);
  const mrlFineDim = reqStage11IntJs(bundle.mrl_fine_dim, "mrl_fine_dim", mrlCoarseDim);
  const mergeOrderErrPpm = reqStage11IntJs(bundle.merge_order_err_ppm, "merge_order_err_ppm", 0, 1000);

  if (typeof bundle.online_delta_applied !== "boolean") {
    throw new AuditError("Fab16mMeshReceipt online_delta_applied must be boolean");
  }

  requireSha256HexJs(bundle.query_digest, "query_digest");
  requireSha256HexJs(bundle.answer_digest, "answer_digest");
  const declRdg = requireSha256HexJs(bundle.receipt_digest, "receipt_digest");

  const body = { ...bundle };
  delete body.receipt_digest;
  const expRdg = domainDigest("vl.fab16m-mesh.v1", body);
  if (declRdg !== expRdg) {
    throw new AuditError("Fab16mMeshReceipt receipt_digest mismatch");
  }

  return {
    address_space_size: addrSpace,
    bit_identical: true,
    hot_vm_count: hotVmCount,
    max_hot_vms: maxHotVms,
    merge_order_err_ppm: mergeOrderErrPpm,
    mesh_id: bundle.mesh_id,
    mrl_coarse_dim: mrlCoarseDim,
    mrl_fine_dim: mrlFineDim,
    online_delta_applied: bundle.online_delta_applied,
    realizers_used: [...realizersUsed],
    receipt_digest: expRdg,
    routed_loci_count: checkedLoci.length,
    status: "PASS",
    vm_steps_verified: vmStepsVerified,
  };
}

const VLLANG_ALLOWED_STAGES = new Set(["ground", "locus", "exec", "cert", "lower"]);
const VLLANG_ALLOWED_TARGETS = new Set(["vlkc", "wasm", "verilog_rtl"]);

export function auditVllangExecutionReceipt(bundle) {
  const expectedKeys = [
    "bit_identical",
    "causal_ticks",
    "energy_ratio_ppm",
    "idle_wakes_avoided",
    "lowered_targets",
    "morphogenesis_triggered",
    "output_digest",
    "program_sha256",
    "rank_expanded",
    "receipt_digest",
    "routed_locus_count",
    "schema",
    "sheaf_h1_after",
    "sheaf_h1_before",
    "stages_executed",
    "statement_count",
  ];
  if (!hasExactKeysJs(bundle, expectedKeys)) {
    throw new AuditError("VllangExecutionReceipt missing or unexpected top-level keys");
  }
  if (bundle.schema !== "vl.vllang-execution.v1") {
    throw new AuditError("Invalid VllangExecutionReceipt schema");
  }

  const programSha256 = requireSha256HexJs(bundle.program_sha256, "program_sha256");
  const statementCount = reqStage11IntJs(bundle.statement_count, "statement_count", 1);

  const stagesExecuted = bundle.stages_executed;
  if (!Array.isArray(stagesExecuted) || stagesExecuted.length === 0) {
    throw new AuditError("VllangExecutionReceipt stages_executed must be non-empty array of strings");
  }
  for (let i = 0; i < stagesExecuted.length; i++) {
    const stg = stagesExecuted[i];
    if (typeof stg !== "string" || !VLLANG_ALLOWED_STAGES.has(stg)) {
      throw new AuditError(`VllangExecutionReceipt stages_executed[${i}] invalid: ${stg}`);
    }
  }

  const routedLocusCount = reqStage11IntJs(bundle.routed_locus_count, "routed_locus_count", 0);
  const sheafH1Before = reqStage11IntJs(bundle.sheaf_h1_before, "sheaf_h1_before", 0);
  const sheafH1After = reqStage11IntJs(bundle.sheaf_h1_after, "sheaf_h1_after", 0);

  if (typeof bundle.rank_expanded !== "boolean") {
    throw new AuditError("VllangExecutionReceipt rank_expanded must be boolean");
  }
  if (typeof bundle.morphogenesis_triggered !== "boolean") {
    throw new AuditError("VllangExecutionReceipt morphogenesis_triggered must be boolean");
  }

  const loweredTargets = bundle.lowered_targets;
  if (!Array.isArray(loweredTargets)) {
    throw new AuditError("VllangExecutionReceipt lowered_targets must be array of strings");
  }
  for (let i = 0; i < loweredTargets.length; i++) {
    const tgt = loweredTargets[i];
    if (typeof tgt !== "string" || !VLLANG_ALLOWED_TARGETS.has(tgt)) {
      throw new AuditError(`VllangExecutionReceipt lowered_targets[${i}] invalid: ${tgt}`);
    }
  }
  const sortedTargets = [...loweredTargets].sort(compareCodePoints);
  if (!loweredTargets.every((v, i) => v === sortedTargets[i])) {
    throw new AuditError("VllangExecutionReceipt lowered_targets must be sorted");
  }

  if (bundle.bit_identical !== true) {
    throw new AuditError("VllangExecutionReceipt bit_identical must be true");
  }

  const causalTicks = reqStage11IntJs(bundle.causal_ticks, "causal_ticks", 0);
  const idleWakesAvoided = reqStage11IntJs(bundle.idle_wakes_avoided, "idle_wakes_avoided", 0);
  const energyRatioPpm = reqStage11IntJs(bundle.energy_ratio_ppm, "energy_ratio_ppm", 0, 1000000);

  const outputDigest = requireSha256HexJs(bundle.output_digest, "output_digest");
  const declRdg = requireSha256HexJs(bundle.receipt_digest, "receipt_digest");

  const body = { ...bundle };
  delete body.receipt_digest;
  const expRdg = domainDigest("vl.vllang-execution.v1", body);
  if (declRdg !== expRdg) {
    throw new AuditError("VllangExecutionReceipt receipt_digest mismatch");
  }

  return {
    bit_identical: true,
    causal_ticks: causalTicks,
    energy_ratio_ppm: energyRatioPpm,
    idle_wakes_avoided: idleWakesAvoided,
    lowered_targets: [...loweredTargets],
    morphogenesis_triggered: bundle.morphogenesis_triggered,
    output_digest: outputDigest,
    program_sha256: programSha256,
    rank_expanded: bundle.rank_expanded,
    receipt_digest: expRdg,
    routed_locus_count: routedLocusCount,
    sheaf_h1_after: sheafH1After,
    sheaf_h1_before: sheafH1Before,
    stages_executed: [...stagesExecuted],
    statement_count: statementCount,
    status: "PASS",
  };
}

const WORKBENCH_ADMISSION_MODES = new Set([
  "task_sufficient",
  "transition_congruent",
  "refused",
]);
const WORKBENCH_FRESHNESS_POLICIES = new Set(["snapshot", "current"]);
const OBSTRUCTION_DOMAIN_KINDS = new Set([
  "sat_cnf",
  "csp",
  "bqp_circuit",
  "affine_ground",
]);
const OBSTRUCTION_STRATIFICATIONS = new Set([
  "navigated_p",
  "quotient_reduced",
  "obstruction_certified",
  "indeterminate",
]);
const OBSTRUCTION_VERDICTS = new Set([
  "SAT",
  "UNSAT",
  "EXACT",
  "OBSTRUCTED",
  "UNKNOWN",
]);
const OBSTRUCTION_DECISIVE_VERDICTS = new Set([
  "SAT",
  "UNSAT",
  "EXACT",
  "OBSTRUCTED",
]);

export function auditWorkbenchSessionReceipt(bundle) {
  const expectedKeys = [
    "admission_mode",
    "calibrator_observations",
    "freshness_policy",
    "implication_edges",
    "journal_frame_count",
    "journal_head_digest",
    "lineage_generation",
    "lineage_verified",
    "mounted_handle_count",
    "operations_committed",
    "operations_published",
    "receipt_digest",
    "schema",
    "session_id",
    "strong_pin_count",
  ];
  if (!hasExactKeysJs(bundle, expectedKeys)) {
    throw new AuditError("WorkbenchSessionReceipt missing or unexpected top-level keys");
  }
  if (bundle.schema !== "vl.workbench-session.v1") {
    throw new AuditError("Invalid WorkbenchSessionReceipt schema");
  }
  if (typeof bundle.session_id !== "string" || !bundle.session_id.trim()) {
    throw new AuditError("WorkbenchSessionReceipt session_id must be non-empty string");
  }

  const lineageGeneration = reqStage11IntJs(bundle.lineage_generation, "lineage_generation", 0);
  const journalFrameCount = reqStage11IntJs(bundle.journal_frame_count, "journal_frame_count", 0);
  const journalHeadDigest = requireSha256HexJs(bundle.journal_head_digest, "journal_head_digest");

  const mountedHandleCount = reqStage11IntJs(bundle.mounted_handle_count, "mounted_handle_count", 0);
  const strongPinCount = reqStage11IntJs(
    bundle.strong_pin_count,
    "strong_pin_count",
    0,
    mountedHandleCount
  );

  const operationsCommitted = reqStage11IntJs(bundle.operations_committed, "operations_committed", 0);
  const operationsPublished = reqStage11IntJs(
    bundle.operations_published,
    "operations_published",
    0,
    operationsCommitted
  );

  const admissionMode = bundle.admission_mode;
  if (typeof admissionMode !== "string" || !WORKBENCH_ADMISSION_MODES.has(admissionMode)) {
    throw new AuditError(`WorkbenchSessionReceipt invalid admission_mode: ${admissionMode}`);
  }

  const freshnessPolicy = bundle.freshness_policy;
  if (typeof freshnessPolicy !== "string" || !WORKBENCH_FRESHNESS_POLICIES.has(freshnessPolicy)) {
    throw new AuditError(`WorkbenchSessionReceipt invalid freshness_policy: ${freshnessPolicy}`);
  }

  const calibratorObservations = reqStage11IntJs(
    bundle.calibrator_observations,
    "calibrator_observations",
    0
  );
  const implicationEdges = reqStage11IntJs(bundle.implication_edges, "implication_edges", 0);

  if (typeof bundle.lineage_verified !== "boolean") {
    throw new AuditError("WorkbenchSessionReceipt lineage_verified must be boolean");
  }

  const declRdg = requireSha256HexJs(bundle.receipt_digest, "receipt_digest");
  const body = { ...bundle };
  delete body.receipt_digest;
  const expRdg = domainDigest("vl.workbench-session.v1", body);
  if (declRdg !== expRdg) {
    throw new AuditError("WorkbenchSessionReceipt receipt_digest mismatch");
  }

  return {
    admission_mode: admissionMode,
    calibrator_observations: calibratorObservations,
    freshness_policy: freshnessPolicy,
    implication_edges: implicationEdges,
    journal_frame_count: journalFrameCount,
    journal_head_digest: journalHeadDigest,
    lineage_generation: lineageGeneration,
    lineage_verified: bundle.lineage_verified,
    mounted_handle_count: mountedHandleCount,
    operations_committed: operationsCommitted,
    operations_published: operationsPublished,
    receipt_digest: expRdg,
    session_id: bundle.session_id,
    status: "PASS",
    strong_pin_count: strongPinCount,
  };
}

export function auditObstructionRouteReceipt(bundle) {
  const expectedKeys = [
    "calibrator_score_ppm",
    "coupling_order_kappa",
    "domain_kind",
    "global_rank_or_backdoor",
    "independent_verified",
    "local_h1_blind",
    "problem_digest",
    "qstar_promoted",
    "receipt_digest",
    "route_id",
    "schema",
    "solver_backend",
    "source_pin_digest",
    "stratification",
    "verdict",
    "witness_digest",
  ];
  if (!hasExactKeysJs(bundle, expectedKeys)) {
    throw new AuditError("ObstructionRouteReceipt missing or unexpected top-level keys");
  }
  if (bundle.schema !== "vl.obstruction-route.v1") {
    throw new AuditError("Invalid ObstructionRouteReceipt schema");
  }
  if (typeof bundle.route_id !== "string" || !bundle.route_id.trim()) {
    throw new AuditError("ObstructionRouteReceipt route_id must be non-empty string");
  }

  const domainKind = bundle.domain_kind;
  if (typeof domainKind !== "string" || !OBSTRUCTION_DOMAIN_KINDS.has(domainKind)) {
    throw new AuditError(`ObstructionRouteReceipt invalid domain_kind: ${domainKind}`);
  }

  const stratification = bundle.stratification;
  if (typeof stratification !== "string" || !OBSTRUCTION_STRATIFICATIONS.has(stratification)) {
    throw new AuditError(`ObstructionRouteReceipt invalid stratification: ${stratification}`);
  }

  const verdict = bundle.verdict;
  if (typeof verdict !== "string" || !OBSTRUCTION_VERDICTS.has(verdict)) {
    throw new AuditError(`ObstructionRouteReceipt invalid verdict: ${verdict}`);
  }

  if (typeof bundle.solver_backend !== "string" || !bundle.solver_backend.trim()) {
    throw new AuditError("ObstructionRouteReceipt solver_backend must be non-empty string");
  }

  if (typeof bundle.independent_verified !== "boolean") {
    throw new AuditError("ObstructionRouteReceipt independent_verified must be boolean");
  }
  if (OBSTRUCTION_DECISIVE_VERDICTS.has(verdict) && bundle.independent_verified !== true) {
    throw new AuditError(
      `ObstructionRouteReceipt verdict ${verdict} requires independent_verified === true`
    );
  }

  if (typeof bundle.qstar_promoted !== "boolean") {
    throw new AuditError("ObstructionRouteReceipt qstar_promoted must be boolean");
  }

  const couplingOrderKappa = reqStage11IntJs(bundle.coupling_order_kappa, "coupling_order_kappa", 1);

  if (typeof bundle.local_h1_blind !== "boolean") {
    throw new AuditError("ObstructionRouteReceipt local_h1_blind must be boolean");
  }

  const globalRankOrBackdoor = reqStage11IntJs(
    bundle.global_rank_or_backdoor,
    "global_rank_or_backdoor",
    0
  );
  const calibratorScorePpm = reqStage11IntJs(
    bundle.calibrator_score_ppm,
    "calibrator_score_ppm",
    0
  );

  const sourcePinDigest = requireSha256HexJs(bundle.source_pin_digest, "source_pin_digest");
  const problemDigest = requireSha256HexJs(bundle.problem_digest, "problem_digest");
  const witnessDigest = requireSha256HexJs(bundle.witness_digest, "witness_digest");
  const declRdg = requireSha256HexJs(bundle.receipt_digest, "receipt_digest");

  const body = { ...bundle };
  delete body.receipt_digest;
  const expRdg = domainDigest("vl.obstruction-route.v1", body);
  if (declRdg !== expRdg) {
    throw new AuditError("ObstructionRouteReceipt receipt_digest mismatch");
  }

  return {
    calibrator_score_ppm: calibratorScorePpm,
    coupling_order_kappa: couplingOrderKappa,
    domain_kind: domainKind,
    global_rank_or_backdoor: globalRankOrBackdoor,
    independent_verified: bundle.independent_verified,
    local_h1_blind: bundle.local_h1_blind,
    problem_digest: problemDigest,
    qstar_promoted: bundle.qstar_promoted,
    receipt_digest: expRdg,
    route_id: bundle.route_id,
    solver_backend: bundle.solver_backend,
    source_pin_digest: sourcePinDigest,
    status: "PASS",
    stratification,
    verdict,
    witness_digest: witnessDigest,
  };
}

const INTERNET_VI_SOURCE_MODES = new Set(["live_internet", "offline_fixture"]);
const INTERNET_VI_TOKENIZER_KINDS = new Set(["sentencepiece_eg2", "byte_fallback"]);

export function auditInternetViReceipt(bundle) {
  const expectedKeys = [
    "bytes_fetched",
    "conditional_304_hits",
    "corpus_digest",
    "max_local_bytes",
    "mrr_after_ppm",
    "mrr_before_ppm",
    "peak_resident_bytes",
    "receipt_digest",
    "schema",
    "source_mode",
    "strong_pins_verified",
    "surgery_h1_after",
    "tokenizer_kind",
    "tokens_indexed",
    "urls_observed",
    "vi_session_id",
  ];
  if (!hasExactKeysJs(bundle, expectedKeys)) {
    throw new AuditError("InternetViReceipt missing or unexpected top-level keys");
  }
  if (bundle.schema !== "vl.internet-vi.v1") {
    throw new AuditError("Invalid InternetViReceipt schema");
  }
  if (typeof bundle.vi_session_id !== "string" || !bundle.vi_session_id.trim()) {
    throw new AuditError("InternetViReceipt vi_session_id must be non-empty string");
  }

  const sourceMode = bundle.source_mode;
  if (typeof sourceMode !== "string" || !INTERNET_VI_SOURCE_MODES.has(sourceMode)) {
    throw new AuditError(`InternetViReceipt invalid source_mode: ${sourceMode}`);
  }

  const urlsObserved = reqStage11IntJs(bundle.urls_observed, "urls_observed", 1);
  const strongPinsVerified = reqStage11IntJs(
    bundle.strong_pins_verified,
    "strong_pins_verified",
    0,
    urlsObserved
  );
  const conditional304Hits = reqStage11IntJs(
    bundle.conditional_304_hits,
    "conditional_304_hits",
    0
  );
  const bytesFetched = reqStage11IntJs(bundle.bytes_fetched, "bytes_fetched", 0);
  const maxLocalBytes = reqStage11IntJs(bundle.max_local_bytes, "max_local_bytes", 1);
  const peakResidentBytes = reqStage11IntJs(
    bundle.peak_resident_bytes,
    "peak_resident_bytes",
    0,
    maxLocalBytes
  );

  const tokenizerKind = bundle.tokenizer_kind;
  if (typeof tokenizerKind !== "string" || !INTERNET_VI_TOKENIZER_KINDS.has(tokenizerKind)) {
    throw new AuditError(`InternetViReceipt invalid tokenizer_kind: ${tokenizerKind}`);
  }

  const tokensIndexed = reqStage11IntJs(bundle.tokens_indexed, "tokens_indexed", 1);
  const mrrBeforePpm = reqStage11IntJs(bundle.mrr_before_ppm, "mrr_before_ppm", 0, 1000000);
  const mrrAfterPpm = reqStage11IntJs(bundle.mrr_after_ppm, "mrr_after_ppm", 0, 1000000);
  const surgeryH1After = reqStage11IntJs(bundle.surgery_h1_after, "surgery_h1_after", 0);

  const corpusDigest = requireSha256HexJs(bundle.corpus_digest, "corpus_digest");
  const declRdg = requireSha256HexJs(bundle.receipt_digest, "receipt_digest");

  const body = { ...bundle };
  delete body.receipt_digest;
  const expRdg = domainDigest("vl.internet-vi.v1", body);
  if (declRdg !== expRdg) {
    throw new AuditError("InternetViReceipt receipt_digest mismatch");
  }

  return {
    bytes_fetched: bytesFetched,
    conditional_304_hits: conditional304Hits,
    corpus_digest: corpusDigest,
    max_local_bytes: maxLocalBytes,
    mrr_after_ppm: mrrAfterPpm,
    mrr_before_ppm: mrrBeforePpm,
    peak_resident_bytes: peakResidentBytes,
    receipt_digest: expRdg,
    source_mode: sourceMode,
    status: "PASS",
    strong_pins_verified: strongPinsVerified,
    surgery_h1_after: surgeryH1After,
    tokenizer_kind: tokenizerKind,
    tokens_indexed: tokensIndexed,
    urls_observed: urlsObserved,
    vi_session_id: bundle.vi_session_id,
  };
}

export function auditBenchmarkScorecardReceipt(bundle) {
  const expectedKeys = [
    "all_checks_passed",
    "bqp64_collapse_ms",
    "bqp8_hankel_ms",
    "fwht_rust_speedup_milli",
    "internet_vi_mrr_gain_ppm",
    "php21_unsat_ms",
    "platform",
    "receipt_digest",
    "rust_native_loaded",
    "schema",
    "scorecard_id",
    "vlkc_jump_us",
    "wan_relay_refused_tampered",
    "wan_relay_verified_slices",
    "wasm_zero_import_verified",
  ];
  if (!hasExactKeysJs(bundle, expectedKeys)) {
    throw new AuditError("BenchmarkScorecardReceipt missing or unexpected top-level keys");
  }
  if (bundle.schema !== "vl.benchmark-scorecard.v1") {
    throw new AuditError("Invalid BenchmarkScorecardReceipt schema");
  }
  if (typeof bundle.scorecard_id !== "string" || !bundle.scorecard_id.trim()) {
    throw new AuditError("BenchmarkScorecardReceipt scorecard_id must be non-empty string");
  }
  if (typeof bundle.platform !== "string" || !bundle.platform.trim()) {
    throw new AuditError("BenchmarkScorecardReceipt platform must be non-empty string");
  }
  if (typeof bundle.rust_native_loaded !== "boolean") {
    throw new AuditError("BenchmarkScorecardReceipt rust_native_loaded must be boolean");
  }
  if (typeof bundle.wasm_zero_import_verified !== "boolean") {
    throw new AuditError("BenchmarkScorecardReceipt wasm_zero_import_verified must be boolean");
  }
  if (typeof bundle.all_checks_passed !== "boolean") {
    throw new AuditError("BenchmarkScorecardReceipt all_checks_passed must be boolean");
  }

  const vlkcJumpUs = reqStage11IntJs(bundle.vlkc_jump_us, "vlkc_jump_us", 0);
  const fwhtRustSpeedupMilli = reqStage11IntJs(
    bundle.fwht_rust_speedup_milli,
    "fwht_rust_speedup_milli",
    0
  );
  const php21UnsatMs = reqStage11IntJs(bundle.php21_unsat_ms, "php21_unsat_ms", 0);
  const bqp64CollapseMs = reqStage11IntJs(bundle.bqp64_collapse_ms, "bqp64_collapse_ms", 0);
  const bqp8HankelMs = reqStage11IntJs(bundle.bqp8_hankel_ms, "bqp8_hankel_ms", 0);
  const wanRelayVerifiedSlices = reqStage11IntJs(
    bundle.wan_relay_verified_slices,
    "wan_relay_verified_slices",
    0
  );
  const wanRelayRefusedTampered = reqStage11IntJs(
    bundle.wan_relay_refused_tampered,
    "wan_relay_refused_tampered",
    0
  );
  const internetViMrrGainPpm = reqStage11IntJs(
    bundle.internet_vi_mrr_gain_ppm,
    "internet_vi_mrr_gain_ppm",
    -1000000,
    1000000
  );

  if (!bundle.rust_native_loaded && fwhtRustSpeedupMilli !== 0) {
    throw new AuditError(
      "BenchmarkScorecardReceipt fwht_rust_speedup_milli must be 0 when rust_native_loaded is false"
    );
  }
  if (bundle.all_checks_passed) {
    if (wanRelayVerifiedSlices < 1) {
      throw new AuditError(
        "BenchmarkScorecardReceipt all_checks_passed=true requires wan_relay_verified_slices >= 1"
      );
    }
    if (wanRelayRefusedTampered < 1) {
      throw new AuditError(
        "BenchmarkScorecardReceipt all_checks_passed=true requires wan_relay_refused_tampered >= 1"
      );
    }
    if (internetViMrrGainPpm < 0) {
      throw new AuditError(
        "BenchmarkScorecardReceipt all_checks_passed=true requires internet_vi_mrr_gain_ppm >= 0"
      );
    }
  }

  const declRdg = requireSha256HexJs(bundle.receipt_digest, "receipt_digest");
  const body = { ...bundle };
  delete body.receipt_digest;
  const expRdg = domainDigest("vl.benchmark-scorecard.v1", body);
  if (declRdg !== expRdg) {
    throw new AuditError("BenchmarkScorecardReceipt receipt_digest mismatch");
  }

  return {
    all_checks_passed: bundle.all_checks_passed,
    bqp64_collapse_ms: bqp64CollapseMs,
    bqp8_hankel_ms: bqp8HankelMs,
    fwht_rust_speedup_milli: fwhtRustSpeedupMilli,
    internet_vi_mrr_gain_ppm: internetViMrrGainPpm,
    php21_unsat_ms: php21UnsatMs,
    platform: bundle.platform,
    receipt_digest: expRdg,
    rust_native_loaded: bundle.rust_native_loaded,
    scorecard_id: bundle.scorecard_id,
    status: "PASS",
    vlkc_jump_us: vlkcJumpUs,
    wan_relay_refused_tampered: wanRelayRefusedTampered,
    wan_relay_verified_slices: wanRelayVerifiedSlices,
    wasm_zero_import_verified: bundle.wasm_zero_import_verified,
  };
}

export function auditBootstrapManifestReceipt(bundle) {
  if (!bundle || typeof bundle !== "object" || Array.isArray(bundle)) {
    throw new AuditError("BootstrapManifest must be a JSON object");
  }
  const expectedKeys = [
    "active_nucleus",
    "boot_epoch",
    "boot_id",
    "chat_turns_count",
    "daemon_url",
    "external_spaces_count",
    "fleet_wal_entries",
    "memory_grounds_count",
    "mesh_registered_nodes",
    "receipt_digest",
    "registered_hooks",
    "resumed",
    "schema",
    "substrates_available",
    "wasm_sha256",
  ];
  const actualKeys = Object.keys(bundle).sort();
  if (actualKeys.length !== expectedKeys.length || actualKeys.some((k, i) => k !== expectedKeys[i])) {
    throw new AuditError("BootstrapManifest key set mismatch");
  }
  if (bundle.schema !== "vl.bootstrap-manifest.v1") {
    throw new AuditError("BootstrapManifest schema must be vl.bootstrap-manifest.v1");
  }
  if (typeof bundle.boot_id !== "string" || !/^[A-Za-z0-9._:@/-]{1,128}$/.test(bundle.boot_id)) {
    throw new AuditError("BootstrapManifest invalid boot_id");
  }
  if (!Number.isSafeInteger(bundle.boot_epoch) || bundle.boot_epoch < 1) {
    throw new AuditError("BootstrapManifest boot_epoch must be safe integer >= 1");
  }
  if (typeof bundle.resumed !== "boolean") {
    throw new AuditError("BootstrapManifest resumed must be boolean");
  }
  if (!["rust_native", "wasm_zero_import", "python_exact"].includes(bundle.active_nucleus)) {
    throw new AuditError(`BootstrapManifest invalid active_nucleus: ${bundle.active_nucleus}`);
  }
  if (
    !Array.isArray(bundle.substrates_available) ||
    bundle.substrates_available.length === 0 ||
    bundle.substrates_available.some((s) => typeof s !== "string" || !s.trim())
  ) {
    throw new AuditError("BootstrapManifest substrates_available must be non-empty string array");
  }
  if (typeof bundle.wasm_sha256 !== "string" || !/^[0-9a-f]{64}$/.test(bundle.wasm_sha256)) {
    throw new AuditError("BootstrapManifest invalid wasm_sha256");
  }
  if (typeof bundle.daemon_url !== "string") {
    throw new AuditError("BootstrapManifest daemon_url must be string");
  }
  for (const k of [
    "fleet_wal_entries",
    "mesh_registered_nodes",
    "memory_grounds_count",
    "external_spaces_count",
    "chat_turns_count",
  ]) {
    if (!Number.isSafeInteger(bundle[k]) || bundle[k] < 0) {
      throw new AuditError(`BootstrapManifest ${k} must be non-negative safe integer`);
    }
  }
  if (
    !bundle.registered_hooks ||
    typeof bundle.registered_hooks !== "object" ||
    Array.isArray(bundle.registered_hooks) ||
    Object.entries(bundle.registered_hooks).some(([k, v]) => typeof k !== "string" || typeof v !== "string")
  ) {
    throw new AuditError("BootstrapManifest registered_hooks must be string-to-string object");
  }
  if (typeof bundle.receipt_digest !== "string" || !/^[0-9a-f]{64}$/.test(bundle.receipt_digest)) {
    throw new AuditError("BootstrapManifest invalid receipt_digest");
  }
  const body = { ...bundle };
  delete body.receipt_digest;
  const expRdg = domainDigest("vl.bootstrap-manifest.v1", body);
  if (bundle.receipt_digest !== expRdg) {
    throw new AuditError("BootstrapManifest receipt_digest mismatch");
  }
  return {
    active_nucleus: bundle.active_nucleus,
    boot_epoch: bundle.boot_epoch,
    boot_id: bundle.boot_id,
    receipt_digest: expRdg,
    resumed: bundle.resumed,
    status: "PASS",
    wasm_sha256: bundle.wasm_sha256,
  };
}

export function auditChatTurnReceipt(bundle) {
  if (!bundle || typeof bundle !== "object" || Array.isArray(bundle)) {
    throw new AuditError("ChatTurnReceipt must be a JSON object");
  }
  const expectedKeys = [
    "epistemic_status",
    "execution_receipt_digest",
    "genomic_bucket_5adic",
    "genomic_hook",
    "intent_kind",
    "observer_hook",
    "prev_digest",
    "prompt_sha256",
    "receipt_digest",
    "response_sha256",
    "ribosome_hook",
    "schema",
    "session_id",
    "target_engine",
    "turn_seq",
  ];
  const actualKeys = Object.keys(bundle).sort();
  if (actualKeys.length !== expectedKeys.length || actualKeys.some((k, i) => k !== expectedKeys[i])) {
    throw new AuditError("ChatTurnReceipt key set mismatch");
  }
  if (bundle.schema !== "vl.chat-turn.v1") {
    throw new AuditError("ChatTurnReceipt schema must be vl.chat-turn.v1");
  }
  if (
    typeof bundle.session_id !== "string" ||
    !/^[A-Za-z0-9._-]{1,64}$/.test(bundle.session_id) ||
    bundle.session_id.includes("..")
  ) {
    throw new AuditError("ChatTurnReceipt invalid session_id");
  }
  if (!Number.isSafeInteger(bundle.turn_seq) || bundle.turn_seq < 1) {
    throw new AuditError("ChatTurnReceipt turn_seq must be safe integer >= 1");
  }
  for (const hf of ["prev_digest", "prompt_sha256", "execution_receipt_digest", "response_sha256", "receipt_digest"]) {
    if (typeof bundle[hf] !== "string" || !/^[0-9a-f]{64}$/.test(bundle[hf])) {
      throw new AuditError(`ChatTurnReceipt invalid ${hf}`);
    }
  }
  const validIntents = [
    "vllang_exec",
    "sequence_navigate",
    "ca_navigate",
    "capsule_navigate",
    "vdna_strand",
    "genomic_encode",
    "system_inspect",
    "nl_observe",
  ];
  if (!validIntents.includes(bundle.intent_kind)) {
    throw new AuditError(`ChatTurnReceipt invalid intent_kind: ${bundle.intent_kind}`);
  }
  if (!["certified_ground", "hypothesis", "refused"].includes(bundle.epistemic_status)) {
    throw new AuditError(`ChatTurnReceipt invalid epistemic_status: ${bundle.epistemic_status}`);
  }
  if (
    !Number.isSafeInteger(bundle.genomic_bucket_5adic) ||
    bundle.genomic_bucket_5adic < 0 ||
    bundle.genomic_bucket_5adic > 24
  ) {
    throw new AuditError("ChatTurnReceipt genomic_bucket_5adic must be integer in [0, 24]");
  }
  for (const sf of ["target_engine", "observer_hook", "genomic_hook", "ribosome_hook"]) {
    if (typeof bundle[sf] !== "string" || !bundle[sf].trim()) {
      throw new AuditError(`ChatTurnReceipt ${sf} must be non-empty string`);
    }
  }
  const body = { ...bundle };
  delete body.receipt_digest;
  const expRdg = domainDigest("vl.chat-turn.v1", body);
  if (bundle.receipt_digest !== expRdg) {
    throw new AuditError("ChatTurnReceipt receipt_digest mismatch");
  }
  return {
    epistemic_status: bundle.epistemic_status,
    genomic_bucket_5adic: bundle.genomic_bucket_5adic,
    intent_kind: bundle.intent_kind,
    receipt_digest: expRdg,
    session_id: bundle.session_id,
    status: "PASS",
    turn_seq: bundle.turn_seq,
  };
}

export function auditCrossWaveEvidenceReceipt(bundle) {
  if (!bundle || typeof bundle !== "object" || Array.isArray(bundle)) {
    throw new AuditError("CrossWaveEvidence must be a JSON object");
  }
  const expectedKeys = new Set([
    "admitted",
    "contains_float",
    "ecpu_qualification",
    "filevisor_constraints",
    "ifs_structural_evidence",
    "receipt_digest",
    "repos_composed",
    "schema",
    "source_binding",
    "status",
    "temp_model_graph",
    "vl_capsule_parity",
  ]);
  const keys = Object.keys(bundle);
  if (keys.length !== expectedKeys.size || !keys.every((k) => expectedKeys.has(k))) {
    throw new AuditError("CrossWaveEvidence key set mismatch");
  }
  if (bundle.schema !== "vl.cross-wave-evidence.v1") {
    throw new AuditError("CrossWaveEvidence schema must be vl.cross-wave-evidence.v1");
  }
  if (bundle.contains_float !== false) {
    throw new AuditError("CrossWaveEvidence must declare contains_float=false");
  }
  if (typeof bundle.admitted !== "boolean") {
    throw new AuditError("CrossWaveEvidence admitted must be boolean");
  }
  const validStatuses = new Set([
    "ADMITTED_AND_PARITY_VERIFIED",
    "REFUSED_OBSTRUCTION",
    "REFUSED_UNIDENTIFIED",
    "REFUSED_ECPU_GATE",
    "REFUSED_EXCEEDS_VLKC_WIDTH",
    "REFUSED_KOOPMAN_DIMENSION_WALL",
  ]);
  if (!validStatuses.has(bundle.status)) {
    throw new AuditError(`CrossWaveEvidence invalid status ${bundle.status}`);
  }
  if (bundle.admitted !== (bundle.status === "ADMITTED_AND_PARITY_VERIFIED")) {
    throw new AuditError("CrossWaveEvidence admitted/status contradiction");
  }
  if (
    !Array.isArray(bundle.repos_composed) ||
    bundle.repos_composed.length < 6 ||
    !bundle.repos_composed.every((r) => typeof r === "string" && r.trim().length > 0)
  ) {
    throw new AuditError("CrossWaveEvidence repos_composed must list >= 6 repos");
  }
  const isObj = (v) => Boolean(v) && typeof v === "object" && !Array.isArray(v);
  const sb = bundle.source_binding;
  const ifs = bundle.ifs_structural_evidence;
  const fv = bundle.filevisor_constraints;
  const ecpu = bundle.ecpu_qualification;
  const tmg = bundle.temp_model_graph;
  const vlp = bundle.vl_capsule_parity;
  if (!isObj(sb) || !isObj(ifs) || !isObj(fv) || !isObj(ecpu) || !isObj(tmg) || !isObj(vlp)) {
    throw new AuditError("CrossWaveEvidence sub-blocks must be JSON objects");
  }
  if (typeof sb.revision_sha256 !== "string" || !/^[0-9a-f]{64}$/.test(sb.revision_sha256)) {
    throw new AuditError("CrossWaveEvidence invalid source_binding.revision_sha256");
  }
  if (typeof fv.consistent !== "boolean") {
    throw new AuditError("CrossWaveEvidence filevisor_constraints.consistent must be boolean");
  }
  if (typeof ecpu.admission_status !== "string" || !ecpu.admission_status.trim()) {
    throw new AuditError("CrossWaveEvidence ecpu_qualification.admission_status must be non-empty string");
  }
  if (vlp.lifted !== bundle.admitted) {
    throw new AuditError("CrossWaveEvidence vl_capsule_parity.lifted must match admitted");
  }
  if (!isObj(tmg.gate_verdict) || tmg.gate_verdict.admitted !== bundle.admitted) {
    throw new AuditError("CrossWaveEvidence temp_model_graph.gate_verdict.admitted must match admitted");
  }
  if (bundle.admitted) {
    if (fv.consistent !== true) {
      throw new AuditError("CrossWaveEvidence admitted receipt must have consistent filevisor_constraints");
    }
    if (ecpu.admission_status !== "WINDOW_VERIFIED_ONLY") {
      throw new AuditError("CrossWaveEvidence admitted receipt must have ecpu admission_status=WINDOW_VERIFIED_ONLY");
    }
    if (vlp.ie_vlkc_bit_exact_match !== true) {
      throw new AuditError("CrossWaveEvidence admitted receipt must prove ie_vlkc_bit_exact_match=true");
    }
  } else if (bundle.status === "REFUSED_OBSTRUCTION" && fv.consistent !== false) {
    throw new AuditError("CrossWaveEvidence REFUSED_OBSTRUCTION must have filevisor_constraints.consistent=false");
  }
  if (typeof bundle.receipt_digest !== "string" || !/^[0-9a-f]{64}$/.test(bundle.receipt_digest)) {
    throw new AuditError("CrossWaveEvidence invalid receipt_digest");
  }
  const body = { ...bundle };
  delete body.receipt_digest;
  const expRdg = domainDigest("vl.cross-wave-evidence.v1", body);
  if (bundle.receipt_digest !== expRdg) {
    throw new AuditError("CrossWaveEvidence receipt_digest mismatch");
  }
  return {
    admitted: bundle.admitted,
    receipt_digest: expRdg,
    status: "PASS",
    verdict: bundle.status,
  };
}

export function auditCompoundingLoopReceipt(bundle) {
  if (!bundle || typeof bundle !== "object" || Array.isArray(bundle)) {
    throw new AuditError("CompoundingLoopReceipt must be a JSON object");
  }
  const expectedKeys = new Set([
    "admissible_domains",
    "adversarial_injected",
    "adversarial_refused",
    "cold_start_solve_rate_ppm",
    "cold_start_solved",
    "cold_start_total_evals",
    "compounding_gain_ppm",
    "compounding_solve_rate_ppm",
    "compounding_solved",
    "compounding_total_evals",
    "contains_float",
    "cycles",
    "final_gtnd_bytes",
    "final_gtnd_sha256",
    "final_library_digest",
    "forgetting_checks_total",
    "forgetting_regressions",
    "lean_contracts_verified",
    "lean_modules_sha256",
    "library_digest_preserved_on_refusals",
    "nonlinear_koopman_lifted_count",
    "receipt_digest",
    "repos_composed",
    "schema",
    "total_cycles",
  ]);
  const keys = Object.keys(bundle);
  if (keys.length !== expectedKeys.size || !keys.every((k) => expectedKeys.has(k))) {
    throw new AuditError("CompoundingLoopReceipt key set mismatch");
  }
  if (bundle.schema !== "vl.compounding-loop.v1") {
    throw new AuditError("CompoundingLoopReceipt schema must be vl.compounding-loop.v1");
  }
  if (bundle.contains_float !== false) {
    throw new AuditError("CompoundingLoopReceipt must declare contains_float=false");
  }
  if (bundle.lean_contracts_verified !== true || bundle.library_digest_preserved_on_refusals !== true) {
    throw new AuditError("CompoundingLoopReceipt lean_contracts_verified and library_digest_preserved_on_refusals must be true");
  }
  const reqInt = (val, label, lo = 0, hi = Number.MAX_SAFE_INTEGER) => {
    if (typeof val !== "number" || !Number.isSafeInteger(val) || val < lo || val > hi) {
      throw new AuditError(`CompoundingLoopReceipt invalid ${label}`);
    }
    return val;
  };
  const adm = reqInt(bundle.admissible_domains, "admissible_domains", 1);
  const coldS = reqInt(bundle.cold_start_solved, "cold_start_solved", 0, adm);
  const compS = reqInt(bundle.compounding_solved, "compounding_solved", 0, adm);
  const coldPpm = reqInt(bundle.cold_start_solve_rate_ppm, "cold_start_solve_rate_ppm", 0, 1000000);
  const compPpm = reqInt(bundle.compounding_solve_rate_ppm, "compounding_solve_rate_ppm", 0, 1000000);
  const gainPpm = reqInt(bundle.compounding_gain_ppm, "compounding_gain_ppm", -1000000, 1000000);
  if (BigInt(coldPpm) !== (BigInt(coldS) * 1000000n) / BigInt(adm)) {
    throw new AuditError("CompoundingLoopReceipt cold_start_solve_rate_ppm mismatch");
  }
  if (BigInt(compPpm) !== (BigInt(compS) * 1000000n) / BigInt(adm)) {
    throw new AuditError("CompoundingLoopReceipt compounding_solve_rate_ppm mismatch");
  }
  if (gainPpm !== compPpm - coldPpm) {
    throw new AuditError("CompoundingLoopReceipt compounding_gain_ppm mismatch");
  }
  const advInj = reqInt(bundle.adversarial_injected, "adversarial_injected", 0);
  const advRef = reqInt(bundle.adversarial_refused, "adversarial_refused", 0, advInj);
  if (advRef !== advInj) {
    throw new AuditError("CompoundingLoopReceipt must refuse all adversarial injections");
  }
  reqInt(bundle.cold_start_total_evals, "cold_start_total_evals", 0);
  reqInt(bundle.compounding_total_evals, "compounding_total_evals", 0);
  reqInt(bundle.final_gtnd_bytes, "final_gtnd_bytes", 0);
  const fChecks = reqInt(bundle.forgetting_checks_total, "forgetting_checks_total", 0);
  const fReg = reqInt(bundle.forgetting_regressions, "forgetting_regressions", 0, fChecks);
  if (fReg !== 0) {
    throw new AuditError("CompoundingLoopReceipt must have forgetting_regressions=0");
  }
  reqInt(bundle.nonlinear_koopman_lifted_count, "nonlinear_koopman_lifted_count", 0, adm);
  const totC = reqInt(bundle.total_cycles, "total_cycles", 1);
  if (adm + advInj !== totC) {
    throw new AuditError("CompoundingLoopReceipt admissible_domains + adversarial_injected must equal total_cycles");
  }
  if (!Array.isArray(bundle.cycles) || bundle.cycles.length !== totC) {
    throw new AuditError("CompoundingLoopReceipt cycles length mismatch");
  }
  for (let ci = 0; ci < bundle.cycles.length; ci++) {
    const cItem = bundle.cycles[ci];
    if (!cItem || typeof cItem !== "object" || Array.isArray(cItem)) {
      throw new AuditError(`CompoundingLoopReceipt cycles[${ci}] must be a JSON object`);
    }
    reqInt(cItem.cycle_index, `cycles[${ci}].cycle_index`, 1);
  }
  if (
    !Array.isArray(bundle.repos_composed) ||
    bundle.repos_composed.length < 6 ||
    !bundle.repos_composed.every((r) => typeof r === "string" && r.trim().length > 0)
  ) {
    throw new AuditError("CompoundingLoopReceipt repos_composed must list >= 6 repos");
  }
  for (const hf of ["final_gtnd_sha256", "final_library_digest", "receipt_digest"]) {
    if (typeof bundle[hf] !== "string" || !/^[0-9a-f]{64}$/.test(bundle[hf])) {
      throw new AuditError(`CompoundingLoopReceipt invalid ${hf}`);
    }
  }
  const lm = bundle.lean_modules_sha256;
  if (!lm || typeof lm !== "object" || Array.isArray(lm) || Object.keys(lm).length === 0) {
    throw new AuditError("CompoundingLoopReceipt lean_modules_sha256 must be non-empty object");
  }
  for (const [k, v] of Object.entries(lm)) {
    if (!k.trim() || typeof v !== "string" || !/^[0-9a-f]{64}$/.test(v)) {
      throw new AuditError(`CompoundingLoopReceipt invalid lean_modules_sha256.${k}`);
    }
  }
  const body = { ...bundle };
  delete body.receipt_digest;
  const expRdg = domainDigest("vl.compounding-loop.v1", body);
  if (bundle.receipt_digest !== expRdg) {
    throw new AuditError("CompoundingLoopReceipt receipt_digest mismatch");
  }
  return {
    compounding_gain_ppm: gainPpm,
    forgetting_regressions: fReg,
    receipt_digest: expRdg,
    status: "PASS",
    total_cycles: totC,
  };
}

export function auditFactoredKoopmanReceipt(bundle) {
  if (!bundle || typeof bundle !== "object" || Array.isArray(bundle)) {
    throw new AuditError("FactoredKoopmanReceipt must be a JSON object");
  }
  const expectedKeys = new Set([
    "admitted",
    "combinator_anf",
    "contains_float",
    "decomposition_kind",
    "factor_count",
    "factor_dims",
    "flat_wall_exceeded",
    "horizon_steps",
    "interpreters_verified",
    "lean_module_sha256",
    "max_capsule_dim",
    "parity_verified",
    "predicted_bit",
    "receipt_digest",
    "schema",
    "state_width",
    "status",
    "total_factored_dim",
  ]);
  const keys = Object.keys(bundle);
  if (keys.length !== expectedKeys.size || !keys.every((k) => expectedKeys.has(k))) {
    throw new AuditError("FactoredKoopmanReceipt key set mismatch");
  }
  if (bundle.schema !== "vl.factored-koopman.v1") {
    throw new AuditError("FactoredKoopmanReceipt schema must be vl.factored-koopman.v1");
  }
  if (bundle.contains_float !== false) {
    throw new AuditError("FactoredKoopmanReceipt must declare contains_float=false");
  }
  if (typeof bundle.admitted !== "boolean") {
    throw new AuditError("FactoredKoopmanReceipt admitted must be bool");
  }
  const verdict = bundle.status;
  if (verdict !== "ADMITTED_FACTORED_KOOPMAN" && verdict !== "REFUSED_IRREDUCIBLE_KOOPMAN_WALL") {
    throw new AuditError(`FactoredKoopmanReceipt invalid status ${verdict}`);
  }
  if (bundle.admitted !== (verdict === "ADMITTED_FACTORED_KOOPMAN")) {
    throw new AuditError("FactoredKoopmanReceipt admitted/status contradiction");
  }
  if (typeof bundle.flat_wall_exceeded !== "boolean") {
    throw new AuditError("FactoredKoopmanReceipt flat_wall_exceeded must be bool");
  }
  if (typeof bundle.parity_verified !== "boolean" || bundle.parity_verified !== bundle.admitted) {
    throw new AuditError("FactoredKoopmanReceipt parity_verified must match admitted");
  }
  const reqInt = (val, label, lo = 0, hi = Number.MAX_SAFE_INTEGER) => {
    if (typeof val !== "number" || !Number.isSafeInteger(val) || val < lo || val > hi) {
      throw new AuditError(`FactoredKoopmanReceipt invalid ${label}`);
    }
    return val;
  };
  reqInt(bundle.state_width, "state_width", 2);
  const maxDim = reqInt(bundle.max_capsule_dim, "max_capsule_dim", 1);
  reqInt(bundle.horizon_steps, "horizon_steps", 0);
  const fCount = reqInt(bundle.factor_count, "factor_count", 0);
  const totDim = reqInt(bundle.total_factored_dim, "total_factored_dim", 0);
  if (!Array.isArray(bundle.factor_dims) || bundle.factor_dims.length !== fCount) {
    throw new AuditError("FactoredKoopmanReceipt factor_dims length mismatch");
  }
  let sumDims = 0;
  for (let i = 0; i < bundle.factor_dims.length; i++) {
    sumDims += reqInt(bundle.factor_dims[i], `factor_dims[${i}]`, 1, maxDim);
  }
  if (sumDims !== totDim) {
    throw new AuditError("FactoredKoopmanReceipt total_factored_dim must equal sum(factor_dims)");
  }
  const validDkinds = new Set([
    "single_capsule",
    "invariant_closure_product",
    "skew_product_fiber",
    "additive_split",
    "refused_irreducible",
  ]);
  if (!validDkinds.has(bundle.decomposition_kind)) {
    throw new AuditError(`FactoredKoopmanReceipt invalid decomposition_kind ${bundle.decomposition_kind}`);
  }
  if (!Array.isArray(bundle.combinator_anf)) {
    throw new AuditError("FactoredKoopmanReceipt combinator_anf must be array");
  }
  for (let i = 0; i < bundle.combinator_anf.length; i++) {
    reqInt(bundle.combinator_anf[i], `combinator_anf[${i}]`, 0);
  }
  const interps = bundle.interpreters_verified;
  if (!Array.isArray(interps) || !interps.every((x) => typeof x === "string" && x.trim().length > 0)) {
    throw new AuditError("FactoredKoopmanReceipt interpreters_verified must be string array");
  }
  const sortedInterps = Array.from(new Set(interps)).sort(compareCodePoints);
  if (sortedInterps.length !== interps.length || interps.some((v, i) => v !== sortedInterps[i])) {
    throw new AuditError("FactoredKoopmanReceipt interpreters_verified must be strictly sorted unique");
  }
  const predBit = reqInt(bundle.predicted_bit, "predicted_bit", -1, 1);
  if (bundle.admitted) {
    if (fCount < 1 || bundle.decomposition_kind === "refused_irreducible") {
      throw new AuditError("Admitted FactoredKoopmanReceipt requires >=1 factor and valid decomposition_kind");
    }
    if (predBit !== 0 && predBit !== 1) {
      throw new AuditError("Admitted FactoredKoopmanReceipt predicted_bit must be 0 or 1");
    }
    if (!interps.includes("python")) {
      throw new AuditError("Admitted FactoredKoopmanReceipt must include python");
    }
  } else {
    if (
      fCount !== 0 ||
      bundle.decomposition_kind !== "refused_irreducible" ||
      predBit !== -1 ||
      interps.length !== 0 ||
      bundle.combinator_anf.length !== 0
    ) {
      throw new AuditError("Refused FactoredKoopmanReceipt must have empty factors/combinator/interpreters");
    }
  }
  requireSha256HexJs(bundle.lean_module_sha256, "lean_module_sha256");
  const declRdg = requireSha256HexJs(bundle.receipt_digest, "receipt_digest");
  const body = { ...bundle };
  delete body.receipt_digest;
  const expRdg = domainDigest("vl.factored-koopman.v1", body);
  if (declRdg !== expRdg) {
    throw new AuditError("FactoredKoopmanReceipt receipt_digest mismatch");
  }
  return {
    admitted: bundle.admitted,
    factor_count: fCount,
    receipt_digest: expRdg,
    status: "PASS",
    total_factored_dim: totDim,
    verdict,
  };
}

export function auditCarlemanFpCapsuleReceipt(bundle) {
  if (!bundle || typeof bundle !== "object" || Array.isArray(bundle)) {
    throw new AuditError("CarlemanFpCapsuleReceipt must be a JSON object");
  }
  const expectedKeys = new Set([
    "admitted",
    "carleman_dim",
    "contains_float",
    "degree",
    "discovery_method",
    "horizon_steps",
    "initial_capsule_digest",
    "interpreters_verified",
    "jumped_capsule_digest",
    "lean_module_sha256",
    "modulus_p",
    "predicted_state",
    "receipt_digest",
    "schema",
    "status",
    "three_way_parity_verified",
    "variety_verified",
  ]);
  const keys = Object.keys(bundle);
  if (keys.length !== expectedKeys.size || !keys.every((k) => expectedKeys.has(k))) {
    throw new AuditError("CarlemanFpCapsuleReceipt key set mismatch");
  }
  if (bundle.schema !== "vl.carleman-fp-capsule.v1") {
    throw new AuditError("CarlemanFpCapsuleReceipt schema must be vl.carleman-fp-capsule.v1");
  }
  if (bundle.contains_float !== false) {
    throw new AuditError("CarlemanFpCapsuleReceipt must declare contains_float=false");
  }
  if (typeof bundle.admitted !== "boolean") {
    throw new AuditError("CarlemanFpCapsuleReceipt admitted must be bool");
  }
  const verdict = bundle.status;
  const validStatuses = new Set([
    "ADMITTED_CARLEMAN_FP",
    "REFUSED_CARLEMAN_DIMENSION_WALL",
    "REFUSED_UNIDENTIFIED_FP_LAW",
  ]);
  if (!validStatuses.has(verdict)) {
    throw new AuditError(`CarlemanFpCapsuleReceipt invalid status ${verdict}`);
  }
  if (bundle.admitted !== (verdict === "ADMITTED_CARLEMAN_FP")) {
    throw new AuditError("CarlemanFpCapsuleReceipt admitted/status contradiction");
  }
  const reqInt = (val, label, lo = 0, hi = Number.MAX_SAFE_INTEGER) => {
    if (typeof val !== "number" || !Number.isSafeInteger(val) || val < lo || val > hi) {
      throw new AuditError(`CarlemanFpCapsuleReceipt invalid ${label}`);
    }
    return val;
  };
  const modP = reqInt(bundle.modulus_p, "modulus_p", 3, 0x7fffffff);
  if (!isPrimeJs(modP)) {
    throw new AuditError("CarlemanFpCapsuleReceipt modulus_p must be odd prime");
  }
  const cdim = reqInt(bundle.carleman_dim, "carleman_dim", 0);
  const deg = reqInt(bundle.degree, "degree", 0);
  reqInt(bundle.horizon_steps, "horizon_steps", 0);
  if (!["observed_unique_fit", "declared_polynomial", "refused"].includes(bundle.discovery_method)) {
    throw new AuditError(`CarlemanFpCapsuleReceipt invalid discovery_method ${bundle.discovery_method}`);
  }
  const interps = bundle.interpreters_verified;
  if (!Array.isArray(interps) || !interps.every((x) => typeof x === "string" && x.trim().length > 0)) {
    throw new AuditError("CarlemanFpCapsuleReceipt interpreters_verified must be string array");
  }
  const sortedInterps = Array.from(new Set(interps)).sort(compareCodePoints);
  if (sortedInterps.length !== interps.length || interps.some((v, i) => v !== sortedInterps[i])) {
    throw new AuditError("CarlemanFpCapsuleReceipt interpreters_verified must be strictly sorted unique");
  }
  const predState = bundle.predicted_state;
  if (!Array.isArray(predState)) {
    throw new AuditError("CarlemanFpCapsuleReceipt predicted_state must be array");
  }
  for (let i = 0; i < predState.length; i++) {
    reqInt(predState[i], `predicted_state[${i}]`, 0, modP - 1);
  }
  if (typeof bundle.three_way_parity_verified !== "boolean" || typeof bundle.variety_verified !== "boolean") {
    throw new AuditError("CarlemanFpCapsuleReceipt parity/variety flags must be bool");
  }
  if (bundle.admitted) {
    if (cdim < 1 || deg < 2 || bundle.discovery_method === "refused" || predState.length === 0) {
      throw new AuditError("Admitted CarlemanFpCapsuleReceipt requires carleman_dim>=1, degree>=2, non-empty predicted_state");
    }
    if (bundle.variety_verified !== true) {
      throw new AuditError("Admitted CarlemanFpCapsuleReceipt requires variety_verified=true");
    }
    const expTwp = ["python", "rust", "wasm"].every((k) => interps.includes(k));
    if (bundle.three_way_parity_verified !== expTwp) {
      throw new AuditError("CarlemanFpCapsuleReceipt three_way_parity_verified disagrees with interpreters_verified");
    }
    if (!interps.includes("python")) {
      throw new AuditError("Admitted CarlemanFpCapsuleReceipt must include python");
    }
  } else {
    if (
      cdim !== 0 ||
      deg !== 0 ||
      bundle.discovery_method !== "refused" ||
      predState.length !== 0 ||
      interps.length !== 0 ||
      bundle.three_way_parity_verified ||
      bundle.variety_verified
    ) {
      throw new AuditError("Refused CarlemanFpCapsuleReceipt must have zeroed dimensions and false flags");
    }
  }
  for (const hf of ["initial_capsule_digest", "jumped_capsule_digest", "lean_module_sha256"]) {
    requireSha256HexJs(bundle[hf], hf);
  }
  const declRdg = requireSha256HexJs(bundle.receipt_digest, "receipt_digest");
  const body = { ...bundle };
  delete body.receipt_digest;
  const expRdg = domainDigest("vl.carleman-fp-capsule.v1", body);
  if (declRdg !== expRdg) {
    throw new AuditError("CarlemanFpCapsuleReceipt receipt_digest mismatch");
  }
  return {
    admitted: bundle.admitted,
    carleman_dim: cdim,
    modulus_p: modP,
    receipt_digest: expRdg,
    status: "PASS",
    three_way_parity_verified: bundle.three_way_parity_verified,
    verdict,
  };
}

export function auditSiliconSkillReceipt(bundle) {
  if (!bundle || typeof bundle !== "object" || Array.isArray(bundle)) {
    throw new AuditError("SiliconSkillReceipt must be a JSON object");
  }
  const expectedKeys = new Set([
    "activations",
    "contains_float",
    "four_way_parity",
    "input_size",
    "layer_count",
    "lean_soundness",
    "module_name",
    "network_digest",
    "output_size",
    "receipt_digest",
    "schema",
    "skill_name",
    "status",
    "total_macs",
    "vdna_wasm",
    "verilog_rtl",
  ]);
  const keys = Object.keys(bundle);
  if (keys.length !== expectedKeys.size || !keys.every((k) => expectedKeys.has(k))) {
    throw new AuditError("SiliconSkillReceipt key set mismatch");
  }
  if (bundle.schema !== "vl.silicon-skill-receipt.v1") {
    throw new AuditError("SiliconSkillReceipt schema must be vl.silicon-skill-receipt.v1");
  }
  if (bundle.contains_float !== false) {
    throw new AuditError("SiliconSkillReceipt must declare contains_float=false");
  }
  if (typeof bundle.skill_name !== "string" || !bundle.skill_name.trim()) {
    throw new AuditError("SiliconSkillReceipt skill_name must be non-empty string");
  }
  if (typeof bundle.module_name !== "string" || !/^[A-Za-z_][A-Za-z0-9_]*$/.test(bundle.module_name)) {
    throw new AuditError("SiliconSkillReceipt module_name must be valid Verilog identifier");
  }
  const validStatuses = new Set([
    "VERIFIED_FOUR_WAY_SILICON_PARITY",
    "REFUSED_PARITY_MISMATCH",
    "REFUSED_FLOAT_CONTAMINATION",
    "REFUSED_SIMULATOR_UNAVAILABLE",
  ]);
  const verdict = bundle.status;
  if (!validStatuses.has(verdict)) {
    throw new AuditError(`SiliconSkillReceipt invalid status ${verdict}`);
  }
  const reqInt = (val, label, lo = 0, hi = Number.MAX_SAFE_INTEGER) => {
    if (typeof val !== "number" || !Number.isSafeInteger(val) || val < lo || val > hi) {
      throw new AuditError(`SiliconSkillReceipt invalid ${label}`);
    }
    return val;
  };
  const inputSize = reqInt(bundle.input_size, "input_size", 1, 16);
  const outputSize = reqInt(bundle.output_size, "output_size", 1, 16);
  const layerCount = reqInt(bundle.layer_count, "layer_count", 1, 64);
  reqInt(bundle.total_macs, "total_macs", 0);

  const validActs = new Set(["linear", "relu", "step", "hard_tanh", "pwl_tanh"]);
  if (!Array.isArray(bundle.activations) || bundle.activations.length !== layerCount) {
    throw new AuditError("SiliconSkillReceipt activations length must equal layer_count");
  }
  for (const a of bundle.activations) {
    if (typeof a !== "string" || !validActs.has(a)) {
      throw new AuditError(`SiliconSkillReceipt invalid activation ${a}`);
    }
  }
  requireSha256HexJs(bundle.network_digest, "network_digest");

  const lean = bundle.lean_soundness;
  if (!hasExactKeysJs(lean, ["lean_file_sha256", "module", "theorem", "zero_sorry_verified"])) {
    throw new AuditError("SiliconSkillReceipt invalid lean_soundness");
  }
  requireSha256HexJs(lean.lean_file_sha256, "lean_file_sha256");
  if (lean.module !== "VDNA.Q16LoweringSoundness") {
    throw new AuditError("SiliconSkillReceipt invalid lean_soundness.module");
  }
  if (typeof lean.theorem !== "string" || !lean.theorem.startsWith("VDNA.Q16LoweringSoundness.")) {
    throw new AuditError("SiliconSkillReceipt invalid lean_soundness.theorem");
  }
  if (typeof lean.zero_sorry_verified !== "boolean") {
    throw new AuditError("SiliconSkillReceipt zero_sorry_verified must be bool");
  }

  const vw = bundle.vdna_wasm;
  if (!hasExactKeysJs(vw, ["vdna_strand_sha256", "wasm_imports", "wasm_sha256"])) {
    throw new AuditError("SiliconSkillReceipt invalid vdna_wasm");
  }
  requireSha256HexJs(vw.vdna_strand_sha256, "vdna_strand_sha256");
  requireSha256HexJs(vw.wasm_sha256, "wasm_sha256");
  const wasmImports = reqInt(vw.wasm_imports, "wasm_imports", 0);

  const vrtl = bundle.verilog_rtl;
  if (
    !hasExactKeysJs(vrtl, [
      "iverilog_compiled",
      "iverilog_zero_warnings",
      "verilog_bytes",
      "verilog_sha256",
      "yosys_available",
      "yosys_status",
      "zero_float_audit",
    ])
  ) {
    throw new AuditError("SiliconSkillReceipt invalid verilog_rtl");
  }
  requireSha256HexJs(vrtl.verilog_sha256, "verilog_sha256");
  reqInt(vrtl.verilog_bytes, "verilog_bytes", 1);
  if (
    typeof vrtl.iverilog_compiled !== "boolean" ||
    typeof vrtl.iverilog_zero_warnings !== "boolean" ||
    typeof vrtl.yosys_available !== "boolean"
  ) {
    throw new AuditError("SiliconSkillReceipt verilog_rtl flags must be bool");
  }
  if (
    vrtl.yosys_status !== "VERIFIED_ZERO_FP_CELLS" &&
    vrtl.yosys_status !== "NOT_INSTALLED_STATIC_AST_AUDITED"
  ) {
    throw new AuditError(`SiliconSkillReceipt invalid yosys_status ${vrtl.yosys_status}`);
  }
  if (vrtl.yosys_available === false && vrtl.yosys_status === "VERIFIED_ZERO_FP_CELLS") {
    throw new AuditError("SiliconSkillReceipt yosys_status=VERIFIED_ZERO_FP_CELLS contradicts yosys_available=false");
  }
  const zfa = vrtl.zero_float_audit;
  if (!hasExactKeysJs(zfa, ["contains_float", "fp_violation_count", "status"])) {
    throw new AuditError("SiliconSkillReceipt invalid zero_float_audit");
  }
  if (typeof zfa.contains_float !== "boolean") {
    throw new AuditError("SiliconSkillReceipt zero_float_audit.contains_float must be bool");
  }
  const fpVc = reqInt(zfa.fp_violation_count, "fp_violation_count", 0);
  if (zfa.status !== "PASS" && zfa.status !== "FAIL_FLOAT_LEAK") {
    throw new AuditError("SiliconSkillReceipt invalid zero_float_audit.status");
  }
  if ((zfa.status === "PASS") !== (fpVc === 0 && zfa.contains_float === false)) {
    throw new AuditError("SiliconSkillReceipt zero_float_audit internal contradiction");
  }

  const fwp = bundle.four_way_parity;
  if (
    !hasExactKeysJs(fwp, [
      "all_four_substrates_bit_identical",
      "extreme_i32_vectors_included",
      "mismatches_py_vs_vdna_py",
      "mismatches_py_vs_verilog_rtl",
      "mismatches_py_vs_wasm0",
      "output_trace_digest",
      "vectors_tested",
    ])
  ) {
    throw new AuditError("SiliconSkillReceipt invalid four_way_parity");
  }
  const vecs = reqInt(fwp.vectors_tested, "vectors_tested", 1);
  const mmVp = reqInt(fwp.mismatches_py_vs_vdna_py, "mismatches_py_vs_vdna_py", 0, vecs);
  const mmW0 = reqInt(fwp.mismatches_py_vs_wasm0, "mismatches_py_vs_wasm0", 0, vecs);
  const mmRtl = reqInt(fwp.mismatches_py_vs_verilog_rtl, "mismatches_py_vs_verilog_rtl", 0, vecs);
  if (
    typeof fwp.extreme_i32_vectors_included !== "boolean" ||
    typeof fwp.all_four_substrates_bit_identical !== "boolean"
  ) {
    throw new AuditError("SiliconSkillReceipt parity flags must be bool");
  }
  requireSha256HexJs(fwp.output_trace_digest, "output_trace_digest");

  if (verdict === "VERIFIED_FOUR_WAY_SILICON_PARITY") {
    if (
      fwp.all_four_substrates_bit_identical !== true ||
      mmVp !== 0 ||
      mmW0 !== 0 ||
      mmRtl !== 0 ||
      wasmImports !== 0 ||
      vrtl.iverilog_compiled !== true ||
      vrtl.iverilog_zero_warnings !== true ||
      zfa.status !== "PASS" ||
      lean.zero_sorry_verified !== true
    ) {
      throw new AuditError("VERIFIED_FOUR_WAY_SILICON_PARITY contradicts parity/WASM0/RTL/Lean invariants");
    }
  } else if (fwp.all_four_substrates_bit_identical !== false) {
    throw new AuditError("Refused SiliconSkillReceipt must have all_four_substrates_bit_identical=false");
  }

  const declRdg = requireSha256HexJs(bundle.receipt_digest, "receipt_digest");
  const body = { ...bundle };
  delete body.receipt_digest;
  const expRdg = domainDigest("vl.silicon-skill-receipt.v1", body);
  if (declRdg !== expRdg) {
    throw new AuditError("SiliconSkillReceipt receipt_digest mismatch");
  }
  return {
    all_four_substrates_bit_identical: fwp.all_four_substrates_bit_identical,
    input_size: inputSize,
    layer_count: layerCount,
    output_size: outputSize,
    receipt_digest: expRdg,
    skill_name: bundle.skill_name,
    status: "PASS",
    vectors_tested: vecs,
    verdict,
  };
}

export function auditOnlineCompoundingReceipt(bundle) {
  if (!bundle || typeof bundle !== "object" || Array.isArray(bundle)) {
    throw new AuditError("OnlineCompoundingReceipt must be a JSON object");
  }
  const expectedKeys = [
    "cell0_federation",
    "cold_start_continuity",
    "contains_float",
    "eg2_gtnd_compounding",
    "http206_virtualization",
    "receipt_digest",
    "schema",
    "status",
  ];
  if (!hasExactKeysJs(bundle, expectedKeys)) {
    throw new AuditError("OnlineCompoundingReceipt key set mismatch");
  }
  if (bundle.schema !== "vl.online-compounding.v1") {
    throw new AuditError("OnlineCompoundingReceipt schema must be vl.online-compounding.v1");
  }
  if (bundle.contains_float !== false) {
    throw new AuditError("OnlineCompoundingReceipt must declare contains_float=false");
  }
  const verdict = bundle.status;
  if (verdict !== "VERIFIED_ONLINE_COMPOUNDING" && verdict !== "REFUSED_ONLINE_COMPOUNDING") {
    throw new AuditError(`OnlineCompoundingReceipt invalid status ${verdict}`);
  }
  const reqInt = (val, label, lo = 0, hi = Number.MAX_SAFE_INTEGER) => {
    if (typeof val !== "number" || !Number.isSafeInteger(val) || val < lo || val > hi) {
      throw new AuditError(`OnlineCompoundingReceipt invalid ${label}`);
    }
    return val;
  };

  const hv = bundle.http206_virtualization;
  if (
    !hasExactKeysJs(hv, [
      "external_total_bytes",
      "http_206_requests",
      "http_412_drift_refused",
      "http_412_server_responses",
      "library_uncorrupted_on_412",
      "local_bytes_transferred",
      "matroid_selected_sensor_count",
      "matroid_total_cost",
      "virtualization_ratio_x",
    ])
  ) {
    throw new AuditError("OnlineCompoundingReceipt invalid http206_virtualization");
  }
  const extB = reqInt(hv.external_total_bytes, "external_total_bytes", 1);
  const locB = reqInt(hv.local_bytes_transferred, "local_bytes_transferred", 1);
  const vratio = reqInt(hv.virtualization_ratio_x, "virtualization_ratio_x", 0);
  if (BigInt(vratio) !== BigInt(extB) / BigInt(locB)) {
    throw new AuditError("OnlineCompoundingReceipt virtualization_ratio_x mismatch");
  }
  reqInt(hv.http_206_requests, "http_206_requests", 1);
  const h412N = reqInt(hv.http_412_server_responses, "http_412_server_responses", 0);
  reqInt(hv.matroid_selected_sensor_count, "matroid_selected_sensor_count", 1);
  reqInt(hv.matroid_total_cost, "matroid_total_cost", 0);
  if (
    typeof hv.http_412_drift_refused !== "boolean" ||
    typeof hv.library_uncorrupted_on_412 !== "boolean"
  ) {
    throw new AuditError("OnlineCompoundingReceipt http_412 flags must be bool");
  }

  const eg = bundle.eg2_gtnd_compounding;
  if (
    !hasExactKeysJs(eg, [
      "avg_margin_gain_ppm",
      "domains_compounded",
      "final_gtnd_bytes",
      "final_gtnd_sha256",
      "max_base_lsb_drift",
      "max_prior_domain_lsb_drift",
      "recall_after_ppm",
      "recall_before_ppm",
      "sheaf_h1_ppm",
    ])
  ) {
    throw new AuditError("OnlineCompoundingReceipt invalid eg2_gtnd_compounding");
  }
  const doms = reqInt(eg.domains_compounded, "domains_compounded", 1);
  reqInt(eg.final_gtnd_bytes, "final_gtnd_bytes", 64);
  requireSha256HexJs(eg.final_gtnd_sha256, "final_gtnd_sha256");
  const rb = reqInt(eg.recall_before_ppm, "recall_before_ppm", 0, 1000000);
  const ra = reqInt(eg.recall_after_ppm, "recall_after_ppm", 0, 1000000);
  const mg = reqInt(eg.avg_margin_gain_ppm, "avg_margin_gain_ppm", -2000000, 2000000);
  const baseDrift = reqInt(eg.max_base_lsb_drift, "max_base_lsb_drift", 0);
  const priorDrift = reqInt(eg.max_prior_domain_lsb_drift, "max_prior_domain_lsb_drift", 0);
  const h1Ppm = reqInt(eg.sheaf_h1_ppm, "sheaf_h1_ppm", 0);

  const cs = bundle.cold_start_continuity;
  if (
    !hasExactKeysJs(cs, [
      "cold_start_distinct_pid",
      "holonomy_chain_verified_on_resume",
      "lineage_generation_after",
      "reorder_tamper_refused",
      "rollback_tamper_refused",
      "torn_tail_detected_and_truncated",
      "total_epochs_committed",
    ])
  ) {
    throw new AuditError("OnlineCompoundingReceipt invalid cold_start_continuity");
  }
  for (const bf of [
    "cold_start_distinct_pid",
    "holonomy_chain_verified_on_resume",
    "reorder_tamper_refused",
    "rollback_tamper_refused",
    "torn_tail_detected_and_truncated",
  ]) {
    if (typeof cs[bf] !== "boolean") {
      throw new AuditError(`OnlineCompoundingReceipt cold_start_continuity.${bf} must be bool`);
    }
  }
  reqInt(cs.lineage_generation_after, "lineage_generation_after", 1);
  const epochs = reqInt(cs.total_epochs_committed, "total_epochs_committed", 1);

  const c0 = bundle.cell0_federation;
  if (!hasExactKeysJs(c0, ["atlas_digest", "capabilities_published", "public_safe"])) {
    throw new AuditError("OnlineCompoundingReceipt invalid cell0_federation");
  }
  requireSha256HexJs(c0.atlas_digest, "atlas_digest");
  reqInt(c0.capabilities_published, "capabilities_published", 1);
  if (typeof c0.public_safe !== "boolean") {
    throw new AuditError("OnlineCompoundingReceipt cell0_federation.public_safe must be bool");
  }

  if (verdict === "VERIFIED_ONLINE_COMPOUNDING") {
    if (
      vratio < 1000 ||
      hv.http_412_drift_refused !== true ||
      h412N < 1 ||
      hv.library_uncorrupted_on_412 !== true ||
      ra <= rb ||
      mg <= 0 ||
      baseDrift !== 0 ||
      priorDrift !== 0 ||
      h1Ppm !== 0 ||
      cs.cold_start_distinct_pid !== true ||
      cs.torn_tail_detected_and_truncated !== true ||
      cs.holonomy_chain_verified_on_resume !== true ||
      cs.reorder_tamper_refused !== true ||
      cs.rollback_tamper_refused !== true ||
      epochs !== doms ||
      c0.public_safe !== true
    ) {
      throw new AuditError("VERIFIED_ONLINE_COMPOUNDING contradicts Stage 23 invariants");
    }
  }

  const declRdg = requireSha256HexJs(bundle.receipt_digest, "receipt_digest");
  const body = { ...bundle };
  delete body.receipt_digest;
  const expRdg = domainDigest("vl.online-compounding.v1", body);
  if (declRdg !== expRdg) {
    throw new AuditError("OnlineCompoundingReceipt receipt_digest mismatch");
  }
  return {
    avg_margin_gain_ppm: mg,
    domains_compounded: doms,
    receipt_digest: expRdg,
    status: "PASS",
    verdict,
    virtualization_ratio_x: vratio,
  };
}

export function auditOntologyExtensionReceipt(bundle) {
  if (!bundle || typeof bundle !== "object" || Array.isArray(bundle)) {
    throw new AuditError("OntologyExtensionReceipt must be a JSON object");
  }
  const expectedKeys = [
    "contains_float",
    "irreducible_control",
    "lean_proof",
    "linear_covering_extension",
    "receipt_digest",
    "schema",
    "sheaf_covering_extensions",
    "status",
  ];
  if (!hasExactKeysJs(bundle, expectedKeys)) {
    throw new AuditError("OntologyExtensionReceipt key set mismatch");
  }
  if (bundle.schema !== "vl.ontology-extension.v1") {
    throw new AuditError("OntologyExtensionReceipt schema must be vl.ontology-extension.v1");
  }
  if (bundle.contains_float !== false) {
    throw new AuditError("OntologyExtensionReceipt must declare contains_float=false");
  }
  const verdict = bundle.status;
  if (
    verdict !== "COVERING_EXTENSION_SYNTHESIZED" &&
    verdict !== "IRREDUCIBLE_CONTRADICTION" &&
    verdict !== "ALREADY_FLAT_CONSISTENT"
  ) {
    throw new AuditError(`OntologyExtensionReceipt invalid status ${verdict}`);
  }
  const reqInt = (val, label, lo = 0, hi = Number.MAX_SAFE_INTEGER) => {
    if (typeof val !== "number" || !Number.isSafeInteger(val) || val < lo || val > hi) {
      throw new AuditError(`OntologyExtensionReceipt invalid ${label}`);
    }
    return val;
  };

  const lp = bundle.lean_proof;
  if (!hasExactKeysJs(lp, ["lean_file_sha256", "module", "zero_sorry_verified"])) {
    throw new AuditError("OntologyExtensionReceipt invalid lean_proof");
  }
  requireSha256HexJs(lp.lean_file_sha256, "lean_file_sha256");
  if (lp.module !== "VLMath.Core.ObstructionCoveringExtension") {
    throw new AuditError("OntologyExtensionReceipt invalid lean_proof.module");
  }
  if (typeof lp.zero_sorry_verified !== "boolean") {
    throw new AuditError("OntologyExtensionReceipt zero_sorry_verified must be bool");
  }

  const validOntStatuses = new Set([
    "COVERING_EXTENSION_SYNTHESIZED",
    "IRREDUCIBLE_CONTRADICTION",
    "ALREADY_FLAT_CONSISTENT",
  ]);
  const ic = bundle.irreducible_control;
  if (!hasExactKeysJs(ic, ["contradiction_refused", "lifted_consistent", "status"])) {
    throw new AuditError("OntologyExtensionReceipt invalid irreducible_control");
  }
  if (typeof ic.contradiction_refused !== "boolean" || typeof ic.lifted_consistent !== "boolean") {
    throw new AuditError("OntologyExtensionReceipt irreducible_control flags must be bool");
  }
  if (typeof ic.status !== "string" || !validOntStatuses.has(ic.status)) {
    throw new AuditError("OntologyExtensionReceipt invalid irreducible_control.status");
  }

  const lc = bundle.linear_covering_extension;
  if (
    !hasExactKeysJs(lc, [
      "base_augmented_rank",
      "base_rank",
      "extended_rank",
      "extension_dims_added",
      "flat_consistent",
      "lam_dot_latent_col_nonzero",
      "lifted_consistent",
      "prior_subsystem_max_drift",
      "q16_network_digest",
      "q16_regime_mismatches",
      "status",
      "vlkc_capsule_digest",
    ])
  ) {
    throw new AuditError("OntologyExtensionReceipt invalid linear_covering_extension");
  }
  const br = reqInt(lc.base_rank, "base_rank", 0);
  const bar = reqInt(lc.base_augmented_rank, "base_augmented_rank", br);
  const er = reqInt(lc.extended_rank, "extended_rank", br);
  const dimsAdded = reqInt(lc.extension_dims_added, "extension_dims_added", 0);
  const priorDrift = reqInt(lc.prior_subsystem_max_drift, "prior_subsystem_max_drift", 0);
  const q16Mm = reqInt(lc.q16_regime_mismatches, "q16_regime_mismatches", 0);
  requireSha256HexJs(lc.q16_network_digest, "q16_network_digest");
  requireSha256HexJs(lc.vlkc_capsule_digest, "vlkc_capsule_digest");
  for (const bf of ["flat_consistent", "lam_dot_latent_col_nonzero", "lifted_consistent"]) {
    if (typeof lc[bf] !== "boolean") {
      throw new AuditError(`OntologyExtensionReceipt linear_covering_extension.${bf} must be bool`);
    }
  }
  if (typeof lc.status !== "string" || !validOntStatuses.has(lc.status)) {
    throw new AuditError("OntologyExtensionReceipt invalid linear_covering_extension.status");
  }

  const sce = bundle.sheaf_covering_extensions;
  if (!hasExactKeysJs(sce, ["additive_cycle_p5", "mobius_cycle_p7"])) {
    throw new AuditError("OntologyExtensionReceipt invalid sheaf_covering_extensions");
  }
  for (const [kname, expectedTriv] of [
    ["additive_cycle_p5", 0],
    ["mobius_cycle_p7", 1],
  ]) {
    const sc = sce[kname];
    if (
      !hasExactKeysJs(sc, [
        "base_patch_max_drift",
        "cover_sheets",
        "flat_h1_nonzero",
        "lifted_h1_zero",
        "monodromy_flat",
        "monodromy_lifted",
        "status",
      ])
    ) {
      throw new AuditError(`OntologyExtensionReceipt invalid sheaf_covering_extensions.${kname}`);
    }
    const sheets = reqInt(sc.cover_sheets, `${kname}.cover_sheets`, 1);
    const bpDrift = reqInt(sc.base_patch_max_drift, `${kname}.base_patch_max_drift`, 0);
    const mflat = reqInt(sc.monodromy_flat, `${kname}.monodromy_flat`, 0);
    const mlift = reqInt(sc.monodromy_lifted, `${kname}.monodromy_lifted`, 0);
    if (typeof sc.flat_h1_nonzero !== "boolean" || typeof sc.lifted_h1_zero !== "boolean") {
      throw new AuditError(`OntologyExtensionReceipt ${kname} h1 flags must be bool`);
    }
    if (typeof sc.status !== "string" || !validOntStatuses.has(sc.status)) {
      throw new AuditError(`OntologyExtensionReceipt invalid ${kname}.status`);
    }
    if (verdict === "COVERING_EXTENSION_SYNTHESIZED") {
      if (
        sc.flat_h1_nonzero !== true ||
        sc.lifted_h1_zero !== true ||
        sheets < 2 ||
        bpDrift !== 0 ||
        mflat === expectedTriv ||
        mlift !== expectedTriv ||
        sc.status !== "COVERING_EXTENSION_SYNTHESIZED"
      ) {
        throw new AuditError(`OntologyExtensionReceipt ${kname} violates covering trivialization`);
      }
    }
  }

  if (verdict === "COVERING_EXTENSION_SYNTHESIZED") {
    if (
      lp.zero_sorry_verified !== true ||
      ic.contradiction_refused !== true ||
      ic.lifted_consistent !== false ||
      ic.status !== "IRREDUCIBLE_CONTRADICTION" ||
      lc.flat_consistent !== false ||
      bar <= br ||
      dimsAdded < 1 ||
      er < bar ||
      lc.lam_dot_latent_col_nonzero !== true ||
      lc.lifted_consistent !== true ||
      priorDrift !== 0 ||
      q16Mm !== 0 ||
      lc.status !== "COVERING_EXTENSION_SYNTHESIZED"
    ) {
      throw new AuditError("COVERING_EXTENSION_SYNTHESIZED contradicts Stage 24 invariants");
    }
  } else if (verdict === "IRREDUCIBLE_CONTRADICTION") {
    if (lc.lifted_consistent !== false) {
      throw new AuditError("IRREDUCIBLE_CONTRADICTION must have linear_covering_extension.lifted_consistent=false");
    }
  }

  const declRdg = requireSha256HexJs(bundle.receipt_digest, "receipt_digest");
  const body = { ...bundle };
  delete body.receipt_digest;
  const expRdg = domainDigest("vl.ontology-extension.v1", body);
  if (declRdg !== expRdg) {
    throw new AuditError("OntologyExtensionReceipt receipt_digest mismatch");
  }
  return {
    extension_dims_added: dimsAdded,
    irreducible_refused: ic.contradiction_refused,
    receipt_digest: expRdg,
    status: "PASS",
    verdict,
  };
}

export function auditIntentionNavigationReceipt(bundle) {
  if (!bundle || typeof bundle !== "object" || Array.isArray(bundle)) {
    throw new AuditError("IntentionNavigationReceipt must be a JSON object");
  }
  const expectedKeys = [
    "contains_float",
    "family1_entangled_nfsr",
    "family2_xor_sat_krawtchouk",
    "family3_temp_cofactor_quotient",
    "lean_proof",
    "lossy_reframing_refused",
    "receipt_digest",
    "schema",
    "status",
    "transforms_verified",
  ];
  if (!hasExactKeysJs(bundle, expectedKeys)) {
    throw new AuditError("IntentionNavigationReceipt key set mismatch");
  }
  if (bundle.schema !== "vl.intention-navigation.v1") {
    throw new AuditError("IntentionNavigationReceipt schema must be vl.intention-navigation.v1");
  }
  if (bundle.contains_float !== false) {
    throw new AuditError("IntentionNavigationReceipt must declare contains_float=false");
  }
  const verdict = bundle.status;
  if (verdict !== "ADMITTED_ACTION_SUFFICIENT_REFRAMING" && verdict !== "REFUSED_LOSSY_REFRAMING") {
    throw new AuditError(`IntentionNavigationReceipt invalid status ${verdict}`);
  }
  if (typeof bundle.lossy_reframing_refused !== "boolean") {
    throw new AuditError("IntentionNavigationReceipt lossy_reframing_refused must be bool");
  }
  const validTransforms = new Set([
    "Krawtchouk_symmetrization",
    "cofactor_split",
    "dual_polar_reframe",
    "fiber_quotient",
    "invertible_GF2_basis",
  ]);
  const tv = bundle.transforms_verified;
  if (!Array.isArray(tv) || tv.length === 0) {
    throw new AuditError("IntentionNavigationReceipt transforms_verified must be non-empty array");
  }
  const sortedTv = Array.from(new Set(tv)).sort(compareCodePoints);
  if (sortedTv.length !== tv.length || tv.some((v, i) => v !== sortedTv[i])) {
    throw new AuditError("IntentionNavigationReceipt transforms_verified must be sorted unique");
  }
  for (const t of tv) {
    if (typeof t !== "string" || !validTransforms.has(t)) {
      throw new AuditError(`IntentionNavigationReceipt invalid transform ${t}`);
    }
  }
  const reqInt = (val, label, lo = 0, hi = Number.MAX_SAFE_INTEGER) => {
    if (typeof val !== "number" || !Number.isSafeInteger(val) || val < lo || val > hi) {
      throw new AuditError(`IntentionNavigationReceipt invalid ${label}`);
    }
    return val;
  };
  const lp = bundle.lean_proof;
  if (!hasExactKeysJs(lp, ["lean_file_sha256", "module", "zero_sorry_verified"])) {
    throw new AuditError("IntentionNavigationReceipt invalid lean_proof");
  }
  requireSha256HexJs(lp.lean_file_sha256, "lean_file_sha256");
  if (lp.module !== "VLMath.Core.IntentionReframingSoundness") {
    throw new AuditError("IntentionNavigationReceipt invalid lean_proof.module");
  }
  if (typeof lp.zero_sorry_verified !== "boolean") {
    throw new AuditError("IntentionNavigationReceipt zero_sorry_verified must be bool");
  }

  const validNavStatuses = new Set(["ADMITTED_ACTION_SUFFICIENT_REFRAMING", "REFUSED_LOSSY_REFRAMING"]);
  const f1 = bundle.family1_entangled_nfsr;
  if (
    !hasExactKeysJs(f1, [
      "anf_monomials_after",
      "anf_monomials_before",
      "core_subspace_dim",
      "external_checker_verified",
      "horizon_predicted_bit",
      "horizon_steps",
      "koopman_dim_after",
      "koopman_dim_before_cap",
      "naive_hit_koopman_wall",
      "state_width",
      "status",
      "transform",
    ])
  ) {
    throw new AuditError("IntentionNavigationReceipt invalid family1_entangled_nfsr");
  }
  const kAfter = reqInt(f1.koopman_dim_after, "koopman_dim_after", 1, 512);
  const kBefore = reqInt(f1.koopman_dim_before_cap, "koopman_dim_before_cap", 1);
  reqInt(f1.anf_monomials_after, "anf_monomials_after", 0);
  reqInt(f1.anf_monomials_before, "anf_monomials_before", 0);
  reqInt(f1.core_subspace_dim, "core_subspace_dim", 1);
  reqInt(f1.horizon_predicted_bit, "horizon_predicted_bit", 0, 1);
  reqInt(f1.horizon_steps, "horizon_steps", 0);
  reqInt(f1.state_width, "state_width", 1);
  if (typeof f1.external_checker_verified !== "boolean" || typeof f1.naive_hit_koopman_wall !== "boolean") {
    throw new AuditError("IntentionNavigationReceipt family1 bool flags invalid");
  }
  if (typeof f1.status !== "string" || !validNavStatuses.has(f1.status)) {
    throw new AuditError("IntentionNavigationReceipt family1 invalid status");
  }
  if (typeof f1.transform !== "string" || !validTransforms.has(f1.transform)) {
    throw new AuditError("IntentionNavigationReceipt family1 invalid transform");
  }

  const f2 = bundle.family2_xor_sat_krawtchouk;
  if (
    !hasExactKeysJs(f2, [
      "dual_polar_external_verified",
      "dual_polar_naive_nodes",
      "dual_polar_naive_status",
      "dual_polar_pivot_steps",
      "dual_polar_vars",
      "krawtchouk_naive_states",
      "krawtchouk_orbits_checked",
      "krawtchouk_unsat_certified",
      "status",
      "transforms",
    ])
  ) {
    throw new AuditError("IntentionNavigationReceipt invalid family2_xor_sat_krawtchouk");
  }
  const pivots = reqInt(f2.dual_polar_pivot_steps, "dual_polar_pivot_steps", 1);
  const naiveNodes = reqInt(f2.dual_polar_naive_nodes, "dual_polar_naive_nodes", 1);
  reqInt(f2.dual_polar_vars, "dual_polar_vars", 1);
  const orbits = reqInt(f2.krawtchouk_orbits_checked, "krawtchouk_orbits_checked", 1);
  const naiveStates = reqInt(f2.krawtchouk_naive_states, "krawtchouk_naive_states", 2);
  if (typeof f2.dual_polar_external_verified !== "boolean" || typeof f2.krawtchouk_unsat_certified !== "boolean") {
    throw new AuditError("IntentionNavigationReceipt family2 bool flags invalid");
  }
  if (typeof f2.dual_polar_naive_status !== "string" || !f2.dual_polar_naive_status.trim()) {
    throw new AuditError("IntentionNavigationReceipt family2 invalid dual_polar_naive_status");
  }
  if (typeof f2.status !== "string" || !validNavStatuses.has(f2.status)) {
    throw new AuditError("IntentionNavigationReceipt family2 invalid status");
  }
  if (!Array.isArray(f2.transforms) || !f2.transforms.every((t) => typeof t === "string" && validTransforms.has(t))) {
    throw new AuditError("IntentionNavigationReceipt family2 invalid transforms");
  }

  const f3 = bundle.family3_temp_cofactor_quotient;
  if (
    !hasExactKeysJs(f3, [
      "cofactor_slice_cardinality",
      "dropped_irrelevant_dims",
      "external_checker_verified",
      "lifted_mismatches",
      "lossy_collision_witness",
      "lossy_reframing_refused",
      "naive_best_correct_of_16",
      "naive_monolithic_solved",
      "navigable_compute_fibre_states",
      "original_domain_cardinality",
      "q16_network_digest",
      "quotient_cardinality",
      "status",
      "transforms",
    ])
  ) {
    throw new AuditError("IntentionNavigationReceipt invalid family3_temp_cofactor_quotient");
  }
  const origCard = reqInt(f3.original_domain_cardinality, "original_domain_cardinality", 2);
  const quotCard = reqInt(f3.quotient_cardinality, "quotient_cardinality", 1);
  const cofCard = reqInt(f3.cofactor_slice_cardinality, "cofactor_slice_cardinality", 1);
  const liftedMm = reqInt(f3.lifted_mismatches, "lifted_mismatches", 0);
  reqInt(f3.naive_best_correct_of_16, "naive_best_correct_of_16", 0, 16);
  reqInt(f3.navigable_compute_fibre_states, "navigable_compute_fibre_states", 1);
  requireSha256HexJs(f3.q16_network_digest, "q16_network_digest");
  if (
    typeof f3.external_checker_verified !== "boolean" ||
    typeof f3.lossy_reframing_refused !== "boolean" ||
    typeof f3.naive_monolithic_solved !== "boolean"
  ) {
    throw new AuditError("IntentionNavigationReceipt family3 bool flags invalid");
  }
  if (!Array.isArray(f3.dropped_irrelevant_dims) || !f3.dropped_irrelevant_dims.every((d) => Number.isSafeInteger(d) && d >= 0)) {
    throw new AuditError("IntentionNavigationReceipt family3 dropped_irrelevant_dims invalid");
  }
  if (
    f3.lossy_collision_witness !== null &&
    (!Array.isArray(f3.lossy_collision_witness) ||
      f3.lossy_collision_witness.length !== 2 ||
      !f3.lossy_collision_witness.every((x) => Number.isSafeInteger(x) && x >= 0))
  ) {
    throw new AuditError("IntentionNavigationReceipt family3 lossy_collision_witness invalid");
  }
  if (typeof f3.status !== "string" || !validNavStatuses.has(f3.status)) {
    throw new AuditError("IntentionNavigationReceipt family3 invalid status");
  }
  if (!Array.isArray(f3.transforms) || !f3.transforms.every((t) => typeof t === "string" && validTransforms.has(t))) {
    throw new AuditError("IntentionNavigationReceipt family3 invalid transforms");
  }

  if (verdict === "ADMITTED_ACTION_SUFFICIENT_REFRAMING") {
    if (
      lp.zero_sorry_verified !== true ||
      bundle.lossy_reframing_refused !== true ||
      f1.external_checker_verified !== true ||
      f1.naive_hit_koopman_wall !== true ||
      kAfter >= kBefore ||
      f2.dual_polar_external_verified !== true ||
      pivots >= naiveNodes ||
      f2.krawtchouk_unsat_certified !== true ||
      orbits >= naiveStates ||
      f3.external_checker_verified !== true ||
      f3.lossy_reframing_refused !== true ||
      liftedMm !== 0 ||
      !(cofCard < quotCard && quotCard < origCard)
    ) {
      throw new AuditError("ADMITTED_ACTION_SUFFICIENT_REFRAMING contradicts Stage 25 invariants");
    }
  } else if (bundle.lossy_reframing_refused !== true) {
    throw new AuditError("REFUSED_LOSSY_REFRAMING must have lossy_reframing_refused=true");
  }

  const declRdg = requireSha256HexJs(bundle.receipt_digest, "receipt_digest");
  const body = { ...bundle };
  delete body.receipt_digest;
  const expRdg = domainDigest("vl.intention-navigation.v1", body);
  if (declRdg !== expRdg) {
    throw new AuditError("IntentionNavigationReceipt receipt_digest mismatch");
  }
  return {
    koopman_dim_after: kAfter,
    lossy_reframing_refused: bundle.lossy_reframing_refused,
    receipt_digest: expRdg,
    status: "PASS",
    transforms_count: tv.length,
    verdict,
  };
}

export function auditPolyphonicBridgeReceipt(bundle) {
  if (!bundle || typeof bundle !== "object" || Array.isArray(bundle)) {
    throw new AuditError("PolyphonicBridgeReceipt must be a JSON object");
  }
  const expectedKeys = [
    "byzantine_defense",
    "commons_merge",
    "contains_float",
    "holonomy_sealing",
    "perspective_bridge",
    "receipt_digest",
    "schema",
    "status",
  ];
  if (!hasExactKeysJs(bundle, expectedKeys)) {
    throw new AuditError("PolyphonicBridgeReceipt key set mismatch");
  }
  if (bundle.schema !== "vl.polyphonic-bridge.v1") {
    throw new AuditError("PolyphonicBridgeReceipt schema must be vl.polyphonic-bridge.v1");
  }
  if (bundle.contains_float !== false) {
    throw new AuditError("PolyphonicBridgeReceipt must declare contains_float=false");
  }
  const verdict = bundle.status;
  if (verdict !== "VERIFIED_POLYPHONIC_COMMONS" && verdict !== "REFUSED_POLYPHONIC_COMMONS") {
    throw new AuditError(`PolyphonicBridgeReceipt invalid status ${verdict}`);
  }
  const reqInt = (val, label, lo = 0, hi = Number.MAX_SAFE_INTEGER) => {
    if (typeof val !== "number" || !Number.isSafeInteger(val) || val < lo || val > hi) {
      throw new AuditError(`PolyphonicBridgeReceipt invalid ${label}`);
    }
    return val;
  };

  const cm = bundle.commons_merge;
  if (
    !hasExactKeysJs(cm, [
      "base_lsb_drift",
      "commons_gtnd_bytes",
      "commons_gtnd_sha256",
      "distinct_worker_pids",
      "honest_minds_count",
      "honest_sheaf_h1_ppm",
      "max_honest_local_forgetting_lsb",
    ])
  ) {
    throw new AuditError("PolyphonicBridgeReceipt invalid commons_merge");
  }
  const honestN = reqInt(cm.honest_minds_count, "honest_minds_count", 1);
  reqInt(cm.commons_gtnd_bytes, "commons_gtnd_bytes", 64);
  requireSha256HexJs(cm.commons_gtnd_sha256, "commons_gtnd_sha256");
  const h1Hon = reqInt(cm.honest_sheaf_h1_ppm, "honest_sheaf_h1_ppm", 0);
  const maxForg = reqInt(cm.max_honest_local_forgetting_lsb, "max_honest_local_forgetting_lsb", 0);
  const baseD = reqInt(cm.base_lsb_drift, "base_lsb_drift", 0);
  if (typeof cm.distinct_worker_pids !== "boolean") {
    throw new AuditError("PolyphonicBridgeReceipt distinct_worker_pids must be bool");
  }

  const hs = bundle.holonomy_sealing;
  if (!hasExactKeysJs(hs, ["encounters_sealed", "holonomy_reorder_refused", "istar8_seal_digest"])) {
    throw new AuditError("PolyphonicBridgeReceipt invalid holonomy_sealing");
  }
  reqInt(hs.encounters_sealed, "encounters_sealed", 2);
  requireSha256HexJs(hs.istar8_seal_digest, "istar8_seal_digest");
  if (typeof hs.holonomy_reorder_refused !== "boolean") {
    throw new AuditError("PolyphonicBridgeReceipt holonomy_reorder_refused must be bool");
  }

  const pb = bundle.perspective_bridge;
  if (
    !hasExactKeysJs(pb, [
      "best_single_mind_accuracy_ppm",
      "bridge_accuracy_gain_ppm",
      "bridge_joint_accuracy_ppm",
      "extension_dims_added",
      "flat_consistent",
      "lifted_consistent",
      "prior_projection_max_drift",
    ])
  ) {
    throw new AuditError("PolyphonicBridgeReceipt invalid perspective_bridge");
  }
  const bsm = reqInt(pb.best_single_mind_accuracy_ppm, "best_single_mind_accuracy_ppm", 0, 1000000);
  const bja = reqInt(pb.bridge_joint_accuracy_ppm, "bridge_joint_accuracy_ppm", 0, 1000000);
  const bg = reqInt(pb.bridge_accuracy_gain_ppm, "bridge_accuracy_gain_ppm", -1000000, 1000000);
  if (bg !== bja - bsm) {
    throw new AuditError("PolyphonicBridgeReceipt bridge_accuracy_gain_ppm mismatch");
  }
  reqInt(pb.extension_dims_added, "extension_dims_added", 1);
  const projDrift = reqInt(pb.prior_projection_max_drift, "prior_projection_max_drift", 0);
  if (typeof pb.flat_consistent !== "boolean" || typeof pb.lifted_consistent !== "boolean") {
    throw new AuditError("PolyphonicBridgeReceipt bridge flags must be bool");
  }

  const bd = bundle.byzantine_defense;
  if (!hasExactKeysJs(bd, ["attacks_injected", "attacks_refused", "commons_gtnd_uncorrupted", "k5_conflict_receipt"])) {
    throw new AuditError("PolyphonicBridgeReceipt invalid byzantine_defense");
  }
  const attIn = reqInt(bd.attacks_injected, "attacks_injected", 1);
  const attRef = reqInt(bd.attacks_refused, "attacks_refused", 0, attIn);
  if (typeof bd.commons_gtnd_uncorrupted !== "boolean") {
    throw new AuditError("PolyphonicBridgeReceipt commons_gtnd_uncorrupted must be bool");
  }
  const k5 = bd.k5_conflict_receipt;
  if (
    !hasExactKeysJs(k5, [
      "accused_mind_id",
      "conflict_digest",
      "contradiction_refused",
      "gtnd_collision_refused",
      "gtnd_h1_obstruction_ppm",
      "k5_2i_class",
      "k5_2i_monodromy_elem",
      "k5_twist_refused",
      "schema",
    ]) ||
    k5.schema !== "savce.k5-conflict-receipt.v1"
  ) {
    throw new AuditError("PolyphonicBridgeReceipt invalid k5_conflict_receipt");
  }
  if (typeof k5.accused_mind_id !== "string" || !k5.accused_mind_id.trim()) {
    throw new AuditError("PolyphonicBridgeReceipt invalid k5 accused_mind_id");
  }
  const k5H1Ppm = reqInt(k5.gtnd_h1_obstruction_ppm, "gtnd_h1_obstruction_ppm", 0);
  const k5Elem = reqInt(k5.k5_2i_monodromy_elem, "k5_2i_monodromy_elem", 0, 119);
  for (const k5bf of ["contradiction_refused", "gtnd_collision_refused", "k5_twist_refused"]) {
    if (typeof k5[k5bf] !== "boolean") {
      throw new AuditError(`PolyphonicBridgeReceipt k5_conflict_receipt.${k5bf} must be bool`);
    }
  }
  const validK5 = new Set([
    "CLASS_0_FLAT_TRIVIAL",
    "CLASS_1_SPINOR_FLIP_Z2",
    "CLASS_2_QUATERNION_ORDER4",
    "CLASS_3_TRIADIC_TWIST_ORDER3_6",
    "CLASS_4_ICOSAHEDRAL_PENTAGON_ORDER5_10",
  ]);
  if (typeof k5.k5_2i_class !== "string" || !validK5.has(k5.k5_2i_class)) {
    throw new AuditError(`PolyphonicBridgeReceipt invalid k5_2i_class ${k5.k5_2i_class}`);
  }
  const k5Decl = requireSha256HexJs(k5.conflict_digest, "conflict_digest");
  const k5Body = { ...k5 };
  delete k5Body.conflict_digest;
  if (k5Decl !== domainDigest("savce.k5-conflict-receipt.v1", k5Body)) {
    throw new AuditError("PolyphonicBridgeReceipt k5_conflict_receipt digest mismatch");
  }

  if (verdict === "VERIFIED_POLYPHONIC_COMMONS") {
    if (
      honestN < 3 ||
      cm.distinct_worker_pids !== true ||
      h1Hon !== 0 ||
      maxForg !== 0 ||
      baseD !== 0 ||
      hs.holonomy_reorder_refused !== true ||
      pb.flat_consistent !== false ||
      pb.lifted_consistent !== true ||
      projDrift !== 0 ||
      bg <= 0 ||
      attRef !== attIn ||
      bd.commons_gtnd_uncorrupted !== true ||
      k5.k5_2i_class === "CLASS_0_FLAT_TRIVIAL" ||
      k5Elem === 0 ||
      k5H1Ppm <= 0 ||
      k5.contradiction_refused !== true ||
      k5.gtnd_collision_refused !== true ||
      k5.k5_twist_refused !== true
    ) {
      throw new AuditError("VERIFIED_POLYPHONIC_COMMONS contradicts Stage 26 invariants");
    }
  }

  const declRdg = requireSha256HexJs(bundle.receipt_digest, "receipt_digest");
  const body = { ...bundle };
  delete body.receipt_digest;
  const expRdg = domainDigest("vl.polyphonic-bridge.v1", body);
  if (declRdg !== expRdg) {
    throw new AuditError("PolyphonicBridgeReceipt receipt_digest mismatch");
  }
  return {
    attacks_refused: attRef,
    bridge_accuracy_gain_ppm: bg,
    honest_minds_count: honestN,
    max_honest_local_forgetting_lsb: maxForg,
    receipt_digest: expRdg,
    status: "PASS",
    verdict,
  };
}

export function auditEpistemicPhysicsReceipt(bundle) {
  if (!bundle || typeof bundle !== "object" || Array.isArray(bundle)) {
    throw new AuditError("EpistemicPhysicsReceipt must be a JSON object");
  }
  const expectedKeys = [
    "contains_float",
    "obstruction_and_u2_lift",
    "receipt_digest",
    "schema",
    "status",
    "substrate1_lean4_spine",
    "substrate2_wasm0_nuclei",
    "substrate3_verilog_rtl",
    "substrate4_acoustic_wav_qpsk",
    "substrate5_vdna_crn_wgsl",
    "substrates_verified_count",
  ];
  if (!hasExactKeysJs(bundle, expectedKeys)) {
    throw new AuditError("EpistemicPhysicsReceipt key set mismatch");
  }
  if (bundle.schema !== "vl.epistemic-physics.v1") {
    throw new AuditError("EpistemicPhysicsReceipt schema must be vl.epistemic-physics.v1");
  }
  if (bundle.contains_float !== false) {
    throw new AuditError("EpistemicPhysicsReceipt must declare contains_float=false");
  }
  const verdict = bundle.status;
  if (
    verdict !== "VERIFIED_FIVE_SUBSTRATE_EPISTEMIC_PHYSICS" &&
    verdict !== "REFUSED_EPISTEMIC_PHYSICS"
  ) {
    throw new AuditError(`EpistemicPhysicsReceipt invalid status ${verdict}`);
  }
  const reqInt = (val, label, lo = 0, hi = Number.MAX_SAFE_INTEGER) => {
    if (typeof val !== "number" || !Number.isSafeInteger(val) || val < lo || val > hi) {
      throw new AuditError(`EpistemicPhysicsReceipt invalid ${label}`);
    }
    return val;
  };
  const subCnt = reqInt(bundle.substrates_verified_count, "substrates_verified_count", 0, 5);

  const ob = bundle.obstruction_and_u2_lift;
  if (
    !hasExactKeysJs(ob, [
      "compensated_q16_decoded_exact",
      "flat_gate_naive_admitted",
      "flat_gate_obstructed",
      "q16_compensator_digest",
      "stage24_covering_status",
      "stage24_prior_drift",
      "stage25_reframing_status",
    ])
  ) {
    throw new AuditError("EpistemicPhysicsReceipt invalid obstruction_and_u2_lift");
  }
  requireSha256HexJs(ob.q16_compensator_digest, "q16_compensator_digest");
  const naiveAdm = reqInt(ob.flat_gate_naive_admitted, "flat_gate_naive_admitted", 0);
  const s24Drift = reqInt(ob.stage24_prior_drift, "stage24_prior_drift", 0);
  if (typeof ob.flat_gate_obstructed !== "boolean" || typeof ob.compensated_q16_decoded_exact !== "boolean") {
    throw new AuditError("EpistemicPhysicsReceipt obstruction flags invalid");
  }
  if (typeof ob.stage24_covering_status !== "string" || !ob.stage24_covering_status.trim()) {
    throw new AuditError("EpistemicPhysicsReceipt stage24_covering_status must be non-empty string");
  }
  if (typeof ob.stage25_reframing_status !== "string" || !ob.stage25_reframing_status.trim()) {
    throw new AuditError("EpistemicPhysicsReceipt stage25_reframing_status must be non-empty string");
  }

  const s1 = bundle.substrate1_lean4_spine;
  if (!hasExactKeysJs(s1, ["all_four_modules_zero_sorry_zero_axiom", "modules_sha256"])) {
    throw new AuditError("EpistemicPhysicsReceipt invalid substrate1_lean4_spine");
  }
  if (typeof s1.all_four_modules_zero_sorry_zero_axiom !== "boolean") {
    throw new AuditError("EpistemicPhysicsReceipt substrate1 bool invalid");
  }
  const mods = s1.modules_sha256;
  if (
    !hasExactKeysJs(mods, [
      "CrossWaveCompanion",
      "IntentionReframingSoundness",
      "ObstructionCoveringExtension",
      "Q16LoweringSoundness",
    ])
  ) {
    throw new AuditError("EpistemicPhysicsReceipt substrate1 requires exact 4 Lean modules");
  }
  for (const k of Object.keys(mods)) {
    requireSha256HexJs(mods[k], `modules_sha256.${k}`);
  }

  const s2 = bundle.substrate2_wasm0_nuclei;
  if (
    !hasExactKeysJs(s2, [
      "vdna_wasm0_imports",
      "vdna_wasm0_mismatches",
      "vdna_wasm0_sha256",
      "vl_wasm0_imports",
      "vl_wasm0_verified",
    ])
  ) {
    throw new AuditError("EpistemicPhysicsReceipt invalid substrate2_wasm0_nuclei");
  }
  const vdnaImp = reqInt(s2.vdna_wasm0_imports, "vdna_wasm0_imports", 0);
  const vdnaMm = reqInt(s2.vdna_wasm0_mismatches, "vdna_wasm0_mismatches", 0);
  const vlImp = reqInt(s2.vl_wasm0_imports, "vl_wasm0_imports", -1);
  requireSha256HexJs(s2.vdna_wasm0_sha256, "vdna_wasm0_sha256");
  if (typeof s2.vl_wasm0_verified !== "boolean") {
    throw new AuditError("EpistemicPhysicsReceipt vl_wasm0_verified must be bool");
  }

  const s3 = bundle.substrate3_verilog_rtl;
  if (
    !hasExactKeysJs(s3, [
      "iverilog_compiled",
      "iverilog_zero_warnings",
      "mismatches_py_vs_verilog_rtl",
      "silicon_receipt_digest",
      "vectors_tested",
      "verilog_sha256",
      "zero_float_audit_pass",
    ])
  ) {
    throw new AuditError("EpistemicPhysicsReceipt invalid substrate3_verilog_rtl");
  }
  const rtlMm = reqInt(s3.mismatches_py_vs_verilog_rtl, "mismatches_py_vs_verilog_rtl", 0);
  reqInt(s3.vectors_tested, "vectors_tested", 1);
  requireSha256HexJs(s3.silicon_receipt_digest, "silicon_receipt_digest");
  requireSha256HexJs(s3.verilog_sha256, "verilog_sha256");
  for (const bf of ["iverilog_compiled", "iverilog_zero_warnings", "zero_float_audit_pass"]) {
    if (typeof s3[bf] !== "boolean") {
      throw new AuditError(`EpistemicPhysicsReceipt substrate3.${bf} must be bool`);
    }
  }

  const s4 = bundle.substrate4_acoustic_wav_qpsk;
  if (
    !hasExactKeysJs(s4, [
      "empirical_18khz_wav_decoded_4_of_4",
      "high_noise_low_snr_admitted",
      "high_noise_rayleigh_refused_4_of_4",
      "synthetic_qpsk_wav_decoded_4_of_4",
    ])
  ) {
    throw new AuditError("EpistemicPhysicsReceipt invalid substrate4_acoustic_wav_qpsk");
  }
  const lowAdm = reqInt(s4.high_noise_low_snr_admitted, "high_noise_low_snr_admitted", 0);
  for (const bf of [
    "empirical_18khz_wav_decoded_4_of_4",
    "high_noise_rayleigh_refused_4_of_4",
    "synthetic_qpsk_wav_decoded_4_of_4",
  ]) {
    if (typeof s4[bf] !== "boolean") {
      throw new AuditError(`EpistemicPhysicsReceipt substrate4.${bf} must be bool`);
    }
  }

  const s5 = bundle.substrate5_vdna_crn_wgsl;
  if (
    !hasExactKeysJs(s5, [
      "base_wgsl_sha256",
      "emitted_wgsl_bytes",
      "emitted_wgsl_sha256",
      "vdnat_length_chars",
      "vdnat_sha256",
      "wgsl_zero_float",
    ])
  ) {
    throw new AuditError("EpistemicPhysicsReceipt invalid substrate5_vdna_crn_wgsl");
  }
  requireSha256HexJs(s5.base_wgsl_sha256, "base_wgsl_sha256");
  requireSha256HexJs(s5.emitted_wgsl_sha256, "emitted_wgsl_sha256");
  requireSha256HexJs(s5.vdnat_sha256, "vdnat_sha256");
  reqInt(s5.emitted_wgsl_bytes, "emitted_wgsl_bytes", 1);
  reqInt(s5.vdnat_length_chars, "vdnat_length_chars", 1);
  if (typeof s5.wgsl_zero_float !== "boolean") {
    throw new AuditError("EpistemicPhysicsReceipt wgsl_zero_float must be bool");
  }

  if (verdict === "VERIFIED_FIVE_SUBSTRATE_EPISTEMIC_PHYSICS") {
    if (
      subCnt !== 5 ||
      ob.flat_gate_obstructed !== true ||
      naiveAdm !== 0 ||
      ob.compensated_q16_decoded_exact !== true ||
      ob.stage24_covering_status !== "COVERING_EXTENSION_SYNTHESIZED" ||
      ob.stage25_reframing_status !== "ADMITTED_ACTION_SUFFICIENT_REFRAMING" ||
      s24Drift !== 0 ||
      s1.all_four_modules_zero_sorry_zero_axiom !== true ||
      vdnaImp !== 0 ||
      vdnaMm !== 0 ||
      vlImp !== 0 ||
      s2.vl_wasm0_verified !== true ||
      s3.iverilog_compiled !== true ||
      s3.iverilog_zero_warnings !== true ||
      s3.zero_float_audit_pass !== true ||
      rtlMm !== 0 ||
      s4.synthetic_qpsk_wav_decoded_4_of_4 !== true ||
      s4.empirical_18khz_wav_decoded_4_of_4 !== true ||
      s4.high_noise_rayleigh_refused_4_of_4 !== true ||
      lowAdm !== 0 ||
      s5.wgsl_zero_float !== true
    ) {
      throw new AuditError("VERIFIED_FIVE_SUBSTRATE_EPISTEMIC_PHYSICS contradicts Stage 27 invariants");
    }
  } else if (subCnt === 5) {
    throw new AuditError("REFUSED_EPISTEMIC_PHYSICS must have substrates_verified_count < 5");
  }

  const declRdg = requireSha256HexJs(bundle.receipt_digest, "receipt_digest");
  const body = { ...bundle };
  delete body.receipt_digest;
  const expRdg = domainDigest("vl.epistemic-physics.v1", body);
  if (declRdg !== expRdg) {
    throw new AuditError("EpistemicPhysicsReceipt receipt_digest mismatch");
  }
  return {
    receipt_digest: expRdg,
    status: "PASS",
    substrates_verified_count: subCnt,
    verdict,
  };
}

function sha256DimacsStreamJs(nVars, clauses, label) {
  if (!Array.isArray(clauses)) {
    throw new AuditError(`${label} must be a JSON array of clauses`);
  }
  const h = crypto.createHash("sha256");
  const zeroBuf = Buffer.alloc(4);
  const litBuf = Buffer.alloc(4);
  for (let ci = 0; ci < clauses.length; ci++) {
    const cl = clauses[ci];
    if (!Array.isArray(cl)) {
      throw new AuditError(`${label}[${ci}] must be an array of non-zero int literals`);
    }
    for (let li = 0; li < cl.length; li++) {
      const lit = cl[li];
      if (typeof lit !== "number" || !Number.isSafeInteger(lit) || lit === 0 || Math.abs(lit) > nVars) {
        throw new AuditError(`${label}[${ci}][${li}] invalid literal ${lit} for n_vars=${nVars}`);
      }
      litBuf.writeInt32LE(lit, 0);
      h.update(litBuf);
    }
    h.update(zeroBuf);
  }
  return h.digest("hex");
}

const STAGE30_ASCII_NONEMPTY_RE = /^[\x20-\x7e]*[\x21-\x7e][\x20-\x7e]*$/;
const STAGE30_VERILOG_IDENT_RE = /^[A-Za-z_][A-Za-z0-9_$]{0,255}$/;
const STAGE30_VALID_RUP_LEAN_PAIRS = new Set([
  "VLMath.Core.Stage30ComputationSoundness::VLMath.Stage30ComputationSoundness.rup_proof_unsat_sound",
  "VLMath.Core.Stage30WitnessBridge::VLMath.Stage30WitnessBridge.checkHintedRUP_unsat_sound",
  "VLMath.Core.Stage30WitnessBridge::VLMath.Stage30WitnessBridge.checkTreeRUP_unsat_sound",
]);

function normalizeRupClauseCompactJs(rawLits, nVars, varMap) {
  if (rawLits.length === 0) return [];
  const encSet = new Set();
  for (const d of rawLits) {
    if (typeof d !== "number" || !Number.isSafeInteger(d) || d === 0 || Math.abs(d) > nVars) {
      throw new AuditError(`Invalid RUP literal ${d} for n_vars=${nVars}`);
    }
    const av = Math.abs(d);
    let v = varMap.get(av);
    if (v === undefined) {
      v = varMap.size;
      varMap.set(av, v);
    }
    encSet.add(v * 2 + (d < 0 ? 1 : 0));
  }
  const enc = Array.from(encSet).sort((a, b) => a - b);
  for (let i = 0; i + 1 < enc.length; i++) {
    if ((enc[i] ^ 1) === enc[i + 1]) return null;
  }
  return enc;
}

function verifyRupStandaloneJs(nVars, formulaClauses, proofClauses) {
  if (proofClauses.length === 0) return [false, "empty_proof"];
  const varMap = new Map();
  const normFormula = formulaClauses.map((raw) => normalizeRupClauseCompactJs(raw, nVars, varMap));
  const normProof = proofClauses.map((raw) => normalizeRupClauseCompactJs(raw, nVars, varMap));
  const nActive = varMap.size;
  const assigns = new Int8Array(nActive);
  assigns.fill(-1);
  const watches = Array.from({ length: 2 * nActive }, () => []);
  const clausesDb = [];
  const trail = [];

  const litVal = (lit) => {
    const v = assigns[lit >>> 1];
    if (v === -1) return -1;
    return v === 1 - (lit & 1) ? 1 : 0;
  };

  const bcp = (qhead) => {
    while (qhead < trail.length) {
      const p = trail[qhead++];
      const falseLit = p ^ 1;
      const ws = watches[p];
      let i = 0;
      let j = 0;
      const wlen = ws.length;
      let conflict = false;
      while (i < wlen) {
        const cid = ws[i];
        const cl = clausesDb[cid];
        if (cl[0] === falseLit) {
          const tmp = cl[0];
          cl[0] = cl[1];
          cl[1] = tmp;
        }
        const first = cl[0];
        const fv = litVal(first);
        if (fv === 1) {
          ws[j++] = cid;
          i++;
          continue;
        }
        let found = false;
        for (let k = 2; k < cl.length; k++) {
          if (litVal(cl[k]) !== 0) {
            const tmp = cl[1];
            cl[1] = cl[k];
            cl[k] = tmp;
            watches[cl[1] ^ 1].push(cid);
            found = true;
            break;
          }
        }
        if (found) {
          i++;
          continue;
        }
        ws[j++] = cid;
        i++;
        if (fv === 0) {
          conflict = true;
          while (i < wlen) ws[j++] = ws[i++];
          break;
        }
        assigns[first >>> 1] = 1 - (first & 1);
        trail.push(first);
      }
      ws.length = j;
      if (conflict) return true;
    }
    return false;
  };

  let baseUnsat = false;
  for (const lits of normFormula) {
    if (lits === null) continue;
    const cid = clausesDb.length;
    clausesDb.push(lits);
    if (baseUnsat) continue;
    if (lits.length === 0) {
      baseUnsat = true;
    } else if (lits.length === 1) {
      const l0 = lits[0];
      const lv = litVal(l0);
      if (lv === 0) baseUnsat = true;
      else if (lv === -1) {
        assigns[l0 >>> 1] = 1 - (l0 & 1);
        trail.push(l0);
      }
    } else {
      watches[lits[0] ^ 1].push(cid);
      watches[lits[1] ^ 1].push(cid);
    }
  }

  if (!baseUnsat && bcp(0)) baseUnsat = true;
  let baseLen = trail.length;

  let derivedEmpty = false;
  const nSteps = normProof.length;
  for (let idx = 0; idx < nSteps; idx++) {
    const isLast = idx + 1 === nSteps;
    const lits = normProof[idx];
    if (lits === null) {
      if (isLast) return [false, "missing_empty_clause"];
      continue;
    }
    if (!baseUnsat) {
      let rupOk = false;
      for (const lEnc of lits) {
        const neg = lEnc ^ 1;
        const lv = litVal(neg);
        if (lv === 0) {
          rupOk = true;
          break;
        }
        if (lv === -1) {
          assigns[neg >>> 1] = 1 - (neg & 1);
          trail.push(neg);
        }
      }
      if (!rupOk) rupOk = bcp(baseLen);
      while (trail.length > baseLen) {
        const tlit = trail.pop();
        assigns[tlit >>> 1] = -1;
      }
      if (!rupOk) return [false, `rup_step_failed:${idx}`];
    }
    if (lits.length === 0) {
      derivedEmpty = true;
      if (!isLast) return [false, "trailing_clauses_after_empty"];
      break;
    }
    const cid = clausesDb.length;
    clausesDb.push(lits);
    if (!baseUnsat) {
      let satisfiedL0 = false;
      let undefCount = 0;
      for (let k = 0; k < lits.length; k++) {
        const lv = litVal(lits[k]);
        if (lv === 1) {
          satisfiedL0 = true;
          break;
        }
        if (lv === -1) {
          const tmp = lits[undefCount];
          lits[undefCount] = lits[k];
          lits[k] = tmp;
          undefCount++;
        }
      }
      if (!satisfiedL0) {
        if (undefCount === 0) {
          baseUnsat = true;
        } else if (undefCount === 1) {
          const u = lits[0];
          assigns[u >>> 1] = 1 - (u & 1);
          trail.push(u);
          if (bcp(baseLen)) baseUnsat = true;
          baseLen = trail.length;
        } else {
          watches[lits[0] ^ 1].push(cid);
          watches[lits[1] ^ 1].push(cid);
        }
      }
    }
  }
  if (!derivedEmpty) return [false, "missing_empty_clause"];
  return [true, "ok"];
}

export function auditRupCertificateReceipt(bundle) {
  if (!bundle || typeof bundle !== "object" || Array.isArray(bundle)) {
    throw new AuditError("RupCertificateReceipt must be a JSON object");
  }
  const expectedKeys = [
    "contains_float",
    "core_formula_clauses",
    "formula_sha256",
    "inline_witness",
    "lean_soundness",
    "n_clauses",
    "n_vars",
    "problem_id",
    "proof_mode",
    "proof_sha256",
    "raw_proof_steps",
    "receipt_digest",
    "schema",
    "status",
    "trimmed_proof_steps",
    "verifiers_passed",
    "wasm_imports",
  ];
  if (!hasExactKeysJs(bundle, expectedKeys)) {
    throw new AuditError("RupCertificateReceipt key set mismatch");
  }
  if (bundle.schema !== "vl.rup-certificate.v1") {
    throw new AuditError("RupCertificateReceipt schema must be vl.rup-certificate.v1");
  }
  if (bundle.contains_float !== false) {
    throw new AuditError("RupCertificateReceipt must declare contains_float=false");
  }
  if (
    typeof bundle.problem_id !== "string" ||
    bundle.problem_id.length > 256 ||
    !STAGE30_ASCII_NONEMPTY_RE.test(bundle.problem_id)
  ) {
    throw new AuditError("RupCertificateReceipt problem_id must be a non-empty printable ASCII string (<=256 chars)");
  }
  const verdict = bundle.status;
  if (
    verdict !== "CERTIFIED_UNSAT_RUP" &&
    verdict !== "CERTIFIED_SAT_MODEL" &&
    verdict !== "REFUSED_INVALID_PROOF"
  ) {
    throw new AuditError(`RupCertificateReceipt invalid status ${verdict}`);
  }
  const proofMode = bundle.proof_mode;
  if (proofMode !== "INLINE_WITNESS" && proofMode !== "EXTERNAL_DIGEST_3WAY") {
    throw new AuditError(`RupCertificateReceipt invalid proof_mode ${proofMode}`);
  }
  const reqInt = (val, label, lo = 0, hi = Number.MAX_SAFE_INTEGER) => {
    if (typeof val !== "number" || !Number.isSafeInteger(val) || val < lo || val > hi) {
      throw new AuditError(`RupCertificateReceipt invalid ${label}`);
    }
    return val;
  };
  const nVars = reqInt(bundle.n_vars, "n_vars", 1, 0x7fffffff);
  const nClauses = reqInt(bundle.n_clauses, "n_clauses", 1);
  const rawSteps = reqInt(bundle.raw_proof_steps, "raw_proof_steps", 0);
  const trimSteps = reqInt(bundle.trimmed_proof_steps, "trimmed_proof_steps", 0);
  const coreCls = reqInt(bundle.core_formula_clauses, "core_formula_clauses", 0, nClauses);
  const wasmImp = reqInt(bundle.wasm_imports, "wasm_imports", -1);
  const formulaSha = requireSha256HexJs(bundle.formula_sha256, "formula_sha256");
  const proofSha = requireSha256HexJs(bundle.proof_sha256, "proof_sha256");

  const vp = bundle.verifiers_passed;
  const validVerifiers = new Set(["lean4", "python", "rust", "wasm0"]);
  if (!Array.isArray(vp) || !vp.every((v) => typeof v === "string" && validVerifiers.has(v))) {
    throw new AuditError("RupCertificateReceipt invalid verifiers_passed");
  }
  const sortedVp = Array.from(new Set(vp)).sort(compareCodePoints);
  if (sortedVp.length !== vp.length || vp.some((v, i) => v !== sortedVp[i])) {
    throw new AuditError("RupCertificateReceipt verifiers_passed must be sorted and unique");
  }
  if (vp.includes("wasm0") && wasmImp !== 0) {
    throw new AuditError("RupCertificateReceipt wasm0 verifier requires wasm_imports == 0");
  }

  const ls = bundle.lean_soundness;
  if (!hasExactKeysJs(ls, ["lean_file_sha256", "module", "theorem", "zero_sorry_verified"])) {
    throw new AuditError("RupCertificateReceipt invalid lean_soundness");
  }
  requireSha256HexJs(ls.lean_file_sha256, "lean_file_sha256");
  if (
    typeof ls.module !== "string" ||
    typeof ls.theorem !== "string" ||
    !STAGE30_VALID_RUP_LEAN_PAIRS.has(`${ls.module}::${ls.theorem}`)
  ) {
    throw new AuditError("RupCertificateReceipt invalid (lean_soundness.module, theorem) pair");
  }
  if (typeof ls.zero_sorry_verified !== "boolean") {
    throw new AuditError("RupCertificateReceipt zero_sorry_verified must be bool");
  }
  if (vp.includes("lean4") && (ls.module !== "VLMath.Core.Stage30WitnessBridge" || ls.zero_sorry_verified !== true)) {
    throw new AuditError("RupCertificateReceipt lean4 verifier requires Stage30WitnessBridge + zero_sorry_verified");
  }

  const iw = bundle.inline_witness;
  let inlineReplayed = false;
  if (proofMode === "INLINE_WITNESS") {
    if (!hasExactKeysJs(iw, ["formula_clauses", "model", "proof_clauses"])) {
      throw new AuditError("RupCertificateReceipt INLINE_WITNESS requires inline_witness object");
    }
    const fCls = iw.formula_clauses;
    if (!Array.isArray(fCls) || fCls.length !== nClauses) {
      throw new AuditError("RupCertificateReceipt inline formula_clauses length != n_clauses");
    }
    const calcFSha = sha256DimacsStreamJs(nVars, fCls, "formula_clauses");
    if (calcFSha !== formulaSha) {
      throw new AuditError("RupCertificateReceipt inline formula_clauses SHA-256 mismatch");
    }

    if (verdict === "CERTIFIED_UNSAT_RUP") {
      if (iw.model !== null) {
        throw new AuditError("CERTIFIED_UNSAT_RUP must have inline_witness.model == null");
      }
      const pCls = iw.proof_clauses;
      if (!Array.isArray(pCls) || pCls.length === 0 || pCls.length !== trimSteps) {
        throw new AuditError("CERTIFIED_UNSAT_RUP inline proof_clauses length != trimmed_proof_steps");
      }
      if (trimSteps > rawSteps || coreCls < 1 || ls.zero_sorry_verified !== true || vp.length === 0) {
        throw new AuditError("CERTIFIED_UNSAT_RUP violates step/core/Lean/verifier bounds");
      }
      const calcPSha = sha256DimacsStreamJs(nVars, pCls, "proof_clauses");
      if (calcPSha !== proofSha) {
        throw new AuditError("CERTIFIED_UNSAT_RUP inline proof_clauses SHA-256 mismatch");
      }
      const [okRup, errRup] = verifyRupStandaloneJs(nVars, fCls, pCls);
      if (!okRup) {
        throw new AuditError(`CERTIFIED_UNSAT_RUP failed standalone zero-import RUP replay: ${errRup}`);
      }
      inlineReplayed = true;
    } else if (verdict === "CERTIFIED_SAT_MODEL") {
      if (iw.proof_clauses !== null || rawSteps !== 0 || trimSteps !== 0 || coreCls !== 0) {
        throw new AuditError("CERTIFIED_SAT_MODEL must have proof_clauses=null and zero RUP counts");
      }
      if (
        vp.length === 0 ||
        vp.some((v) => v !== "python" && v !== "rust") ||
        wasmImp !== -1 ||
        ls.zero_sorry_verified !== true
      ) {
        throw new AuditError("CERTIFIED_SAT_MODEL requires python/rust verifiers, wasm_imports=-1, zero_sorry");
      }
      const model = iw.model;
      if (
        !Array.isArray(model) ||
        model.length !== nVars ||
        !model.every((b) => typeof b === "number" && (b === 0 || b === 1))
      ) {
        throw new AuditError("CERTIFIED_SAT_MODEL invalid inline model");
      }
      const calcMSha = crypto.createHash("sha256").update(Buffer.from(model)).digest("hex");
      if (calcMSha !== proofSha) {
        throw new AuditError("CERTIFIED_SAT_MODEL model SHA-256 mismatch");
      }
      for (let ci = 0; ci < fCls.length; ci++) {
        const sat = fCls[ci].some((lit) => (lit > 0 && model[lit - 1] === 1) || (lit < 0 && model[-lit - 1] === 0));
        if (!sat) throw new AuditError(`CERTIFIED_SAT_MODEL model falsifies clause ${ci}`);
      }
      inlineReplayed = true;
    } else {
      if (vp.length !== 0 || coreCls !== 0 || trimSteps > rawSteps) {
        throw new AuditError("REFUSED_INVALID_PROOF must have empty verifiers_passed, core=0, trim<=raw");
      }
      const hasProof = iw.proof_clauses !== null;
      const hasModel = iw.model !== null;
      if (hasProof === hasModel) {
        throw new AuditError("REFUSED_INVALID_PROOF INLINE_WITNESS requires exclusively proof_clauses or model");
      }
      if (hasProof) {
        const pCls = iw.proof_clauses;
        if (!Array.isArray(pCls) || pCls.length !== trimSteps) {
          throw new AuditError("REFUSED_INVALID_PROOF proof_clauses must be array matching trimmed_proof_steps");
        }
        const calcPSha = sha256DimacsStreamJs(nVars, pCls, "proof_clauses");
        if (calcPSha !== proofSha) {
          throw new AuditError("REFUSED_INVALID_PROOF inline proof_clauses SHA-256 mismatch");
        }
        const [okRup] = verifyRupStandaloneJs(nVars, fCls, pCls);
        if (okRup) {
          throw new AuditError("REFUSED_INVALID_PROOF falsely refuses a valid RUP proof");
        }
        inlineReplayed = true;
      } else {
        if (rawSteps !== 0 || trimSteps !== 0) {
          throw new AuditError("REFUSED_INVALID_PROOF model refusal requires zero RUP counts");
        }
        const model = iw.model;
        if (
          !Array.isArray(model) ||
          model.length !== nVars ||
          !model.every((b) => typeof b === "number" && (b === 0 || b === 1))
        ) {
          throw new AuditError("REFUSED_INVALID_PROOF invalid inline model");
        }
        const calcMSha = crypto.createHash("sha256").update(Buffer.from(model)).digest("hex");
        if (calcMSha !== proofSha) {
          throw new AuditError("REFUSED_INVALID_PROOF inline model SHA-256 mismatch");
        }
        const allSat = fCls.every((cl) =>
          cl.some((lit) => (lit > 0 && model[lit - 1] === 1) || (lit < 0 && model[-lit - 1] === 0))
        );
        if (allSat) {
          throw new AuditError("REFUSED_INVALID_PROOF falsely refuses a valid SAT model");
        }
        inlineReplayed = true;
      }
    }
  } else {
    if (iw !== null) {
      throw new AuditError("EXTERNAL_DIGEST_3WAY must have inline_witness == null");
    }
    if (verdict === "CERTIFIED_UNSAT_RUP") {
      if (
        ls.zero_sorry_verified !== true ||
        !vp.includes("rust") ||
        !vp.includes("wasm0") ||
        wasmImp !== 0 ||
        trimSteps < 1 ||
        trimSteps > rawSteps ||
        coreCls < 1
      ) {
        throw new AuditError("EXTERNAL_DIGEST_3WAY CERTIFIED_UNSAT_RUP contradicts multi-substrate invariants");
      }
    } else if (verdict === "CERTIFIED_SAT_MODEL") {
      if (
        rawSteps !== 0 ||
        trimSteps !== 0 ||
        coreCls !== 0 ||
        vp.length === 0 ||
        vp.some((v) => v !== "python" && v !== "rust") ||
        wasmImp !== -1 ||
        ls.zero_sorry_verified !== true
      ) {
        throw new AuditError("EXTERNAL_DIGEST_3WAY CERTIFIED_SAT_MODEL contradicts SAT invariants");
      }
    } else if (vp.length !== 0 || coreCls !== 0 || trimSteps > rawSteps) {
      throw new AuditError("REFUSED_INVALID_PROOF must have empty verifiers_passed, core=0, trim<=raw");
    }
  }

  const declRdg = requireSha256HexJs(bundle.receipt_digest, "receipt_digest");
  const body = { ...bundle };
  delete body.receipt_digest;
  const expRdg = domainDigest("vl.rup-certificate.v1", body);
  if (declRdg !== expRdg) {
    throw new AuditError("RupCertificateReceipt receipt_digest mismatch");
  }
  return {
    inline_replayed: inlineReplayed,
    n_clauses: nClauses,
    n_vars: nVars,
    problem_id: bundle.problem_id,
    receipt_digest: expRdg,
    status: "PASS",
    trimmed_proof_steps: trimSteps,
    verdict,
  };
}

function reconstructHandwrittenQ16ManifestJs(networkName, nStates, nAct, obsDim, obsRows, trRows) {
  const q16Scale = 65536;
  const l1Conns = [];
  const l1Biases = [];
  for (let q = 0; q < nStates; q++) {
    for (let a = 0; a < nAct; a++) {
      l1Conns.push([
        [q, q16Scale],
        [nStates + a, q16Scale],
      ]);
      l1Biases.push(-q16Scale);
    }
  }
  const stateRows = Array.from({ length: nStates }, () => []);
  const obsOutRows = Array.from({ length: obsDim }, () => []);
  for (let q = 0; q < nStates; q++) {
    for (let a = 0; a < nAct; a++) {
      const hIdx = q * nAct + a;
      const nxtQ = trRows[q][a];
      stateRows[nxtQ].push([hIdx, q16Scale]);
      const nxtObs = obsRows[nxtQ];
      for (let di = 0; di < obsDim; di++) {
        if (nxtObs[di] !== 0) {
          obsOutRows[di].push([hIdx, nxtObs[di] * q16Scale]);
        }
      }
    }
  }
  return {
    contains_float: false,
    input_size: nStates + nAct,
    layers: [
      {
        activation: "relu",
        biases: l1Biases,
        connections: l1Conns,
        input_size: nStates + nAct,
        kind: "sparse_q16",
      },
      {
        activation: "linear",
        biases: new Array(nStates + obsDim).fill(0),
        connections: stateRows.concat(obsOutRows),
        input_size: nStates * nAct,
        kind: "sparse_q16",
      },
    ],
    name: networkName,
    scale: q16Scale,
    schema: "tempsynth.q16-network.v1",
  };
}

export function auditHandwrittenAiReceipt(bundle) {
  if (!bundle || typeof bundle !== "object" || Array.isArray(bundle)) {
    throw new AuditError("HandwrittenAiReceipt must be a JSON object");
  }
  const expectedKeys = [
    "automaton",
    "contains_float",
    "drift_adaptation",
    "handwritten_artifact_digest",
    "lean_soundness",
    "network_digest",
    "network_input_size",
    "network_name",
    "network_nonzero_weights",
    "network_output_size",
    "receipt_digest",
    "schema",
    "status",
    "vdna_lowering",
    "verilog_rtl",
    "vlmath_crosscheck",
  ];
  if (!hasExactKeysJs(bundle, expectedKeys)) {
    throw new AuditError("HandwrittenAiReceipt key set mismatch");
  }
  if (bundle.schema !== "vl.handwritten-ai.v1") {
    throw new AuditError("HandwrittenAiReceipt schema must be vl.handwritten-ai.v1");
  }
  if (bundle.contains_float !== false) {
    throw new AuditError("HandwrittenAiReceipt must declare contains_float=false");
  }
  const verdict = bundle.status;
  if (verdict !== "VERIFIED_HANDWRITTEN_SILICON_AI" && verdict !== "REFUSED_HANDWRITTEN_AI") {
    throw new AuditError(`HandwrittenAiReceipt invalid status ${verdict}`);
  }
  const reqInt = (val, label, lo = 0, hi = Number.MAX_SAFE_INTEGER) => {
    if (typeof val !== "number" || !Number.isSafeInteger(val) || val < lo || val > hi) {
      throw new AuditError(`HandwrittenAiReceipt invalid ${label}`);
    }
    return val;
  };
  const netDg = requireSha256HexJs(bundle.network_digest, "network_digest");
  const artDg = requireSha256HexJs(bundle.handwritten_artifact_digest, "handwritten_artifact_digest");
  const netName = bundle.network_name;
  if (typeof netName !== "string" || netName.length > 256 || !STAGE30_ASCII_NONEMPTY_RE.test(netName)) {
    throw new AuditError("HandwrittenAiReceipt network_name must be a non-empty printable ASCII string (<=256 chars)");
  }
  const netIn = reqInt(bundle.network_input_size, "network_input_size", 2);
  const netOut = reqInt(bundle.network_output_size, "network_output_size", 2);
  const netNnz = reqInt(bundle.network_nonzero_weights, "network_nonzero_weights", 1);

  const aut = bundle.automaton;
  if (
    !hasExactKeysJs(aut, [
      "actions",
      "distinguishing_suffixes",
      "initial_state",
      "observations",
      "state_count",
      "state_prefixes",
      "transitions",
    ])
  ) {
    throw new AuditError("HandwrittenAiReceipt invalid automaton manifest");
  }
  const actions = aut.actions;
  if (
    !Array.isArray(actions) ||
    actions.length === 0 ||
    !actions.every((a) => typeof a === "string" && a.length > 0) ||
    new Set(actions).size !== actions.length
  ) {
    throw new AuditError("HandwrittenAiReceipt automaton.actions must be non-empty unique strings");
  }
  const actIdxMap = new Map(actions.map((a, i) => [a, i]));
  const nAct = actions.length;
  const nStates = reqInt(aut.state_count, "state_count", 1, 256);
  const initSt = reqInt(aut.initial_state, "initial_state", 0, nStates - 1);

  const obsRows = aut.observations;
  if (!Array.isArray(obsRows) || obsRows.length !== nStates) {
    throw new AuditError("HandwrittenAiReceipt automaton.observations length mismatch");
  }
  let obsDim = -1;
  for (let q = 0; q < nStates; q++) {
    const row = obsRows[q];
    if (!Array.isArray(row) || row.length === 0) {
      throw new AuditError(`HandwrittenAiReceipt observations[${q}] must be non-empty int array`);
    }
    if (obsDim === -1) obsDim = row.length;
    else if (row.length !== obsDim) {
      throw new AuditError("HandwrittenAiReceipt inconsistent observation dimension");
    }
    for (const val of row) reqInt(val, `observations[${q}]`, -32767, 32767);
  }

  const trRows = aut.transitions;
  if (!Array.isArray(trRows) || trRows.length !== nStates) {
    throw new AuditError("HandwrittenAiReceipt automaton.transitions length mismatch");
  }
  for (let q = 0; q < nStates; q++) {
    const row = trRows[q];
    if (!Array.isArray(row) || row.length !== nAct) {
      throw new AuditError(`HandwrittenAiReceipt transitions[${q}] length mismatch`);
    }
    for (const nxt of row) reqInt(nxt, `transitions[${q}]`, 0, nStates - 1);
  }

  const stPrefs = aut.state_prefixes;
  if (!Array.isArray(stPrefs) || stPrefs.length !== nStates) {
    throw new AuditError("HandwrittenAiReceipt automaton.state_prefixes length mismatch");
  }
  for (const w of stPrefs) {
    if (!Array.isArray(w) || !w.every((a) => typeof a === "string" && actIdxMap.has(a))) {
      throw new AuditError("HandwrittenAiReceipt invalid word in state_prefixes");
    }
  }

  const distSufs = aut.distinguishing_suffixes;
  if (!Array.isArray(distSufs) || distSufs.length === 0) {
    throw new AuditError("HandwrittenAiReceipt automaton.distinguishing_suffixes must be non-empty");
  }
  for (const w of distSufs) {
    if (!Array.isArray(w) || !w.every((a) => typeof a === "string" && actIdxMap.has(a))) {
      throw new AuditError("HandwrittenAiReceipt invalid word in distinguishing_suffixes");
    }
  }

  const runAut = (startQ, word) => {
    let st = startQ;
    for (const a of word) st = trRows[st][actIdxMap.get(a)];
    return [st, obsRows[st]];
  };

  // 1. Verify state_prefixes reachability (`delta*(q0, p_q) == q`) & Moore minimality
  for (let q = 0; q < nStates; q++) {
    const [reachedQ] = runAut(initSt, stPrefs[q]);
    if (reachedQ !== q) {
      throw new AuditError(`HandwrittenAiReceipt state_prefixes[${q}] reaches state ${reachedQ}, expected ${q}`);
    }
  }
  const sigs = new Set();
  for (let q = 0; q < nStates; q++) {
    sigs.add(JSON.stringify(distSufs.map((suf) => runAut(q, suf)[1])));
  }
  const automatonMinimal = sigs.size === nStates;

  // 2. Reconstruct & cryptographically verify exact zero-SGD Q16.16 ReLU circuit + 0-LSB replay
  if (netIn !== nStates + nAct || netOut !== nStates + obsDim) {
    throw new AuditError("HandwrittenAiReceipt network_input_size/network_output_size mismatch");
  }
  const q16Scale = 65536n;
  let expNnz = 3 * nStates * nAct;
  for (let q = 0; q < nStates; q++) {
    for (let a = 0; a < nAct; a++) {
      const nxtQ = trRows[q][a];
      for (const v of obsRows[nxtQ]) {
        if (v !== 0) expNnz++;
      }
    }
  }
  if (netNnz !== expNnz) {
    throw new AuditError(`HandwrittenAiReceipt network_nonzero_weights ${netNnz} != analytic ${expNnz}`);
  }

  const netManifest = reconstructHandwrittenQ16ManifestJs(netName, nStates, nAct, obsDim, obsRows, trRows);
  const expNetDg = domainDigest("tempsynth.q16-network.v1", netManifest);
  if (netDg !== expNetDg) {
    throw new AuditError("HandwrittenAiReceipt network_digest mismatch against analytic Q16Network manifest");
  }

  for (let q = 0; q < nStates; q++) {
    for (let a = 0; a < nAct; a++) {
      const z = new Array(nStates + nAct).fill(0n);
      z[q] = q16Scale;
      z[nStates + a] = q16Scale;
      const hVec = [];
      for (let s = 0; s < nStates; s++) {
        for (let b = 0; b < nAct; b++) {
          const pre = z[s] + z[nStates + b] - q16Scale;
          hVec.push(pre > 0n ? pre : 0n);
        }
      }
      const outSt = new Array(nStates).fill(0n);
      const outObs = new Array(obsDim).fill(0n);
      for (let s = 0; s < nStates; s++) {
        for (let b = 0; b < nAct; b++) {
          const hv = hVec[s * nAct + b];
          if (hv !== 0n) {
            const tgt = trRows[s][b];
            outSt[tgt] += (q16Scale * hv) >> 16n;
            const tobs = obsRows[tgt];
            for (let di = 0; di < obsDim; di++) {
              if (tobs[di] !== 0) {
                outObs[di] += (BigInt(tobs[di]) * q16Scale * hv) >> 16n;
              }
            }
          }
        }
      }
      const expTgt = trRows[q][a];
      for (let i = 0; i < nStates; i++) {
        const expV = i === expTgt ? q16Scale : 0n;
        if (outSt[i] !== expV) {
          throw new AuditError(`HandwrittenAiReceipt Q16 ReLU state replay failed on (q=${q}, a=${a})`);
        }
      }
      for (let di = 0; di < obsDim; di++) {
        const expOv = BigInt(obsRows[expTgt][di]) * q16Scale;
        if (outObs[di] !== expOv) {
          throw new AuditError(`HandwrittenAiReceipt Q16 ReLU obs replay failed on (q=${q}, a=${a})`);
        }
      }
    }
  }

  // 3. Verify nested cross-repo artifact digest (`tempsynth.handwritten-q16-automaton.v1`)
  const expArtDg = domainDigest("tempsynth.handwritten-q16-automaton.v1", {
    automaton: aut,
    network_digest: netDg,
    schema: "tempsynth.handwritten-q16-automaton.v1",
  });
  if (artDg !== expArtDg) {
    throw new AuditError("HandwrittenAiReceipt handwritten_artifact_digest mismatch");
  }

  // 4. Drift adaptation replay
  const da = bundle.drift_adaptation;
  if (
    !hasExactKeysJs(da, [
      "drift_witness",
      "monotone_suffix_retention",
      "v1_predicted_obs",
      "v1_state_count",
      "v1_suffix_count",
      "v2_actual_obs",
      "v2_state_count",
      "v2_suffix_count",
    ])
  ) {
    throw new AuditError("HandwrittenAiReceipt invalid drift_adaptation");
  }
  const v1Sc = reqInt(da.v1_state_count, "v1_state_count", 1);
  const v2Sc = reqInt(da.v2_state_count, "v2_state_count", 1);
  const v1Suf = reqInt(da.v1_suffix_count, "v1_suffix_count", 1);
  const v2Suf = reqInt(da.v2_suffix_count, "v2_suffix_count", 1);
  if (typeof da.monotone_suffix_retention !== "boolean") {
    throw new AuditError("HandwrittenAiReceipt monotone_suffix_retention must be bool");
  }
  const dw = da.drift_witness;
  if (!Array.isArray(dw) || !dw.every((a) => typeof a === "string" && actIdxMap.has(a))) {
    throw new AuditError("HandwrittenAiReceipt invalid drift_witness");
  }
  const v1Obs = da.v1_predicted_obs;
  const v2Obs = da.v2_actual_obs;
  if (!Array.isArray(v1Obs) || !Array.isArray(v2Obs) || v1Obs.length !== obsDim || v2Obs.length !== obsDim) {
    throw new AuditError("HandwrittenAiReceipt drift observation vectors dimension mismatch");
  }
  for (const val of v1Obs) reqInt(val, "v1_predicted_obs", -32767, 32767);
  for (const val of v2Obs) reqInt(val, "v2_actual_obs", -32767, 32767);
  if (v2Sc !== nStates) {
    throw new AuditError("HandwrittenAiReceipt v2_state_count != automaton.state_count");
  }
  const [, replayedDwObs] = runAut(initSt, dw);
  if (replayedDwObs.some((v, i) => v !== v2Obs[i])) {
    throw new AuditError("HandwrittenAiReceipt drift_witness replay disagreed with v2_actual_obs");
  }
  const obsEqual = v1Obs.every((v, i) => v === v2Obs[i]);

  // 5. VL-Math cross-check, vDNA lowering, Verilog RTL, and Lean soundness
  const vm = bundle.vlmath_crosscheck;
  if (
    !hasExactKeysJs(vm, [
      "agrees_with_active_lstar",
      "vlmath_class_count",
      "vlmath_refinement_rounds",
      "witness_moore_bounded",
    ])
  ) {
    throw new AuditError("HandwrittenAiReceipt invalid vlmath_crosscheck");
  }
  const vmCc = reqInt(vm.vlmath_class_count, "vlmath_class_count", 1);
  const vmRounds = reqInt(vm.vlmath_refinement_rounds, "vlmath_refinement_rounds", 0);
  if (typeof vm.agrees_with_active_lstar !== "boolean" || typeof vm.witness_moore_bounded !== "boolean") {
    throw new AuditError("HandwrittenAiReceipt vlmath_crosscheck bools invalid");
  }

  const vd = bundle.vdna_lowering;
  if (!hasExactKeysJs(vd, ["all_transitions_exact", "ecc", "tile_count", "transitions_verified_0_lsb"])) {
    throw new AuditError("HandwrittenAiReceipt invalid vdna_lowering");
  }
  reqInt(vd.tile_count, "tile_count", 1);
  const vdVer = reqInt(vd.transitions_verified_0_lsb, "transitions_verified_0_lsb", 0);
  if (vd.ecc !== "rs32_28" || typeof vd.all_transitions_exact !== "boolean") {
    throw new AuditError("HandwrittenAiReceipt invalid vdna_lowering ecc or flag");
  }

  const vr = bundle.verilog_rtl;
  if (
    !hasExactKeysJs(vr, [
      "iverilog_0_lsb_exact",
      "iverilog_simulated",
      "module_name",
      "verilog_bytes",
      "verilog_sha256",
      "zero_float_audit_pass",
    ])
  ) {
    throw new AuditError("HandwrittenAiReceipt invalid verilog_rtl");
  }
  if (typeof vr.module_name !== "string" || !STAGE30_VERILOG_IDENT_RE.test(vr.module_name)) {
    throw new AuditError("HandwrittenAiReceipt verilog_rtl.module_name must be a valid Verilog-2001 identifier");
  }
  reqInt(vr.verilog_bytes, "verilog_bytes", 64);
  requireSha256HexJs(vr.verilog_sha256, "verilog_sha256");
  for (const bf of ["iverilog_0_lsb_exact", "iverilog_simulated", "zero_float_audit_pass"]) {
    if (typeof vr[bf] !== "boolean") {
      throw new AuditError(`HandwrittenAiReceipt verilog_rtl.${bf} must be bool`);
    }
  }

  const ls = bundle.lean_soundness;
  if (!hasExactKeysJs(ls, ["lean_file_sha256", "module", "theorem", "zero_sorry_verified"])) {
    throw new AuditError("HandwrittenAiReceipt invalid lean_soundness");
  }
  requireSha256HexJs(ls.lean_file_sha256, "lean_file_sha256");
  if (ls.module !== "VLMath.Core.Stage30ComputationSoundness") {
    throw new AuditError("HandwrittenAiReceipt invalid lean_soundness.module");
  }
  if (ls.theorem !== "VLMath.Stage30ComputationSoundness.q16_handwritten_automaton_readout_exact") {
    throw new AuditError("HandwrittenAiReceipt invalid lean_soundness.theorem");
  }
  if (typeof ls.zero_sorry_verified !== "boolean") {
    throw new AuditError("HandwrittenAiReceipt zero_sorry_verified must be bool");
  }

  const allVerified =
    automatonMinimal &&
    dw.length >= 1 &&
    !obsEqual &&
    da.monotone_suffix_retention === true &&
    v2Suf >= v1Suf &&
    v1Sc >= 1 &&
    vm.agrees_with_active_lstar === true &&
    vmCc === nStates &&
    vmRounds <= Math.max(0, nStates - 1) &&
    vm.witness_moore_bounded === true &&
    vd.all_transitions_exact === true &&
    vdVer === nStates * nAct &&
    vr.zero_float_audit_pass === true &&
    vr.iverilog_simulated === true &&
    vr.iverilog_0_lsb_exact === true &&
    ls.zero_sorry_verified === true;
  if (verdict === "VERIFIED_HANDWRITTEN_SILICON_AI") {
    if (!allVerified) {
      throw new AuditError("VERIFIED_HANDWRITTEN_SILICON_AI contradicts Stage 30 handwritten silicon invariants");
    }
  } else if (allVerified) {
    throw new AuditError("REFUSED_HANDWRITTEN_AI falsely refuses a fully verified Stage 30 handwritten AI receipt");
  }

  const declRdg = requireSha256HexJs(bundle.receipt_digest, "receipt_digest");
  const body = { ...bundle };
  delete body.receipt_digest;
  const expRdg = domainDigest("vl.handwritten-ai.v1", body);
  if (declRdg !== expRdg) {
    throw new AuditError("HandwrittenAiReceipt receipt_digest mismatch");
  }
  return {
    network_nonzero_weights: netNnz,
    q16_transitions_replayed: nStates * nAct,
    receipt_digest: expRdg,
    state_count: nStates,
    status: "PASS",
    verdict,
    verilog_0_lsb_exact: vr.iverilog_0_lsb_exact,
  };
}

export function auditPslmMotionReceipt(bundle) {
  if (!bundle || typeof bundle !== "object" || Array.isArray(bundle)) {
    throw new AuditError("PslmMotionReceipt must be a JSON object");
  }
  const expectedKeys = [
    "axiom_bytes",
    "axiom_count_admitted",
    "axiom_count_blocked_poison",
    "axiom_count_in",
    "axiom_count_pruned_mdl",
    "conditional_304_hits",
    "crawl_pages_blocked",
    "crawl_pages_fetched",
    "drift_rejections",
    "entailed_prop_count",
    "external_bytes_fetched",
    "hallucination_ppm",
    "injection_sanitized_count",
    "manifold_bytes",
    "manifold_dim",
    "max_local_bytes",
    "mdl_ratio_ppm",
    "peak_resident_bytes",
    "prev_receipt_sha256",
    "receipt_digest",
    "receipt_version",
    "schema",
    "seq",
    "ssrf_blocks",
    "status",
    "total_state_bytes",
  ];
  const extendedKeys = [
    ...expectedKeys,
    "memory_accounting_scope",
    "whole_process_memory_bound",
    "peak_accounted_bytes",
    "provenance_pin_count",
    "provenance_reference_count",
    "provenance_orphan_count",
    "provenance_bytes",
  ];
  const extended = hasExactKeysJs(bundle, extendedKeys);
  if (!extended && !hasExactKeysJs(bundle, expectedKeys)) {
    throw new AuditError("PslmMotionReceipt key set mismatch");
  }
  if (bundle.schema !== "vl.pslm-motion.v1") {
    throw new AuditError("PslmMotionReceipt schema must be vl.pslm-motion.v1");
  }
  for (const [k, v] of Object.entries(bundle)) {
    if (typeof v === "boolean" || (typeof v === "number" && !Number.isSafeInteger(v))) {
      throw new AuditError(`PslmMotionReceipt forbidden float/bool in ${k}`);
    }
  }
  const reqInt = (key, lo = 0, hi = Number.MAX_SAFE_INTEGER) => {
    const val = bundle[key];
    if (typeof val !== "number" || !Number.isSafeInteger(val) || val < lo || val > hi) {
      throw new AuditError(`PslmMotionReceipt invalid integer ${key}`);
    }
    return val;
  };
  const rv = reqInt("receipt_version", 1, 1);
  const seq = reqInt("seq", 1);
  const status = bundle.status;
  if (status !== "OK" && status !== "DEGRADED" && status !== "REFUSED") {
    throw new AuditError(`PslmMotionReceipt invalid status ${status}`);
  }
  reqInt("axiom_count_in", 0);
  const axAdm = reqInt("axiom_count_admitted", 0);
  reqInt("axiom_count_blocked_poison", 0);
  reqInt("axiom_count_pruned_mdl", 0);
  const ent = reqInt("entailed_prop_count", 0);
  const axB = reqInt("axiom_bytes", 0);
  reqInt("manifold_dim", 1);
  const manB = reqInt("manifold_bytes", 0);
  const totB = reqInt("total_state_bytes", 0);
  reqInt("mdl_ratio_ppm", 0);
  reqInt("external_bytes_fetched", 0);
  reqInt("crawl_pages_fetched", 0);
  reqInt("crawl_pages_blocked", 0);
  reqInt("conditional_304_hits", 0);
  reqInt("ssrf_blocks", 0);
  reqInt("drift_rejections", 0);
  reqInt("injection_sanitized_count", 0);
  const peakB = reqInt("peak_resident_bytes", 0);
  const maxB = reqInt("max_local_bytes", 1);
  const hallPpm = reqInt("hallucination_ppm", 0, 1000000);
  requireSha256HexJs(bundle.prev_receipt_sha256, "prev_receipt_sha256");
  if (extended) {
    const accountedB = reqInt("peak_accounted_bytes", 0);
    const pinCount = reqInt("provenance_pin_count", 0);
    const referenceCount = reqInt("provenance_reference_count", 0);
    const orphanCount = reqInt("provenance_orphan_count", 0);
    reqInt("provenance_bytes", 0);
    if (typeof bundle.memory_accounting_scope !== "string" || bundle.memory_accounting_scope.length === 0) {
      throw new AuditError("PslmMotionReceipt invalid memory_accounting_scope");
    }
    if (bundle.whole_process_memory_bound !== "not_claimed") {
      throw new AuditError("PslmMotionReceipt must not claim a whole-process memory bound");
    }
    if (accountedB !== peakB) {
      throw new AuditError("PslmMotionReceipt peak_accounted_bytes mismatch");
    }
    if (referenceCount < pinCount) {
      throw new AuditError("PslmMotionReceipt provenance references below live pin count");
    }
    if (status === "OK" && orphanCount !== 0) {
      throw new AuditError("PslmMotionReceipt OK status contains orphaned provenance pins");
    }
  }
  if (totB !== axB + manB) {
    throw new AuditError("PslmMotionReceipt total_state_bytes != axiom_bytes + manifold_bytes");
  }
  if (status === "OK" && peakB > maxB) {
    throw new AuditError("PslmMotionReceipt OK status violates peak_resident_bytes <= max_local_bytes");
  }
  if (status === "OK" && hallPpm !== 0) {
    throw new AuditError("PslmMotionReceipt OK status requires hallucination_ppm == 0");
  }
  const declRdg = requireSha256HexJs(bundle.receipt_digest, "receipt_digest");
  const body = { ...bundle };
  delete body.receipt_digest;
  const expRdg = domainDigest("vl.pslm-motion.v1", body);
  if (declRdg !== expRdg) {
    throw new AuditError("PslmMotionReceipt receipt_digest mismatch");
  }
  return {
    axiom_count_admitted: axAdm,
    entailed_prop_count: ent,
    receipt_digest: expRdg,
    receipt_version: rv,
    seq,
    status: "PASS",
    verdict: status,
  };
}

export function auditConstraintMotionReceipt(bundle) {
  if (!bundle || typeof bundle !== "object" || Array.isArray(bundle)) {
    throw new AuditError("ConstraintMotionReceipt must be a JSON object");
  }
  const expectedKeys = [
    "assignment_sha256",
    "certificate_sha256",
    "certified_automorphisms",
    "clauses",
    "decided_by_stage",
    "dpll_nodes",
    "f2_xors_extracted",
    "receipt_digest",
    "receipt_version",
    "schema",
    "source_digest",
    "status",
    "unsatisfied",
    "variables",
    "verified_flips",
    "weight_events",
    "z_adders_lifted",
  ];
  if (!hasExactKeysJs(bundle, expectedKeys)) {
    throw new AuditError("ConstraintMotionReceipt key set mismatch");
  }
  if (bundle.schema !== "vl.constraint-motion.v1") {
    throw new AuditError("ConstraintMotionReceipt schema must be vl.constraint-motion.v1");
  }
  for (const [k, v] of Object.entries(bundle)) {
    if (typeof v === "boolean" || (typeof v === "number" && !Number.isSafeInteger(v))) {
      throw new AuditError(`ConstraintMotionReceipt forbidden float/bool in ${k}`);
    }
  }
  const reqInt = (key, lo = 0, hi = Number.MAX_SAFE_INTEGER) => {
    const val = bundle[key];
    if (typeof val !== "number" || !Number.isSafeInteger(val) || val < lo || val > hi) {
      throw new AuditError(`ConstraintMotionReceipt invalid integer ${key}`);
    }
    return val;
  };
  const rv = reqInt("receipt_version", 1, 1);
  const status = bundle.status;
  if (status !== "SAT" && status !== "UNSAT" && status !== "UNRESOLVED") {
    throw new AuditError(`ConstraintMotionReceipt invalid status ${status}`);
  }
  const stage = bundle.decided_by_stage;
  if (typeof stage !== "string" || !/^[\x21-\x7e](?:[\x20-\x7e]*[\x21-\x7e])?$/.test(stage)) {
    throw new AuditError("ConstraintMotionReceipt decided_by_stage must be a non-empty printable ASCII string");
  }
  const variables = reqInt("variables", 0);
  const clauses = reqInt("clauses", 0);
  const unsatisfied = reqInt("unsatisfied", 0);
  if (unsatisfied > clauses) {
    throw new AuditError("ConstraintMotionReceipt unsatisfied cannot exceed clauses");
  }
  reqInt("verified_flips", 0);
  reqInt("weight_events", 0);
  reqInt("dpll_nodes", 0);
  reqInt("f2_xors_extracted", 0);
  reqInt("z_adders_lifted", 0);
  reqInt("certified_automorphisms", 0);

  requireSha256HexJs(bundle.source_digest, "source_digest");
  const assignSha = requireSha256HexJs(bundle.assignment_sha256, "assignment_sha256");
  const certSha = requireSha256HexJs(bundle.certificate_sha256, "certificate_sha256");
  const zero64 = "0".repeat(64);
  if (certSha === zero64) {
    throw new AuditError("ConstraintMotionReceipt requires non-zero certificate_sha256");
  }
  if (status === "SAT") {
    if (unsatisfied !== 0) {
      throw new AuditError("ConstraintMotionReceipt SAT status requires unsatisfied == 0");
    }
    if (assignSha === zero64) {
      throw new AuditError("ConstraintMotionReceipt SAT status requires non-zero assignment_sha256");
    }
  } else if (status === "UNSAT") {
    if (clauses < 1 || unsatisfied < 1) {
      throw new AuditError("ConstraintMotionReceipt UNSAT status requires clauses >= 1 and unsatisfied >= 1");
    }
    if (assignSha !== zero64) {
      throw new AuditError("ConstraintMotionReceipt UNSAT status requires zero assignment_sha256");
    }
  } else if (status === "UNRESOLVED") {
    if (clauses < 1 || unsatisfied < 1) {
      throw new AuditError("ConstraintMotionReceipt UNRESOLVED status requires clauses >= 1 and unsatisfied >= 1");
    }
  }
  const declRdg = requireSha256HexJs(bundle.receipt_digest, "receipt_digest");
  const body = { ...bundle };
  delete body.receipt_digest;
  const expRdg = domainDigest("vl.constraint-motion.v1", body);
  if (declRdg !== expRdg) {
    throw new AuditError("ConstraintMotionReceipt receipt_digest mismatch");
  }
  return {
    clauses,
    decided_by_stage: stage,
    receipt_digest: expRdg,
    receipt_version: rv,
    status: "PASS",
    unsatisfied,
    variables,
    verdict: status,
  };
}

export function auditAnyBundle(bundle) {
  switch (bundle.schema) {
    case "vl.continuity-bundle.v1":
      return auditContinuityBundle(bundle);
    case "vl.rewrite-proof.v1":
      return auditRewriteProof(bundle);
    case "vl.sheaf-bundle.v1":
      return auditSheafBundle(bundle);
    case "vl.snc-capsule.v1":
      return auditSncCapsule(bundle);
    case "vl.koopman-bundle.v1":
      return auditKoopmanBundle(bundle);
    case "vl.pfg001-flow.v1":
      return auditPfg001FlowBundle(bundle);
    case "vl.vi-consensus.v1":
      return auditViConsensusBundle(bundle);
    case "vl.precision-enclosure.v1":
      return auditPrecisionEnclosureBundle(bundle);
    case "vl.symplectic-ray.v1":
      return auditSymplecticRayBundle(bundle);
    case "vl.lift-receipt.v1":
      return auditLiftReceipt(bundle);
    case "vl.model-state-snapshot.v2":
      return auditModelStateSnapshotV2(bundle);
    case "vl.procedural-model-genome.v1":
      return auditProceduralModelGenome(bundle);
    case "vl.key-state-capsule.v1":
      return auditKeyStateCapsule(bundle);
    case "vl.path-compute-receipt.v1":
      return auditPathComputeReceipt(bundle);
    case "vl.gcpu-relay.v1":
      return auditGcpuRelayReceipt(bundle);
    case "vl.workspace-coherence.v1":
      return auditWorkspaceCoherenceReceipt(bundle);
    case "vl.hardware-realizer.v1":
      return auditHardwareRealizerReceipt(bundle);
    case "vl.fleet-dispatch.v1":
      return auditFleetDispatchReceipt(bundle);
    case "vl.eg2-fleet-expansion.v1":
      return auditEg2FleetExpansionReceipt(bundle);
    case "vl.fab16m-mesh.v1":
      return auditFab16mMeshReceipt(bundle);
    case "vl.vllang-execution.v1":
      return auditVllangExecutionReceipt(bundle);
    case "vl.workbench-session.v1":
      return auditWorkbenchSessionReceipt(bundle);
    case "vl.obstruction-route.v1":
      return auditObstructionRouteReceipt(bundle);
    case "vl.internet-vi.v1":
      return auditInternetViReceipt(bundle);
    case "vl.benchmark-scorecard.v1":
      return auditBenchmarkScorecardReceipt(bundle);
    case "vl.bootstrap-manifest.v1":
      return auditBootstrapManifestReceipt(bundle);
    case "vl.chat-turn.v1":
      return auditChatTurnReceipt(bundle);
    case "vl.cross-wave-evidence.v1":
      return auditCrossWaveEvidenceReceipt(bundle);
    case "vl.compounding-loop.v1":
      return auditCompoundingLoopReceipt(bundle);
    case "vl.factored-koopman.v1":
      return auditFactoredKoopmanReceipt(bundle);
    case "vl.carleman-fp-capsule.v1":
      return auditCarlemanFpCapsuleReceipt(bundle);
    case "vl.silicon-skill-receipt.v1":
      return auditSiliconSkillReceipt(bundle);
    case "vl.online-compounding.v1":
      return auditOnlineCompoundingReceipt(bundle);
    case "vl.ontology-extension.v1":
      return auditOntologyExtensionReceipt(bundle);
    case "vl.intention-navigation.v1":
      return auditIntentionNavigationReceipt(bundle);
    case "vl.polyphonic-bridge.v1":
      return auditPolyphonicBridgeReceipt(bundle);
    case "vl.epistemic-physics.v1":
      return auditEpistemicPhysicsReceipt(bundle);
    case "vl.rup-certificate.v1":
      return auditRupCertificateReceipt(bundle);
    case "vl.handwritten-ai.v1":
      return auditHandwrittenAiReceipt(bundle);
    case "vl.pslm-motion.v1":
      return auditPslmMotionReceipt(bundle);
    case "vl.constraint-motion.v1":
      return auditConstraintMotionReceipt(bundle);
    default:
      throw new AuditError(`Unknown bundle schema: ${bundle.schema}`);
  }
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
    const rawBuf = fs.readFileSync(args[1]);
    if (rawBuf.length >= 3 && rawBuf[0] === 0xef && rawBuf[1] === 0xbb && rawBuf[2] === 0xbf) {
      throw new AuditError("UTF-8 BOM rejected");
    }
    let raw;
    try {
      raw = new TextDecoder("utf-8", { fatal: true, ignoreBOM: true }).decode(rawBuf);
    } catch {
      throw new AuditError("Invalid UTF-8 byte sequence");
    }
    const bundle = scanStrictJsonTokens(raw, false);
    if (
      bundle &&
      typeof bundle === "object" &&
      (bundle.schema === "vl.workbench-session.v1" ||
        bundle.schema === "vl.obstruction-route.v1" ||
        bundle.schema === "vl.internet-vi.v1" ||
        bundle.schema === "vl.benchmark-scorecard.v1" ||
        bundle.schema === "vl.bootstrap-manifest.v1" ||
        bundle.schema === "vl.chat-turn.v1" ||
        bundle.schema === "vl.cross-wave-evidence.v1" ||
        bundle.schema === "vl.compounding-loop.v1" ||
        bundle.schema === "vl.factored-koopman.v1" ||
        bundle.schema === "vl.carleman-fp-capsule.v1" ||
        bundle.schema === "vl.silicon-skill-receipt.v1" ||
        bundle.schema === "vl.online-compounding.v1" ||
        bundle.schema === "vl.ontology-extension.v1" ||
        bundle.schema === "vl.intention-navigation.v1" ||
        bundle.schema === "vl.polyphonic-bridge.v1" ||
        bundle.schema === "vl.epistemic-physics.v1" ||
        bundle.schema === "vl.rup-certificate.v1" ||
        bundle.schema === "vl.handwritten-ai.v1" ||
        bundle.schema === "vl.pslm-motion.v1" ||
        bundle.schema === "vl.constraint-motion.v1")
    ) {
      scanStrictJsonTokens(raw, true);
    }
    const res = auditAnyBundle(bundle);
    console.log(JSON.stringify(res));
  } else {
    console.error("Usage: node audit.mjs [--selftest [vectors.json] | --verify-wasm <file.wasm> | --bundle <bundle.json>]");
    process.exit(2);
  }
}
