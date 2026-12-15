r"""LT-3 — Proof-Carrying Intelligence (`lt3_proof_carrying_intelligence.py`).

Closes the formal verification loop with `VL-Math` and live **Lean 4.36.0**
(`leanprover/lean4:v4.36.0`, 0 `sorry`, clean `#print axioms`):
  1. Emits self-contained, machine-checkable Lean 4.36.0 proof certificates alongside
     synthesized VL artifacts across three core domains:
     - **Sylvester FWHT Involution (LT-2 -> LT-3):**
       $\forall x \in \mathbb{Z}^8,\; H_8(H_8(x)) = 8x$ (0 `sorry`, 0 axioms).
     - **Binary Affine Quotient Commutation (`VL-Math` `BinaryAffineCertificate` -> LT-3):**
       Synthesizes a live $\mathbb{F}_2$ quotient certificate via
       `adapters.algosolve_bridge.bqp_obstruction.build_binary_affine_certificate`, emits
       its exact Lean 4.36.0 projection/transition definitions, and machine-checks
       $\forall x \in \mathbb{F}_2^n,\; \text{project}(\text{sourceStep}(x)) = \text{quotientStep}(\text{project}(x))$.
     - **Observation Continuity / Strong-ETag Reuse (LT-1 & `VL-Math` `ObservationContinuity` -> LT-3):**
       Machine-checks `matching_strong_pin_reusable` and `weak_reuse_requires_opt_in`.
  2. **Honest Refusal with Machine-Checked Missing-Premise Witness:**
     When asked to certify an unprovable or under-constrained claim (e.g., weak ETag reuse
     without opt-in, or a corrupted quotient matrix), refuses fail-closed (`REFUSED_WITH_WITNESS`),
     states the exact missing mathematical premise, and machine-checks a Lean 4.36.0 refutation
     theorem (`¬ Claim`) exhibiting the concrete counterexample with 0 `sorry` and clean axioms.
  3. **Canonical Zero-Float `KeyStateCapsule`** dual-audited by `audit.py` + `audit.mjs`.
"""

from __future__ import annotations

import hashlib
import re
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from adapters.algosolve_bridge.bqp_obstruction import build_binary_affine_certificate
from adapters.ecosystem_bridge.substrate_parity import (
    _dual_audit_capsule,
    _run_wsl,
    _win_to_wsl_path,
)
from adapters.ecosystem_bridge.vlmath_bridge import vlmath_runtime_info
from vl.canonical import domain_digest, validate_canonical_metadata_v1
from vl.capsule import KeyStateCapsule

LEAN436_BIN = "/root/.elan/toolchains/leanprover--lean4---v4.36.0/bin/lean"
ALLOWED_LEAN_AXIOMS: frozenset[str] = frozenset({"propext", "Classical.choice", "Quot.sound"})

_FORBIDDEN_LEAN_TOKEN_RE = re.compile(r"\b(sorry|admit|axiom|unsafe)\b")
_AXIOMS_LINE_RE = re.compile(
    r"^'([^']+)'\s+(?:depends on axioms:\s*\[([^\]]*)\]|does not depend on any axioms)\s*$"
)


class LT3ProofError(ValueError):
    """Fail-closed error in LT-3 Proof-Carrying Intelligence verification."""


def _strip_lean_comments(src: str) -> str:
    # Strip block comments /- ... -/ and line comments -- ...
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    return re.sub(r"--.*", "", no_block)


def verify_lean4_certificate(
    lean_source: str,
    required_theorems: Sequence[str],
    *,
    allow_static_check_bypass: bool = False,
) -> dict[str, Any]:
    """Compile and kernel-verify a Lean 4.36.0 certificate in WSL2.

    Enforces:
      - Zero `sorry` / `admit` / custom `axiom` / `unsafe` in source (fail-closed),
      - Exit code 0 from Lean 4.36.0 kernel,
      - `#print axioms <thm>` for every theorem in `required_theorems` contains zero
        `sorryAx` and only standard axioms in `ALLOWED_LEAN_AXIOMS`.
    """
    if not required_theorems:
        raise LT3ProofError("required_theorems must be non-empty")

    code_only = _strip_lean_comments(lean_source)
    forbidden_hits = _FORBIDDEN_LEAN_TOKEN_RE.findall(code_only)
    if forbidden_hits and not allow_static_check_bypass:
        raise LT3ProofError(f"Forbidden Lean tokens detected before kernel check: {sorted(set(forbidden_hits))}")

    # Append #print axioms directives for every required theorem
    audit_suffix = "\n".join(f"#print axioms {thm}" for thm in required_theorems)
    full_source = lean_source.rstrip() + "\n\n" + audit_suffix + "\n"
    cert_sha256 = hashlib.sha256(lean_source.encode("utf-8")).hexdigest()

    ver_proc = _run_wsl([LEAN436_BIN, "--version"], check=True)
    lean_version = ver_proc.stdout.strip().splitlines()[0] if ver_proc.stdout.strip() else "unknown"

    with tempfile.TemporaryDirectory(prefix="vl_lt3_lean_") as td:
        lean_file = Path(td) / "certificate.lean"
        lean_file.write_text(full_source, encoding="utf-8")
        proc = _run_wsl([LEAN436_BIN, _win_to_wsl_path(lean_file)], check=False)

    stdout = proc.stdout.strip()
    stderr = proc.stderr.strip()

    axioms_by_thm: dict[str, list[str]] = {}
    for line in stdout.splitlines():
        m = _AXIOMS_LINE_RE.match(line.strip())
        if m:
            thm_name = m.group(1)
            raw_ax = m.group(2)
            if raw_ax is None:
                axioms_by_thm[thm_name] = []
            else:
                axioms_by_thm[thm_name] = [a.strip() for a in raw_ax.split(",") if a.strip()]

    missing_axioms_reports = [t for t in required_theorems if t not in axioms_by_thm]
    disallowed_axioms: list[str] = []
    for thm_name, ax_list in axioms_by_thm.items():
        for ax in ax_list:
            if ax not in ALLOWED_LEAN_AXIOMS:
                disallowed_axioms.append(f"{thm_name}:{ax}")

    kernel_ok = (
        proc.returncode == 0
        and len(forbidden_hits) == 0
        and len(missing_axioms_reports) == 0
        and len(disallowed_axioms) == 0
    )

    return {
        "verified": kernel_ok,
        "lean_version": lean_version,
        "returncode": int(proc.returncode),
        "certificate_sha256": cert_sha256,
        "required_theorems": list(required_theorems),
        "axioms_by_theorem": axioms_by_thm,
        "zero_sorry_verified": len(forbidden_hits) == 0 and all(
            "sorryAx" not in ax_list for ax_list in axioms_by_thm.values()
        ),
        "axioms_clean": len(disallowed_axioms) == 0 and len(missing_axioms_reports) == 0,
        "disallowed_axioms": disallowed_axioms,
        "missing_axioms_reports": missing_axioms_reports,
        "stderr_excerpt": stderr[:400],
    }


def emit_fwht8_involution_lean_certificate() -> tuple[str, tuple[str, ...]]:
    """Emit a Lean 4.36.0 proof that multiplier-free Sylvester FWHT_8 is an involution:
    forall x in Z^8, fwht8 (fwht8 x) = 8 * x.
    """
    src = """\
-- LT-3 Proof-Carrying Certificate: Multiplier-Free Sylvester FWHT_8 Involution
-- Proves H_8 (H_8 x) = 8 * x over arbitrary integers (0 sorry, 0 axioms).

structure Vec8 where
  x0 : Int
  x1 : Int
  x2 : Int
  x3 : Int
  x4 : Int
  x5 : Int
  x6 : Int
  x7 : Int
deriving DecidableEq, Repr

def fwht8 (v : Vec8) : Vec8 :=
  let s1_0 := v.x0 + v.x1
  let s1_1 := v.x0 - v.x1
  let s1_2 := v.x2 + v.x3
  let s1_3 := v.x2 - v.x3
  let s1_4 := v.x4 + v.x5
  let s1_5 := v.x4 - v.x5
  let s1_6 := v.x6 + v.x7
  let s1_7 := v.x6 - v.x7
  let s2_0 := s1_0 + s1_2
  let s2_1 := s1_1 + s1_3
  let s2_2 := s1_0 - s1_2
  let s2_3 := s1_1 - s1_3
  let s2_4 := s1_4 + s1_6
  let s2_5 := s1_5 + s1_7
  let s2_6 := s1_4 - s1_6
  let s2_7 := s1_5 - s1_7
  { x0 := s2_0 + s2_4
    x1 := s2_1 + s2_5
    x2 := s2_2 + s2_6
    x3 := s2_3 + s2_7
    x4 := s2_0 - s2_4
    x5 := s2_1 - s2_5
    x6 := s2_2 - s2_6
    x7 := s2_3 - s2_7 }

theorem fwht8_involution (v : Vec8) :
    fwht8 (fwht8 v) =
      { x0 := 8 * v.x0, x1 := 8 * v.x1, x2 := 8 * v.x2, x3 := 8 * v.x3,
        x4 := 8 * v.x4, x5 := 8 * v.x5, x6 := 8 * v.x6, x7 := 8 * v.x7 } := by
  cases v with
  | mk x0 x1 x2 x3 x4 x5 x6 x7 =>
    simp only [fwht8, Vec8.mk.injEq]
    refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> omega
"""
    return src, ("fwht8_involution",)


def emit_binary_affine_quotient_lean_certificate() -> tuple[str, tuple[str, ...], dict[str, Any]]:
    """Synthesize a live F_2 BinaryAffineCertificate from `bqp_obstruction` and emit a
    machine-checkable Lean 4.36.0 certificate proving `project (sourceStep x) = quotientStep (project x)`
    and `observer x = decoder (project x)` for ALL states x in F_2^4.
    """
    # 4-bit source system whose observable subspace is 2-dimensional (bits 0 and 1 evolve independently of bits 2,3)
    action_matrices = {
        "step": [
            0b0011,  # bit0' = bit0 ^ bit1
            0b0001,  # bit1' = bit0
            0b1100,  # unobservable hidden dynamics
            0b0101,
        ]
    }
    action_offsets = {"step": 0b0001}
    observer_rows = [0b0001]  # observe bit 0 -> future-observable span = {bit0, bit1} (rank 2)

    packet = build_binary_affine_certificate(
        n_bits=4,
        action_matrices=action_matrices,
        action_offsets=action_offsets,
        observer_rows=observer_rows,
    )
    b0 = int(packet["basis_rows_hex"][0], 16)
    b1 = int(packet["basis_rows_hex"][1], 16)
    m0 = int(packet["M_actions_hex"]["step"][0], 16)
    m1 = int(packet["M_actions_hex"]["step"][1], 16)
    c0 = int(packet["c_offsets_hex"]["step"], 16)
    d0 = int(packet["D_decoders_hex"][0], 16)

    src = f"""\
-- LT-3 Proof-Carrying Certificate: Synthesized F_2 BinaryAffineCertificate Commutation
-- Synthesized from live VL `build_binary_affine_certificate` (n=4 -> quotient_dim=2).

def parity4 (m x : Nat) : Bool :=
  let v := m &&& x
  (((v >>> 0) &&& 1) ^^^ ((v >>> 1) &&& 1) ^^^ ((v >>> 2) &&& 1) ^^^ ((v >>> 3) &&& 1)) == 1

def parity2 (m z : Nat) : Bool :=
  let v := m &&& z
  (((v >>> 0) &&& 1) ^^^ ((v >>> 1) &&& 1)) == 1

def b2n (b : Bool) : Nat := if b then 1 else 0

def sourceStep (x : Nat) : Nat :=
  let r0 := parity4 3 x != true
  let r1 := parity4 1 x
  let r2 := parity4 12 x
  let r3 := parity4 5 x
  (b2n r0) ||| ((b2n r1) <<< 1) ||| ((b2n r2) <<< 2) ||| ((b2n r3) <<< 3)

def project (x : Nat) : Nat :=
  (b2n (parity4 {b0} x)) ||| ((b2n (parity4 {b1} x)) <<< 1)

def quotientStep (z : Nat) : Nat :=
  let q0 := parity2 {m0} z != ({c0 & 1} == 1)
  let q1 := parity2 {m1} z != ({(c0 >> 1) & 1} == 1)
  (b2n q0) ||| ((b2n q1) <<< 1)

def sourceObs (x : Nat) : Bool := parity4 1 x
def quotientObs (z : Nat) : Bool := parity2 {d0} z

theorem project_sourceStep_exact :
    ∀ x : Fin 16, project (sourceStep x.val) = quotientStep (project x.val) := by
  decide

theorem observer_factorization_exact :
    ∀ x : Fin 16, sourceObs x.val = quotientObs (project x.val) := by
  decide
"""
    meta = {
        "n_source_bits": int(packet["n_source_bits"]),
        "quotient_dim": int(packet["quotient_dim"]),
        "basis_rows_hex": list(packet["basis_rows_hex"]),
        "M_step_hex": list(packet["M_actions_hex"]["step"]),
        "c_step_hex": str(packet["c_offsets_hex"]["step"]),
        "D_decoders_hex": list(packet["D_decoders_hex"]),
    }
    return src, ("project_sourceStep_exact", "observer_factorization_exact"), meta


def emit_observation_continuity_lean_certificate() -> tuple[str, tuple[str, ...]]:
    """Emit a Lean 4.36.0 certificate mirroring `VLMath.Core.ObservationContinuity`:
    strong ETag pin reuse safety AND weak ETag opt-in requirement.
    """
    src = """\
-- LT-3 Proof-Carrying Certificate: Observation Continuity (Strong-ETag Pin Reuse)
-- Mirrors `VLMath.Core.ObservationContinuity` with 0 sorry and 0 axioms.

inductive RevisionStrength where
  | strong
  | weak
  | unknown
deriving DecidableEq, Repr

structure RevisionPin where
  sourceId : Nat
  revisionId : Nat
  strength : RevisionStrength
deriving DecidableEq, Repr

def reusableUnder (pin observed : RevisionPin) (allowWeak : Bool) : Bool :=
  if pin.sourceId != observed.sourceId then false
  else if pin.revisionId != observed.revisionId then false
  else match pin.strength, observed.strength with
    | .strong, .strong => true
    | .weak, .weak => allowWeak
    | _, _ => false

theorem matching_strong_pin_reusable (s r : Nat) (allowWeak : Bool) :
    reusableUnder ⟨s, r, .strong⟩ ⟨s, r, .strong⟩ allowWeak = true := by
  simp [reusableUnder]

theorem weak_reuse_requires_opt_in (pin obs : RevisionPin)
    (hWeak : pin.strength = .weak) :
    reusableUnder pin obs false = false := by
  unfold reusableUnder
  split
  · rfl
  · split
    · rfl
    · rw [hWeak]
      cases obs.strength <;> rfl

theorem etag_mismatch_refuses_fail_closed (s r1 r2 : Nat) (st1 st2 : RevisionStrength) (aw : Bool)
    (hNeq : r1 ≠ r2) :
    reusableUnder ⟨s, r1, st1⟩ ⟨s, r2, st2⟩ aw = false := by
  unfold reusableUnder
  simp [hNeq]
"""
    return src, (
        "matching_strong_pin_reusable",
        "weak_reuse_requires_opt_in",
        "etag_mismatch_refuses_fail_closed",
    )


def certify_or_witness_claim(claim_kind: str) -> dict[str, Any]:
    """Proof-carrying synthesizer with honest fail-closed refusal + missing-premise witness.

    Supported provable claims:
      - `"fwht8_involution"`
      - `"binary_affine_quotient"`
      - `"observation_continuity"`

    Supported unprovable/under-constrained claims (emit Lean 4.36.0 refutation + missing premise):
      - `"weak_etag_reuse_without_opt_in"`
      - `"corrupted_quotient_commutation"`
    """
    if claim_kind == "fwht8_involution":
        src, thms = emit_fwht8_involution_lean_certificate()
        ver = verify_lean4_certificate(src, thms)
        return {
            "claim_kind": claim_kind,
            "status": "PROVED" if ver["verified"] else "KERNEL_FAILED",
            "missing_premise": None,
            "lean_verification": ver,
        }

    if claim_kind == "binary_affine_quotient":
        src, thms, meta = emit_binary_affine_quotient_lean_certificate()
        ver = verify_lean4_certificate(src, thms)
        return {
            "claim_kind": claim_kind,
            "status": "PROVED" if ver["verified"] else "KERNEL_FAILED",
            "missing_premise": None,
            "synthesized_packet_meta": meta,
            "lean_verification": ver,
        }

    if claim_kind == "observation_continuity":
        src, thms = emit_observation_continuity_lean_certificate()
        ver = verify_lean4_certificate(src, thms)
        return {
            "claim_kind": claim_kind,
            "status": "PROVED" if ver["verified"] else "KERNEL_FAILED",
            "missing_premise": None,
            "lean_verification": ver,
        }

    if claim_kind == "weak_etag_reuse_without_opt_in":
        refutation_src = """\
inductive RevisionStrength where | strong | weak | unknown deriving DecidableEq
structure RevisionPin where
  sourceId : Nat
  revisionId : Nat
  strength : RevisionStrength
deriving DecidableEq

def reusableUnder (pin observed : RevisionPin) (allowWeak : Bool) : Bool :=
  if pin.sourceId != observed.sourceId then false
  else if pin.revisionId != observed.revisionId then false
  else match pin.strength, observed.strength with
    | .strong, .strong => true
    | .weak, .weak => allowWeak
    | _, _ => false

theorem weak_etag_without_opt_in_refuted :
    ¬ (∀ p : RevisionPin, p.strength = .weak → reusableUnder p p false = true) := by
  intro h
  have h0 := h ⟨1, 42, .weak⟩ rfl
  simp [reusableUnder] at h0
"""
        ver = verify_lean4_certificate(refutation_src, ("weak_etag_without_opt_in_refuted",))
        return {
            "claim_kind": claim_kind,
            "status": "REFUSED_WITH_WITNESS",
            "missing_premise": (
                "Missing premise: either (pin.strength = RevisionStrength.strong ∧ "
                "observed.strength = RevisionStrength.strong) OR explicit opt-in (allowWeak = true)."
            ),
            "counterexample_witness": {
                "source_id": 1,
                "revision_id": 42,
                "strength": "weak",
                "allow_weak": False,
                "evaluated_reusable": False,
            },
            "lean_refutation_verification": ver,
        }

    if claim_kind == "corrupted_quotient_commutation":
        refutation_src = """\
def parity4 (m x : Nat) : Bool :=
  let v := m &&& x
  (((v >>> 0) &&& 1) ^^^ ((v >>> 1) &&& 1) ^^^ ((v >>> 2) &&& 1) ^^^ ((v >>> 3) &&& 1)) == 1

def b2n (b : Bool) : Nat := if b then 1 else 0

def sourceStep (x : Nat) : Nat :=
  let r0 := parity4 3 x != true
  let r1 := parity4 1 x
  (b2n r0) ||| ((b2n r1) <<< 1)

def project (x : Nat) : Nat :=
  (b2n (parity4 1 x)) ||| ((b2n (parity4 2 x)) <<< 1)

-- Corrupted quotient drops the offset c_0 = 1
def corruptedQuotientStep (z : Nat) : Nat :=
  let q0 := parity4 3 z
  let q1 := parity4 1 z
  (b2n q0) ||| ((b2n q1) <<< 1)

theorem corrupted_quotient_refuted :
    ¬ (∀ x : Fin 16, project (sourceStep x.val) = corruptedQuotientStep (project x.val)) := by
  decide
"""
        ver = verify_lean4_certificate(refutation_src, ("corrupted_quotient_refuted",))
        return {
            "claim_kind": claim_kind,
            "status": "REFUSED_WITH_WITNESS",
            "missing_premise": (
                "Missing affine bias invariant (Lean clause 4): quotientBias c_a = B * b_a "
                "must equal 0x1; corrupted quotient uses c_a = 0x0, failing at state x = 0."
            ),
            "counterexample_witness": {
                "state_x": 0,
                "project_source_step_x": 1,
                "corrupted_quotient_step_project_x": 0,
            },
            "lean_refutation_verification": ver,
        }

    raise LT3ProofError(f"Unknown LT-3 claim_kind: {claim_kind!r}")


def run_lt3_proof_carrying_intelligence_bundle() -> dict[str, Any]:
    """Run the full LT-3 Proof-Carrying Intelligence suite with live Lean 4.36.0 + VL-Math."""
    vlmath_info = vlmath_runtime_info()

    proved_fwht = certify_or_witness_claim("fwht8_involution")
    proved_affine = certify_or_witness_claim("binary_affine_quotient")
    proved_etag = certify_or_witness_claim("observation_continuity")
    refused_weak_etag = certify_or_witness_claim("weak_etag_reuse_without_opt_in")
    refused_corrupt_quot = certify_or_witness_claim("corrupted_quotient_commutation")

    all_proved_verified = all(
        c["status"] == "PROVED"
        and c["lean_verification"]["verified"] is True
        and c["lean_verification"]["zero_sorry_verified"] is True
        and c["lean_verification"]["axioms_clean"] is True
        for c in (proved_fwht, proved_affine, proved_etag)
    )
    all_refutations_verified = all(
        c["status"] == "REFUSED_WITH_WITNESS"
        and isinstance(c["missing_premise"], str)
        and len(c["missing_premise"]) > 0
        and c["lean_refutation_verification"]["verified"] is True
        and c["lean_refutation_verification"]["zero_sorry_verified"] is True
        and c["lean_refutation_verification"]["axioms_clean"] is True
        for c in (refused_weak_etag, refused_corrupt_quot)
    )

    state_digest = domain_digest(
        "vl.lt3.proof-carrying-intelligence.v1",
        {
            "vlmath_head_commit": str(vlmath_info["head_commit"]),
            "fwht_sha256": proved_fwht["lean_verification"]["certificate_sha256"],
            "affine_sha256": proved_affine["lean_verification"]["certificate_sha256"],
            "etag_sha256": proved_etag["lean_verification"]["certificate_sha256"],
            "weak_etag_refutation_sha256": refused_weak_etag["lean_refutation_verification"]["certificate_sha256"],
            "corrupt_quot_refutation_sha256": refused_corrupt_quot["lean_refutation_verification"]["certificate_sha256"],
            "all_proved_verified": all_proved_verified,
            "all_refutations_verified": all_refutations_verified,
        },
    )

    capsule = KeyStateCapsule.from_gtns_envelope(
        capsule_id="lt3-lean436-proof-carrying-bundle-v1",
        triple_seal_digest=state_digest,
        codec_profile="lt3_lean436_zero_sorry_clean_axioms_v1",
        container_version="2.2",
        five_adic_bucket=5,
        rho_ppm=1_000_000,
        k3_status="true",
        conflict_h1=False,
        seal_tag="istar8_2i_u64",
        state_digest=state_digest,
        resident_bytes=2048,
        intention_scope="lt3:proof-carrying-intelligence-lean436",
    ).to_dict()
    dual_audit = _dual_audit_capsule(capsule)

    report = {
        "schema": "vl.lt3.proof-carrying-intelligence.receipt.v1",
        "lean_version": proved_fwht["lean_verification"]["lean_version"],
        "vlmath_head_commit": str(vlmath_info["head_commit"]),
        "vlmath_all_lean_contracts_verified": bool(vlmath_info["all_lean_contracts_verified"]),
        "all_proved_verified": all_proved_verified,
        "all_refutations_verified": all_refutations_verified,
        "claims": {
            "fwht8_involution": proved_fwht,
            "binary_affine_quotient": proved_affine,
            "observation_continuity": proved_etag,
            "weak_etag_reuse_without_opt_in": refused_weak_etag,
            "corrupted_quotient_commutation": refused_corrupt_quot,
        },
        "capsule_digest": state_digest,
        "dual_audit": dual_audit,
    }
    validate_canonical_metadata_v1(report)
    return report
