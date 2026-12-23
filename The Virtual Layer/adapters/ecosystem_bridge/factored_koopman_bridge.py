r"""Stage 21 (`U_{1.1}`) — Factored Multi-Capsule Koopman & Prime-Field `F_p` Carleman Lift Bridge
(`adapters/ecosystem_bridge/factored_koopman_bridge.py`).

Unites:
  - `The Virtual Layer`: `vl.nonlinear.FactoredBooleanKoopmanLift`, `vl.nonlinear.FpCarlemanRecurrenceLift`,
    `vl.capsule.KeyStateCapsule` (`VLKC` Kind 4 `gf2_affine` + Kind 5 `carleman_fp`),
    native Rust `vl-core`, 0-import `vl_wasm.wasm`, and dual `verifiers/audit.{py,mjs}` (#30 & #31)
  - `Navigable-Compute`: `navigable_compute.nonlinear_koopman.construct_factored_koopman_ground`
  - `Intelligent-Emulation`: `intelligent_emulation.boolean_flow.infer_factored_boolean_observable_flow`
  - `VL-Math`: Lean 4.36.0 `VLMath/Core/FactoredKoopman.lean` (0 `sorry`, 0 custom axioms)

Governing Equations:
  $$K_{\text{total}} \cong K_1 \ltimes K_2 \ltimes \dots \ltimes K_r, \quad \forall j:\; \dim(K_j) \le 512$$
  $$\Phi_{\mathbb{F}_p}\!\left(T_{\text{poly}}^{[N]}(x_0)\right) \equiv M_p^N \,\Phi_{\mathbb{F}_p}(x_0) \pmod p$$
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import hashlib
import json
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
FACTORED_KOOPMAN_SCHEMA = "vl.factored-koopman.v1"
CARLEMAN_FP_SCHEMA = "vl.carleman-fp-capsule.v1"
_ZERO64 = "0" * 64


def _ensure_paths(workspace_root: Path = WORKSPACE_ROOT) -> None:
    for rel in (
        "The Virtual Layer/python",
        "The Virtual Layer",
        "Navigable-Compute-main",
        "Intelligent-Emulation-main",
    ):
        p = str(workspace_root / rel)
        if p not in sys.path:
            sys.path.insert(0, p)


def _lean_factored_koopman_sha256(workspace_root: Path = WORKSPACE_ROOT) -> str:
    lean_file = workspace_root / "VL-Math" / "VLMath" / "Core" / "FactoredKoopman.lean"
    if not lean_file.is_file():
        raise FileNotFoundError(f"Required Lean 4 proof module missing: {lean_file}")
    return hashlib.sha256(lean_file.read_bytes()).hexdigest()


def run_dual_auditors_on_receipt(
    receipt: Mapping[str, Any], workspace_root: Path = WORKSPACE_ROOT
) -> dict[str, Any]:
    """Run BOTH zero-import standalone auditors (`audit.py` and `audit.mjs`) on any Stage 21 receipt."""
    verifiers = workspace_root / "The Virtual Layer" / "verifiers"
    audit_py = verifiers / "audit.py"
    audit_mjs = verifiers / "audit.mjs"
    raw = json.dumps(receipt, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    with tempfile.TemporaryDirectory(prefix="vl_stage21_audit_") as td:
        fp = Path(td) / "receipt.json"
        fp.write_text(raw, encoding="ascii")
        p_py = subprocess.run(
            [sys.executable, "-B", str(audit_py), "--bundle", str(fp)],
            check=False,
            capture_output=True,
            text=True,
            timeout=20,
        )
        p_js = subprocess.run(
            ["node", str(audit_mjs), "--bundle", str(fp)],
            check=False,
            capture_output=True,
            text=True,
            timeout=20,
        )
        if p_py.returncode != 0:
            raise ValueError(f"audit.py refused receipt: {p_py.stderr or p_py.stdout}")
        if p_js.returncode != 0:
            raise ValueError(f"audit.mjs refused receipt: {p_js.stderr or p_js.stdout}")
        out_py = json.loads(p_py.stdout)
        out_js = json.loads(p_js.stdout)
        if out_py != out_js or out_py.get("status") != "PASS":
            raise ValueError(f"Dual auditor mismatch: py={out_py} vs js={out_js}")
        return out_py


def compile_and_verify_factored_koopman(
    *,
    width: int,
    operator_anf: Sequence[Sequence[int]],
    observer_anf: Sequence[int],
    initial_state: int,
    horizon_steps: int,
    max_capsule_dim: int | None = None,
    include_wasm: bool = True,
    verify_direct_oracle: bool = True,
    workspace_root: Path = WORKSPACE_ROOT,
) -> dict[str, Any]:
    """Compile a coupled nonlinear Boolean system into a Factored Multi-Capsule Koopman receipt
    (`vl.factored-koopman.v1`), proving whether a single flat capsule exceeds `max_capsule_dim`
    (when a finite cap is provided) or lifting at arbitrary unbounded width when `max_capsule_dim is None`,
    verifying 3-way Python/Rust/WASM parity at `horizon_steps`, and running dual auditors.
    """
    _ensure_paths(workspace_root)
    from vl.canonical import domain_digest
    from vl.nonlinear import (
        BooleanKoopmanLift,
        FactoredBooleanKoopmanLift,
        NonlinearLiftRefused,
    )

    lean_sha = _lean_factored_koopman_sha256(workspace_root)

    # Probe whether single flat VLKC capsule hits the requested dimension budget (only if finite cap requested)
    flat_wall_exceeded = False
    if max_capsule_dim is not None:
        try:
            BooleanKoopmanLift.construct(
                width=width,
                operators_anf=(operator_anf,),
                observers_anf=(observer_anf,),
                max_basis_dim=max_capsule_dim,
            )
        except NonlinearLiftRefused:
            flat_wall_exceeded = True

    try:
        factored = FactoredBooleanKoopmanLift.construct(
            width=width,
            operator_anf=operator_anf,
            observer_anf=observer_anf,
            max_capsule_dim=max_capsule_dim,
            skip_flat_attempt=flat_wall_exceeded,
        )
    except NonlinearLiftRefused:
        body: dict[str, Any] = {
            "admitted": False,
            "combinator_anf": [],
            "contains_float": False,
            "decomposition_kind": "refused_irreducible",
            "factor_count": 0,
            "factor_dims": [],
            "flat_wall_exceeded": True,
            "horizon_steps": int(horizon_steps),
            "interpreters_verified": [],
            "lean_module_sha256": lean_sha,
            "max_capsule_dim": int(max_capsule_dim) if max_capsule_dim is not None else 1,
            "parity_verified": False,
            "predicted_bit": -1,
            "schema": FACTORED_KOOPMAN_SCHEMA,
            "state_width": int(width),
            "status": "REFUSED_IRREDUCIBLE_KOOPMAN_WALL",
            "total_factored_dim": 0,
        }
        receipt = {**body, "receipt_digest": domain_digest(FACTORED_KOOPMAN_SCHEMA, body)}
        run_dual_auditors_on_receipt(receipt, workspace_root)
        return receipt

    jump = factored.jump_with_parity(
        initial_state, horizon_steps, include_wasm=include_wasm
    )
    if verify_direct_oracle:
        oracle_bit = factored.evaluate_direct(initial_state, horizon_steps)
        if oracle_bit != jump["predicted_bit"]:
            raise ValueError(
                f"Factored Koopman prediction {jump['predicted_bit']} != direct oracle {oracle_bit}"
            )

    eff_max_dim = (
        int(max_capsule_dim)
        if max_capsule_dim is not None
        else max(1, *(int(d) for d in factored.factor_dims))
    )
    body = {
        "admitted": True,
        "combinator_anf": list(jump["combinator_anf"]),
        "contains_float": False,
        "decomposition_kind": str(jump["decomposition_kind"]),
        "factor_count": int(jump["factor_count"]),
        "factor_dims": [int(d) for d in factored.factor_dims],
        "flat_wall_exceeded": bool(flat_wall_exceeded),
        "horizon_steps": int(horizon_steps),
        "interpreters_verified": sorted(set(jump["interpreters_verified"])),
        "lean_module_sha256": lean_sha,
        "max_capsule_dim": eff_max_dim,
        "parity_verified": True,
        "predicted_bit": int(jump["predicted_bit"]),
        "schema": FACTORED_KOOPMAN_SCHEMA,
        "state_width": int(width),
        "status": "ADMITTED_FACTORED_KOOPMAN",
        "total_factored_dim": int(factored.total_factored_dim),
    }
    receipt = {**body, "receipt_digest": domain_digest(FACTORED_KOOPMAN_SCHEMA, body)}
    run_dual_auditors_on_receipt(receipt, workspace_root)
    return receipt


def discover_and_verify_carleman_fp(
    *,
    modulus_p: int,
    transitions: Sequence[tuple[Sequence[int], Sequence[int]]] | None = None,
    transition_polys: Sequence[Mapping[tuple[int, ...], int]] | None = None,
    x0: Sequence[int],
    horizon_steps: int,
    max_degree: int = 3,
    holdout: int = 6,
    max_carleman_dim: int | None = None,
    include_wasm: bool = True,
    verify_direct_oracle: bool = True,
    workspace_root: Path = WORKSPACE_ROOT,
) -> dict[str, Any]:
    """Discover or compile a prime-field F_p polynomial recurrence into VLKC Kind 5 (`carleman_fp`),
    verify 3-way Python/Rust/WASM parity at `horizon_steps`, and emit dual-audited
    `vl.carleman-fp-capsule.v1` (#31).
    """
    _ensure_paths(workspace_root)
    from vl.canonical import domain_digest
    from vl.nonlinear import FpCarlemanRecurrenceLift, NonlinearLiftRefused

    lean_sha = _lean_factored_koopman_sha256(workspace_root)

    try:
        if transitions is not None:
            lift = FpCarlemanRecurrenceLift.discover_from_transitions(
                modulus_p=modulus_p,
                transitions=transitions,
                max_degree=max_degree,
                holdout=holdout,
                max_carleman_dim=max_carleman_dim,
            )
        elif transition_polys is not None:
            lift = FpCarlemanRecurrenceLift.from_polynomials(
                modulus_p=modulus_p,
                transition_polys=transition_polys,
                max_carleman_dim=max_carleman_dim,
                discovery_method="declared_polynomial",
            )
        else:
            raise NonlinearLiftRefused("REFUSED_UNIDENTIFIED_FP_LAW: must supply transitions or transition_polys.")
    except NonlinearLiftRefused as exc:
        msg = str(exc)
        status = (
            "REFUSED_CARLEMAN_DIMENSION_WALL"
            if "REFUSED_CARLEMAN_DIMENSION_WALL" in msg
            else "REFUSED_UNIDENTIFIED_FP_LAW"
        )
        body: dict[str, Any] = {
            "admitted": False,
            "carleman_dim": 0,
            "contains_float": False,
            "degree": 0,
            "discovery_method": "refused",
            "horizon_steps": int(horizon_steps),
            "initial_capsule_digest": _ZERO64,
            "interpreters_verified": [],
            "jumped_capsule_digest": _ZERO64,
            "lean_module_sha256": lean_sha,
            "modulus_p": int(modulus_p),
            "predicted_state": [],
            "schema": CARLEMAN_FP_SCHEMA,
            "status": status,
            "three_way_parity_verified": False,
            "variety_verified": False,
        }
        receipt = {**body, "receipt_digest": domain_digest(CARLEMAN_FP_SCHEMA, body)}
        run_dual_auditors_on_receipt(receipt, workspace_root)
        return receipt

    jump = lift.jump_with_parity(
        x0, horizon_steps, include_wasm=include_wasm, capsule_id=f"stage21-fp{modulus_p}"
    )
    if verify_direct_oracle:
        oracle_state = list(lift.evaluate_direct(x0, horizon_steps))
        if oracle_state != jump["predicted_state"]:
            raise ValueError(
                f"Carleman F_{modulus_p} prediction {jump['predicted_state']} != direct oracle {oracle_state}"
            )
    interps = sorted(set(jump["interpreters_verified"]))
    three_way = all(k in interps for k in ("python", "rust", "wasm"))

    body = {
        "admitted": True,
        "carleman_dim": int(lift.carleman_dim),
        "contains_float": False,
        "degree": int(lift.degree),
        "discovery_method": str(lift.discovery_method),
        "horizon_steps": int(horizon_steps),
        "initial_capsule_digest": str(jump["initial_capsule_digest"]),
        "interpreters_verified": interps,
        "jumped_capsule_digest": str(jump["jumped_capsule_digest"]),
        "lean_module_sha256": lean_sha,
        "modulus_p": int(modulus_p),
        "predicted_state": [int(v) for v in jump["predicted_state"]],
        "schema": CARLEMAN_FP_SCHEMA,
        "status": "ADMITTED_CARLEMAN_FP",
        "three_way_parity_verified": bool(three_way),
        "variety_verified": bool(jump["variety_verified"]),
    }
    receipt = {**body, "receipt_digest": domain_digest(CARLEMAN_FP_SCHEMA, body)}
    run_dual_auditors_on_receipt(receipt, workspace_root)
    return receipt
