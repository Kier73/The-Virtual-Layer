"""Stage 21 (`U_{1.1}`) End-to-End Verification Suite:
Factored Multi-Capsule Koopman (`vl.factored-koopman.v1`) & Prime-Field F_p Carleman
(`vl.carleman-fp-capsule.v1`, VLKC Kind 5) across Python, Native Rust `vl-core`, 0-import
`vl_wasm.wasm`, `Navigable-Compute`, `Intelligent-Emulation`, Lean 4.36.0 `VLMath.Core.FactoredKoopman`,
and Dual Zero-Import Auditors (`audit.py` / `audit.mjs`).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
for rel in (
    "The Virtual Layer/python",
    "The Virtual Layer",
    "Navigable-Compute-main",
    "Intelligent-Emulation-main",
):
    p = str(WORKSPACE_ROOT / rel)
    if p not in sys.path:
        sys.path.insert(0, p)

from intelligent_emulation.boolean_flow import infer_factored_boolean_observable_flow
from navigable_compute.nonlinear_koopman import (
    BooleanOperator,
    construct_factored_koopman_ground,
)
from vl.accel import BRIDGE
from vl.capsule import KeyStateCapsule, verify_cross_interpreter_parity
from vl.nonlinear import (
    BooleanKoopmanLift,
    FpCarlemanRecurrenceLift,
    NonlinearLiftRefused,
)

from adapters.ecosystem_bridge.factored_koopman_bridge import (
    compile_and_verify_factored_koopman,
    discover_and_verify_carleman_fp,
    run_dual_auditors_on_receipt,
)


def _nfsr_block_anf(offset: int, width: int, feedback_local: tuple[int, ...]) -> list[tuple[int, ...]]:
    """Build `width` ANF shift-register rows shifted by `offset` bits."""
    def _shift_mask(m: int) -> int:
        if m == 0:
            return 0
        out = 0
        b = m
        while b:
            lsb = b & -b
            out |= 1 << (offset + (lsb.bit_length() - 1))
            b ^= lsb
        return out

    rows: list[tuple[int, ...]] = [tuple(sorted(_shift_mask(m) for m in feedback_local))]
    for i in range(1, width):
        rows.append((1 << (offset + i - 1),))
    return rows


def test_stage21_coupled_nfsr_exceeds_512_flat_wall_but_succeeds_factored_at_1e9() -> None:
    """Two 6-bit nonlinear NFSRs whose product observable `x_0 * x_6` exceeds the 512-bit
    single-capsule VLKC wall, yet factors cleanly into 2 bounded VLKC capsules with exact
    3-way Python/Rust/WASM parity at N = 10^9 and cross-repo Navigable-Compute & IE parity."""
    # Block A (bits 0..5): b_t = b_{t-6} ^ b_{t-1} ^ (b_{t-2} & b_{t-4})  (monomials: 32, 1, 2|8=10)
    # Block B (bits 6..11): c_t = c_{t-6} ^ c_{t-5} ^ (c_{t-1} & c_{t-3}) (monomials: 32, 16, 1|4=5)
    fb_a = (1, 10, 32)
    fb_b = (5, 16, 32)
    op_rows = tuple(_nfsr_block_anf(0, 6, fb_a) + _nfsr_block_anf(6, 6, fb_b))
    observer = ((1 << 0) | (1 << 6),)  # product observable x_0 * x_6

    # 1. Confirm Stage 20 flat single-capsule Koopman FAILS CLOSED at the 512-bit wall!
    with pytest.raises(NonlinearLiftRefused):
        BooleanKoopmanLift.construct(
            width=12,
            operators_anf=(op_rows,),
            observers_anf=(observer,),
            max_basis_dim=512,
        )

    # 2. Confirm Stage 21 Factored Multi-Capsule Koopman SUCCEEDS at N = 10^9 with 3-way parity!
    x0 = 0b101101_011011
    horizon = 1_000_000_000
    receipt = compile_and_verify_factored_koopman(
        width=12,
        operator_anf=op_rows,
        observer_anf=observer,
        initial_state=x0,
        horizon_steps=horizon,
        max_capsule_dim=512,
        include_wasm=True,
        verify_direct_oracle=True,
    )
    assert receipt["admitted"] is True
    assert receipt["status"] == "ADMITTED_FACTORED_KOOPMAN"
    assert receipt["flat_wall_exceeded"] is True
    assert receipt["decomposition_kind"] == "invariant_closure_product"
    assert receipt["factor_count"] == 2
    assert all(1 <= d <= 512 for d in receipt["factor_dims"])
    assert receipt["total_factored_dim"] < 512
    assert receipt["interpreters_verified"] == ["python", "rust", "wasm"]
    assert receipt["parity_verified"] is True

    # 3. Cross-check against Navigable-Compute & Intelligent-Emulation factored flows at N = 10^9!
    nc_ground = construct_factored_koopman_ground(BooleanOperator(op_rows), observer, max_factor_features=512)
    assert nc_ground.navigate(x0, horizon) == receipt["predicted_bit"]

    ie_flow = infer_factored_boolean_observable_flow(op_rows, observer, max_factor_width=6, max_rank=128)
    assert ie_flow.observe(x0, horizon) == receipt["predicted_bit"]


def test_stage21_skew_product_overlapping_base_exceeds_512_flat_wall_and_factors() -> None:
    """Overlapping triangular skew-product `K_B ⋊ K_1`, `K_B ⋊ K_2` where a shared 3-bit nonlinear
    base drives two separate 4-bit nonlinear fibers (`S_1 ∩ S_2 = B ≠ ∅`) whose product observable
    exceeds 512 flat bits, yet factors into 2 overlapping skew-product VLKC capsules at N = 10^9!"""
    # Base B (bits 0..2): 3-bit de Bruijn / nonlinear shift register
    # b0' = b2 ^ (b0 & b1) ^ 1, b1' = b0, b2' = b1
    base_rows: list[tuple[int, ...]] = [
        (0, 1 << 2, (1 << 0) | (1 << 1)),
        (1 << 0,),
        (1 << 1,),
    ]
    # Fiber 1 (bits 3..6) driven by base bit 0:
    # f0' = f3 ^ b0 ^ (f0 & f2), f1' = f0, f2' = f1, f3' = f2
    f1_rows: list[tuple[int, ...]] = [
        (1 << 0, 1 << 6, (1 << 3) | (1 << 5)),
        (1 << 3,),
        (1 << 4,),
        (1 << 5,),
    ]
    # Fiber 2 (bits 7..10) driven by base bit 1:
    # g0' = g3 ^ b1 ^ (g1 & g2), g1' = g0, g2' = g1, g3' = g2
    f2_rows: list[tuple[int, ...]] = [
        (1 << 1, 1 << 10, (1 << 8) | (1 << 9)),
        (1 << 7,),
        (1 << 8,),
        (1 << 9,),
    ]
    op_rows = tuple(base_rows + f1_rows + f2_rows)
    # Observable = f0 * g0 ^ b0
    observer = ((1 << 3) | (1 << 7), 1 << 0)

    # Confirm flat Koopman exceeds 512-bit single-capsule cap
    with pytest.raises(NonlinearLiftRefused):
        BooleanKoopmanLift.construct(
            width=11,
            operators_anf=(op_rows,),
            observers_anf=(observer,),
            max_basis_dim=512,
        )

    receipt = compile_and_verify_factored_koopman(
        width=11,
        operator_anf=op_rows,
        observer_anf=observer,
        initial_state=0b1011_0110_101,
        horizon_steps=1_000_000_000,
        max_capsule_dim=512,
        include_wasm=True,
        verify_direct_oracle=True,
    )
    assert receipt["admitted"] is True
    assert receipt["flat_wall_exceeded"] is True
    assert receipt["decomposition_kind"] == "skew_product_fiber"
    assert receipt["factor_count"] >= 2
    assert all(1 <= d <= 512 for d in receipt["factor_dims"])
    assert receipt["interpreters_verified"] == ["python", "rust", "wasm"]


def test_stage21_irreducible_nonlinear_nfsr_refuses_fail_closed() -> None:
    """Single strongly connected 10-bit nonlinear NFSR with dense quadratic feedback whose
    single minimal invariant closure exceeds 512 bits MUST refuse fail-closed."""
    # Single 10-bit NFSR: x0' = x9 ^ x6 ^ (x0 & x3) ^ (x1 & x4) ^ (x2 & x7)
    fb = (1 << 9, 1 << 6, (1 << 0) | (1 << 3), (1 << 1) | (1 << 4), (1 << 2) | (1 << 7))
    op_rows = tuple(_nfsr_block_anf(0, 10, fb))
    receipt = compile_and_verify_factored_koopman(
        width=10,
        operator_anf=op_rows,
        observer_anf=(1,),
        initial_state=0b1010110101,
        horizon_steps=1000,
        max_capsule_dim=512,
        include_wasm=False,
    )
    assert receipt["admitted"] is False
    assert receipt["status"] == "REFUSED_IRREDUCIBLE_KOOPMAN_WALL"
    assert receipt["decomposition_kind"] == "refused_irreducible"
    assert receipt["factor_count"] == 0
    assert receipt["predicted_bit"] == -1


@pytest.mark.parametrize(
    ("modulus_p", "degree"),
    [
        (5, 2),
        (7, 2),
        (7, 3),
        (257, 2),
        (257, 3),
    ],
)
def test_stage21_carleman_fp_discovery_and_3way_parity_at_1e9(modulus_p: int, degree: int) -> None:
    """Discover unique quadratic (d=2) & cubic (d=3) polynomial recurrences over F_p
    for p in {5, 7, 257}, lift to VLKC Kind 5, and prove exact 3-way Python/Rust/WASM
    parity at N = 10^9 + dual audit.py/audit.mjs verification."""
    assert BRIDGE.is_native_loaded, "Native Rust vl_core DLL must be loaded for 3-way parity"

    def _step(s: tuple[int, int]) -> tuple[int, int]:
        x, y = s
        ny = (3 * y + 2) % modulus_p
        if degree == 2:
            nx = (2 * x + 4 * y * y + 3 * y + 1) % modulus_p
        else:
            nx = (2 * x + 3 * pow(y, 3, modulus_p) + 2 * y * y + y + 1) % modulus_p
        return (nx, ny)

    # Generate rich 2D grid of independent transition pairs covering full Vandermonde rank + holdout
    grid_side = min(modulus_p, 7)
    transitions: list[tuple[tuple[int, int], tuple[int, int]]] = []
    for a in range(grid_side):
        for b in range(grid_side):
            st = (a, b)
            transitions.append((st, _step(st)))

    x0 = (3 % modulus_p, 2 % modulus_p)
    horizon = 1_000_000_000
    receipt = discover_and_verify_carleman_fp(
        modulus_p=modulus_p,
        transitions=transitions,
        x0=x0,
        horizon_steps=horizon,
        max_degree=degree,
        holdout=6,
        max_carleman_dim=64,
        include_wasm=True,
        verify_direct_oracle=True,
    )
    assert receipt["admitted"] is True
    assert receipt["status"] == "ADMITTED_CARLEMAN_FP"
    assert receipt["modulus_p"] == modulus_p
    assert receipt["degree"] == degree
    assert receipt["discovery_method"] == "observed_unique_fit"
    assert receipt["interpreters_verified"] == ["python", "rust", "wasm"]
    assert receipt["three_way_parity_verified"] is True
    assert receipt["variety_verified"] is True

    # Also verify KeyStateCapsule(carleman_fp) itself passes BOTH audit.py and audit.mjs!
    lift = FpCarlemanRecurrenceLift.discover_from_transitions(
        modulus_p=modulus_p,
        transitions=transitions,
        max_degree=degree,
        holdout=6,
    )
    cap = lift.to_vlkc_capsule(capsule_id=f"test-fp-{modulus_p}-d{degree}", x0=x0)
    parity = verify_cross_interpreter_parity(cap, horizon, include_wasm=True)
    assert parity["bit_identical"] is True
    assert parity["interpreters_verified"] == ["python", "rust", "wasm"]
    run_dual_auditors_on_receipt(cap.to_dict())
    run_dual_auditors_on_receipt(parity["next_capsule"])


def test_stage21_carleman_fp_non_triangular_fermat_closure_and_refusals() -> None:
    """Verify non-triangular F_5 polynomial map closes via Fermat reduction (x^5 = x),
    while underdetermined data and over-budget closures refuse fail-closed."""
    # Non-triangular over F_5: x' = x^2 + y + 1, y' = x (25 states -> Carleman dim <= 25 <= 64)
    polys = [
        {(2, 0): 1, (0, 1): 1, (0, 0): 1},
        {(1, 0): 1},
    ]
    rec_ok = discover_and_verify_carleman_fp(
        modulus_p=5,
        transition_polys=polys,
        x0=(1, 2),
        horizon_steps=1_000_000_000,
        include_wasm=True,
        verify_direct_oracle=True,
    )
    assert rec_ok["admitted"] is True
    assert rec_ok["three_way_parity_verified"] is True
    assert 1 <= rec_ok["carleman_dim"] <= 25

    # Refusal 1: Carleman dimension wall (cap = 3 on degree-3 system needing dim 5)
    rec_wall = discover_and_verify_carleman_fp(
        modulus_p=257,
        transition_polys=[
            {(1, 0): 2, (0, 3): 1, (0, 0): 1},
            {(0, 1): 3, (0, 0): 2},
        ],
        x0=(1, 1),
        horizon_steps=100,
        max_carleman_dim=3,
    )
    assert rec_wall["admitted"] is False
    assert rec_wall["status"] == "REFUSED_CARLEMAN_DIMENSION_WALL"

    # Refusal 2: Corrupted/inconsistent transition samples refused fail-closed
    bad_transitions = [((i % 7, (2 * i) % 7), ((i * i) % 7, i % 7)) for i in range(20)]
    bad_transitions[-1] = ((1, 2), (6, 6))  # poison holdout
    rec_unid = discover_and_verify_carleman_fp(
        modulus_p=7,
        transitions=bad_transitions,
        x0=(1, 2),
        horizon_steps=100,
        holdout=4,
    )
    assert rec_unid["admitted"] is False
    assert rec_unid["status"] == "REFUSED_UNIDENTIFIED_FP_LAW"

    # Refusal 3: Non-prime modulus refused in KeyStateCapsule.from_carleman_fp
    with pytest.raises(ValueError):
        KeyStateCapsule.from_carleman_fp(
            capsule_id="bad-nonprime",
            modulus_p=9,
            values=[1, 0],
            matrix=[[1, 0], [0, 1]],
        )

    # Edge case 4: Total degree-3 polynomial over F_3 (x0^2 * x1 + 1 mod 3) where p - 1 = 2 < 3
    trans_f3 = [((a, b), ((a * a * b + 1) % 3, (b + 1) % 3)) for a in range(3) for b in range(3)]
    lift_f3 = FpCarlemanRecurrenceLift.discover_from_transitions(
        modulus_p=3,
        transitions=trans_f3 * 3,
        max_degree=3,
        holdout=3,
    )
    assert lift_f3.degree == 3
    assert lift_f3.step_state((2, 1)) == ((4 * 1 + 1) % 3, 2)

    # Edge case 5: holdout <= 0 must refuse fail-closed (never silently slice [:-0] == [])
    with pytest.raises(ValueError):
        FpCarlemanRecurrenceLift.discover_from_transitions(
            modulus_p=5,
            transitions=[((0,), (1,))] * 10,
            max_degree=2,
            holdout=0,
        )
