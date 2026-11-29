r"""Phase 1 Verification Suite — Ground Algebra, Signal8 4,772-Case VM, Explicit Stride & Cellular Sheaf."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

from vl.ground import (
    CoordinateDomainError,
    CoordinateFrame,
    NavigationCostVector,
    SemanticAddress,
    StructuralMemory,
    VirtualGroundSpec,
    select_pareto_frontier,
)
from vl.law import (
    HorizonExceededError,
    RealizedOrbitNavigator,
    certify_sequence_law,
    exhaustive_channel_capacity_certify,
    find_coordinate_int,
    find_coordinate_lcg,
    lcg_navigate_dual,
)
from vl.sheaf import CellularSheaf
from vl.signal import (
    AmbiguousBranchError,
    Signal8Backend,
    SignalInstruction,
    SignalInterpreter,
    SignalProgram,
    verify_differential_backends,
    verify_signal8_exhaustive,
)
from vl.triad import EpistemicAdmissionError, EpistemicStatus

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]


def test_signal8_exhaustive_4772_cases_and_differential_backends() -> None:
    report = verify_signal8_exhaustive()
    assert report["status"] == "PASS", report["errors"]
    assert report["total_cases"] == 4772
    # Deterministic fingerprint repeatability check
    report2 = verify_signal8_exhaustive()
    assert report["ground_fingerprint"] == report2["ground_fingerprint"]

    diff = verify_differential_backends()
    assert diff["status"] == "PASS"
    assert diff["cases_checked"] == 512


def test_signal8_atomic_trap_on_indeterminate_branch() -> None:
    backend = Signal8Backend()
    interp = SignalInterpreter(backend)

    # First commit a known good execution
    good_prog = SignalProgram(
        "seed-state",
        (
            SignalInstruction("LOAD", {"dst": "persist", "address": "in"}),
            SignalInstruction("EMIT", {"src": "persist", "label": "out"}),
            SignalInstruction("HALT", {}),
        ),
    )
    seed_val = backend.encode_symbol(3, 1)
    interp.execute(good_prog, {"in": seed_val})
    assert interp.last_committed_registers["persist"] == seed_val

    # Now execute a program that mutates `persist` THEN hits an indeterminate interval guard [0, 0.08] vs tau=0.04
    trap_prog = SignalProgram(
        "trap-prog",
        (
            SignalInstruction("LOAD", {"dst": "persist", "address": "mutated"}),
            SignalInstruction("LOAD", {"dst": "noisy", "address": "noisy"}),
            SignalInstruction("BRANCH_IDENTITY", {"src": "noisy", "target": 4, "tolerance_rad": 0.04}),
            SignalInstruction("HALT", {}),
            SignalInstruction("HALT", {}),
        ),
    )
    noisy_zero = backend.encode_symbol(0, 1, phase_error_bound=0.08)  # [0.0, 0.08] straddles 0.04 -> K3.UNKNOWN!
    with pytest.raises(AmbiguousBranchError):
        interp.execute(trap_prog, {"mutated": backend.encode_symbol(7, 1), "noisy": noisy_zero})

    # Verify zero state mutation!
    assert interp.last_committed_registers["persist"] == seed_val


def test_stride2_regression_gate_90_never_53() -> None:
    """Regression Gate (`observed_orbit_pipeline.py:1307`):
    `logical_time = 100 + 2 * k`, `value = (30 + 3 * k) % 97` queried at `tick = 140` MUST return `90` (never `53`),
    and mismatched stride or misaligned ticks MUST raise `CoordinateDomainError`.
    """
    times = [100 + 2 * k for k in range(50)]
    values = [(30 + 3 * k) % 97 for k in range(50)]

    nav = RealizedOrbitNavigator.from_timed_trace(times, values, domain_id="trace.orbit.v1")
    assert nav.frame.origin == 100
    assert nav.frame.stride == 2
    assert nav.law.status is EpistemicStatus.CERTIFIED_GROUND
    assert nav.law.params["modulus"] == 97

    val_140 = nav.realize_at_tick(140, query_stride=2, query_domain="trace.orbit.v1")
    assert val_140 == 90
    assert val_140 != 53

    # Misaligned odd tick (141) -> CoordinateDomainError
    with pytest.raises(CoordinateDomainError):
        nav.realize_at_tick(141)

    # Mismatched scheduler stride (1 vs 2) -> CoordinateDomainError
    with pytest.raises(CoordinateDomainError):
        nav.realize_at_tick(140, query_stride=1)

    # Mismatched scheduler domain -> CoordinateDomainError
    with pytest.raises(CoordinateDomainError):
        nav.realize_at_tick(140, query_domain="other.scheduler.v1")

    # Also verify SemanticAddress enforces CoordinateFrame directly
    g = VirtualGroundSpec(
        ground_id="orbit.mod97",
        version="1.0",
        law_class="int-mod",
        state_domain="Z/97Z",
        transitions=("step",),
        invariants=("mod-97",),
        observers=("value",),
    )
    addr = SemanticAddress(
        source_ground=g,
        context_ground=None,
        program="step",
        params={"delta": 3},
        input_key="x0",
        frame=CoordinateFrame(origin=100, stride=2, domain_id="trace.orbit.v1"),
        coordinate=140,
        observer="value",
    )
    assert addr.ordinal_steps == 20
    with pytest.raises(CoordinateDomainError):
        addr.advance_to_coordinate(140, stride=1)


def test_six_rung_law_certifier_inverse_and_negative_controls() -> None:
    # Negative Control 1: Unwrapped monotonic sequence (N=50) MUST be FITTED, NEVER CERTIFIED_GROUND!
    unwrapped = [10 + 3 * i for i in range(50)]
    law_unwrapped = certify_sequence_law(unwrapped)
    assert law_unwrapped.status is EpistemicStatus.FITTED
    assert not law_unwrapped.status.is_admissible_ground

    # Negative Control 2: StructuralMemory refuses FITTED and TAPE admission
    mem = StructuralMemory()
    with pytest.raises(EpistemicAdmissionError):
        mem.admit("bad-1", law_family="int", status=law_unwrapped.status, spec=law_unwrapped.params)
    with pytest.raises(EpistemicAdmissionError):
        mem.admit("bad-2", law_family="tape", status=EpistemicStatus.CERTIFIED_GROUND, spec={"values": [1, 2]})

    # Certified Rung 2 LCG + 2-adic Hensel O(log M) inverse + BSGS inverse
    lcg_samples = [lcg_navigate_dual(5, 3, 256, 7, t) for t in range(12)]
    law_lcg = certify_sequence_law(lcg_samples, declared_modulus=256)
    assert law_lcg.status is EpistemicStatus.CERTIFIED_GROUND
    assert law_lcg.family == "lcg"
    mem.admit("good-lcg", law_family=law_lcg.family, status=law_lcg.status, spec=law_lcg.params)
    assert len(mem) == 1

    # 2-adic Hensel inverse over Z/2^32Z
    target_dyadic = lcg_navigate_dual(1664525, 1013904223, 1 << 32, 19, 123_456_789)
    inv_step = find_coordinate_lcg(1664525, 1013904223, 1 << 32, 19, target_dyadic)
    assert inv_step == 123_456_789

    # Prime-modulus BSGS inverse
    target_prime = lcg_navigate_dual(17, 29, 65537, 11, 42_195)
    inv_prime = find_coordinate_lcg(17, 29, 65537, 11, target_prime)
    assert inv_prime is not None
    assert lcg_navigate_dual(17, 29, 65537, 11, inv_prime) == target_prime

    assert find_coordinate_int(30, 3, 97, 90) == 20

    # Rung 3 GF(2) LFSR certification
    # x_t = x_{t-1} ^ x_{t-4} (primitive degree-4 LFSR, period 15)
    bits = [1, 0, 0, 1]
    for _ in range(28):
        bits.append(bits[-1] ^ bits[-4])
    law_gf2 = certify_sequence_law(bits)
    assert law_gf2.family == "gf2"
    assert law_gf2.status is EpistemicStatus.CERTIFIED_GROUND
    assert law_gf2.evaluate_step(30) == bits[30]

    # Rung 4 Functional graph orbit certification + Prefix horizon guard
    f_succ = {0: 1, 1: 2, 2: 3, 3: 4, 4: 2}  # tail mu=2, cycle lam=3
    orbit_vals = [0]
    for _ in range(15):
        orbit_vals.append(f_succ[orbit_vals[-1]])
    law_fg = certify_sequence_law(orbit_vals)
    assert law_fg.family == "fgraph"
    assert law_fg.status is EpistemicStatus.CERTIFIED_GROUND
    assert law_fg.evaluate_step(10**18 + 2) == 3  # 10^18 == 1 (mod 3) -> orbit[2 + 1] == 3
    assert law_fg.evaluate_step(3 * (10**18) + 2) == 2  # 3*10^18 == 0 (mod 3) -> orbit[2 + 0] == 2

    law_prefix = certify_sequence_law(lcg_samples, declared_modulus=256, first_bad=25)
    assert law_prefix.status is EpistemicStatus.HYPOTHESIS
    assert law_prefix.evaluate_step(24) == lcg_navigate_dual(5, 3, 256, 7, 24)
    with pytest.raises(HorizonExceededError):
        law_prefix.evaluate_step(25)

    # CAPACITY-001 0-packet jump after exhaustive Z/97Z channel certification
    cap_law = exhaustive_channel_capacity_certify(lambda x: (19 * x + 41) % 97, 97)
    assert cap_law.status is EpistemicStatus.CERTIFIED_GROUND
    assert cap_law.evaluate_step(10**30 + 11) == lcg_navigate_dual(19, 41, 97, 0, 10**30 + 11)

    # Rung 5 (`kreg`) 2-regular sequence certification + O(log t) jump at t = 10^30 + 7!
    # x_0 = 1, x_{2n} = x_n, x_{2n+1} = x_n + 1 => x_n == popcount(n) + 1!
    pop_plus_1 = [n.bit_count() + 1 for n in range(24)]
    law_kreg = certify_sequence_law(pop_plus_1)
    assert law_kreg.rung == 5 and law_kreg.family == "kreg"
    assert law_kreg.status is EpistemicStatus.CERTIFIED_GROUND
    big_t = 10**30 + 7
    assert law_kreg.evaluate_step(big_t) == big_t.bit_count() + 1

    # GF(2) LFSR inverse coordinate search (`find_coordinate_gf2`)
    from vl.law import find_coordinate_gf2
    coord_gf2 = find_coordinate_gf2(law_gf2.params["taps"], law_gf2.params["init_bits"], bits[9:13])
    assert coord_gf2 == 9


def test_sheaf_fredholm_cocycle_and_zero_import_audit(tmp_path: Path) -> None:
    """Sheaf Audit Gate: cyclic inconsistent 1-cocycle produces Fredholm witness verified by `verifiers/audit.py`
    and rejects tampered witnesses."""
    sheaf = CellularSheaf.scalar_graph(
        vertices=("A", "B", "C"),
        weighted_edges=(
            ("e_ab", "A", "B", 1, 1),
            ("e_bc", "B", "C", 1, 1),
            ("e_ca", "C", "A", 1, 1),
        ),
    )

    # 1. Consistent cocycle: (x_B - x_A = 3), (x_C - x_B = 4), (x_A - x_C = -7) -> sum around cycle = 0
    ok_res = sheaf.resolve({"e_ab": 3, "e_bc": 4, "e_ca": -7})
    assert ok_res.consistent is True
    ok_path = tmp_path / "sheaf_ok.json"
    ok_path.write_text(json.dumps(ok_res.bundle), encoding="utf-8")
    proc_ok = subprocess.run(
        [sys.executable, str(WORKSPACE_ROOT / "verifiers" / "audit.py"), "--bundle", str(ok_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(proc_ok.stdout)["status"] == "PASS"

    # 2. Inconsistent cocycle: sum around cycle = 3 + 4 + (-5) = 2 != 0 -> Fredholm witness y = (1, 1, 1)
    bad_res = sheaf.resolve({"e_ab": 3, "e_bc": 4, "e_ca": -5})
    assert bad_res.consistent is False
    assert set(bad_res.inconsistent_edge_ids) == {"e_ab", "e_bc", "e_ca"}
    bad_path = tmp_path / "sheaf_inconsistent.json"
    bad_path.write_text(json.dumps(bad_res.bundle), encoding="utf-8")
    proc_bad = subprocess.run(
        [sys.executable, str(WORKSPACE_ROOT / "verifiers" / "audit.py"), "--bundle", str(bad_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    audit_out = json.loads(proc_bad.stdout)
    assert audit_out["status"] == "PASS"
    assert audit_out["consistent"] is False
    assert audit_out["support_size"] == 3

    # 3. Tampered witness MUST be rejected by BOTH `verifiers/audit.py` and `verifiers/audit.mjs`!
    r_node_ok = subprocess.run(
        ["node", str(WORKSPACE_ROOT / "verifiers" / "audit.mjs"), "--bundle", str(ok_path)],
        check=True, capture_output=True, text=True,
    )
    assert json.loads(r_node_ok.stdout)["status"] == "PASS"
    r_node_bad = subprocess.run(
        ["node", str(WORKSPACE_ROOT / "verifiers" / "audit.mjs"), "--bundle", str(bad_path)],
        check=True, capture_output=True, text=True,
    )
    assert json.loads(r_node_bad.stdout)["consistent"] is False

    tampered = dict(bad_res.bundle)
    tampered["obstruction_witness_y"] = ["1", "0", "1"]  # breaks (delta^0)^T y == 0!
    tamp_path = tmp_path / "sheaf_tampered.json"
    tamp_path.write_text(json.dumps(tampered), encoding="utf-8")
    proc_tamp = subprocess.run(
        [sys.executable, str(WORKSPACE_ROOT / "verifiers" / "audit.py"), "--bundle", str(tamp_path)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc_tamp.returncode != 0

    # 4. Forged modulus=1 or tampered bundle_digest MUST be rejected!
    forged_mod1 = dict(ok_res.bundle)
    forged_mod1["modulus"] = 1
    fmod_path = tmp_path / "sheaf_mod1.json"
    fmod_path.write_text(json.dumps(forged_mod1), encoding="utf-8")
    assert subprocess.run(
        [sys.executable, str(WORKSPACE_ROOT / "verifiers" / "audit.py"), "--bundle", str(fmod_path)],
        capture_output=True,
    ).returncode != 0
    assert subprocess.run(
        ["node", str(WORKSPACE_ROOT / "verifiers" / "audit.mjs"), "--bundle", str(fmod_path)],
        capture_output=True,
    ).returncode != 0

    with pytest.raises(ValueError):
        CellularSheaf.scalar_graph(("A", "B"), (("e", "A", "B", 1, 1),), modulus=4)


def test_pareto_cost_vector_frontier() -> None:
    c1 = NavigationCostVector(latency_ms=1.0, compute_ops=50.0, bytes_moved=64.0, verification_ops=10.0)
    c2 = NavigationCostVector(latency_ms=2.0, compute_ops=100.0, bytes_moved=64.0, verification_ops=10.0)  # dominated by c1
    c3 = NavigationCostVector(latency_ms=0.5, compute_ops=200.0, bytes_moved=64.0, verification_ops=10.0)  # trade-off
    ceiling = NavigationCostVector(latency_ms=5.0, compute_ops=250.0, bytes_moved=128.0, verification_ops=50.0, probe_count=10.0, fallback_risk=1.0)

    frontier = select_pareto_frontier([("r1", c1), ("r2", c2), ("r3", c3)], ceiling=ceiling)
    assert [rid for rid, _ in frontier] == ["r3", "r1"]
