"""Stage 31 Frontier F12 — Native Rust QPG-6 CH-Form Stabilizer-Rank Parity,
Adversarial Edge-Case, Unitary-Cancellation, and Speedup Test Suite
(`tests/test_stage31_rust_stabilizer_rank.py`).

Verifies:
1. Exact bit-for-bit `Cyclotomic8(a0, a1, a2, a3, k)` parity between native Rust (`vl-core`),
   pure-Python CH-form reference (`stabilizer_rank.py`), and independent dense `np.complex128`
   statevector oracle with exact `Q(sqrt(2))` unitarity `sum_x |amp(x)|^2 == 1`.
2. Every `t mod 6` block decomposition regime (QPG-6, Pair-2, Single-1), every gate opcode
   (`I, H, S, SDG, Z, X, Y, CX, CNOT, CZ, SWAP, T, TDG`), and every Rust `CHState` word-width
   specialization boundary (`W=1..8` and unbounded `CHStateDyn` at 520 qubits).
3. Exact multi-threaded determinism (`n_threads=1` vs `n_threads=4` vs compiled handle).
4. Ground-truth 100-qubit / 30-T-gate (7,776 QPG-6 branches, 130 total qubits) exact unitary
   round-trip `V^dg * V |0^100> == |0^100>` (zero algebraic cancellation; all 7,776 branches
   evaluated) plus non-cancelling scrambling `100q / 30T` brickwork and Rust-vs-Python speedup.
5. Fail-closed validation, branch-budget enforcement, and idempotent native handle lifecycle.
"""

from __future__ import annotations

import cmath
import math
import random
import time

import numpy as np
import pytest
from vl.accel import BRIDGE

from adapters.algosolve_bridge.bqp_obstruction import QSqrt2
from adapters.algosolve_bridge.stabilizer_rank import (
    Cyclotomic8,
    compile_clifford_t_stabilizer_rank,
    eval_clifford_t_amplitudes,
)


def _dense_statevector_oracle(n_qubits: int, gates: list[tuple[str, tuple[int, ...]]]) -> np.ndarray:
    """Independent O(G * 2^n) complex128 statevector simulator for ground-truth cross-check."""
    state = np.zeros(1 << n_qubits, dtype=np.complex128)
    state[0] = 1.0
    s2 = 1.0 / math.sqrt(2.0)
    w = cmath.exp(1j * math.pi / 4.0)
    for g, qs in gates:
        gu = g.upper()
        if gu == "I":
            continue
        if gu in ("H", "S", "SDG", "S_DAG", "S^DG", "Z", "X", "Y", "T", "TDG", "T_DAG", "T^DG"):
            q = qs[0]
            step = 1 << q
            for base in range(0, 1 << n_qubits, step << 1):
                for off in range(step):
                    i0, i1 = base + off, base + off + step
                    a, b = state[i0], state[i1]
                    if gu == "H":
                        state[i0], state[i1] = (a + b) * s2, (a - b) * s2
                    elif gu == "S":
                        state[i1] = b * 1j
                    elif gu in ("SDG", "S_DAG", "S^DG"):
                        state[i1] = b * (-1j)
                    elif gu == "Z":
                        state[i1] = -b
                    elif gu == "X":
                        state[i0], state[i1] = b, a
                    elif gu == "Y":
                        state[i0], state[i1] = -1j * b, 1j * a
                    elif gu == "T":
                        state[i1] = b * w
                    elif gu in ("TDG", "T_DAG", "T^DG"):
                        state[i1] = b * w.conjugate()
        elif gu in ("CX", "CNOT"):
            mc, mt = 1 << qs[0], 1 << qs[1]
            for idx in range(1 << n_qubits):
                if (idx & mc) and not (idx & mt):
                    j = idx | mt
                    state[idx], state[j] = state[j], state[idx]
        elif gu == "CZ":
            ma, mb = 1 << qs[0], 1 << qs[1]
            for idx in range(1 << n_qubits):
                if (idx & ma) and (idx & mb):
                    state[idx] = -state[idx]
        elif gu == "SWAP":
            if qs[0] != qs[1]:
                ma, mb = 1 << qs[0], 1 << qs[1]
                for idx in range(1 << n_qubits):
                    if (idx & ma) and not (idx & mb):
                        j = (idx ^ ma) | mb
                        state[idx], state[j] = state[j], state[idx]
        else:
            raise ValueError(f"Unsupported oracle gate {g!r}")
    return state


def _adjoint_circuit(
    gates: list[tuple[str, tuple[int, ...]]],
) -> list[tuple[str, tuple[int, ...]]]:
    """Exact gate-by-gate unitary adjoint U^dg for independent round-trip verification."""
    inv_map = {
        "I": "I",
        "H": "H",
        "X": "X",
        "Y": "Y",
        "Z": "Z",
        "S": "SDG",
        "SDG": "S",
        "CX": "CX",
        "CNOT": "CNOT",
        "CZ": "CZ",
        "SWAP": "SWAP",
        "T": "TDG",
        "TDG": "T",
    }
    return [(inv_map[g.upper()], qs) for g, qs in reversed(gates)]


def _build_connected_brickwork(
    n_qubits: int,
    t_per_layer: int,
    *,
    t_layers: tuple[int, ...] = (0, 1, 2),
    n_layers: int = 4,
) -> list[tuple[str, tuple[int, ...]]]:
    gates: list[tuple[str, tuple[int, ...]]] = [("H", (q,)) for q in range(n_qubits)]
    for layer in range(n_layers):
        for q in range(layer % 2, n_qubits - 1, 2):
            gates.append(("CX" if (layer + q) % 2 == 0 else "CZ", (q, q + 1)))
        if layer in t_layers:
            stride = max(1, n_qubits // t_per_layer)
            for idx in range(t_per_layer):
                q = (layer * 11 + idx * stride) % n_qubits
                gates.append(("T" if idx % 2 == 0 else "TDG", (q,)))
        for q in range(0, n_qubits, 4):
            gates.append(("H" if (q + layer) % 2 == 0 else "S", (q,)))
    return gates


def test_rust_native_loaded_and_qpg6_exact_64_state_identity() -> None:
    assert BRIDGE.is_native_loaded is True
    assert BRIDGE.has_stabilizer_rank is True

    gates: list[tuple[str, tuple[int, ...]]] = [("H", (q,)) for q in range(6)] + [
        ("T", (q,)) for q in range(6)
    ]
    xs = list(range(64))

    py_decomp = compile_clifford_t_stabilizer_rank(6, gates, backend="python")
    with compile_clifford_t_stabilizer_rank(6, gates, backend="rust") as rs_decomp:
        assert rs_decomp.backend == "rust"
        assert rs_decomp.t_count == 6
        assert rs_decomp.n_branches == 6
        rs_batch = rs_decomp.amplitudes(xs)
        rs_stream, meta = eval_clifford_t_amplitudes(6, gates, xs, backend="rust")
        assert meta["backend"] == "rust"
        assert meta["t_count"] == 6
        assert meta["n_branches"] == 6

        for x in xs:
            expected = Cyclotomic8.omega_pow(x.bit_count(), k=6)
            py_amp = py_decomp.amplitude(x)
            rs_single = rs_decomp.amplitude(x)
            assert py_amp == expected
            assert rs_single == expected
            assert rs_batch[x] == expected
            assert rs_stream[x] == expected


@pytest.mark.parametrize("t_count", [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 13])
def test_bit_exact_parity_and_unitarity_across_all_t_regimes(t_count: int) -> None:
    """Bit-for-bit Cyclotomic8 parity across Python, Rust compiled, Rust streaming (1T/4T), and dense oracle."""
    n_qubits = 5
    rng = random.Random(3100 + t_count)
    gates: list[tuple[str, tuple[int, ...]]] = [("I", ()), ("I", (0, 2))]
    for q in range(n_qubits):
        gates.append(("H", (q,)))

    t_placed = 0
    for step in range(max(6, t_count + 4)):
        q0 = rng.randrange(n_qubits)
        q1 = (q0 + rng.randrange(1, n_qubits)) % n_qubits
        gates.append((rng.choice(["CX", "CNOT", "CZ", "SWAP"]), (q0, q1)))
        if step % 3 == 0:
            gates.append(("SWAP", (q0, q0)))  # explicit self-SWAP no-op check
        gates.append((rng.choice(["H", "S", "SDG", "S_DAG", "S^DG", "X", "Y", "Z"]), (q0,)))
        if t_placed < t_count:
            gates.append((rng.choice(["T", "TDG", "T_DAG", "T^DG"]), (q1,)))
            t_placed += 1
    while t_placed < t_count:
        gates.append(("T" if t_placed % 2 == 0 else "TDG", (t_placed % n_qubits,)))
        t_placed += 1
    for q in range(n_qubits):
        gates.append(("H", (q,)))

    xs = list(range(1 << n_qubits))
    dense = _dense_statevector_oracle(n_qubits, gates)

    py_decomp = compile_clifford_t_stabilizer_rank(n_qubits, gates, backend="python")
    with compile_clifford_t_stabilizer_rank(
        n_qubits, gates, backend="rust", n_threads=4
    ) as rs_decomp:
        assert rs_decomp.n_branches == py_decomp.n_branches
        assert rs_decomp.t_count == t_count
        rs_compiled_amps = rs_decomp.amplitudes(xs)

    rs_stream_1t, meta1 = eval_clifford_t_amplitudes(
        n_qubits, gates, xs, backend="rust", n_threads=1
    )
    rs_stream_4t, meta4 = eval_clifford_t_amplitudes(
        n_qubits, gates, xs, backend="rust", n_threads=4
    )
    assert meta1["n_branches"] == py_decomp.n_branches
    assert meta4["n_branches"] == py_decomp.n_branches

    total_prob = QSqrt2.from_val(0)
    for x in xs:
        py_amp = py_decomp.amplitude(x)
        assert rs_compiled_amps[x] == py_amp, f"compiled mismatch at t={t_count}, x={x}"
        assert rs_stream_1t[x] == py_amp, f"stream-1T mismatch at t={t_count}, x={x}"
        assert rs_stream_4t[x] == py_amp, f"stream-4T mismatch at t={t_count}, x={x}"
        assert abs(rs_compiled_amps[x].to_complex() - dense[x]) < 1e-11
        total_prob = total_prob + rs_compiled_amps[x].norm_squared_qsqrt2()
    assert total_prob == QSqrt2.from_val(1)


@pytest.mark.parametrize(
    ("n_qubits", "t_count"),
    [
        (58, 6),   # total = 64  (exact W=1 upper boundary)
        (59, 6),   # total = 65  (W=2 lower boundary)
        (122, 6),  # total = 128 (exact W=2 upper boundary)
        (123, 6),  # total = 129 (W=3 lower boundary)
        (187, 6),  # total = 193 (W=4 lower boundary)
        (251, 6),  # total = 257 (W=8 lower boundary)
        (514, 6),  # total = 520 (CHStateDyn > 512 qubits!)
    ],
)
def test_exact_parity_across_all_word_width_specializations(n_qubits: int, t_count: int) -> None:
    """Verify bit-exact Rust vs Python parity across W=1, 2, 3, 4, 8 and CHStateDyn (>512q)."""
    rng = random.Random(4000 + n_qubits)
    gates: list[tuple[str, tuple[int, ...]]] = [("H", (q,)) for q in range(n_qubits)]
    # Cross-word entanglement spanning word 0 to top word
    for q in range(0, n_qubits - 1, 7):
        t_cx = (q + 37) % n_qubits
        if t_cx != q:
            gates.append(("CX", (q, t_cx)))
        a_cz = (q + 13) % n_qubits
        b_cz = n_qubits - 1 - (q % 11)
        if a_cz != b_cz:
            gates.append(("CZ", (a_cz, b_cz)))
    for idx in range(t_count):
        q = (idx * (n_qubits // t_count)) % n_qubits
        gates.append(("T" if idx % 2 == 0 else "TDG", (q,)))
        gates.append(("H", (q,)))
        gates.append(("CX", (q, (q + 63) % n_qubits)))
    gates.append(("X", (0,)))
    gates.append(("Y", (n_qubits - 1,)))
    gates.append(("SWAP", (1, n_qubits - 2)))
    for q in range(0, n_qubits, 19):
        gates.append(("H", (q,)))

    # Multi-word dense bitstring queries including MSB (bit n_qubits - 1)
    x_masks = [
        0,
        1,
        1 << (n_qubits - 1),
        (1 << (n_qubits - 1)) | 1,
        rng.getrandbits(n_qubits),
        rng.getrandbits(n_qubits),
    ]

    py_decomp = compile_clifford_t_stabilizer_rank(n_qubits, gates, backend="python")
    py_amps = [py_decomp.amplitude(x) for x in x_masks]
    rs_amps, meta = eval_clifford_t_amplitudes(n_qubits, gates, x_masks, backend="rust", n_threads=2)
    assert meta["total_qubits"] == n_qubits + t_count
    assert rs_amps == py_amps

    with compile_clifford_t_stabilizer_rank(n_qubits, gates, backend="rust") as rs_decomp:
        assert rs_decomp.amplitudes(x_masks) == py_amps


def test_frontier_100q_30t_exact_unitary_cancellation_and_speedup_benchmark() -> None:
    """Non-toy Stage 31 frontier verification:
    1. Exact 100q / 18T head-to-head Rust vs Python parity + measured speedup.
    2. Exact 100q / 30T (7,776 QPG-6 branches, 130 total qubits) unitary round-trip V^dg * V == I
       with zero gate simplification, proving exact phase/sign cancellation across all 7,776 branches.
    3. Non-cancelling scrambling 100q / 30T brickwork determinism across 1 vs auto threads.
    """
    # 1. Head-to-head 100q / 18T (216 branches) Rust vs Python benchmark & parity
    gates_100q_18t = _build_connected_brickwork(100, 6, t_layers=(0, 1, 2), n_layers=4)
    rng = random.Random(3118)
    queries_100q = [0, 1, (1 << 99) | 0x5555, rng.getrandbits(100), rng.getrandbits(100)]

    t_py0 = time.perf_counter()
    py_decomp = compile_clifford_t_stabilizer_rank(100, gates_100q_18t, backend="python")
    py_amps = [py_decomp.amplitude(x) for x in queries_100q]
    py_ms = (time.perf_counter() - t_py0) * 1000.0

    t_rs0 = time.perf_counter()
    with compile_clifford_t_stabilizer_rank(100, gates_100q_18t, backend="rust") as rs_decomp:
        rs_amps = rs_decomp.amplitudes(queries_100q)
    rs_compile_ms = (time.perf_counter() - t_rs0) * 1000.0

    t_st0 = time.perf_counter()
    rs_stream_amps, meta18 = eval_clifford_t_amplitudes(
        100, gates_100q_18t, queries_100q, backend="rust"
    )
    rs_stream_ms = (time.perf_counter() - t_st0) * 1000.0

    assert rs_amps == py_amps
    assert rs_stream_amps == py_amps
    assert meta18["n_branches"] == 216
    assert py_ms / max(rs_stream_ms, 0.001) > 10.0, (
        f"Expected substantial native Rust speedup on 100q/18T: py={py_ms:.2f}ms, "
        f"rust_compile={rs_compile_ms:.2f}ms, rust_stream={rs_stream_ms:.2f}ms"
    )

    # 2. Ground-truth 100q / 30T (7,776 branches, 130 total qubits) exact unitary V^dg * V == I
    v_half = _build_connected_brickwork(100, 5, t_layers=(0, 1, 2), n_layers=3)
    assert sum(1 for g, _ in v_half if g in ("T", "TDG")) == 15
    roundtrip_100q_30t = v_half + _adjoint_circuit(v_half)
    rt_queries = [0, 1, 1 << 50, 1 << 99, rng.getrandbits(100)]
    rt_amps, rt_meta = eval_clifford_t_amplitudes(
        100, roundtrip_100q_30t, rt_queries, max_branches=10_000, backend="rust"
    )
    assert rt_meta["t_count"] == 30
    assert rt_meta["total_qubits"] == 130
    assert rt_meta["n_branches"] == 7776  # 6^5 vs 2^30 = 1,073,741,824 naive!
    assert rt_amps[0] == Cyclotomic8.one()
    for amp in rt_amps[1:]:
        assert amp == Cyclotomic8.zero()

    # 3. Scrambling non-cancelling 100q / 30T connected brickwork (7,776 branches)
    gates_100q_30t = _build_connected_brickwork(100, 6, t_layers=(0, 1, 2, 3, 4), n_layers=5)
    amps_auto, meta30 = eval_clifford_t_amplitudes(
        100, gates_100q_30t, [0, (1 << 99) | 1], max_branches=10_000, backend="rust"
    )
    amps_1t, _ = eval_clifford_t_amplitudes(
        100, gates_100q_30t, [0, (1 << 99) | 1], max_branches=10_000, n_threads=1, backend="rust"
    )
    assert meta30["t_count"] == 30
    assert meta30["n_branches"] == 7776
    assert amps_auto == amps_1t
    assert not amps_auto[0].is_zero()


def test_fail_closed_guards_and_handle_lifecycle() -> None:
    with pytest.raises(ValueError, match="Unsupported backend"):
        compile_clifford_t_stabilizer_rank(2, [("H", (0,))], backend="invalid")
    with pytest.raises(ValueError, match="Unsupported backend"):
        eval_clifford_t_amplitudes(2, [("H", (0,))], [0], backend="invalid")
    with pytest.raises(ValueError, match="n_threads"):
        compile_clifford_t_stabilizer_rank(2, [("H", (0,))], n_threads=-1)
    with pytest.raises(RuntimeError, match="branch budget exceeded"):
        compile_clifford_t_stabilizer_rank(
            4, [("T", (i % 4,)) for i in range(18)], max_branches=200, backend="rust"
        )
    with pytest.raises(RuntimeError, match="branch budget exceeded"):
        eval_clifford_t_amplitudes(
            4, [("T", (i % 4,)) for i in range(18)], [0], max_branches=200, backend="rust"
        )
    with pytest.raises(ValueError, match="x_mask out of"):
        eval_clifford_t_amplitudes(4, [("H", (0,))], [16], backend="rust")
    with pytest.raises(ValueError, match="x_mask out of"):
        eval_clifford_t_amplitudes(4, [("H", (0,))], [-1], backend="rust")
    with pytest.raises(ValueError, match="x_mask out of"):
        eval_clifford_t_amplitudes(4, [("H", (0,))], [True], backend="rust")  # type: ignore[list-item]

    # Empty gate list & empty query list
    empty_amps, empty_meta = eval_clifford_t_amplitudes(8, [], [], backend="rust")
    assert empty_amps == []
    assert empty_meta["n_branches"] == 1
    id_amps, _ = eval_clifford_t_amplitudes(8, [], [0, 1, 255], backend="rust")
    assert id_amps == [Cyclotomic8.one(), Cyclotomic8.zero(), Cyclotomic8.zero()]

    # Huge Python int max_branches (>= 2^64) works cleanly identically to Python backend
    big_amps, _ = eval_clifford_t_amplitudes(
        3, [("H", (0,)), ("T", (0,))], [0, 1], max_branches=1 << 80, backend="rust"
    )
    assert big_amps == [Cyclotomic8(1, 0, 0, 0, 1), Cyclotomic8(0, 1, 0, 0, 1)]

    # Idempotent close & closed-handle refusal
    decomp = compile_clifford_t_stabilizer_rank(3, [("H", (0,)), ("T", (0,))], backend="rust")
    assert decomp.amplitude(0) == Cyclotomic8(1, 0, 0, 0, 1)
    assert decomp.amplitudes([]) == []
    decomp.close()
    decomp.close()  # idempotent double close must not crash
    with pytest.raises(RuntimeError, match="closed"):
        decomp.amplitude(0)
    with pytest.raises(RuntimeError, match="closed"):
        decomp.amplitudes([])
