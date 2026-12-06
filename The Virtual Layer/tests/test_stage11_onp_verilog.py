"""Stage 11 Pillar 3 Verification Suite:
Intention- & Observation-Formed Minimal Processors (`INTENT-001` / `ONP-001`)
-> `VLKC` Capsules + Synthesizable Verilog-2001 RTL verified live via `iverilog`/`vvp`.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
import pytest

from adapters.hardware_synth import (
    HARDWARE_RECEIPT_SCHEMA,
    FiniteMooreMachine,
    FormedMooreQuotient,
    HardwareSynthError,
    ObservationTransitionSample,
    detect_iverilog_backend,
    form_minimal_moore_quotient,
    lower_moore_quotient_to_verilog,
    lower_vlkc_capsule_to_verilog,
    synthesize_moore_from_external_space,
    synthesize_moore_from_observations,
    verify_hardware_realizer_receipt,
    verify_moore_quotient,
    verify_moore_quotient_rtl,
    verify_vlkc_capsule_rtl,
)
from vl.canonical import validate_canonical_metadata_v1
from vl.capsule import KeyStateCapsule
from vl.external_bus import ExternalMemoryBus, FileRangeSpaceMount


def _build_8state_counter_samples() -> list[ObservationTransitionSample]:
    """8-state ring counter with two actions (`inc` = +1 mod 8, `dbl_inc` = +2 mod 8)
    and three observation fields (`parity`, `mod4`, `identity`).
    """
    samples: list[ObservationTransitionSample] = []
    for i in range(8):
        s_from = f"s{i}"
        obs_from = {"identity": i, "mod4": i % 4, "parity": i % 2}
        for act_name, delta in (("inc", 1), ("dbl_inc", 2)):
            j = (i + delta) % 8
            s_to = f"s{j}"
            obs_to = {"identity": j, "mod4": j % 4, "parity": j % 2}
            samples.append(
                ObservationTransitionSample(
                    from_state=s_from,
                    action=act_name,
                    to_state=s_to,
                    from_obs=obs_from,
                    to_obs=obs_to,
                )
            )
    return samples


def _build_gf2_xorshift64_capsule() -> KeyStateCapsule:
    """Construct a 64-bit GF(2) affine operator `x_{t+1} = A x_t ^ b` (1 word = 64 bits)."""
    mask64 = (1 << 64) - 1

    def _step_lin(x: int) -> int:
        y = x ^ ((x << 13) & mask64)
        y ^= y >> 7
        y ^= (y << 17) & mask64
        return y & mask64

    a_cols = [_step_lin(1 << j) for j in range(64)]
    b_words = [0x9E37_79B9_7F4A_7C15]
    x_words = [0x0123_4567_89AB_CDEF]
    return KeyStateCapsule.from_gf2_affine(
        capsule_id="stage11-gf2-xorshift64",
        n_words=1,
        x_words=x_words,
        b_words=b_words,
        a_cols=a_cols,
    )


def test_moore_quotient_minimality_and_compression() -> None:
    samples = _build_8state_counter_samples()
    machine = synthesize_moore_from_observations(
        samples,
        initial_state="s0",
        fields=("parity", "mod4", "identity"),
        actions=("inc", "dbl_inc"),
    )
    assert len(machine.states) == 8

    # Intention: parity -> 8 states collapse to 2 states (4.0x compression, 1 bit)
    q_parity = form_minimal_moore_quotient(machine, ("parity",))
    assert q_parity.source_state_count == 8
    assert q_parity.quotient_state_count == 2
    assert q_parity.compression_ratio == pytest.approx(4.0)
    assert q_parity.register_bits == 1
    assert q_parity.operator_profile == "form.execute.compact.v1"
    assert "0:1" in q_parity.separating_witnesses
    assert verify_moore_quotient(machine, q_parity)["minimal"] is True

    # Intention: mod4 -> 8 states collapse to 4 states (2.0x compression, 2 bits)
    q_mod4 = form_minimal_moore_quotient(machine, ("mod4",))
    assert q_mod4.quotient_state_count == 4
    assert q_mod4.compression_ratio == pytest.approx(2.0)
    assert q_mod4.register_bits == 2
    assert q_mod4.operator_profile == "form.execute.general.v1"

    # Intention: identity -> all 8 states required (1.0x, 3 bits)
    q_id = form_minimal_moore_quotient(machine, ("identity",))
    assert q_id.quotient_state_count == 8
    assert q_id.compression_ratio == pytest.approx(1.0)
    assert q_id.register_bits == 3

    # Verify behavioral equivalence over a long action word
    word = [0, 1, 0, 0, 1, 1, 0, 1, 0, 1, 1, 0]
    src_trace = machine.replay(word, intention_fields=("parity",))
    quot_trace = q_parity.replay(word)
    assert [row["obs"] for row in src_trace] == [row["obs"] for row in quot_trace]

    # Independent verifier must refuse a non-minimal (over-split) quotient
    oversplit = FormedMooreQuotient(
        source_fingerprint=machine.fingerprint,
        intention_fields=("parity",),
        groups=tuple((i,) for i in range(8)),
        state_to_group=tuple(range(8)),
        actions=machine.actions,
        quotient_transitions=machine.transitions,
        quotient_observations=tuple((i % 2,) for i in range(8)),
        initial_group=0,
        source_state_count=8,
        quotient_state_count=8,
        compression_ratio=1.0,
        register_bits=3,
        operator_profile="form.execute.general.v1",
        separating_witnesses={},
    )
    with pytest.raises(HardwareSynthError, match="Minimality/soundness violation"):
        verify_moore_quotient(machine, oversplit)


def test_onp_external_memory_bus_bounded_streaming(tmp_path: Path) -> None:
    ndjson_path = tmp_path / "moore_observations.ndjson"
    samples = _build_8state_counter_samples()
    lines = [
        json.dumps(
            {
                "action": s.action,
                "from_obs": dict(s.from_obs),
                "from_state": s.from_state,
                "to_obs": dict(s.to_obs),
                "to_state": s.to_state,
            },
            sort_keys=True,
        )
        for s in samples
    ]
    ndjson_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    bus = ExternalMemoryBus(max_local_bytes=512)
    bus.mount(FileRangeSpaceMount("obs-stream-0", ndjson_path))
    try:
        machine = synthesize_moore_from_external_space(
            bus,
            "obs-stream-0",
            initial_state="s0",
            fields=("parity", "mod4"),
            actions=("inc", "dbl_inc"),
            window_size=128,
            max_windows=64,
        )
        assert bus.peak_resident_bytes <= 512
        assert machine.source_anchor is not None
        assert machine.source_anchor.space_id == "obs-stream-0"
        assert machine.source_anchor.scope == "COMPLETE"
        quotient = form_minimal_moore_quotient(machine, ("parity",))
        assert quotient.quotient_state_count == 2
        assert quotient.compression_ratio == pytest.approx(4.0)
    finally:
        bus.unmount("obs-stream-0")


def test_fail_closed_refusals() -> None:
    base = _build_8state_counter_samples()

    # 1. Non-deterministic transition must be refused
    nondet = list(base) + [
        ObservationTransitionSample(
            from_state="s0",
            action="inc",
            to_state="s5",  # contradicts s0 + inc -> s1
            from_obs={"identity": 0, "mod4": 0, "parity": 0},
            to_obs={"identity": 5, "mod4": 1, "parity": 1},
        )
    ]
    with pytest.raises(HardwareSynthError, match="non-deterministic transition"):
        synthesize_moore_from_observations(
            nondet, initial_state="s0", fields=("parity", "mod4", "identity")
        )

    # 2. Contradictory state observation must be refused
    bad_obs = list(base) + [
        ObservationTransitionSample(
            from_state="s0",
            action="inc",
            to_state="s1",
            from_obs={"identity": 0, "mod4": 0, "parity": 1},  # contradicts parity=0
            to_obs={"identity": 1, "mod4": 1, "parity": 1},
        )
    ]
    with pytest.raises(HardwareSynthError, match="non-deterministic observation"):
        synthesize_moore_from_observations(
            bad_obs, initial_state="s0", fields=("parity", "mod4", "identity")
        )

    # 3. Unclosed / incomplete transition table must be refused
    unclosed = base[:-1]
    with pytest.raises(HardwareSynthError, match="unclosed observation table"):
        synthesize_moore_from_observations(
            unclosed, initial_state="s0", fields=("parity", "mod4", "identity")
        )

    # 4. Unsafe Verilog module identifier (shell/RTL injection) must be refused
    machine = synthesize_moore_from_observations(
        base, initial_state="s0", fields=("parity", "mod4", "identity")
    )
    quot = form_minimal_moore_quotient(machine, ("parity",))
    with pytest.raises(HardwareSynthError, match="Invalid Verilog module_name"):
        lower_moore_quotient_to_verilog(quot, module_name="bad; rm -rf /")

    # 5. Unsupported VLKC substrate must be refused
    cap_shear = KeyStateCapsule.from_cubic_shear(capsule_id="shear", x0=7, k=65536)
    with pytest.raises(HardwareSynthError, match="Unsupported capsule substrate"):
        lower_vlkc_capsule_to_verilog(cap_shear, steps=4)


def test_live_iverilog_moore_quotient_parity() -> None:
    backend = detect_iverilog_backend()
    if not backend["available"]:
        pytest.skip("iverilog/vvp unavailable on this host")

    machine = synthesize_moore_from_observations(
        _build_8state_counter_samples(),
        initial_state="s0",
        fields=("parity", "mod4", "identity"),
        actions=("inc", "dbl_inc"),
    )
    action_trace = [0, 0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 0, 0, 1, 0, 1]

    # Parity quotient (8 -> 2 states, 1 register bit)
    q_parity = form_minimal_moore_quotient(machine, ("parity",))
    receipt_p = verify_moore_quotient_rtl(
        machine, q_parity, action_trace, module_name="vl_moore_parity"
    )
    assert receipt_p["schema"] == HARDWARE_RECEIPT_SCHEMA
    assert receipt_p["bit_identical"] is True
    assert receipt_p["compression_ratio"] == "4"
    assert receipt_p["register_bits"] == 1
    assert receipt_p["cycles_verified"] == len(action_trace) + 1
    assert "verilog_iverilog" in receipt_p["interpreters_verified"]
    validate_canonical_metadata_v1(receipt_p)
    assert verify_hardware_realizer_receipt(receipt_p)["valid"] is True

    # Mod-4 quotient (8 -> 4 states, 2 register bits)
    q_mod4 = form_minimal_moore_quotient(machine, ("mod4",))
    receipt_m4 = verify_moore_quotient_rtl(
        machine, q_mod4, action_trace, module_name="vl_moore_mod4"
    )
    assert receipt_m4["bit_identical"] is True
    assert receipt_m4["compression_ratio"] == "2"
    assert receipt_m4["register_bits"] == 2
    validate_canonical_metadata_v1(receipt_m4)
    assert verify_hardware_realizer_receipt(receipt_m4)["valid"] is True

    # Fail-closed receipt tamper & type-confusion detection
    tampered = copy.deepcopy(receipt_p)
    tampered["cycles_verified"] = 999
    with pytest.raises(HardwareSynthError, match="receipt_digest mismatch"):
        verify_hardware_realizer_receipt(tampered)

    bad_interps = copy.deepcopy(receipt_p)
    bad_interps["interpreters_verified"] = "verilog_iverilog"
    with pytest.raises(HardwareSynthError, match="interpreters_verified must be a list of strings"):
        verify_hardware_realizer_receipt(bad_interps)


def test_live_iverilog_vlkc_4way_parity() -> None:
    backend = detect_iverilog_backend()
    if not backend["available"]:
        pytest.skip("iverilog/vvp unavailable on this host")

    # 1. lcg_mod (64-bit modulus) -> 4-way parity: Verilog RTL == Python == Rust == WASM
    lcg_cap = KeyStateCapsule.from_lcg(
        capsule_id="stage11-lcg-rtl",
        a=6364136223846793005,
        c=1442695040888963407,
        modulus=(1 << 63) - 25,
        x0=123456789,
    )
    rec_lcg = verify_vlkc_capsule_rtl(lcg_cap, steps=16, include_wasm=True)
    assert rec_lcg["schema"] == HARDWARE_RECEIPT_SCHEMA
    assert rec_lcg["bit_identical"] is True
    assert rec_lcg["cycles_verified"] == 17
    assert {"python", "verilog_iverilog", "wasm"}.issubset(set(rec_lcg["interpreters_verified"]))
    assert verify_hardware_realizer_receipt(rec_lcg)["valid"] is True

    # 2. affine_z32 (3x3 homogeneous Z/2^32Z matrix) -> 4-way parity
    z32_cap = KeyStateCapsule.from_affine_z32(
        capsule_id="stage11-z32-rtl",
        values=[3, 5, 1],
        matrix=[
            [1, 1, 7],
            [1, 0, 0],
            [0, 0, 1],
        ],
    )
    rec_z32 = verify_vlkc_capsule_rtl(z32_cap, steps=12, include_wasm=True)
    assert rec_z32["bit_identical"] is True
    assert rec_z32["cycles_verified"] == 13
    assert {"python", "verilog_iverilog", "wasm"}.issubset(set(rec_z32["interpreters_verified"]))
    assert verify_hardware_realizer_receipt(rec_z32)["valid"] is True

    # 3. gf2_affine (64-bit F_2 affine xorshift + constant) -> 4-way parity
    gf2_cap = _build_gf2_xorshift64_capsule()
    rec_gf2 = verify_vlkc_capsule_rtl(gf2_cap, steps=12, include_wasm=True)
    assert rec_gf2["bit_identical"] is True
    assert rec_gf2["cycles_verified"] == 13
    assert {"python", "verilog_iverilog", "wasm"}.issubset(set(rec_gf2["interpreters_verified"]))
    assert verify_hardware_realizer_receipt(rec_gf2)["valid"] is True
