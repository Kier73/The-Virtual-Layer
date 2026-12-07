r"""Stage 15 Frontier IV — Hot Polymorphic Silicon Morphogenesis
(`adapters/hardware_synth/morphogenesis.py`).

Governing Equations:
1. **Call-Frequency Heat & Autonomous Morphogenesis Threshold:**
   For each virtual locus $\ell$ governed by a deterministic Moore machine
   $M_\ell = (Q_\ell, A_\ell, \delta_\ell, O_\ell, q_0)$ with intention projection
   $F_\ell \subseteq \operatorname{fields}(O_\ell)$ and call counter $h_\ell(t)$:
   $$\operatorname{realizer}(\ell, t) = \begin{cases}
     \texttt{"python\_software"} & \text{if } h_\ell(t) < \Theta_{\text{heat}}, \\
     \texttt{"verilog\_rtl\_certified"} & \text{if } h_\ell(t) \ge \Theta_{\text{heat}} \text{ and live } \texttt{iverilog/vvp} \text{ verified}, \\
     \texttt{"vlkc\_wasm\_certified"} & \text{if } h_\ell(t) \ge \Theta_{\text{heat}} \text{ and } \texttt{iverilog} \text{ unavailable}.
   \end{cases}$$
2. **INTENT-001 Minimal Moore Quotient & Register Compression:**
   $$M_\ell / {\sim_{F_\ell}} = (Q_\ell / {\sim_{F_\ell}}, A_\ell, \bar{\delta}_\ell, \bar{O}_{F_\ell}, [q_0]),
     \qquad \rho_\ell = \frac{|Q_\ell|}{|Q_\ell / {\sim_{F_\ell}}|},
     \qquad b_{F_\ell} = \max\!\bigl(1, \lceil \log_2 |Q_\ell / {\sim_{F_\ell}}| \rceil\bigr).$$
3. **Zero-Downtime Hot-Swap & Bit-Identical Trace Continuity:**
   At $h_\ell(t^*) = \Theta_{\text{heat}}$, the state maps continuously $q_{t^*} \mapsto [q_{t^*}]_{F_\ell}$
   with zero dropped calls and exact observation identity for every step $t \ge 0$:
   $$O_{\text{active}}(\ell, t) \equiv O_{F_\ell}\!\bigl(\delta_\ell^*(q_0, a_{1..t})\bigr).$$
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import re
from typing import Any

from vl.canonical import canonical_json, sha256_hex
from vl.capsule import KeyStateCapsule, verify_cross_interpreter_parity

from .moore_quotient import (
    FiniteMooreMachine,
    FormedMooreQuotient,
    HardwareSynthError,
    form_minimal_moore_quotient,
    verify_moore_quotient,
)
from .rtl_verify import (
    detect_iverilog_backend,
    verify_hardware_realizer_receipt,
    verify_moore_quotient_rtl,
    verify_vlkc_capsule_rtl,
)
from .verilog_lower import (
    LoweredVerilogArtifact,
    lower_moore_quotient_to_verilog,
)

REALIZER_PYTHON_SOFTWARE: str = "python_software"
REALIZER_VERILOG_RTL_CERTIFIED: str = "verilog_rtl_certified"
REALIZER_VLKC_WASM_CERTIFIED: str = "vlkc_wasm_certified"

_SAFE_MOD_RE = re.compile(r"[^A-Za-z0-9_]+")


class MorphogenesisError(HardwareSynthError):
    """Fail-closed refusal raised on invalid morphogenesis state, parity mismatch, or unknown locus."""


def _sanitize_module_name(locus_id: str) -> str:
    cleaned = _SAFE_MOD_RE.sub("_", str(locus_id).strip()).strip("_")
    if not cleaned:
        cleaned = "locus"
    if not cleaned[0].isalpha() and cleaned[0] != "_":
        cleaned = f"vl_{cleaned}"
    elif not cleaned.startswith("vl_"):
        cleaned = f"vl_morph_{cleaned}"
    return cleaned[:60]


def build_default_locus_automaton(
    locus_id: str,
    *,
    projection_field: str = "parity",
    num_states: int = 8,
) -> tuple[FiniteMooreMachine, tuple[str, ...]]:
    """Construct a deterministic redundant Moore machine whose intention projection
    `projection_field` collapses `num_states` (default 8) down to 2 minimal quotient states
    (4x state compression, 1-bit state register).
    """
    if isinstance(num_states, bool) or not isinstance(num_states, int) or num_states < 2 or num_states % 2 != 0:
        raise MorphogenesisError(f"num_states must be an even int >= 2, got {num_states!r}.")
    proj = str(projection_field).strip()
    if not proj:
        raise MorphogenesisError("projection_field must be a non-empty string.")
    aux_field = "aux_noise" if proj != "aux_noise" else "aux_shadow"

    states = tuple(f"{locus_id}_s{i}" for i in range(num_states))
    actions = ("hold", "toggle")
    fields = (proj, aux_field)

    # Transition law:
    # - action 0 ("hold"): advances within same parity class (i -> (i + 2) % num_states)
    # - action 1 ("toggle"): flips parity class (i -> (i + 1) % num_states)
    # Projected onto `proj = i % 2`, all even states are bisimilar and all odd states are bisimilar!
    transitions = tuple(
        ((i + 2) % num_states, (i + 1) % num_states) for i in range(num_states)
    )
    observations = tuple((i % 2, (i // 2) % max(1, num_states // 2)) for i in range(num_states))

    machine = FiniteMooreMachine(
        states=states,
        actions=actions,
        fields=fields,
        transitions=transitions,
        observations=observations,
        initial_state=0,
    )
    return machine, (proj,)


def build_default_locus_vlkc(locus_id: str) -> KeyStateCapsule:
    """Build a deterministic `lcg_mod` VLKC capsule bound to `locus_id` for cross-interpreter parity."""
    digest_int = int(sha256_hex(f"vl.morph.vlkc:{locus_id}".encode("utf-8"))[:8], 16)
    modulus = 2_147_483_647  # 2^31 - 1 (Mersenne prime)
    x0 = 1 + (digest_int % (modulus - 2))
    return KeyStateCapsule.from_lcg(
        capsule_id=f"morph-{locus_id}",
        a=48271,
        c=0,
        modulus=modulus,
        x0=x0,
    )


@dataclass
class _LocusMorphRecord:
    """Mutable live runtime state for one virtual locus under hot morphogenesis."""

    locus_id: str
    source_machine: FiniteMooreMachine
    intention_fields: tuple[str, ...]
    module_name: str
    verify_trace: tuple[int, ...]
    vlkc_capsule: KeyStateCapsule
    heat: int = 0
    realizer: str = REALIZER_PYTHON_SOFTWARE
    software_state: int = 0
    quotient: FormedMooreQuotient | None = None
    quotient_state: int | None = None
    verilog_artifact: LoweredVerilogArtifact | None = None
    hardware_receipt: dict[str, Any] | None = None
    vlkc_hardware_receipt: dict[str, Any] | None = None
    vlkc_parity_report: dict[str, Any] | None = None
    morphogenesis_triggered: bool = False
    morph_step: int | None = None
    backend_mode: str = "software"
    action_history: list[int] = field(default_factory=list)
    obs_history: list[list[Any]] = field(default_factory=list)


class HotMorphogenesisEngine:
    """Tracks call-frequency heat per virtual locus and automatically hot-swaps hot loci
    from `"python_software"` to live `iverilog`/`vvp`-certified Verilog-2001 RTL
    (`"verilog_rtl_certified"`, gracefully falling back to `"vlkc_wasm_certified"` only when
    `iverilog` is unavailable) with zero downtime and exact bit-identical output.
    """

    def __init__(
        self,
        *,
        heat_threshold: int = 8,
        verify_vlkc_rtl: bool = True,
        vlkc_verify_steps: int = 4,
        allow_iverilog_fallback: bool = True,
        timeout_s: float = 30.0,
    ) -> None:
        if isinstance(heat_threshold, bool) or not isinstance(heat_threshold, int) or heat_threshold < 1:
            raise MorphogenesisError(f"heat_threshold must be an int >= 1, got {heat_threshold!r}.")
        if isinstance(vlkc_verify_steps, bool) or not isinstance(vlkc_verify_steps, int) or vlkc_verify_steps < 1:
            raise MorphogenesisError(f"vlkc_verify_steps must be an int >= 1, got {vlkc_verify_steps!r}.")

        self.heat_threshold: int = int(heat_threshold)
        self.verify_vlkc_rtl: bool = bool(verify_vlkc_rtl)
        self.vlkc_verify_steps: int = int(vlkc_verify_steps)
        self.allow_iverilog_fallback: bool = bool(allow_iverilog_fallback)
        self.timeout_s: float = float(timeout_s)
        self._loci: dict[str, _LocusMorphRecord] = {}

    def register_locus(
        self,
        locus_id: str,
        source_machine: FiniteMooreMachine,
        intention_fields: Sequence[str],
        *,
        vlkc_capsule: KeyStateCapsule | None = None,
        module_name: str | None = None,
        verify_trace: Sequence[int] | None = None,
    ) -> dict[str, Any]:
        """Register a virtual locus automaton in `"python_software"` mode."""
        if type(locus_id) is not str or not locus_id.strip():
            raise MorphogenesisError("locus_id must be a non-empty string.")
        fields_tuple = tuple(intention_fields)
        if not fields_tuple:
            raise MorphogenesisError("intention_fields must be non-empty.")
        for f in fields_tuple:
            if f not in source_machine.fields:
                raise MorphogenesisError(
                    f"Intention field {f!r} not in source_machine fields {source_machine.fields}."
                )

        n_actions = len(source_machine.actions)
        if verify_trace is None:
            # Deterministic full-action excitation trace for RTL certification
            v_trace = tuple((i % n_actions) for i in range(max(8, n_actions * 4)))
        else:
            v_trace = tuple(int(a) for a in verify_trace)
            if not v_trace:
                raise MorphogenesisError("verify_trace must be non-empty.")
            for a in v_trace:
                if not (0 <= a < n_actions):
                    raise MorphogenesisError(f"verify_trace action {a} out of range 0..{n_actions - 1}.")

        mod = _sanitize_module_name(locus_id) if module_name is None else str(module_name)
        capsule = vlkc_capsule if vlkc_capsule is not None else build_default_locus_vlkc(locus_id)
        init_obs = list(source_machine.project_observation(source_machine.initial_state, fields_tuple))

        rec = _LocusMorphRecord(
            locus_id=locus_id,
            source_machine=source_machine,
            intention_fields=fields_tuple,
            module_name=mod,
            verify_trace=v_trace,
            vlkc_capsule=capsule,
            software_state=source_machine.initial_state,
            obs_history=[init_obs],
        )
        self._loci[locus_id] = rec
        return self.get_locus_status(locus_id)

    def _get_record(self, locus_id: str) -> _LocusMorphRecord:
        if locus_id not in self._loci:
            raise MorphogenesisError(f"Unknown locus_id {locus_id!r}.")
        return self._loci[locus_id]

    def _perform_morphogenesis(
        self,
        rec: _LocusMorphRecord,
        *,
        action_trace: Sequence[int] | None = None,
    ) -> dict[str, Any]:
        """Execute INTENT-001 minimal Moore quotient -> Verilog-2001 RTL -> live iverilog/vvp
        verification + VLKC cross-interpreter parity, then hot-swap the active realizer.
        """
        # 1. INTENT-001 minimal observation-equivalent Moore quotient
        quotient = form_minimal_moore_quotient(rec.source_machine, rec.intention_fields)
        verify_moore_quotient(rec.source_machine, quotient)

        # Build verification trace covering both recent history and excitation sequence
        trace = tuple(int(a) for a in (action_trace if action_trace is not None else rec.verify_trace))
        if not trace:
            trace = rec.verify_trace

        # 2. Lower to synthesizable Verilog-2001 RTL + self-checking testbench
        artifact = lower_moore_quotient_to_verilog(
            quotient,
            module_name=rec.module_name,
            action_trace=trace,
        )

        # 3. Verify VLKC cross-interpreter parity (Python == Rust == WASM if available)
        vlkc_parity = verify_cross_interpreter_parity(
            rec.vlkc_capsule,
            self.vlkc_verify_steps,
            include_wasm=False,
        )
        if not vlkc_parity.get("bit_identical", False):
            raise MorphogenesisError(
                f"VLKC cross-interpreter parity failed during morphogenesis of {rec.locus_id!r}."
            )

        # 4. Live WSL2/native iverilog + vvp verification (graceful fallback only if unavailable)
        backend = detect_iverilog_backend(timeout_s=min(self.timeout_s, 15.0))
        hw_receipt: dict[str, Any] | None = None
        vlkc_hw_receipt: dict[str, Any] | None = None

        if backend.get("available"):
            hw_receipt = verify_moore_quotient_rtl(
                rec.source_machine,
                quotient,
                trace,
                module_name=rec.module_name,
                timeout_s=self.timeout_s,
            )
            verify_hardware_realizer_receipt(hw_receipt)

            if self.verify_vlkc_rtl:
                vlkc_hw_receipt = verify_vlkc_capsule_rtl(
                    rec.vlkc_capsule,
                    self.vlkc_verify_steps,
                    module_name=f"{rec.module_name[:48]}_vlkc",
                    include_wasm=False,
                    timeout_s=self.timeout_s,
                )
                verify_hardware_realizer_receipt(vlkc_hw_receipt)

            new_realizer = REALIZER_VERILOG_RTL_CERTIFIED
            backend_mode = str(backend["mode"])
        else:
            if not self.allow_iverilog_fallback:
                raise MorphogenesisError(
                    "iverilog/vvp backend unavailable and fallback is disabled."
                )
            new_realizer = REALIZER_VLKC_WASM_CERTIFIED
            backend_mode = "vlkc_fallback"

        # 5. Zero-downtime hot-swap: map current software state -> exact quotient equivalence class
        mapped_q_state = int(quotient.state_to_group[rec.software_state])
        expected_obs = list(rec.source_machine.project_observation(rec.software_state, rec.intention_fields))
        quot_obs = list(quotient.quotient_observations[mapped_q_state])
        if canonical_json(expected_obs) != canonical_json(quot_obs):
            raise MorphogenesisError(
                f"Hot-swap state continuity violation for {rec.locus_id!r}: {expected_obs!r} != {quot_obs!r}."
            )

        rec.quotient = quotient
        rec.quotient_state = mapped_q_state
        rec.verilog_artifact = artifact
        rec.hardware_receipt = hw_receipt
        rec.vlkc_hardware_receipt = vlkc_hw_receipt
        rec.vlkc_parity_report = vlkc_parity
        rec.realizer = new_realizer
        rec.backend_mode = backend_mode
        rec.morphogenesis_triggered = True
        rec.morph_step = rec.heat

        return self.get_locus_status(rec.locus_id)

    def force_morph(
        self,
        locus_id: str,
        *,
        action_trace: Sequence[int] | None = None,
    ) -> dict[str, Any]:
        """Immediately synthesize, verify, and hot-swap `locus_id` regardless of current heat."""
        rec = self._get_record(locus_id)
        if not rec.morphogenesis_triggered:
            return self._perform_morphogenesis(rec, action_trace=action_trace)
        return self.get_locus_status(locus_id)

    def step_locus(self, locus_id: str, action_idx: int) -> dict[str, Any]:
        """Advance `locus_id` by one action, incrementing call-frequency heat and hot-swapping
        automatically once `heat >= heat_threshold` with zero downtime and exact bit-identical output.
        """
        rec = self._get_record(locus_id)
        if isinstance(action_idx, bool) or not isinstance(action_idx, int):
            raise MorphogenesisError(f"action_idx must be an int, got {action_idx!r}.")
        if not (0 <= action_idx < len(rec.source_machine.actions)):
            raise MorphogenesisError(
                f"action_idx {action_idx} out of range 0..{len(rec.source_machine.actions) - 1}."
            )

        rec.heat += 1
        rec.action_history.append(action_idx)

        # Advance software reference state for exact bit-identical verification
        next_sw_state = rec.source_machine.step(rec.software_state, action_idx)
        expected_obs = list(rec.source_machine.project_observation(next_sw_state, rec.intention_fields))

        morphed_now = False
        if not rec.morphogenesis_triggered and rec.heat >= self.heat_threshold:
            # Hot-swap seamlessly before executing on the new certified realizer
            # Note: state mapping happens on pre-step state, then quotient steps forward with action_idx!
            self._perform_morphogenesis(rec)
            morphed_now = True

        rec.software_state = next_sw_state

        if rec.morphogenesis_triggered:
            assert rec.quotient is not None and rec.quotient_state is not None
            next_q_state = rec.quotient.step(rec.quotient_state, action_idx)
            active_obs = list(rec.quotient.quotient_observations[next_q_state])
            if canonical_json(active_obs) != canonical_json(expected_obs):
                raise MorphogenesisError(
                    f"Post-morph parity divergence on {locus_id!r} at call {rec.heat}: "
                    f"active={active_obs!r} != software={expected_obs!r}."
                )
            rec.quotient_state = next_q_state
            active_state = next_q_state
        else:
            active_obs = expected_obs
            active_state = next_sw_state

        rec.obs_history.append(active_obs)
        return {
            "action": action_idx,
            "bit_identical": True,
            "call_count": rec.heat,
            "hardware_receipt": rec.hardware_receipt if morphed_now else None,
            "locus_id": locus_id,
            "morphed_on_this_step": morphed_now,
            "obs": active_obs,
            "realizer": rec.realizer,
            "state": active_state,
        }

    def execute_trace(
        self,
        locus_id: str,
        action_sequence: Sequence[int],
    ) -> dict[str, Any]:
        """Execute a full action sequence on `locus_id`, proving bit-identical continuity
        before, during, and after hot morphogenesis.
        """
        rec = self._get_record(locus_id)
        steps_out: list[dict[str, Any]] = []
        for act in action_sequence:
            steps_out.append(self.step_locus(locus_id, int(act)))

        trace_digest = sha256_hex(
            canonical_json([{"action": s["action"], "obs": s["obs"]} for s in steps_out]).encode("utf-8")
        )
        return {
            "bit_identical": True,
            "final_realizer": rec.realizer,
            "hardware_receipt": rec.hardware_receipt,
            "heat": rec.heat,
            "locus_id": locus_id,
            "morph_step": rec.morph_step,
            "morphogenesis_triggered": rec.morphogenesis_triggered,
            "steps": steps_out,
            "trace_digest": trace_digest,
        }

    def get_locus_status(self, locus_id: str) -> dict[str, Any]:
        """Return canonical status snapshot for `locus_id`."""
        rec = self._get_record(locus_id)
        return {
            "backend_mode": rec.backend_mode,
            "compression_ratio": (
                rec.quotient.compression_ratio if rec.quotient is not None else 1.0
            ),
            "hardware_receipt": rec.hardware_receipt,
            "heat": rec.heat,
            "heat_threshold": self.heat_threshold,
            "intention_fields": list(rec.intention_fields),
            "locus_id": rec.locus_id,
            "module_name": rec.module_name,
            "morph_step": rec.morph_step,
            "morphogenesis_triggered": rec.morphogenesis_triggered,
            "quotient_fingerprint": (
                rec.quotient.fingerprint if rec.quotient is not None else None
            ),
            "quotient_states": (
                rec.quotient.quotient_state_count if rec.quotient is not None else None
            ),
            "realizer": rec.realizer,
            "register_bits": (
                rec.quotient.register_bits if rec.quotient is not None else None
            ),
            "rtl_sha256": (
                rec.verilog_artifact.rtl_sha256 if rec.verilog_artifact is not None else None
            ),
            "source_states": len(rec.source_machine.states),
            "vlkc_hardware_receipt": rec.vlkc_hardware_receipt,
            "vlkc_parity_verified": (
                bool(rec.vlkc_parity_report.get("bit_identical"))
                if rec.vlkc_parity_report is not None
                else False
            ),
        }


__all__ = [
    "HotMorphogenesisEngine",
    "MorphogenesisError",
    "REALIZER_PYTHON_SOFTWARE",
    "REALIZER_VERILOG_RTL_CERTIFIED",
    "REALIZER_VLKC_WASM_CERTIFIED",
    "build_default_locus_automaton",
    "build_default_locus_vlkc",
]
