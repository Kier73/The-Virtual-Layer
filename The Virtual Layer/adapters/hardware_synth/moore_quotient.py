r"""Active Observation-Formed Moore Synthesis (`ONP-001`) & Minimal Observation-Equivalent
Moore Quotient (`INTENT-001`) for **The Virtual Layer** (`adapters.hardware_synth.moore_quotient`).

Mathematical Contract:
- **ONP-001 (Observation-Formed Law):** Given active transition observations
  $(q, a) \mapsto (q', O(q), O(q'))$ (either directly or streamed from a bounded
  `ExternalMemoryBus` space), synthesize a total deterministic Moore machine
  $M = (Q, A, \delta, O, q_0)$ — refusing fail-closed on non-determinism,
  contradictory observations, or unclosed transition tables.
- **INTENT-001 (Intention-Formed Minimal Quotient):** Given $M$ and an intention
  projection $F \subseteq \text{fields}(O)$ with projected output $O_F(q) = F(O(q))$,
  compute the coarsest congruence $\sim_F$:
  $$x \sim_F y \iff \forall w \in A^*:\; O_F(\delta^*(x, w)) = O_F(\delta^*(y, w))$$
  yielding the minimal quotient processor $M / {\sim_F} = (Q/{\sim_F}, A, \bar\delta, \bar O_F, [q_0])$
  with compression ratio $\rho = |Q| / |Q/{\sim_F}|$, register width
  $b_F = \max(1, \lceil \log_2 |Q/{\sim_F}| \rceil)$, and independent pairwise
  distinguishability witnesses proving minimality.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
from typing import Any

from vl.canonical import canonical_json, domain_digest, parse_strict_json
from vl.capsule import ExternalSpaceAnchor
from vl.external_bus import ExternalMemoryBus

MAX_MOORE_STATES: int = 256
MAX_MOORE_ACTIONS: int = 16
MAX_MOORE_FIELDS: int = 16


class HardwareSynthError(ValueError):
    """Fail-closed refusal raised on non-deterministic, unclosed, or invalid hardware synthesis."""


def _validate_canonical_scalar(val: Any, label: str) -> Any:
    if val is None or type(val) in (bool, int, str):
        return val
    raise HardwareSynthError(
        f"{label} must be a canonical scalar (int, str, bool, or None), got {type(val).__name__}."
    )


def _canonical_obs_key(obs_tuple: Sequence[Any]) -> str:
    return canonical_json(list(obs_tuple))


@dataclass(frozen=True)
class ObservationTransitionSample:
    """One observed transition `(from_state, action) -> to_state` with observed state fields."""

    from_state: str
    action: str
    to_state: str
    from_obs: Mapping[str, Any]
    to_obs: Mapping[str, Any]

    def __post_init__(self) -> None:
        if type(self.from_state) is not str or not self.from_state.strip():
            raise HardwareSynthError("from_state must be a non-empty string.")
        if type(self.action) is not str or not self.action.strip():
            raise HardwareSynthError("action must be a non-empty string.")
        if type(self.to_state) is not str or not self.to_state.strip():
            raise HardwareSynthError("to_state must be a non-empty string.")
        if not isinstance(self.from_obs, Mapping) or not isinstance(self.to_obs, Mapping):
            raise HardwareSynthError("from_obs and to_obs must be mappings.")


@dataclass(frozen=True)
class FiniteMooreMachine:
    """Total deterministic finite Moore machine `M = (Q, A, delta, O, q_0)`."""

    states: tuple[str, ...]
    actions: tuple[str, ...]
    fields: tuple[str, ...]
    transitions: tuple[tuple[int, ...], ...]
    observations: tuple[tuple[Any, ...], ...]
    initial_state: int = 0
    source_anchor: ExternalSpaceAnchor | None = None

    def __post_init__(self) -> None:
        n_states = len(self.states)
        n_actions = len(self.actions)
        n_fields = len(self.fields)
        if not (1 <= n_states <= MAX_MOORE_STATES):
            raise HardwareSynthError(f"states count must be in 1..{MAX_MOORE_STATES}, got {n_states}.")
        if not (1 <= n_actions <= MAX_MOORE_ACTIONS):
            raise HardwareSynthError(f"actions count must be in 1..{MAX_MOORE_ACTIONS}, got {n_actions}.")
        if not (1 <= n_fields <= MAX_MOORE_FIELDS):
            raise HardwareSynthError(f"fields count must be in 1..{MAX_MOORE_FIELDS}, got {n_fields}.")
        if len(set(self.states)) != n_states:
            raise HardwareSynthError("Duplicate state names in FiniteMooreMachine.")
        if len(set(self.actions)) != n_actions:
            raise HardwareSynthError("Duplicate action names in FiniteMooreMachine.")
        if len(set(self.fields)) != n_fields:
            raise HardwareSynthError("Duplicate field names in FiniteMooreMachine.")
        if not (0 <= self.initial_state < n_states):
            raise HardwareSynthError(f"initial_state {self.initial_state} out of range 0..{n_states - 1}.")
        if len(self.transitions) != n_states:
            raise HardwareSynthError("transitions row count must match len(states).")
        for s_idx, row in enumerate(self.transitions):
            if len(row) != n_actions:
                raise HardwareSynthError(f"transitions[{s_idx}] length must match len(actions).")
            for a_idx, nxt in enumerate(row):
                if isinstance(nxt, bool) or not isinstance(nxt, int) or not (0 <= nxt < n_states):
                    raise HardwareSynthError(
                        f"transitions[{s_idx}][{a_idx}]={nxt!r} out of range 0..{n_states - 1}."
                    )
        if len(self.observations) != n_states:
            raise HardwareSynthError("observations row count must match len(states).")
        for s_idx, obs_row in enumerate(self.observations):
            if len(obs_row) != n_fields:
                raise HardwareSynthError(f"observations[{s_idx}] length must match len(fields).")
            for f_idx, val in enumerate(obs_row):
                _validate_canonical_scalar(val, f"observations[{s_idx}][{f_idx}]")

    @property
    def fingerprint(self) -> str:
        payload: dict[str, Any] = {
            "actions": list(self.actions),
            "fields": list(self.fields),
            "initial_state": self.initial_state,
            "observations": [list(row) for row in self.observations],
            "states": list(self.states),
            "transitions": [list(row) for row in self.transitions],
        }
        if self.source_anchor is not None:
            payload["source_anchor"] = self.source_anchor.to_dict()
        return domain_digest("vl.moore-machine.v1", payload)

    def project_observation(self, state_idx: int, intention_fields: Sequence[str]) -> tuple[Any, ...]:
        field_index = {name: i for i, name in enumerate(self.fields)}
        obs = self.observations[state_idx]
        return tuple(obs[field_index[f]] for f in intention_fields)

    def step(self, state_idx: int, action_idx: int) -> int:
        if not (0 <= state_idx < len(self.states)):
            raise HardwareSynthError(f"Invalid state_idx {state_idx}.")
        if not (0 <= action_idx < len(self.actions)):
            raise HardwareSynthError(f"Invalid action_idx {action_idx}.")
        return self.transitions[state_idx][action_idx]

    def replay(
        self,
        action_word: Sequence[int],
        *,
        start_state: int | None = None,
        intention_fields: Sequence[str] | None = None,
    ) -> list[dict[str, Any]]:
        cur = self.initial_state if start_state is None else start_state
        proj_fields = tuple(self.fields) if intention_fields is None else tuple(intention_fields)
        trace: list[dict[str, Any]] = [
            {
                "action": None,
                "cycle": 0,
                "obs": list(self.project_observation(cur, proj_fields)),
                "state": cur,
                "state_name": self.states[cur],
            }
        ]
        for step_idx, act in enumerate(action_word, start=1):
            cur = self.step(cur, int(act))
            trace.append(
                {
                    "action": int(act),
                    "cycle": step_idx,
                    "obs": list(self.project_observation(cur, proj_fields)),
                    "state": cur,
                    "state_name": self.states[cur],
                }
            )
        return trace


@dataclass(frozen=True)
class FormedMooreQuotient:
    """Minimal observation-equivalent Moore quotient `M / ~_F` (`INTENT-001`)."""

    source_fingerprint: str
    intention_fields: tuple[str, ...]
    groups: tuple[tuple[int, ...], ...]
    state_to_group: tuple[int, ...]
    actions: tuple[str, ...]
    quotient_transitions: tuple[tuple[int, ...], ...]
    quotient_observations: tuple[tuple[Any, ...], ...]
    initial_group: int
    source_state_count: int
    quotient_state_count: int
    compression_ratio: float
    register_bits: int
    operator_profile: str
    separating_witnesses: Mapping[str, tuple[int, ...]]
    source_anchor: ExternalSpaceAnchor | None = None

    @property
    def fingerprint(self) -> str:
        payload: dict[str, Any] = {
            "actions": list(self.actions),
            "groups": [list(g) for g in self.groups],
            "initial_group": self.initial_group,
            "intention_fields": list(self.intention_fields),
            "operator_profile": self.operator_profile,
            "quotient_observations": [list(o) for o in self.quotient_observations],
            "quotient_transitions": [list(t) for t in self.quotient_transitions],
            "register_bits": self.register_bits,
            "source_fingerprint": self.source_fingerprint,
            "state_to_group": list(self.state_to_group),
        }
        if self.source_anchor is not None:
            payload["source_anchor"] = self.source_anchor.to_dict()
        return domain_digest("vl.moore-quotient.v1", payload)

    def step(self, group_idx: int, action_idx: int) -> int:
        if not (0 <= group_idx < self.quotient_state_count):
            raise HardwareSynthError(f"Invalid group_idx {group_idx}.")
        if not (0 <= action_idx < len(self.actions)):
            raise HardwareSynthError(f"Invalid action_idx {action_idx}.")
        return self.quotient_transitions[group_idx][action_idx]

    def replay(
        self, action_word: Sequence[int], *, start_group: int | None = None
    ) -> list[dict[str, Any]]:
        cur = self.initial_group if start_group is None else start_group
        trace: list[dict[str, Any]] = [
            {
                "action": None,
                "cycle": 0,
                "obs": list(self.quotient_observations[cur]),
                "state": cur,
            }
        ]
        for step_idx, act in enumerate(action_word, start=1):
            cur = self.step(cur, int(act))
            trace.append(
                {
                    "action": int(act),
                    "cycle": step_idx,
                    "obs": list(self.quotient_observations[cur]),
                    "state": cur,
                }
            )
        return trace


def synthesize_moore_from_observations(
    samples: Sequence[ObservationTransitionSample],
    *,
    initial_state: str,
    fields: Sequence[str],
    actions: Sequence[str] | None = None,
    source_anchor: ExternalSpaceAnchor | None = None,
) -> FiniteMooreMachine:
    """ONP-001: Synthesize a total deterministic `FiniteMooreMachine` from active observations.

    Fails closed on:
    - empty observation stream,
    - non-deterministic transitions `(q, a) -> q1 != q2`,
    - contradictory observations for the same state `q`,
    - unclosed / incomplete transition table (any observed state missing any action or field).
    """
    if not samples:
        raise HardwareSynthError("Refused: cannot synthesize Moore machine from empty observations.")
    field_tuple = tuple(fields)
    if not field_tuple or len(set(field_tuple)) != len(field_tuple):
        raise HardwareSynthError("Refused: fields must be non-empty and duplicate-free.")

    observed_states: list[str] = []
    seen_states: set[str] = set()

    def _register_state(name: str) -> None:
        if name not in seen_states:
            seen_states.add(name)
            observed_states.append(name)

    _register_state(initial_state)

    inferred_actions: list[str] = []
    seen_actions: set[str] = set()
    if actions is not None:
        for a in actions:
            if type(a) is not str or not a.strip() or a in seen_actions:
                raise HardwareSynthError(f"Invalid or duplicate declared action {a!r}.")
            seen_actions.add(a)
            inferred_actions.append(a)

    state_obs: dict[str, tuple[Any, ...]] = {}
    trans_map: dict[tuple[str, str], str] = {}

    def _record_obs(state_name: str, raw_obs: Mapping[str, Any]) -> None:
        missing = [f for f in field_tuple if f not in raw_obs]
        if missing:
            raise HardwareSynthError(
                f"Refused (unclosed observation): state {state_name!r} missing fields {missing}."
            )
        vals = tuple(_validate_canonical_scalar(raw_obs[f], f"{state_name}.{f}") for f in field_tuple)
        if state_name in state_obs and _canonical_obs_key(state_obs[state_name]) != _canonical_obs_key(vals):
            raise HardwareSynthError(
                f"Refused (non-deterministic observation): state {state_name!r} reported "
                f"{state_obs[state_name]!r} vs {vals!r}."
            )
        state_obs[state_name] = vals

    for sample in samples:
        _register_state(sample.from_state)
        _register_state(sample.to_state)
        if actions is None:
            if sample.action not in seen_actions:
                seen_actions.add(sample.action)
                inferred_actions.append(sample.action)
        elif sample.action not in seen_actions:
            raise HardwareSynthError(
                f"Refused: observed undeclared action {sample.action!r} not in {tuple(inferred_actions)!r}."
            )
        _record_obs(sample.from_state, sample.from_obs)
        _record_obs(sample.to_state, sample.to_obs)

        key = (sample.from_state, sample.action)
        if key in trans_map and trans_map[key] != sample.to_state:
            raise HardwareSynthError(
                f"Refused (non-deterministic transition): ({sample.from_state!r}, {sample.action!r}) "
                f"mapped to both {trans_map[key]!r} and {sample.to_state!r}."
            )
        trans_map[key] = sample.to_state

    if not inferred_actions:
        raise HardwareSynthError("Refused: no actions observed.")

    # Verify totality / closure across all observed states and actions
    missing_transitions: list[tuple[str, str]] = []
    for st in observed_states:
        if st not in state_obs:
            raise HardwareSynthError(f"Refused (unclosed observation): state {st!r} has no observation.")
        for act in inferred_actions:
            if (st, act) not in trans_map:
                missing_transitions.append((st, act))
    if missing_transitions:
        preview = missing_transitions[:4]
        raise HardwareSynthError(
            f"Refused (unclosed observation table): {len(missing_transitions)} missing transitions, e.g. {preview}."
        )

    state_index = {st: idx for idx, st in enumerate(observed_states)}
    transitions = tuple(
        tuple(state_index[trans_map[(st, act)]] for act in inferred_actions)
        for st in observed_states
    )
    observations = tuple(state_obs[st] for st in observed_states)
    return FiniteMooreMachine(
        states=tuple(observed_states),
        actions=tuple(inferred_actions),
        fields=field_tuple,
        transitions=transitions,
        observations=observations,
        initial_state=state_index[initial_state],
        source_anchor=source_anchor,
    )


def synthesize_moore_from_external_space(
    bus: ExternalMemoryBus,
    space_id: str,
    *,
    initial_state: str,
    fields: Sequence[str],
    actions: Sequence[str] | None = None,
    window_size: int = 256,
    max_windows: int = 128,
) -> FiniteMooreMachine:
    """Stream bounded windows from an `ExternalMemoryBus` mount (never materializing the whole
    external space at once), parse canonical NDJSON transition observations, and synthesize
    an anchored `FiniteMooreMachine`.
    """
    if window_size < 16 or max_windows < 1:
        raise HardwareSynthError("window_size must be >= 16 and max_windows >= 1.")
    mount = bus.get_mount(space_id)
    total_bytes = int(mount.total_bytes)
    hasher = hashlib.sha256()
    samples: list[ObservationTransitionSample] = []
    carry = b""
    offset = 0
    windows_read = 0

    while offset < total_bytes and windows_read < max_windows:
        read_len = min(window_size, total_bytes - offset)
        chunk, _win_receipt = bus.read_window(space_id, offset, read_len)
        if not chunk:
            break
        hasher.update(chunk)
        offset += len(chunk)
        windows_read += 1

        buf = carry + chunk
        lines = buf.split(b"\n")
        carry = lines.pop()
        for raw_line in lines:
            stripped = raw_line.strip()
            if not stripped:
                continue
            obj = parse_strict_json(stripped)
            if not isinstance(obj, Mapping):
                raise HardwareSynthError("External NDJSON observation line must be a JSON object.")
            samples.append(
                ObservationTransitionSample(
                    from_state=obj["from_state"],
                    action=obj["action"],
                    to_state=obj["to_state"],
                    from_obs=obj["from_obs"],
                    to_obs=obj["to_obs"],
                )
            )

    if carry.strip():
        obj = parse_strict_json(carry.strip())
        if not isinstance(obj, Mapping):
            raise HardwareSynthError("Trailing external NDJSON observation line must be a JSON object.")
        samples.append(
            ObservationTransitionSample(
                from_state=obj["from_state"],
                action=obj["action"],
                to_state=obj["to_state"],
                from_obs=obj["from_obs"],
                to_obs=obj["to_obs"],
            )
        )

    anchor = ExternalSpaceAnchor(
        space_id=space_id,
        offset=0,
        length=offset,
        sha256=hasher.hexdigest(),
        scope="COMPLETE" if offset == total_bytes else "OBSERVED_RANGE",
    )
    return synthesize_moore_from_observations(
        samples,
        initial_state=initial_state,
        fields=fields,
        actions=actions,
        source_anchor=anchor,
    )


def _compute_distinguishability_witnesses(
    source: FiniteMooreMachine, intention_fields: Sequence[str]
) -> dict[tuple[int, int], tuple[int, ...]]:
    """Compute exact pairwise distinguishability matrix `D_*` and shortest separating action words
    directly from `source` transitions (independent of any producer quotient).
    """
    n = len(source.states)
    n_act = len(source.actions)
    proj = [_canonical_obs_key(source.project_observation(i, intention_fields)) for i in range(n)]

    witness: dict[tuple[int, int], tuple[int, ...]] = {}
    queue: deque[tuple[int, int]] = deque()
    for i in range(n):
        for j in range(i + 1, n):
            if proj[i] != proj[j]:
                witness[(i, j)] = ()
                queue.append((i, j))

    # Build reverse transition adjacency for BFS shortest separating words
    rev: list[list[list[int]]] = [[[] for _ in range(n)] for _ in range(n_act)]
    for s in range(n):
        for a in range(n_act):
            rev[a][source.transitions[s][a]].append(s)

    while queue:
        u, v = queue.popleft()
        w = witness[(u, v)]
        for a in range(n_act):
            preds_u = rev[a][u]
            preds_v = rev[a][v]
            if not preds_u or not preds_v:
                continue
            for pu in preds_u:
                for pv in preds_v:
                    if pu == pv:
                        continue
                    pair = (pu, pv) if pu < pv else (pv, pu)
                    if pair not in witness:
                        witness[pair] = (a,) + w
                        queue.append(pair)
    return witness


def verify_moore_quotient(
    source: FiniteMooreMachine, quotient: FormedMooreQuotient
) -> dict[str, Any]:
    """Independent fail-closed minimality & bisimulation verifier (`INTENT-001`).

    Verifies without trusting the producer's partition:
    1. Source fingerprint & dimensions match.
    2. `groups` partition `{0..|Q|-1}` cleanly and `state_to_group` is consistent.
    3. Every quotient observation and quotient transition matches `source`.
    4. Exact minimality: `q_F(x) != q_F(y) <=> D_*(x, y)` for all pairs `(x, y)`.
    """
    if quotient.source_fingerprint != source.fingerprint:
        raise HardwareSynthError("Quotient source_fingerprint mismatch.")
    if tuple(quotient.actions) != source.actions:
        raise HardwareSynthError("Quotient actions mismatch.")
    if not quotient.intention_fields or len(set(quotient.intention_fields)) != len(quotient.intention_fields):
        raise HardwareSynthError("Invalid quotient intention_fields.")
    for f in quotient.intention_fields:
        if f not in source.fields:
            raise HardwareSynthError(f"Intention field {f!r} not in source fields.")

    n = len(source.states)
    k = quotient.quotient_state_count
    if len(quotient.groups) != k or len(quotient.state_to_group) != n:
        raise HardwareSynthError("Quotient group/state_to_group dimension mismatch.")

    seen: set[int] = set()
    for g_idx, grp in enumerate(quotient.groups):
        if not grp:
            raise HardwareSynthError(f"Empty quotient group {g_idx}.")
        for s in grp:
            if s in seen or not (0 <= s < n):
                raise HardwareSynthError(f"Invalid or duplicate source state {s} in quotient groups.")
            seen.add(s)
            if quotient.state_to_group[s] != g_idx:
                raise HardwareSynthError(f"state_to_group[{s}] != {g_idx}.")
    if len(seen) != n:
        raise HardwareSynthError("Quotient groups do not cover all source states.")
    if quotient.initial_group != quotient.state_to_group[source.initial_state]:
        raise HardwareSynthError("Quotient initial_group does not match source initial_state.")

    # Check output & transition congruence
    for g_idx, grp in enumerate(quotient.groups):
        expected_obs = source.project_observation(grp[0], quotient.intention_fields)
        if _canonical_obs_key(quotient.quotient_observations[g_idx]) != _canonical_obs_key(expected_obs):
            raise HardwareSynthError(f"Quotient observation mismatch on group {g_idx}.")
        for s in grp:
            if _canonical_obs_key(source.project_observation(s, quotient.intention_fields)) != _canonical_obs_key(expected_obs):
                raise HardwareSynthError(f"Source state {s} disagrees with group {g_idx} observation.")
            for a_idx in range(len(source.actions)):
                nxt_g = quotient.state_to_group[source.transitions[s][a_idx]]
                if quotient.quotient_transitions[g_idx][a_idx] != nxt_g:
                    raise HardwareSynthError(
                        f"Quotient transition mismatch on group {g_idx}, state {s}, action {a_idx}."
                    )

    # Independent minimality check: q_F(x) != q_F(y) <=> D_*(x, y)
    dist = _compute_distinguishability_witnesses(source, quotient.intention_fields)
    for x in range(n):
        for y in range(x + 1, n):
            separated = (x, y) in dist
            diff_group = quotient.state_to_group[x] != quotient.state_to_group[y]
            if separated != diff_group:
                raise HardwareSynthError(
                    f"Minimality/soundness violation for pair ({x}, {y}): "
                    f"distinguishable={separated}, different_groups={diff_group}."
                )

    return {
        "compression_ratio": quotient.compression_ratio,
        "minimal": True,
        "quotient_fingerprint": quotient.fingerprint,
        "quotient_states": k,
        "register_bits": quotient.register_bits,
        "source_states": n,
        "verified_pairs": n * (n - 1) // 2,
    }


def form_minimal_moore_quotient(
    source: FiniteMooreMachine, intention_fields: Sequence[str]
) -> FormedMooreQuotient:
    """INTENT-001: Construct and independently verify the minimal observation-equivalent
    Moore quotient `M / ~_F` for intention projection `F = intention_fields`.
    """
    fields_tuple = tuple(intention_fields)
    if not fields_tuple or len(set(fields_tuple)) != len(fields_tuple):
        raise HardwareSynthError("intention_fields must be non-empty and duplicate-free.")
    for f in fields_tuple:
        if f not in source.fields:
            raise HardwareSynthError(f"Unknown intention field {f!r}; available: {source.fields}.")

    n = len(source.states)
    n_act = len(source.actions)

    # Step 1: Initial partition by projected output O_F(q)
    obs_buckets: dict[str, list[int]] = {}
    for s in range(n):
        key = _canonical_obs_key(source.project_observation(s, fields_tuple))
        obs_buckets.setdefault(key, []).append(s)
    groups: list[tuple[int, ...]] = sorted(
        (tuple(sorted(members)) for members in obs_buckets.values()),
        key=lambda grp: grp[0],
    )

    # Step 2: Iterative partition refinement until fixpoint
    while True:
        state_to_grp = [0] * n
        for g_idx, grp in enumerate(groups):
            for s in grp:
                state_to_grp[s] = g_idx

        next_groups: list[tuple[int, ...]] = []
        for grp in groups:
            sig_buckets: dict[tuple[int, ...], list[int]] = {}
            for s in grp:
                sig = tuple(state_to_grp[source.transitions[s][a]] for a in range(n_act))
                sig_buckets.setdefault(sig, []).append(s)
            for members in sig_buckets.values():
                next_groups.append(tuple(sorted(members)))

        next_groups.sort(key=lambda grp: grp[0])
        if next_groups == groups:
            break
        groups = next_groups

    state_to_group = [0] * n
    for g_idx, grp in enumerate(groups):
        for s in grp:
            state_to_group[s] = g_idx

    k = len(groups)
    q_transitions = tuple(
        tuple(state_to_group[source.transitions[grp[0]][a]] for a in range(n_act))
        for grp in groups
    )
    q_observations = tuple(
        source.project_observation(grp[0], fields_tuple) for grp in groups
    )
    reg_bits = max(1, (k - 1).bit_length())
    op_profile = "form.execute.compact.v1" if reg_bits <= 1 else "form.execute.general.v1"

    # Extract explicit separating action words between every distinct quotient group pair
    dist = _compute_distinguishability_witnesses(source, fields_tuple)
    sep_witnesses: dict[str, tuple[int, ...]] = {}
    for gi in range(k):
        for gj in range(gi + 1, k):
            rep_i = groups[gi][0]
            rep_j = groups[gj][0]
            pair = (rep_i, rep_j) if rep_i < rep_j else (rep_j, rep_i)
            if pair not in dist:
                raise HardwareSynthError(f"Internal error: groups ({gi}, {gj}) lack separating witness.")
            sep_witnesses[f"{gi}:{gj}"] = dist[pair]

    quotient = FormedMooreQuotient(
        source_fingerprint=source.fingerprint,
        intention_fields=fields_tuple,
        groups=tuple(groups),
        state_to_group=tuple(state_to_group),
        actions=source.actions,
        quotient_transitions=q_transitions,
        quotient_observations=q_observations,
        initial_group=state_to_group[source.initial_state],
        source_state_count=n,
        quotient_state_count=k,
        compression_ratio=n / k,
        register_bits=reg_bits,
        operator_profile=op_profile,
        separating_witnesses=sep_witnesses,
        source_anchor=source.source_anchor,
    )
    verify_moore_quotient(source, quotient)
    return quotient
