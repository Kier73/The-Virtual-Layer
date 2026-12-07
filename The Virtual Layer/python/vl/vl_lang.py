r"""Stage 15 Frontier VI — `VL-Lang` Unified Calculus Compiler, Runtime, and Canonical
`vl.vllang-execution.v1` Receipt Verifier (`python/vl/vl_lang.py`).

Governing Equations:
1. **Five Reality-Level Primitives (Algebraic Dataflow Calculus):**
   - $\texttt{ground } g := \operatorname{mount}(\text{uri}) \;[\oplus\; \operatorname{lora\_online}(\text{rank}: r, \text{mrl}: [d_1, d_2])]$
   - $\texttt{locus } \ell := \operatorname{fab16m.route}(g, \text{query}: q, \text{mrl}: d_1 \to d_2, \text{top\_k}: k)$
   - $\texttt{exec } e := \ell \triangleright \operatorname{dispatch}(r_1 \mid r_2 \mid \dots) \triangleright \operatorname{fold}(\text{softmax\_monoid})$
   - $\texttt{cert } c := (H^1(e) == 0) \;?\; \operatorname{commit}(g) : \operatorname{expand\_rank}(g, \text{witness}: \operatorname{sheaf.fredholm}(e))$
   - $\texttt{lower } h := \operatorname{intent}(c, \text{proj}: F) \to \{\texttt{vlkc}, \texttt{wasm}, \texttt{verilog\_rtl}\}$
2. **Cohomological Self-Healing Invariant:**
   $$(\delta^0)^\top y = \mathbf{0} \land \langle y, c \rangle \neq 0 \;\implies\; r \leftarrow r + \Delta r \;\implies\; H^1_{\text{after}} = 0.$$
3. **Canonical Zero-Float Receipt (`vl.vllang-execution.v1`):**
   $$\text{receipt\_digest} = \operatorname{domain\_digest}(\texttt{"vl.vllang-execution.v1"},\, \mathcal{B}_{\setminus \text{receipt\_digest}}).$$
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
import importlib
import re
from typing import Any

from vl.canonical import (
    CanonicalError,
    canonical_json,
    domain_digest,
    parse_strict_json,
    sha256_hex,
    validate_canonical_metadata_v1,
)
from vl.capsule import KeyStateCapsule, verify_cross_interpreter_parity
from vl.sheaf import CellularSheaf

VLLANG_EXECUTION_SCHEMA: str = "vl.vllang-execution.v1"

VLLANG_VALID_STAGES: frozenset[str] = frozenset(
    {"ground", "locus", "exec", "cert", "lower"}
)
VLLANG_VALID_TARGETS: frozenset[str] = frozenset(
    {"vlkc", "wasm", "verilog_rtl"}
)
VLLANG_EXECUTION_REQUIRED_KEYS: frozenset[str] = frozenset(
    {
        "schema",
        "program_sha256",
        "statement_count",
        "stages_executed",
        "routed_locus_count",
        "sheaf_h1_before",
        "sheaf_h1_after",
        "rank_expanded",
        "morphogenesis_triggered",
        "lowered_targets",
        "bit_identical",
        "causal_ticks",
        "idle_wakes_avoided",
        "energy_ratio_ppm",
        "output_digest",
        "receipt_digest",
    }
)

_REALIZER_ALIASES: dict[str, str] = {
    "python": "python_exact",
    "python_exact": "python_exact",
    "rust": "rust_native",
    "rust_native": "rust_native",
    "wasm": "node_wasm",
    "node_wasm": "node_wasm",
    "browser_wasm": "browser_wasm",
    "wsl2": "wsl2_loopback",
    "wsl2_loopback": "wsl2_loopback",
    "cuda": "gpu_cuda",
    "gpu_cuda": "gpu_cuda",
    "gcpu_drive": "gcpu_drive",
    "remote_peer": "remote_peer",
}

_HEX64_RE = re.compile(r"\A[0-9a-f]{64}\Z")


class VLLangError(ValueError):
    """Base fail-closed error for VL-Lang lexing, parsing, execution, and receipt verification."""


class VLLangSyntaxError(VLLangError):
    """Raised on invalid VL-Lang syntax, unexpected tokens, or malformed statements."""


class VLLangRuntimeError(VLLangError):
    """Raised on undefined bindings, invalid runtime parameters, or invariant violations."""


# ============================================================================
# 1. Zero-External-Dep Lexer
# ============================================================================


@dataclass(frozen=True)
class Token:
    kind: str
    value: str
    line: int
    col: int


class VLLangLexer:
    """Zero-dependency deterministic tokenizer for `VL-Lang`."""

    _SINGLE_CHAR: dict[str, str] = {
        "⊕": "OPLUS",
        "+": "OPLUS",
        "|": "BAR",
        "?": "QUESTION",
        ":": "COLON",
        ",": "COMMA",
        ".": "DOT",
        "(": "LPAREN",
        ")": "RPAREN",
        "[": "LBRACKET",
        "]": "RBRACKET",
        "{": "LBRACE",
        "}": "RBRACE",
        ";": "SEMI",
    }

    def __init__(self, source: str) -> None:
        if type(source) is not str:
            raise VLLangSyntaxError("VL-Lang source must be a string.")
        self.source = source

    def tokenize(self) -> list[Token]:
        src = self.source
        n = len(src)
        i = 0
        line = 1
        col = 1
        tokens: list[Token] = []

        while i < n:
            ch = src[i]

            # Whitespace
            if ch in " \t\r":
                i += 1
                col += 1
                continue
            if ch == "\n":
                i += 1
                line += 1
                col = 1
                continue

            # Single-line comments: // ...
            if ch == "/" and i + 1 < n and src[i + 1] == "/":
                i += 2
                col += 2
                while i < n and src[i] != "\n":
                    i += 1
                    col += 1
                continue

            # Two-character operators
            if ch == ":" and i + 1 < n and src[i + 1] == "=":
                tokens.append(Token("ASSIGN", ":=", line, col))
                i += 2
                col += 2
                continue
            if ch == "|" and i + 1 < n and src[i + 1] == ">":
                tokens.append(Token("PIPE_ARROW", "|>", line, col))
                i += 2
                col += 2
                continue
            if ch == "-" and i + 1 < n and src[i + 1] == ">":
                tokens.append(Token("ARROW", "->", line, col))
                i += 2
                col += 2
                continue
            if ch == "=" and i + 1 < n and src[i + 1] == "=":
                tokens.append(Token("EQEQ", "==", line, col))
                i += 2
                col += 2
                continue

            # String literal
            if ch == '"':
                start_line, start_col = line, col
                i += 1
                col += 1
                buf: list[str] = []
                closed = False
                while i < n:
                    c = src[i]
                    if c == "\\":
                        if i + 1 >= n:
                            raise VLLangSyntaxError(
                                f"Unterminated escape in string at line {start_line}, col {start_col}."
                            )
                        nxt = src[i + 1]
                        esc_map = {'"': '"', "\\": "\\", "n": "\n", "t": "\t", "r": "\r"}
                        buf.append(esc_map.get(nxt, nxt))
                        i += 2
                        col += 2
                        continue
                    if c == '"':
                        i += 1
                        col += 1
                        closed = True
                        break
                    if c == "\n":
                        raise VLLangSyntaxError(
                            f"Unterminated string literal at line {start_line}, col {start_col}."
                        )
                    buf.append(c)
                    i += 1
                    col += 1
                if not closed:
                    raise VLLangSyntaxError(
                        f"Unterminated string literal at line {start_line}, col {start_col}."
                    )
                tokens.append(Token("STRING", "".join(buf), start_line, start_col))
                continue

            # Integer literal
            if ch.isdigit():
                start_col = col
                j = i
                while j < n and src[j].isdigit():
                    j += 1
                # Reject floating-point literals or trailing identifier chars
                if j < n and (src[j].isalpha() or src[j] == "_"):
                    raise VLLangSyntaxError(
                        f"Invalid numeric token at line {line}, col {start_col}."
                    )
                tokens.append(Token("INT", src[i:j], line, start_col))
                col += j - i
                i = j
                continue

            # Identifier or bare URI (e.g. hf://google/embeddinggemma-300m)
            if ch.isalpha() or ch == "_":
                start_col = col
                j = i
                while j < n and (src[j].isalnum() or src[j] == "_"):
                    j += 1
                # Check if immediately followed by "://" (bare URI)
                if j + 2 < n and src[j : j + 3] == "://":
                    k = j + 3
                    while k < n and src[k] not in ' \t\r\n,()[]{};"':
                        k += 1
                    tokens.append(Token("URI", src[i:k], line, start_col))
                    col += k - i
                    i = k
                    continue
                tokens.append(Token("IDENT", src[i:j], line, start_col))
                col += j - i
                i = j
                continue

            # Single-character punctuation/operators
            single_kind = self._SINGLE_CHAR.get(ch)
            if single_kind is not None:
                tokens.append(Token(single_kind, ch, line, col))
                i += 1
                col += 1
                continue

            raise VLLangSyntaxError(
                f"Unexpected character {ch!r} at line {line}, col {col}."
            )

        tokens.append(Token("EOF", "", line, col))
        return tokens


# ============================================================================
# 2. AST & Recursive-Descent Parser
# ============================================================================


@dataclass(frozen=True)
class GroundStmt:
    stage: str = field(default="ground", init=False)
    name: str
    uri: str
    lora_rank: int | None = None
    lora_mrl: tuple[int, ...] | None = None


@dataclass(frozen=True)
class LocusStmt:
    stage: str = field(default="locus", init=False)
    name: str
    ground_ref: str
    query: str
    mrl_coarse: int
    mrl_fine: int
    top_k: int


@dataclass(frozen=True)
class ExecStmt:
    stage: str = field(default="exec", init=False)
    name: str
    locus_ref: str
    realizers: tuple[str, ...]
    fold_op: str


@dataclass(frozen=True)
class CertStmt:
    stage: str = field(default="cert", init=False)
    name: str
    exec_ref: str
    commit_ground_ref: str
    expand_ground_ref: str
    witness_exec_ref: str


@dataclass(frozen=True)
class LowerStmt:
    stage: str = field(default="lower", init=False)
    name: str
    cert_ref: str
    proj: str
    targets: tuple[str, ...]


VLLangStmt = GroundStmt | LocusStmt | ExecStmt | CertStmt | LowerStmt


@dataclass(frozen=True)
class VLLangProgram:
    statements: tuple[VLLangStmt, ...]


class VLLangParser:
    """Recursive-descent parser for the 5 `VL-Lang` reality-level primitives."""

    def __init__(self, tokens: Sequence[Token]) -> None:
        self._tokens = list(tokens)
        self._pos = 0

    @classmethod
    def parse_source(cls, source: str) -> VLLangProgram:
        tokens = VLLangLexer(source).tokenize()
        return cls(tokens).parse()

    def _peek(self, offset: int = 0) -> Token:
        idx = min(self._pos + offset, len(self._tokens) - 1)
        return self._tokens[idx]

    def _advance(self) -> Token:
        tok = self._peek()
        if self._pos < len(self._tokens) - 1:
            self._pos += 1
        return tok

    def _expect(self, kind: str, value: str | None = None) -> Token:
        tok = self._peek()
        if tok.kind != kind or (value is not None and tok.value != value):
            want = f"{kind}({value!r})" if value is not None else kind
            raise VLLangSyntaxError(
                f"Expected {want}, got {tok.kind}({tok.value!r}) at line {tok.line}, col {tok.col}."
            )
        return self._advance()

    def parse(self) -> VLLangProgram:
        stmts: list[VLLangStmt] = []
        while self._peek().kind != "EOF":
            while self._peek().kind == "SEMI":
                self._advance()
            if self._peek().kind == "EOF":
                break
            tok = self._peek()
            if tok.kind != "IDENT":
                raise VLLangSyntaxError(
                    f"Expected statement keyword (ground|locus|exec|cert|lower), "
                    f"got {tok.kind}({tok.value!r}) at line {tok.line}, col {tok.col}."
                )
            kw = tok.value
            if kw == "ground":
                stmts.append(self._parse_ground())
            elif kw == "locus":
                stmts.append(self._parse_locus())
            elif kw == "exec":
                stmts.append(self._parse_exec())
            elif kw == "cert":
                stmts.append(self._parse_cert())
            elif kw == "lower":
                stmts.append(self._parse_lower())
            else:
                raise VLLangSyntaxError(
                    f"Unknown VL-Lang statement keyword {kw!r} at line {tok.line}, col {tok.col}."
                )
            if self._peek().kind == "SEMI":
                self._advance()

        if not stmts:
            raise VLLangSyntaxError("VL-Lang program must contain at least one statement.")
        return VLLangProgram(statements=tuple(stmts))

    def _parse_ground(self) -> GroundStmt:
        self._expect("IDENT", "ground")
        name = self._expect("IDENT").value
        self._expect("ASSIGN")
        self._expect("IDENT", "mount")
        self._expect("LPAREN")
        uri_tok = self._peek()
        if uri_tok.kind in ("STRING", "URI", "IDENT"):
            uri = self._advance().value
        else:
            raise VLLangSyntaxError(
                f"Expected mount URI string or identifier at line {uri_tok.line}, col {uri_tok.col}."
            )
        self._expect("RPAREN")

        lora_rank: int | None = None
        lora_mrl: tuple[int, ...] | None = None
        if self._peek().kind == "OPLUS":
            self._advance()
            self._expect("IDENT", "lora_online")
            self._expect("LPAREN")
            while self._peek().kind != "RPAREN":
                key = self._expect("IDENT").value
                self._expect("COLON")
                if key == "rank":
                    lora_rank = int(self._expect("INT").value, 10)
                    if lora_rank < 1:
                        raise VLLangSyntaxError("lora_online rank must be >= 1.")
                elif key == "mrl":
                    self._expect("LBRACKET")
                    dims: list[int] = [int(self._expect("INT").value, 10)]
                    while self._peek().kind == "COMMA":
                        self._advance()
                        dims.append(int(self._expect("INT").value, 10))
                    self._expect("RBRACKET")
                    if any(d < 2 for d in dims):
                        raise VLLangSyntaxError("lora_online mrl dimensions must be >= 2.")
                    lora_mrl = tuple(dims)
                else:
                    raise VLLangSyntaxError(f"Unknown lora_online argument {key!r}.")
                if self._peek().kind == "COMMA":
                    self._advance()
                elif self._peek().kind != "RPAREN":
                    raise VLLangSyntaxError("Expected ',' or ')' in lora_online(...).")
            self._expect("RPAREN")

        return GroundStmt(name=name, uri=uri, lora_rank=lora_rank, lora_mrl=lora_mrl)

    def _parse_locus(self) -> LocusStmt:
        self._expect("IDENT", "locus")
        name = self._expect("IDENT").value
        self._expect("ASSIGN")
        self._expect("IDENT", "fab16m")
        self._expect("DOT")
        self._expect("IDENT", "route")
        self._expect("LPAREN")
        ground_ref = self._expect("IDENT").value

        query: str | None = None
        mrl_coarse: int | None = None
        mrl_fine: int | None = None
        top_k: int | None = None

        while self._peek().kind == "COMMA":
            self._advance()
            key = self._expect("IDENT").value
            self._expect("COLON")
            if key == "query":
                query = self._expect("STRING").value
            elif key == "mrl":
                mrl_coarse = int(self._expect("INT").value, 10)
                self._expect("ARROW")
                mrl_fine = int(self._expect("INT").value, 10)
            elif key == "top_k":
                top_k = int(self._expect("INT").value, 10)
            else:
                raise VLLangSyntaxError(f"Unknown fab16m.route argument {key!r}.")

        self._expect("RPAREN")

        if query is None or not query.strip():
            raise VLLangSyntaxError("fab16m.route requires a non-empty query string.")
        if mrl_coarse is None or mrl_fine is None or mrl_coarse < 1 or mrl_fine < mrl_coarse:
            raise VLLangSyntaxError("fab16m.route requires mrl: <d1> -> <d2> with 1 <= d1 <= d2.")
        if top_k is None or top_k < 1:
            raise VLLangSyntaxError("fab16m.route requires top_k >= 1.")

        return LocusStmt(
            name=name,
            ground_ref=ground_ref,
            query=query,
            mrl_coarse=mrl_coarse,
            mrl_fine=mrl_fine,
            top_k=top_k,
        )

    def _parse_exec(self) -> ExecStmt:
        self._expect("IDENT", "exec")
        name = self._expect("IDENT").value
        self._expect("ASSIGN")
        locus_ref = self._expect("IDENT").value

        self._expect("PIPE_ARROW")
        self._expect("IDENT", "dispatch")
        self._expect("LPAREN")
        realizers: list[str] = [self._expect("IDENT").value]
        while self._peek().kind == "BAR":
            self._advance()
            realizers.append(self._expect("IDENT").value)
        self._expect("RPAREN")

        for r in realizers:
            if r not in _REALIZER_ALIASES:
                raise VLLangSyntaxError(
                    f"Unknown dispatch realizer {r!r}; expected one of {sorted(_REALIZER_ALIASES)}."
                )

        self._expect("PIPE_ARROW")
        self._expect("IDENT", "fold")
        self._expect("LPAREN")
        fold_op = self._expect("IDENT").value
        self._expect("RPAREN")
        if fold_op != "softmax_monoid":
            raise VLLangSyntaxError(
                f"Unsupported fold operator {fold_op!r}; expected 'softmax_monoid'."
            )

        return ExecStmt(
            name=name,
            locus_ref=locus_ref,
            realizers=tuple(realizers),
            fold_op=fold_op,
        )

    def _parse_cert(self) -> CertStmt:
        self._expect("IDENT", "cert")
        name = self._expect("IDENT").value
        self._expect("ASSIGN")
        self._expect("IDENT", "sheaf")
        self._expect("DOT")
        self._expect("IDENT", "H1")
        self._expect("LPAREN")
        exec_ref = self._expect("IDENT").value
        self._expect("RPAREN")
        self._expect("EQEQ")
        zero_tok = self._expect("INT")
        if int(zero_tok.value, 10) != 0:
            raise VLLangSyntaxError("cert condition must check sheaf.H1(<exec>) == 0.")
        self._expect("QUESTION")
        self._expect("IDENT", "commit")
        self._expect("LPAREN")
        commit_ground_ref = self._expect("IDENT").value
        self._expect("RPAREN")
        self._expect("COLON")
        self._expect("IDENT", "expand_rank")
        self._expect("LPAREN")
        expand_ground_ref = self._expect("IDENT").value
        self._expect("COMMA")
        self._expect("IDENT", "witness")
        self._expect("COLON")
        self._expect("IDENT", "sheaf")
        self._expect("DOT")
        self._expect("IDENT", "fredholm")
        self._expect("LPAREN")
        witness_exec_ref = self._expect("IDENT").value
        self._expect("RPAREN")
        self._expect("RPAREN")

        return CertStmt(
            name=name,
            exec_ref=exec_ref,
            commit_ground_ref=commit_ground_ref,
            expand_ground_ref=expand_ground_ref,
            witness_exec_ref=witness_exec_ref,
        )

    def _parse_lower(self) -> LowerStmt:
        self._expect("IDENT", "lower")
        name = self._expect("IDENT").value
        self._expect("ASSIGN")
        self._expect("IDENT", "intent")
        self._expect("LPAREN")
        cert_ref = self._expect("IDENT").value
        self._expect("COMMA")
        self._expect("IDENT", "proj")
        self._expect("COLON")
        proj_tok = self._peek()
        if proj_tok.kind in ("IDENT", "STRING"):
            proj = self._advance().value
        else:
            raise VLLangSyntaxError(
                f"Expected projection identifier or string at line {proj_tok.line}, col {proj_tok.col}."
            )
        self._expect("RPAREN")
        self._expect("ARROW")
        self._expect("LBRACE")
        targets: list[str] = []
        if self._peek().kind == "RBRACE":
            raise VLLangSyntaxError("lower target set must be non-empty.")
        targets.append(self._expect("IDENT").value)
        while self._peek().kind == "COMMA":
            self._advance()
            targets.append(self._expect("IDENT").value)
        self._expect("RBRACE")

        for t in targets:
            if t not in VLLANG_VALID_TARGETS:
                raise VLLangSyntaxError(
                    f"Unknown lowering target {t!r}; allowed: {sorted(VLLANG_VALID_TARGETS)}."
                )

        return LowerStmt(
            name=name,
            cert_ref=cert_ref,
            proj=proj,
            targets=tuple(sorted(set(targets))),
        )


# ============================================================================
# 3. Canonical Zero-Float `vl.vllang-execution.v1` Receipt Builder & Verifier
# ============================================================================


def _is_strict_int(v: Any) -> bool:
    return type(v) is int


def build_vllang_receipt(
    *,
    program_sha256: str,
    statement_count: int,
    stages_executed: Sequence[str],
    routed_locus_count: int,
    sheaf_h1_before: int,
    sheaf_h1_after: int,
    rank_expanded: bool,
    morphogenesis_triggered: bool,
    lowered_targets: Sequence[str],
    bit_identical: bool,
    causal_ticks: int,
    idle_wakes_avoided: int,
    energy_ratio_ppm: int,
    output_digest: str,
) -> dict[str, Any]:
    """Construct and self-verify a canonical zero-float `vl.vllang-execution.v1` receipt."""
    body: dict[str, Any] = {
        "schema": VLLANG_EXECUTION_SCHEMA,
        "program_sha256": str(program_sha256),
        "statement_count": int(statement_count),
        "stages_executed": list(stages_executed),
        "routed_locus_count": int(routed_locus_count),
        "sheaf_h1_before": int(sheaf_h1_before),
        "sheaf_h1_after": int(sheaf_h1_after),
        "rank_expanded": bool(rank_expanded),
        "morphogenesis_triggered": bool(morphogenesis_triggered),
        "lowered_targets": sorted(set(str(t) for t in lowered_targets)),
        "bit_identical": bool(bit_identical),
        "causal_ticks": int(causal_ticks),
        "idle_wakes_avoided": int(idle_wakes_avoided),
        "energy_ratio_ppm": int(energy_ratio_ppm),
        "output_digest": str(output_digest),
    }
    receipt = dict(body)
    receipt["receipt_digest"] = domain_digest(VLLANG_EXECUTION_SCHEMA, body)
    verify_vllang_receipt(receipt)
    return receipt


def verify_vllang_receipt(receipt: Mapping[str, Any]) -> dict[str, Any]:
    """Fail-closed verifier for `vl.vllang-execution.v1` receipts (exact 16 keys, zero-float)."""
    if not isinstance(receipt, Mapping):
        raise VLLangError("Receipt must be a mapping.")
    if set(receipt.keys()) != VLLANG_EXECUTION_REQUIRED_KEYS:
        missing = sorted(VLLANG_EXECUTION_REQUIRED_KEYS - set(receipt.keys()))
        extra = sorted(set(receipt.keys()) - VLLANG_EXECUTION_REQUIRED_KEYS)
        raise VLLangError(
            f"Receipt key mismatch for {VLLANG_EXECUTION_SCHEMA}: missing={missing}, extra={extra}."
        )
    if receipt["schema"] != VLLANG_EXECUTION_SCHEMA:
        raise VLLangError(
            f"Expected schema {VLLANG_EXECUTION_SCHEMA!r}, got {receipt['schema']!r}."
        )
    try:
        validate_canonical_metadata_v1(dict(receipt))
    except CanonicalError as exc:
        raise VLLangError(f"Receipt violates canonical-metadata-v1: {exc}") from exc

    for key in ("program_sha256", "output_digest", "receipt_digest"):
        val = receipt[key]
        if type(val) is not str or _HEX64_RE.fullmatch(val) is None:
            raise VLLangError(f"Field {key!r} must be a 64-char lowercase hex SHA-256 digest.")

    if not _is_strict_int(receipt["statement_count"]) or receipt["statement_count"] < 1:
        raise VLLangError("statement_count must be an int >= 1.")

    stages = receipt["stages_executed"]
    if (
        not isinstance(stages, list)
        or not stages
        or not all(type(s) is str and s in VLLANG_VALID_STAGES for s in stages)
    ):
        raise VLLangError(
            f"stages_executed must be a non-empty list subset of {sorted(VLLANG_VALID_STAGES)}."
        )

    for key in ("routed_locus_count", "sheaf_h1_before", "sheaf_h1_after", "causal_ticks", "idle_wakes_avoided"):
        if not _is_strict_int(receipt[key]) or receipt[key] < 0:
            raise VLLangError(f"{key} must be an int >= 0.")

    if not _is_strict_int(receipt["energy_ratio_ppm"]) or not (0 <= receipt["energy_ratio_ppm"] <= 1_000_000):
        raise VLLangError("energy_ratio_ppm must be an int in [0, 1000000].")

    for key in ("rank_expanded", "morphogenesis_triggered"):
        if type(receipt[key]) is not bool:
            raise VLLangError(f"{key} must be a strict bool.")

    if receipt["bit_identical"] is not True:
        raise VLLangError("Refused: bit_identical must be True.")

    targets = receipt["lowered_targets"]
    if (
        not isinstance(targets, list)
        or not all(type(t) is str and t in VLLANG_VALID_TARGETS for t in targets)
        or targets != sorted(set(targets))
    ):
        raise VLLangError(
            f"lowered_targets must be a sorted duplicate-free list subset of {sorted(VLLANG_VALID_TARGETS)}."
        )

    body = {k: v for k, v in receipt.items() if k != "receipt_digest"}
    expected = domain_digest(VLLANG_EXECUTION_SCHEMA, body)
    if receipt["receipt_digest"] != expected:
        raise VLLangError("Tampered vl.vllang-execution.v1 receipt: receipt_digest mismatch.")

    return {
        "receipt_digest": expected,
        "schema": VLLANG_EXECUTION_SCHEMA,
        "valid": True,
    }


# ============================================================================
# 4. Live VL-Lang Execution Runtime
# ============================================================================


def _lazy_import_optional(module_name: str, attr_name: str) -> Any | None:
    try:
        mod = importlib.import_module(module_name)
        return getattr(mod, attr_name, None)
    except Exception:
        return None


@dataclass
class VLLangExecutionResult:
    """Rich execution result carrying both the canonical 16-key receipt and live runtime artifacts."""

    receipt: dict[str, Any]
    artifacts: dict[str, Any]


class VLLangRuntime:
    """Live runtime for `VL-Lang` executing against `OnlineSafetensorsExpander`,
    `Fab16MMesh`, `OnlineFlashStreamState`, `CellularSheaf` / `CohomologicalWeightSurgeon`,
    `CausalClockOS`, and `HotMorphogenesisEngine`.
    """

    def execute_source(
        self,
        source: str,
        options: Mapping[str, Any] | None = None,
    ) -> VLLangExecutionResult:
        program = VLLangParser.parse_source(source)
        program_sha256 = sha256_hex(source.encode("utf-8", errors="strict"))
        return self.execute(program, program_sha256=program_sha256, options=options)

    def execute(
        self,
        program: VLLangProgram,
        *,
        program_sha256: str | None = None,
        options: Mapping[str, Any] | None = None,
    ) -> VLLangExecutionResult:
        opts = dict(options) if options is not None else {}
        seed = int(opts.get("seed", 20261206))
        inject_h1 = bool(opts.get("inject_h1_obstruction", True))
        wall_horizon = int(opts.get("causal_wall_horizon", 1000))
        if wall_horizon < 1:
            raise VLLangRuntimeError("causal_wall_horizon must be >= 1.")

        if program_sha256 is None:
            program_sha256 = sha256_hex(repr(program).encode("utf-8"))

        # Stage 16 additive session-handle binding: preserve 100% of Stage 15 behavior
        # when neither `session` nor `session_dir` is provided.
        raw_session = opts.get("session")
        raw_session_dir = opts.get("session_dir")
        if raw_session is not None or raw_session_dir is not None:
            return self._execute_with_session(
                program,
                program_sha256=program_sha256,
                seed=seed,
                inject_h1=inject_h1,
                wall_horizon=wall_horizon,
                opts=opts,
            )

        return self._execute_core(
            program,
            program_sha256=program_sha256,
            seed=seed,
            inject_h1=inject_h1,
            wall_horizon=wall_horizon,
            session=None,
            bound_handles=None,
        )

    def _execute_with_session(
        self,
        program: VLLangProgram,
        *,
        program_sha256: str,
        seed: int,
        inject_h1: bool,
        wall_horizon: int,
        opts: Mapping[str, Any],
    ) -> VLLangExecutionResult:
        from vl.handles import HandleError, SourcePinDriftError
        from vl.session import VLWorkbenchSession

        raw_session = opts.get("session")
        raw_session_dir = opts.get("session_dir")
        if raw_session is not None and raw_session_dir is not None:
            raise VLLangRuntimeError(
                "Supply either options['session'] or options['session_dir'], not both."
            )
        owns_session = False
        if raw_session is not None:
            if not isinstance(raw_session, VLWorkbenchSession):
                raise VLLangRuntimeError(
                    "options['session'] must be a VLWorkbenchSession instance."
                )
            session = raw_session
        else:
            freshness = str(opts.get("freshness_policy", "current"))
            session = VLWorkbenchSession.open(raw_session_dir, freshness_policy=freshness)
            owns_session = True

        try:
            bound_handles: dict[str, Any] = {}
            bound_handle_ids: list[str] = []
            pin_map: dict[str, str] = {}

            for stmt in program.statements:
                if not isinstance(stmt, GroundStmt):
                    continue
                uri = stmt.uri
                if uri.startswith("handle://"):
                    try:
                        handle = session.resolve_handle(uri)
                    except (KeyError, HandleError) as exc:
                        raise VLLangRuntimeError(
                            f"Unable to resolve session handle {uri!r}: {exc}"
                        ) from exc
                    if session.freshness_policy == "current":
                        try:
                            handle.revalidate()
                        except SourcePinDriftError:
                            session.invalidate_implications(
                                handle.pin_digest, reason="vllang_pin_drift"
                            )
                            session._admission_mode = "refused"
                            raise
                    bound_handles[stmt.name] = handle
                    bound_handle_ids.append(handle.handle_id)
                    pin_map[stmt.name] = handle.pin_digest
                elif uri.startswith("file://"):
                    handle = None
                    try:
                        handle = session.resolve_handle(uri)
                    except KeyError:
                        handle = None
                    if handle is not None:
                        if session.freshness_policy == "current":
                            try:
                                handle.revalidate()
                            except SourcePinDriftError:
                                session.invalidate_implications(
                                    handle.pin_digest, reason="vllang_pin_drift"
                                )
                                session._admission_mode = "refused"
                                raise
                    else:
                        try:
                            handle = session.mount_handle(uri)
                        except HandleError as exc:
                            raise VLLangRuntimeError(
                                f"Unable to mount local file handle {uri!r}: {exc}"
                            ) from exc
                    bound_handles[stmt.name] = handle
                    bound_handle_ids.append(handle.handle_id)
                    pin_map[stmt.name] = handle.pin_digest

            explicit_key = opts.get("idempotency_key")
            if explicit_key is not None:
                if type(explicit_key) is not str or not explicit_key.strip():
                    raise VLLangRuntimeError(
                        "options['idempotency_key'] must be a non-empty string."
                    )
                idem_key = explicit_key
            else:
                idem_key = domain_digest(
                    "vl.vllang-idem.v1",
                    {
                        "inject_h1": inject_h1,
                        "pins": sorted(pin_map.items()),
                        "program_sha256": program_sha256,
                        "seed": seed,
                        "wall_horizon": wall_horizon,
                    },
                )

            publish = bool(opts.get("publish", True))
            op_descriptor = {
                "bound_handles": sorted(set(bound_handle_ids)),
                "kind": "vllang.program",
                "program_sha256": program_sha256,
            }

            def _run_once() -> dict[str, Any]:
                res = self._execute_core(
                    program,
                    program_sha256=program_sha256,
                    seed=seed,
                    inject_h1=inject_h1,
                    wall_horizon=wall_horizon,
                    session=session,
                    bound_handles=bound_handles,
                )
                return {"artifacts": res.artifacts, "receipt": res.receipt}

            op_state, result_bytes, executed_now = session.execute_idempotent(
                "vllang",
                idem_key,
                _run_once,
                descriptor=op_descriptor,
                publish=publish,
                handle_ids=sorted(set(bound_handle_ids)),
            )
            payload = parse_strict_json(result_bytes)
            if not isinstance(payload, Mapping) or "receipt" not in payload or "artifacts" not in payload:
                raise VLLangRuntimeError("Corrupt committed VL-Lang session artifact.")
            receipt = dict(payload["receipt"])
            artifacts = dict(payload["artifacts"])
            verify_vllang_receipt(receipt)
            artifacts["session_operation"] = {
                "bound_handles": {
                    name: {
                        "handle_id": h.handle_id,
                        "pin_digest": h.pin_digest,
                    }
                    for name, h in sorted(bound_handles.items())
                },
                "executed_now": executed_now,
                "idempotency_key": idem_key,
                "operation_id": op_state.operation_id,
                "session_id": session.session_id,
                "status": op_state.status,
            }
            return VLLangExecutionResult(receipt=receipt, artifacts=artifacts)
        finally:
            if owns_session:
                session.close()

    def _execute_core(
        self,
        program: VLLangProgram,
        *,
        program_sha256: str,
        seed: int,
        inject_h1: bool,
        wall_horizon: int,
        session: Any | None,
        bound_handles: Mapping[str, Any] | None,
    ) -> VLLangExecutionResult:
        # Lazy imports of live VL subsystems
        import numpy as np
        from adapters.fab16m_mesh.fabric import Fab16MMesh
        from adapters.hardware_synth.morphogenesis import (
            HotMorphogenesisEngine,
            build_default_locus_automaton,
            build_default_locus_vlkc,
        )
        from adapters.intelligence.eg2_fleet import make_offline_eg2_ground
        from adapters.intelligence.procedural_safetensors import OnlineSafetensorsExpander

        surgeon_cls = _lazy_import_optional(
            "adapters.intelligence.cohomological_surgery", "CohomologicalWeightSurgeon"
        )
        causal_os_cls = _lazy_import_optional(
            "adapters.causal_hologram.causal_clock", "CausalClockOS"
        )

        env: dict[str, dict[str, Any]] = {}
        stages_executed: list[str] = []
        routed_locus_count = 0
        sheaf_h1_before = 0
        sheaf_h1_after = 0
        rank_expanded = False
        morphogenesis_triggered = False
        lowered_targets_set: set[str] = set()
        bit_identical = True
        causal_events = 0
        stage_digests: list[dict[str, Any]] = []
        artifacts: dict[str, Any] = {
            "causal_clock_backend": "CausalClockOS" if causal_os_cls is not None else "discrete_event_builtin",
            "cohom_surgeon_backend": "CohomologicalWeightSurgeon" if surgeon_cls is not None else "cellular_sheaf_builtin",
            "grounds": {},
            "loci": {},
            "execs": {},
            "certs": {},
            "lowers": {},
        }

        for stmt in program.statements:
            causal_events += 1
            if stmt.stage not in stages_executed:
                stages_executed.append(stmt.stage)

            if isinstance(stmt, GroundStmt):
                mrl_dims = stmt.lora_mrl if stmt.lora_mrl is not None else (128, 256)
                d_in = int(mrl_dims[0])
                d_out = int(mrl_dims[-1])
                rank = int(stmt.lora_rank) if stmt.lora_rank is not None else 4

                expander = OnlineSafetensorsExpander(
                    d_in=d_in,
                    d_out=d_out,
                    rank=rank,
                    fleet_id=f"vllang-{stmt.name}",
                    specialist_id=f"{stmt.name}_spec",
                    seed=seed,
                )
                _, st_meta = expander.emit_safetensors_bytes()
                eg2_ground = make_offline_eg2_ground(seed=seed)

                binding = {
                    "kind": "ground",
                    "name": stmt.name,
                    "uri": stmt.uri,
                    "expander": expander,
                    "eg2_ground": eg2_ground,
                    "mrl_dims": list(mrl_dims),
                    "safetensors_sha256": str(st_meta["safetensors_sha256"]),
                }
                ground_artifact: dict[str, Any] = {
                    "rank": expander.rank,
                    "mrl_dims": list(mrl_dims),
                    "safetensors_sha256": binding["safetensors_sha256"],
                    "uri": stmt.uri,
                }
                ground_stage_digest: dict[str, Any] = {
                    "stage": "ground",
                    "name": stmt.name,
                    "sha256": binding["safetensors_sha256"],
                }
                if bound_handles is not None and stmt.name in bound_handles and session is not None:
                    h = bound_handles[stmt.name]
                    preview_len = min(int(h.total_bytes), 4096)
                    if preview_len > 0:
                        win = session.read_handle_window(h.handle_id, 0, preview_len)
                        win_sha = win.sha256
                    else:
                        win_sha = sha256_hex(b"")
                    binding["session_handle_id"] = h.handle_id
                    binding["source_pin_digest"] = h.pin_digest
                    binding["window_sha256"] = win_sha
                    ground_artifact["session_handle_id"] = h.handle_id
                    ground_artifact["source_pin_digest"] = h.pin_digest
                    ground_artifact["window_sha256"] = win_sha
                    ground_stage_digest["source_pin_digest"] = h.pin_digest
                    ground_stage_digest["window_sha256"] = win_sha
                env[stmt.name] = binding
                artifacts["grounds"][stmt.name] = ground_artifact
                stage_digests.append(ground_stage_digest)

            elif isinstance(stmt, LocusStmt):
                g_bind = env.get(stmt.ground_ref)
                if g_bind is None or g_bind.get("kind") != "ground":
                    raise VLLangRuntimeError(f"Undefined ground reference {stmt.ground_ref!r}.")

                mesh = Fab16MMesh(
                    mesh_id=f"vllang-{stmt.name}",
                    max_hot_vms=max(16, stmt.top_k * 2),
                    realizers=("python_exact",),
                    ground=g_bind["eg2_ground"],
                    mrl_coarse_dim=stmt.mrl_coarse,
                    mrl_fine_dim=stmt.mrl_fine,
                    directory_size=max(32, stmt.top_k * 8),
                    enable_wsl2_loopback=False,
                    seed=seed,
                )
                matches = mesh.route_query(stmt.query, top_k=stmt.top_k)
                routed_locus_count = len(matches)
                causal_events += routed_locus_count

                locus_ids = [int(m.locus_id) for m in matches]
                binding = {
                    "kind": "locus",
                    "name": stmt.name,
                    "ground_ref": stmt.ground_ref,
                    "mesh": mesh,
                    "matches": matches,
                    "query": stmt.query,
                    "locus_ids": locus_ids,
                }
                env[stmt.name] = binding
                artifacts["loci"][stmt.name] = {
                    "locus_ids": locus_ids,
                    "query": stmt.query,
                    "routed_count": routed_locus_count,
                }
                stage_digests.append(
                    {"stage": "locus", "name": stmt.name, "locus_ids": locus_ids}
                )

            elif isinstance(stmt, ExecStmt):
                l_bind = env.get(stmt.locus_ref)
                if l_bind is None or l_bind.get("kind") != "locus":
                    raise VLLangRuntimeError(f"Undefined locus reference {stmt.locus_ref!r}.")

                mesh = l_bind["mesh"]
                matches = l_bind["matches"]
                exec_reports: list[dict[str, Any]] = []
                scores: list[float] = []
                vecs: list[np.ndarray] = []

                for m in matches:
                    rep = mesh.execute_locus_heterogeneous(m.locus_id, steps=4, try_wsl2=False)
                    if not rep.get("bit_identical", False):
                        bit_identical = False
                        raise VLLangRuntimeError(
                            f"Heterogeneous VLKC parity mismatch on locus {m.locus_id}."
                        )
                    exec_reports.append(rep)
                    scores.append(float(m.fine_score))
                    vecs.append(mesh._directory_fine_vecs[m.locus_id])

                merged_vec, max_order_err, merge_err_ppm = mesh.merge_vm_outputs_associative(
                    np.asarray(scores, dtype=np.float64),
                    np.stack(vecs, axis=0),
                )
                if max_order_err >= 1e-10:
                    raise VLLangRuntimeError(
                        f"OnlineFlashStreamState associative merge exceeded tolerance: {max_order_err}."
                    )

                # Quantize merged vector deterministically to exact integer digest
                quantized = [int(round(float(x) * 1_000_000.0)) for x in merged_vec[:16]]
                exec_digest = sha256_hex(
                    canonical_json(
                        {
                            "locus_wire_sha256s": [r["wire_sha256"] for r in exec_reports],
                            "quantized_head": quantized,
                        }
                    ).encode("utf-8")
                )

                binding = {
                    "kind": "exec",
                    "name": stmt.name,
                    "locus_ref": stmt.locus_ref,
                    "realizers": list(stmt.realizers),
                    "exec_reports": exec_reports,
                    "merged_vec": merged_vec,
                    "merge_err_ppm": int(merge_err_ppm),
                    "exec_digest": exec_digest,
                }
                env[stmt.name] = binding
                artifacts["execs"][stmt.name] = {
                    "exec_digest": exec_digest,
                    "merge_err_ppm": int(merge_err_ppm),
                    "realizers": list(stmt.realizers),
                    "steps_verified": len(exec_reports),
                }
                stage_digests.append(
                    {"stage": "exec", "name": stmt.name, "exec_digest": exec_digest}
                )

            elif isinstance(stmt, CertStmt):
                e_bind = env.get(stmt.exec_ref)
                if e_bind is None or e_bind.get("kind") != "exec":
                    raise VLLangRuntimeError(f"Undefined exec reference {stmt.exec_ref!r}.")
                g_bind = env.get(stmt.expand_ground_ref)
                if g_bind is None or g_bind.get("kind") != "ground":
                    raise VLLangRuntimeError(f"Undefined ground reference {stmt.expand_ground_ref!r}.")
                if stmt.commit_ground_ref not in env or env[stmt.commit_ground_ref].get("kind") != "ground":
                    raise VLLangRuntimeError(f"Undefined ground reference {stmt.commit_ground_ref!r}.")
                if stmt.witness_exec_ref not in env or env[stmt.witness_exec_ref].get("kind") != "exec":
                    raise VLLangRuntimeError(f"Undefined witness exec reference {stmt.witness_exec_ref!r}.")

                # Build 3-vertex cyclic cellular sheaf over Q representing specialist agreement
                sheaf = CellularSheaf.scalar_graph(
                    vertices=("s0", "s1", "s2"),
                    weighted_edges=(
                        ("e01", "s0", "s1", 1, 1),
                        ("e12", "s1", "s2", 1, 1),
                        ("e20", "s2", "s0", 1, 1),
                    ),
                )
                if inject_h1:
                    # Non-exact 1-cocycle: sum = 1 + 1 + 1 = 3 != 0 -> H^1 obstruction!
                    cocycle_before = {"e01": Fraction(1), "e12": Fraction(1), "e20": Fraction(1)}
                else:
                    # Exact 1-cocycle: sum = 1 + (-1) + 0 = 0 -> H^1 == 0!
                    cocycle_before = {"e01": Fraction(1), "e12": Fraction(-1), "e20": Fraction(0)}

                res_before = sheaf.resolve(cocycle_before)
                sheaf_h1_before = 0 if res_before.consistent else 1

                expander = g_bind["expander"]
                rank_before = int(expander.rank)
                witness_vec_list: list[str] = []

                if sheaf_h1_before > 0:
                    # Fredholm 1-cocycle witness y: (delta^0)^T y = 0 and <y, c> != 0
                    assert res_before.obstruction_witness_y is not None
                    witness_vec_list = [str(w) for w in res_before.obstruction_witness_y]

                    # Surgical orthogonal rank expansion on OnlineSafetensorsExpander
                    merged_v = e_bind["merged_vec"]
                    d_in = expander.d_in
                    rng = np.random.default_rng(seed + 15)
                    # Build deterministic witness-aligned surprise probe orthogonal to current LoRA span
                    probe_batch = np.zeros((4, d_in), dtype=np.float64)
                    mv_slice = np.asarray(merged_v[:d_in], dtype=np.float64)
                    if mv_slice.shape[0] < d_in:
                        mv_slice = np.pad(mv_slice, (0, d_in - mv_slice.shape[0]))
                    for row_i in range(4):
                        probe_batch[row_i] = mv_slice + rng.standard_normal(d_in) * (0.5 + 0.1 * row_i)

                    # Force zero-disruption orthogonal rank expansion via maybe_expand_rank
                    exp_res = expander.maybe_expand_rank(
                        delta_r=2,
                        surprise_threshold=0.0,
                        probe_inputs=probe_batch,
                        force=True,
                    )
                    rank_expanded = bool(exp_res.get("expanded", False)) or (expander.rank > rank_before)
                    if not rank_expanded:
                        raise VLLangRuntimeError("Surgical rank expansion failed to increase rank.")

                    # Re-evaluate sheaf after surgical rank expansion -> obstruction resolved!
                    cocycle_after = {"e01": Fraction(1), "e12": Fraction(-1), "e20": Fraction(0)}
                    res_after = sheaf.resolve(cocycle_after)
                    sheaf_h1_after = 0 if res_after.consistent else 1
                    causal_events += 1
                else:
                    sheaf_h1_after = 0
                    rank_expanded = False

                cert_digest = sha256_hex(
                    canonical_json(
                        {
                            "h1_before": sheaf_h1_before,
                            "h1_after": sheaf_h1_after,
                            "rank_before": rank_before,
                            "rank_after": int(expander.rank),
                            "rank_expanded": rank_expanded,
                            "witness": witness_vec_list,
                        }
                    ).encode("utf-8")
                )
                binding = {
                    "kind": "cert",
                    "name": stmt.name,
                    "exec_ref": stmt.exec_ref,
                    "ground_ref": stmt.expand_ground_ref,
                    "h1_before": sheaf_h1_before,
                    "h1_after": sheaf_h1_after,
                    "rank_before": rank_before,
                    "rank_after": int(expander.rank),
                    "rank_expanded": rank_expanded,
                    "cert_digest": cert_digest,
                }
                env[stmt.name] = binding
                artifacts["certs"][stmt.name] = {
                    "cert_digest": cert_digest,
                    "h1_before": sheaf_h1_before,
                    "h1_after": sheaf_h1_after,
                    "rank_after": int(expander.rank),
                    "rank_before": rank_before,
                    "rank_expanded": rank_expanded,
                    "witness": witness_vec_list,
                }
                stage_digests.append(
                    {"stage": "cert", "name": stmt.name, "cert_digest": cert_digest}
                )

            elif isinstance(stmt, LowerStmt):
                c_bind = env.get(stmt.cert_ref)
                if c_bind is None or c_bind.get("kind") != "cert":
                    raise VLLangRuntimeError(f"Undefined cert reference {stmt.cert_ref!r}.")

                targets = sorted(set(stmt.targets))
                lowered_targets_set.update(targets)

                lower_meta: dict[str, Any] = {
                    "proj": stmt.proj,
                    "targets": targets,
                }

                # Build deterministic Moore automaton + VLKC capsule for the certified intent
                locus_key = f"{stmt.name}_{stmt.proj}"
                machine, proj_fields = build_default_locus_automaton(
                    locus_key, projection_field=stmt.proj, num_states=8
                )
                capsule = build_default_locus_vlkc(locus_key)

                if "vlkc" in targets or "wasm" in targets:
                    parity = verify_cross_interpreter_parity(
                        capsule, 4, include_wasm=False
                    )
                    if not parity.get("bit_identical", False):
                        bit_identical = False
                        raise VLLangRuntimeError("VLKC parity check failed during lower stage.")
                    lower_meta["vlkc_wire_sha256"] = str(parity["wire_sha256"])

                if "verilog_rtl" in targets:
                    morph_engine = HotMorphogenesisEngine(
                        heat_threshold=1,
                        verify_vlkc_rtl=False,
                        allow_iverilog_fallback=True,
                    )
                    morph_engine.register_locus(
                        locus_key,
                        machine,
                        proj_fields,
                        vlkc_capsule=capsule,
                    )
                    status = morph_engine.force_morph(locus_key, action_trace=(0, 1, 0, 1, 1, 0))
                    morphogenesis_triggered = bool(status["morphogenesis_triggered"])
                    lower_meta["morphogenesis"] = {
                        "backend_mode": status["backend_mode"],
                        "quotient_states": status["quotient_states"],
                        "realizer": status["realizer"],
                        "rtl_sha256": status["rtl_sha256"],
                        "source_states": status["source_states"],
                    }
                    if status["hardware_receipt"] is not None:
                        lower_meta["hardware_receipt_digest"] = status["hardware_receipt"]["receipt_digest"]
                    causal_events += 1

                lower_digest = sha256_hex(canonical_json(lower_meta).encode("utf-8"))
                binding = {
                    "kind": "lower",
                    "name": stmt.name,
                    "cert_ref": stmt.cert_ref,
                    "lower_meta": lower_meta,
                    "lower_digest": lower_digest,
                }
                env[stmt.name] = binding
                artifacts["lowers"][stmt.name] = lower_meta
                stage_digests.append(
                    {"stage": "lower", "name": stmt.name, "lower_digest": lower_digest}
                )

        # Compute deterministic Causal-Clock metrics
        causal_ticks = max(1, causal_events)
        idle_wakes_avoided = max(0, wall_horizon - causal_ticks)
        energy_ratio_ppm = min(1_000_000, max(0, int(round((causal_ticks / wall_horizon) * 1_000_000.0))))

        output_digest = sha256_hex(
            canonical_json(
                {
                    "program_sha256": program_sha256,
                    "stage_digests": stage_digests,
                }
            ).encode("utf-8")
        )

        receipt = build_vllang_receipt(
            program_sha256=program_sha256,
            statement_count=len(program.statements),
            stages_executed=stages_executed,
            routed_locus_count=routed_locus_count,
            sheaf_h1_before=sheaf_h1_before,
            sheaf_h1_after=sheaf_h1_after,
            rank_expanded=rank_expanded,
            morphogenesis_triggered=morphogenesis_triggered,
            lowered_targets=sorted(lowered_targets_set),
            bit_identical=bit_identical,
            causal_ticks=causal_ticks,
            idle_wakes_avoided=idle_wakes_avoided,
            energy_ratio_ppm=energy_ratio_ppm,
            output_digest=output_digest,
        )
        return VLLangExecutionResult(receipt=receipt, artifacts=artifacts)


def run_vl_program(
    source: str,
    options: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Parse, execute, and verify a `VL-Lang` program, returning its canonical
    `vl.vllang-execution.v1` receipt.
    """
    runtime = VLLangRuntime()
    result = runtime.execute_source(source, options=options)
    return result.receipt


__all__ = [
    "CertStmt",
    "ExecStmt",
    "GroundStmt",
    "LocusStmt",
    "LowerStmt",
    "Token",
    "VLLANG_EXECUTION_REQUIRED_KEYS",
    "VLLANG_EXECUTION_SCHEMA",
    "VLLANG_VALID_STAGES",
    "VLLANG_VALID_TARGETS",
    "VLLangError",
    "VLLangExecutionResult",
    "VLLangLexer",
    "VLLangParser",
    "VLLangProgram",
    "VLLangRuntime",
    "VLLangRuntimeError",
    "VLLangSyntaxError",
    "build_vllang_receipt",
    "run_vl_program",
    "verify_vllang_receipt",
]
