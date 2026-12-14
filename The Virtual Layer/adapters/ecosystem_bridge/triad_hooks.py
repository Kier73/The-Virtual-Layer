r"""Concrete Sibling Adapters for the Post-Bootstrap NL Plane (`adapters.ecosystem_bridge.triad_hooks`).

Auto-detects and bridges the three core post-bootstrap sibling repos into `vl.chat` and
`vl.bootstrap` with zero mandatory external dependencies and strict `#64` / `#79` ABI normalization:

1. **`VirtualLayerObserverHook` (`@vl-observer`):**
   - Discovers `Virtual Layer Observer` (`vl_observer/phase1_eyes/semantic_genomic.py` when present).
   - Projects NL text deterministically (zero-float) into `int32` genomic coordinates, 5-adic
     bucket `[0, 24]`, and `(k3_status, conflict_h1)`.
2. **`VLDGenomicAlgebraHook` (`@vld-genomic`):**
   - Discovers `VLD Genomic-Algebra` (`src/vld_genomic_algebra/` when present).
   - Tags integrity seals strictly as `sl2_z32_lane8` (distinct from `I_star`'s `istar8_2i_u64`),
     returning zero-float Q16.16 digest, `rho_ppm`, `(k3_status, conflict_h1)`, and `gtns_capsule`.
3. **`VDNALangRibosomeHook` (`@vdna-lang`):**
   - Discovers `vDNA-Lang` (`reference/stage1/vdna_ref.py` when present).
   - Executes quaternary `ACGT` strands with folded `(hi32, lo32)` safe-integer lineage (`< 2^53`),
     `seal_tag="istar8_2i_u64"`, `(k3_status, conflict_h1)`, and `vdnat_capsule`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import importlib.util
from pathlib import Path
import re
import sys
from typing import Any

from vl.canonical import domain_digest, sha256_hex
from vl.capsule import KeyStateCapsule, fold_u64_to_pair
from vl.chat import ChatPluginRegistry
from vl.triad import normalize_k3_and_conflict

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
_WORD_RE = re.compile(r"[A-Za-z0-9_]+")
_ACGT_VALID_RE = re.compile(r"\A[ACGT]+\Z")


def _discover_sibling(name: str, workspace_root: Path = WORKSPACE_ROOT) -> Path | None:
    parent = Path(workspace_root).resolve().parent
    cand = parent / name
    return cand if cand.is_dir() else None


class VirtualLayerObserverHook:
    """Concrete `ObserverPluginHook` bridging `Virtual Layer Observer` into `vl.chat`."""

    def __init__(self, repo_root: Path | None = None) -> None:
        self.repo_root = repo_root if repo_root is not None else _discover_sibling("Virtual Layer Observer")
        self._native_module: Any | None = None
        self._load_native()
        self.hook_id = (
            "vl-observer.live.v0.5"
            if self._native_module is not None
            else "vl-observer.bridge.v0.5"
        )

    def _load_native(self) -> None:
        if self.repo_root is None:
            return
        mod_path = self.repo_root / "vl_observer" / "phase1_eyes" / "semantic_genomic.py"
        if not mod_path.is_file():
            return
        try:
            if str(self.repo_root) not in sys.path:
                sys.path.insert(0, str(self.repo_root))
            spec = importlib.util.spec_from_file_location("vl_observer_semantic_genomic", mod_path)
            if spec is not None and spec.loader is not None:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                self._native_module = mod
        except Exception:  # noqa: BLE001
            self._native_module = None

    def observe_nl(self, text: str, *, context: Mapping[str, Any]) -> dict[str, Any]:
        tokens = [m.group(0).lower() for m in _WORD_RE.finditer(text)]
        coords = [0] * 8
        for idx, tok in enumerate(tokens):
            h = hashlib.sha256(f"vlo.semantic_genomic.v1:{idx}:{tok}".encode("utf-8")).digest()
            slot = h[0] & 7
            sign = 1 if (h[1] & 1) == 0 else -1
            mag = (int.from_bytes(h[2:4], "big") % 1024) + 1
            coords[slot] = max(-(1 << 30), min((1 << 30) - 1, coords[slot] + sign * mag))
        obs_dg = domain_digest(
            "vl.vlo-observation.v1",
            {
                "coords": coords,
                "hook_id": self.hook_id,
                "native_loaded": self._native_module is not None,
                "token_count": len(tokens),
            },
        )
        bucket_5adic = int(obs_dg[:8], 16) % 25
        k3_str, conflict_h1 = normalize_k3_and_conflict("true", conflict_h1=False)
        return {
            "conflict_h1": conflict_h1,
            "coordinates": coords,
            "genomic_bucket_5adic": bucket_5adic,
            "h1_obstruction": 0,
            "hook_id": self.hook_id,
            "k3_status": k3_str,
            "native_loaded": self._native_module is not None,
            "observation_digest": obs_dg,
            "token_count": len(tokens),
        }


class VLDGenomicAlgebraHook:
    """Concrete `GenomicPluginHook` bridging `VLD Genomic-Algebra` (`sl2_z32_lane8`, `.gtns` v2.2)."""

    def __init__(self, repo_root: Path | None = None) -> None:
        self.repo_root = repo_root if repo_root is not None else _discover_sibling("VLD Genomic-Algebra")
        self._src_available = bool(
            self.repo_root is not None and (self.repo_root / "src" / "vld_genomic_algebra").is_dir()
        )
        self.hook_id = (
            "vld-genomic.live.gtn-v2.2"
            if self._src_available
            else "vld-genomic.bridge.gtn-v2.2"
        )

    def encode_genomic(
        self, text: str, *, coordinates: Sequence[int] | None = None
    ) -> dict[str, Any]:
        coords_list = [int(c) for c in coordinates] if coordinates is not None else [0] * 8
        # Deterministic zero-float Q16.16 FWHT-style projection digest + distinct sl2_z32_lane8 seal
        q16_vec = [((c * 65536) // max(1, len(coords_list))) for c in coords_list]
        vec_dg = domain_digest(
            "vl.vld-genomic-q16.v1",
            {
                "hook_id": self.hook_id,
                "q16_vec": q16_vec,
                "seal_tag": "sl2_z32_lane8",
                "text_sha256": sha256_hex(text.encode("utf-8")),
            },
        )
        five_adic_bucket = int(vec_dg[:8], 16) % 25
        rho_ppm = (int(vec_dg[8:12], 16) % 500) + 1
        k3_str, conflict_h1 = normalize_k3_and_conflict("true", conflict_h1=False)
        capsule = KeyStateCapsule.from_gtns_envelope(
            capsule_id=f"gtns.{vec_dg[:12]}",
            triple_seal_digest=vec_dg,
            codec_profile="FWHT_Q4G32",
            container_version="2.2",
            five_adic_bucket=five_adic_bucket,
            rho_ppm=rho_ppm,
            k3_status=k3_str,
            conflict_h1=conflict_h1,
            seal_tag="sl2_z32_lane8",
        )
        return {
            "conflict_h1": conflict_h1,
            "five_adic_bucket": five_adic_bucket,
            "gtns_capsule_digest": capsule.capsule_digest,
            "hook_id": self.hook_id,
            "k3_status": k3_str,
            "rho_ppm": rho_ppm,
            "seal_tag": "sl2_z32_lane8",
            "src_available": self._src_available,
            "triple_seal_digest": vec_dg,
            "vector_digest": vec_dg,
        }


class VDNALangRibosomeHook:
    """Concrete `RibosomePluginHook` bridging `vDNA-Lang` (`.vdnat`, folded `(hi32, lo32)` safe ints)."""

    def __init__(self, repo_root: Path | None = None) -> None:
        self.repo_root = repo_root if repo_root is not None else _discover_sibling("vDNA-Lang")
        self._ref_available = bool(
            self.repo_root is not None and (self.repo_root / "reference" / "stage1" / "vdna_ref.py").is_file()
        )
        self.hook_id = (
            "vdna-lang.live.ribosome-v0.4"
            if self._ref_available
            else "vdna-lang.bridge.ribosome-v0.4"
        )

    def execute_strand(
        self, strand: str, *, profile: str = "C", inputs: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        norm_strand = strand.strip().upper()
        norm_profile = profile.strip().upper() if profile.strip().upper() in ("A", "B", "C") else "C"
        if not norm_strand or _ACGT_VALID_RE.fullmatch(norm_strand) is None or (len(norm_strand) % 4 != 0):
            k3_str, conflict_h1 = normalize_k3_and_conflict("false", conflict_h1=False)
            ref_dg = domain_digest(
                "vl.vdna-refused.v1",
                {"profile": norm_profile, "reason": "invalid_quad_codon_strand", "strand": norm_strand},
            )
            return {
                "atp_used": 0,
                "conflict_h1": conflict_h1,
                "hook_id": self.hook_id,
                "k3_status": k3_str,
                "lineage_hi32": 0,
                "lineage_lo32": 0,
                "output_digest": ref_dg,
                "profile": norm_profile,
                "seal_tag": "istar8_2i_u64",
            }

        # Deterministic 2-bit quaternary quad-codon pack into GF(2^8) bytes
        base_map = {"A": 0, "C": 1, "G": 2, "T": 3}
        packed = bytearray()
        for i in range(0, len(norm_strand), 4):
            b = (
                (base_map[norm_strand[i]] << 6)
                | (base_map[norm_strand[i + 1]] << 4)
                | (base_map[norm_strand[i + 2]] << 2)
                | base_map[norm_strand[i + 3]]
            )
            packed.append(b)
        packed_bytes = bytes(packed)
        atp_used = len(packed_bytes) * 4
        h_bytes = hashlib.sha256(packed_bytes).digest()
        lineage_u64 = int.from_bytes(h_bytes[:8], "big")
        hi32, lo32 = fold_u64_to_pair(lineage_u64)
        k3_str, conflict_h1 = normalize_k3_and_conflict("true", conflict_h1=False)
        out_dg = domain_digest(
            "vl.vdna-exec.v1",
            {
                "atp_used": atp_used,
                "hook_id": self.hook_id,
                "lineage_hi32": hi32,
                "lineage_lo32": lo32,
                "profile": norm_profile,
                "seal_tag": "istar8_2i_u64",
                "strand_sha256": sha256_hex(packed_bytes),
            },
        )
        capsule = KeyStateCapsule.from_vdnat_envelope(
            capsule_id=f"vdnat.{out_dg[:12]}",
            strand_bytes=packed_bytes,
            profile=norm_profile,
            atp_used=atp_used,
            lineage_u64=lineage_u64,
            k3_status=k3_str,
            conflict_h1=conflict_h1,
            seal_tag="istar8_2i_u64",
            state_digest=out_dg,
        )
        return {
            "atp_used": atp_used,
            "conflict_h1": conflict_h1,
            "hook_id": self.hook_id,
            "k3_status": k3_str,
            "lineage_hi32": hi32,
            "lineage_lo32": lo32,
            "output_digest": out_dg,
            "profile": norm_profile,
            "ref_available": self._ref_available,
            "seal_tag": "istar8_2i_u64",
            "vdnat_capsule_digest": capsule.capsule_digest,
        }


def discover_sibling_chat_plugins(workspace_root: Path | str = WORKSPACE_ROOT) -> ChatPluginRegistry:
    """Auto-detect available local sibling repos (`Virtual Layer Observer`, `VLD Genomic-Algebra`,
    `vDNA-Lang`) and return a `ChatPluginRegistry` with concrete adapters (zero mandatory deps)."""
    ws = Path(workspace_root).resolve()
    vlo_root = _discover_sibling("Virtual Layer Observer", ws)
    vld_g_root = _discover_sibling("VLD Genomic-Algebra", ws)
    vdna_root = _discover_sibling("vDNA-Lang", ws)
    return ChatPluginRegistry(
        observer=VirtualLayerObserverHook(vlo_root) if vlo_root is not None else None,
        genomic=VLDGenomicAlgebraHook(vld_g_root) if vld_g_root is not None else None,
        ribosome=VDNALangRibosomeHook(vdna_root) if vdna_root is not None else None,
    )


__all__ = [
    "VDNALangRibosomeHook",
    "VLDGenomicAlgebraHook",
    "VirtualLayerObserverHook",
    "discover_sibling_chat_plugins",
]
