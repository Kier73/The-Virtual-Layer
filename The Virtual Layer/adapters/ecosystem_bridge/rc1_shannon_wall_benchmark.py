r"""RC-1 — The Shannon Wall & WAN-vs-NVMe Crossover Benchmark (`rc1_shannon_wall_benchmark.py`).

Empirically verifies Reality Check RC-1 directly on the real 1.49 GB
`embeddinggemma-2/model.safetensors` checkpoint and compiled `.gtn` artifacts:

  1. Shannon Wall Audit: measures exact empirical byte-level Shannon entropy H(X)
     (in integer milli-bits/byte) and real `zlib` lossless compression ratio across
     real 1D RMSNorm spines vs real 2D dense projection matrices vs compiled `.gtn`
     containers — proving high-entropy pretrained weights cannot be losslessly compressed
     past Shannon entropy and are instead *virtualized* by Tier-0 `.gtns` seeds.
  2. Real Disk (NVMe) vs Live Loopback TCP HTTP 206 Range I/O Measurement: benchmarks
     real sequential & random sparse reads on `embeddinggemma-2/model.safetensors`
     directly from disk and over `LiveHTTPRangeShardServer` + `SocketHTTPRangeTransport`.
  3. Exact WAN-vs-NVMe Crossover Curve: computes exact integer microsecond latencies
     and crossover step counts K* across sparse (MoE / selective) vs dense repeated
     generation regimes, sealed into a dual-audited zero-float `KeyStateCapsule`.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import struct
import time
from typing import Any
import zlib

from vl.canonical import domain_digest, validate_canonical_metadata_v1
from vl.capsule import KeyStateCapsule

from adapters.ecosystem_bridge.real_http_shard_server import (
    LiveHTTPRangeShardServer,
    SocketHTTPRangeTransport,
)
from adapters.ecosystem_bridge.substrate_parity import _dual_audit_capsule

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
ECOSYSTEM_ROOT = WORKSPACE_ROOT.parent


def _shannon_entropy_milli_bits_per_byte(data: bytes) -> int:
    """Compute empirical byte-level Shannon entropy in integer milli-bits/byte [0..8000]."""
    n = len(data)
    if n == 0:
        return 0
    counts = Counter(data)
    h = 0.0
    for c in counts.values():
        p = c / n
        h -= p * math.log2(p)
    return int(round(h * 1000.0))


def _zlib_ratio_milli_x(data: bytes) -> int:
    """Compute real zlib lossless compression ratio in integer milli-x (1000 = 1.000x)."""
    if not data:
        return 1000
    comp = zlib.compress(data, level=6)
    return int((len(data) * 1000) // max(1, len(comp)))


def _audit_real_safetensors_entropy(
    model_path: Path,
    *,
    max_sample_bytes: int = 131_072,
) -> dict[str, Any]:
    """Read real 1D RMSNorm spines and real 2D dense projections from `model.safetensors`
    and measure empirical Shannon entropy + real zlib compression ratio."""
    with open(model_path, "rb") as fh:
        hlen = struct.unpack("<Q", fh.read(8))[0]
        hdr = json.loads(fh.read(hlen).decode("utf-8"))
        data_base = 8 + hlen

        norm_keys = [
            k for k, v in hdr.items()
            if k != "__metadata__" and len(v.get("shape", [])) == 1 and "norm" in k
        ][:6]
        # Dense BF16 2D projections across language_model and vision_tower (true high-entropy weights)
        proj_keys = [
            k for k, v in hdr.items()
            if k != "__metadata__"
            and (k.startswith("language_model.") or k.startswith("vision_tower."))
            and len(v.get("shape", [])) == 2
            and ("q_proj" in k or "gate_proj" in k or "embed_tokens" in k)
        ][:6]
        if not proj_keys:
            proj_keys = [
                k for k, v in hdr.items()
                if k != "__metadata__" and len(v.get("shape", [])) == 2
            ][:6]

        def _measure_group(keys: list[str]) -> list[dict[str, Any]]:
            rows: list[dict[str, Any]] = []
            for k in keys:
                meta = hdr[k]
                off0, off1 = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
                span = off1 - off0
                read_len = min(span, max_sample_bytes)
                fh.seek(data_base + off0)
                buf = fh.read(read_len)
                rows.append(
                    {
                        "tensor_name": k,
                        "dtype": str(meta["dtype"]),
                        "shape": [int(d) for d in meta["shape"]],
                        "tensor_bytes": span,
                        "sampled_bytes": len(buf),
                        "shannon_entropy_milli_bpb": _shannon_entropy_milli_bits_per_byte(buf),
                        "zlib_ratio_milli_x": _zlib_ratio_milli_x(buf),
                    }
                )
            return rows

        norm_rows = _measure_group(norm_keys)
        proj_rows = _measure_group(proj_keys)

    mean_norm_h = sum(r["shannon_entropy_milli_bpb"] for r in norm_rows) // max(1, len(norm_rows))
    mean_proj_h = sum(r["shannon_entropy_milli_bpb"] for r in proj_rows) // max(1, len(proj_rows))
    mean_norm_cr = sum(r["zlib_ratio_milli_x"] for r in norm_rows) // max(1, len(norm_rows))
    mean_proj_cr = sum(r["zlib_ratio_milli_x"] for r in proj_rows) // max(1, len(proj_rows))

    return {
        "total_tensors": sum(1 for k in hdr if k != "__metadata__"),
        "header_bytes": int(hlen),
        "norm_1d_samples": norm_rows,
        "proj_2d_samples": proj_rows,
        "mean_norm_1d_entropy_milli_bpb": int(mean_norm_h),
        "mean_proj_2d_entropy_milli_bpb": int(mean_proj_h),
        "mean_norm_1d_zlib_milli_x": int(mean_norm_cr),
        "mean_proj_2d_zlib_milli_x": int(mean_proj_cr),
        "shannon_wall_confirmed": bool(mean_proj_h >= 6000 and mean_proj_cr <= 1350),
    }


def _benchmark_real_disk_and_tcp_http206(
    model_path: Path,
    *,
    seq_bytes: int = 8 * 1024 * 1024,
    sparse_slices: int = 32,
    slice_bytes: int = 65_536,
) -> dict[str, Any]:
    """Measure real local disk (NVMe) sequential & sparse read throughput AND real loopback
    TCP HTTP 206 Range throughput directly against `model.safetensors`."""
    total_size = model_path.stat().st_size
    actual_seq = min(seq_bytes, total_size)

    # 1. Real local disk sequential read
    t0 = time.perf_counter_ns()
    with open(model_path, "rb") as fh:
        seq_buf = fh.read(actual_seq)
    t1 = time.perf_counter_ns()
    seq_us = max(1, (t1 - t0) // 1000)
    nvme_seq_mbps = int((len(seq_buf) * 8) // seq_us)  # bits / us == Mbps

    # Deterministic sparse offsets spread across the 1.49 GB file
    stride = max(slice_bytes, (total_size - slice_bytes) // max(1, sparse_slices))
    offsets = [min(total_size - slice_bytes, i * stride) for i in range(sparse_slices)]

    # 2. Real local disk sparse random reads
    t2 = time.perf_counter_ns()
    disk_bytes = 0
    with open(model_path, "rb") as fh:
        for off in offsets:
            fh.seek(off)
            disk_bytes += len(fh.read(slice_bytes))
    t3 = time.perf_counter_ns()
    rand_us = max(1, (t3 - t2) // 1000)
    nvme_rand_mbps = int((disk_bytes * 8) // rand_us)

    # 3. Real loopback TCP HTTP 206 Range reads over the exact same sparse offsets (persistent HTTP/1.1 keep-alive)
    tcp_bytes = 0
    with LiveHTTPRangeShardServer(model_path) as server, SocketHTTPRangeTransport(
        server.host, server.port, keep_alive=True
    ) as transport:
        etag = server.strong_etag
        t4 = time.perf_counter_ns()
        for off in offsets:
            resp = transport.request(
                "GET",
                "https://weights.vl-ground.example/embeddinggemma-2/model.safetensors",
                {"Range": f"bytes={off}-{off + slice_bytes - 1}", "If-Match": etag},
                timeout=10.0,
                max_body_bytes=slice_bytes * 2,
            )
            if resp.status != 206:
                raise RuntimeError(f"Expected HTTP 206 during RC-1 benchmark, got {resp.status}")
            tcp_bytes += len(resp.body)
        t5 = time.perf_counter_ns()

    tcp_us = max(1, (t5 - t4) // 1000)
    tcp_loopback_mbps = int((tcp_bytes * 8) // tcp_us)

    return {
        "file_bytes": int(total_size),
        "seq_read_bytes": int(len(seq_buf)),
        "seq_read_us": int(seq_us),
        "nvme_seq_mbps": int(max(1, nvme_seq_mbps)),
        "sparse_slices": int(sparse_slices),
        "slice_bytes": int(slice_bytes),
        "disk_sparse_bytes": int(disk_bytes),
        "disk_sparse_us": int(rand_us),
        "nvme_rand_mbps": int(max(1, nvme_rand_mbps)),
        "tcp_http206_bytes": int(tcp_bytes),
        "tcp_http206_us": int(tcp_us),
        "tcp_http206_per_req_us": int(tcp_us // max(1, sparse_slices)),
        "tcp_loopback_http206_mbps": int(max(1, tcp_loopback_mbps)),
    }


def compute_wan_vs_nvme_crossover_curve(
    *,
    model_bytes: int,
    nvme_mbps: int,
    wan_profiles: list[tuple[int, int]] | None = None,
    alpha_ppms: list[int] | None = None,
    step_counts: list[int] | None = None,
) -> list[dict[str, Any]]:
    """Compute exact integer microsecond WAN-streaming vs cold-download+NVMe crossover curve.

    Equations:
      T_download_us     = (model_bytes * 8) // wan_mbps
      T_step_wan_us     = ((active_bytes * 8) // wan_mbps) + rtt_ms * 1000
      T_step_nvme_us    = (active_bytes * 8) // nvme_mbps
      T_wan_total(K)    = K * T_step_wan_us
      T_nvme_cold(K)    = T_download_us + K * T_step_nvme_us
      K_crossover       = ceil(T_download_us / (T_step_wan_us - T_step_nvme_us))
    """
    if model_bytes <= 0:
        raise ValueError(f"model_bytes must be > 0, got {model_bytes}")
    if nvme_mbps <= 0:
        raise ValueError(f"nvme_mbps must be > 0, got {nvme_mbps}")
    if wan_profiles is None:
        # (wan_mbps, rtt_ms)
        wan_profiles = [(25, 40), (100, 25), (500, 15), (1000, 10)]
    if alpha_ppms is None:
        # 0.1% sparse, 1% MoE sparse, 5% selective, 100% dense
        alpha_ppms = [1_000, 10_000, 50_000, 1_000_000]
    if step_counts is None:
        step_counts = [1, 4, 16, 64, 256]

    eff_nvme = int(nvme_mbps)
    rows: list[dict[str, Any]] = []
    for wan_mbps, rtt_ms in wan_profiles:
        if int(wan_mbps) <= 0 or int(rtt_ms) < 0:
            raise ValueError(f"Invalid WAN profile ({wan_mbps}, {rtt_ms})")
        eff_wan = int(wan_mbps)
        t_download_us = (model_bytes * 8) // eff_wan
        for alpha_ppm in alpha_ppms:
            if not (1 <= int(alpha_ppm) <= 1_000_000):
                raise ValueError(f"alpha_ppm must be in [1..1_000_000], got {alpha_ppm}")
            active_bytes = max(1, (model_bytes * int(alpha_ppm)) // 1_000_000)
            t_step_wan_us = ((active_bytes * 8) // eff_wan) + (int(rtt_ms) * 1000)
            t_step_nvme_us = max(1, (active_bytes * 8) // eff_nvme)
            delta_per_step = t_step_wan_us - t_step_nvme_us
            if delta_per_step > 0:
                k_crossover = (t_download_us + delta_per_step - 1) // delta_per_step
            else:
                k_crossover = 1_000_000_000

            step_table: list[dict[str, Any]] = []
            for k in step_counts:
                if int(k) < 1:
                    raise ValueError(f"step count k must be >= 1, got {k}")
                t_wan = k * t_step_wan_us
                t_nvme_cold = t_download_us + k * t_step_nvme_us
                winner = "WAN_TIER0_GTNS" if t_wan < t_nvme_cold else "LOCAL_NVME"
                step_table.append(
                    {
                        "steps_k": int(k),
                        "t_wan_us": int(t_wan),
                        "t_nvme_cold_us": int(t_nvme_cold),
                        "winner": winner,
                    }
                )
            rows.append(
                {
                    "wan_mbps": int(eff_wan),
                    "rtt_ms": int(rtt_ms),
                    "alpha_ppm": int(alpha_ppm),
                    "regime": "DENSE" if alpha_ppm >= 500_000 else "SPARSE",
                    "active_bytes_per_step": int(active_bytes),
                    "t_download_us": int(t_download_us),
                    "t_step_wan_us": int(t_step_wan_us),
                    "t_step_nvme_us": int(t_step_nvme_us),
                    "k_crossover_steps": int(k_crossover),
                    "steps": step_table,
                }
            )
    return rows


def run_rc1_shannon_wall_benchmark(
    *,
    safetensors_path: Path | str | None = None,
    gtn_path: Path | str | None = None,
    write_receipt_path: Path | str | None = None,
) -> dict[str, Any]:
    """Run the full RC-1 Shannon Wall & WAN-vs-NVMe Crossover Benchmark over real artifacts."""
    model_path = (
        Path(safetensors_path).resolve()
        if safetensors_path is not None
        else (ECOSYSTEM_ROOT / "embeddinggemma-2" / "model.safetensors").resolve()
    )
    if not model_path.is_file():
        raise FileNotFoundError(f"Real model checkpoint not found: {model_path}")

    resolved_gtn = (
        Path(gtn_path).resolve()
        if gtn_path is not None
        else (ECOSYSTEM_ROOT / "VLD Genomic-Algebra" / "artifacts" / "eg2_text_hybrid_v1.gtn").resolve()
    )

    entropy_audit = _audit_real_safetensors_entropy(model_path)
    io_bench = _benchmark_real_disk_and_tcp_http206(model_path)

    gtn_audit: dict[str, Any] = {"present": False}
    if resolved_gtn.is_file():
        with open(resolved_gtn, "rb") as fh:
            gtn_size = resolved_gtn.stat().st_size
            fh.seek(min(65536, max(0, gtn_size // 4)))
            gtn_sample = fh.read(min(131_072, gtn_size))
        gtn_audit = {
            "present": True,
            "file_name": resolved_gtn.name,
            "file_bytes": int(gtn_size),
            "compression_vs_bf16_milli_x": int((io_bench["file_bytes"] * 1000) // max(1, gtn_size)),
            "sample_shannon_entropy_milli_bpb": _shannon_entropy_milli_bits_per_byte(gtn_sample),
            "sample_zlib_ratio_milli_x": _zlib_ratio_milli_x(gtn_sample),
        }

    # Crossover curves for real 1.49 GB EmbeddingGemma-2 AND 500 GB frontier checkpoint
    eg2_crossover = compute_wan_vs_nvme_crossover_curve(
        model_bytes=io_bench["file_bytes"],
        nvme_mbps=io_bench["nvme_rand_mbps"],
    )
    frontier_500gb_crossover = compute_wan_vs_nvme_crossover_curve(
        model_bytes=500 * 1024 * 1024 * 1024,
        nvme_mbps=io_bench["nvme_rand_mbps"],
        wan_profiles=[(100, 25), (1000, 10)],
        alpha_ppms=[10_000, 1_000_000],
        step_counts=[1, 16, 64, 256],
    )

    # Verify the two fundamental RC-1 scientific findings:
    # (1) Sparse access (1%) has K* >> 10 (WAN Tier-0 beats cold download for sparse/one-shot)
    # (2) Dense repeated access (100%) has K* <= 2 (local NVMe wins for repeated dense gen)
    sparse_1pct_100m = next(
        r for r in eg2_crossover if r["wan_mbps"] == 100 and r["alpha_ppm"] == 10_000
    )
    dense_100pct_100m = next(
        r for r in eg2_crossover if r["wan_mbps"] == 100 and r["alpha_ppm"] == 1_000_000
    )
    crossover_laws_verified = bool(
        entropy_audit["shannon_wall_confirmed"]
        and sparse_1pct_100m["k_crossover_steps"] >= 50
        and dense_100pct_100m["k_crossover_steps"] <= 2
    )

    rev_digest = hashlib.sha256(
        f"{model_path.name}:{io_bench['file_bytes']}:{entropy_audit['mean_proj_2d_entropy_milli_bpb']}".encode("utf-8")
    ).hexdigest()[:24]

    capsule_state_digest = domain_digest(
        "vl.rc1.shannon-wall.capsule.v1",
        {
            "model_file": model_path.name,
            "model_bytes": io_bench["file_bytes"],
            "mean_norm_1d_entropy_milli_bpb": entropy_audit["mean_norm_1d_entropy_milli_bpb"],
            "mean_proj_2d_entropy_milli_bpb": entropy_audit["mean_proj_2d_entropy_milli_bpb"],
            "mean_proj_2d_zlib_milli_x": entropy_audit["mean_proj_2d_zlib_milli_x"],
            "shannon_wall_confirmed": entropy_audit["shannon_wall_confirmed"],
            "nvme_seq_mbps": io_bench["nvme_seq_mbps"],
            "nvme_rand_mbps": io_bench["nvme_rand_mbps"],
            "tcp_loopback_http206_mbps": io_bench["tcp_loopback_http206_mbps"],
            "sparse_1pct_100mbps_k_crossover": sparse_1pct_100m["k_crossover_steps"],
            "dense_100pct_100mbps_k_crossover": dense_100pct_100m["k_crossover_steps"],
            "crossover_laws_verified": crossover_laws_verified,
            "rev_digest": rev_digest,
        },
    )
    capsule_dict = KeyStateCapsule.from_gtns_envelope(
        capsule_id="rc1-shannon-wall-crossover",
        triple_seal_digest=capsule_state_digest,
        codec_profile="rc1_shannon_wall_v1",
        container_version="2.2",
        five_adic_bucket=io_bench["tcp_http206_bytes"] % 25,
        rho_ppm=1_000_000,
        k3_status="true",
        conflict_h1=False,
        seal_tag="istar8_2i_u64",
        state_digest=capsule_state_digest,
        resident_bytes=io_bench["tcp_http206_bytes"],
        intention_scope="rc1:shannon-wall-wan-vs-nvme-crossover",
    ).to_dict()
    dual_audit = _dual_audit_capsule(capsule_dict)

    receipt = {
        "schema": "vl.rc1.shannon-wall-crossover.receipt.v1",
        "contains_float": False,
        "model_file": model_path.name,
        "entropy_audit": entropy_audit,
        "gtn_artifact_audit": gtn_audit,
        "io_benchmark": io_bench,
        "eg2_crossover_curve": eg2_crossover,
        "frontier_500gb_crossover_curve": frontier_500gb_crossover,
        "summary": {
            "shannon_wall_confirmed": entropy_audit["shannon_wall_confirmed"],
            "crossover_laws_verified": crossover_laws_verified,
            "sparse_1pct_100mbps_k_crossover": sparse_1pct_100m["k_crossover_steps"],
            "dense_100pct_100mbps_k_crossover": dense_100pct_100m["k_crossover_steps"],
            "receipt_digest": domain_digest(
                "vl.rc1.summary.v1",
                {
                    "entropy_2d": entropy_audit["mean_proj_2d_entropy_milli_bpb"],
                    "zlib_2d": entropy_audit["mean_proj_2d_zlib_milli_x"],
                    "k_sparse": sparse_1pct_100m["k_crossover_steps"],
                    "k_dense": dense_100pct_100m["k_crossover_steps"],
                },
            ),
        },
        "capsule_digest": capsule_state_digest,
        "dual_audit": dual_audit,
    }
    validate_canonical_metadata_v1(receipt)

    if write_receipt_path is not None:
        out_path = Path(write_receipt_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    return receipt
