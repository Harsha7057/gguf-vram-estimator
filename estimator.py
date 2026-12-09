#!/usr/bin/env python3
"""GGUF VRAM & Memory Estimator CLI for local LLM inference."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

BYTES_PER_GB = 1024 ** 3
DEFAULT_OVERHEAD_GB = 0.6
DEFAULT_ARCH = {"layers": 32, "kv_heads": 8, "head_dim": 128}
PRESETS_PATH = Path(__file__).resolve().parent / "presets.json"

VERDICT_FULL_GPU = "FULL GPU OFFLOAD"
VERDICT_HYBRID = "HYBRID GPU + CPU OFFLOAD"
VERDICT_OOM = "OUT OF MEMORY / EXCEEDS HARDWARE"


@dataclass(frozen=True)
class ModelConfig:
    name: str
    params_b: float
    layers: int
    kv_heads: int
    head_dim: int


@dataclass(frozen=True)
class EstimateResult:
    quant_name: str
    bpw: float
    recommended: bool
    quality_note: str
    weights_gb: float
    kv_cache_gb: float
    overhead_gb: float
    total_gb: float
    vram_gb: float
    ram_gb: float
    gpu_offload_pct: float
    verdict: str


def load_presets(path: Path = PRESETS_PATH) -> dict[str, Any]:
    """Load model and quantization presets from presets.json."""
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def calculate_estimate(
    model: ModelConfig,
    quant: dict[str, Any],
    ctx: int,
    vram_gb: float,
    ram_gb: float,
    overhead_gb: float = DEFAULT_OVERHEAD_GB,
) -> EstimateResult:
    """Calculate weights, KV cache, total memory, GPU offload %, and fit verdict."""
    bpw = float(quant["bpw"])
    weights_gb = (model.params_b * 1_000_000_000 * (bpw / 8.0)) / BYTES_PER_GB
    # FP16 KV cache: 2 tensors (K and V) * 2 bytes per element
    kv_cache_gb = (2 * model.layers * model.kv_heads * model.head_dim * ctx * 2) / BYTES_PER_GB
    total_gb = weights_gb + kv_cache_gb + overhead_gb

    if total_gb <= 0:
        gpu_offload_pct = 100.0
    elif vram_gb > 0 and total_gb <= vram_gb:
        gpu_offload_pct = 100.0
    else:
        gpu_offload_pct = max(0.0, min(100.0, (vram_gb / total_gb) * 100.0))

    if vram_gb > 0 and total_gb <= vram_gb:
        verdict = VERDICT_FULL_GPU
    elif total_gb <= (vram_gb + ram_gb):
        verdict = VERDICT_HYBRID
    else:
        verdict = VERDICT_OOM

    return EstimateResult(
        quant_name=str(quant["name"]),
        bpw=bpw,
        recommended=bool(quant.get("recommended", False)),
        quality_note=str(quant.get("quality_note", "")),
        weights_gb=weights_gb,
        kv_cache_gb=kv_cache_gb,
        overhead_gb=overhead_gb,
        total_gb=total_gb,
        vram_gb=vram_gb,
        ram_gb=ram_gb,
        gpu_offload_pct=gpu_offload_pct,
        verdict=verdict,
    )


def resolve_model(args: argparse.Namespace, models: list[dict[str, Any]], parser: argparse.ArgumentParser) -> ModelConfig:
    """Resolve model parameters from preset (--model) and/or custom CLI flags."""
    preset: dict[str, Any] | None = None

    if args.model:
        needle = args.model.strip().lower()
        for m in models:
            if m["id"].lower() == needle or m["name"].lower() == needle:
                preset = m
                break
        if preset is None:
            available = ", ".join(f"{m['name']} ({m['id']})" for m in models)
            parser.error(f"Unknown model preset '{args.model}'. Available: {available}")
    elif args.params is None:
        # Default to Qwen 2.5 7B if neither --model nor --params is provided
        preset = next((m for m in models if m["id"] == "qwen-2.5-7b"), models[0])

    if preset is not None:
        name = preset["name"] if args.params is None else f"{preset['name']} (custom)"
        params_b = float(args.params) if args.params is not None else float(preset["params_b"])
        layers = int(args.layers) if args.layers is not None else int(preset["layers"])
        kv_heads = int(args.kv_heads) if args.kv_heads is not None else int(preset["kv_heads"])
        head_dim = int(args.head_dim) if args.head_dim is not None else int(preset["head_dim"])
    else:
        params_b = float(args.params)
        name = f"Custom {params_b:g}B"
        layers = int(args.layers) if args.layers is not None else DEFAULT_ARCH["layers"]
        kv_heads = int(args.kv_heads) if args.kv_heads is not None else DEFAULT_ARCH["kv_heads"]
        head_dim = int(args.head_dim) if args.head_dim is not None else DEFAULT_ARCH["head_dim"]

    if params_b <= 0:
        parser.error("--params must be greater than 0.")
    if layers <= 0 or kv_heads <= 0 or head_dim <= 0:
        parser.error("--layers, --kv-heads, and --head-dim must be positive integers.")

    return ModelConfig(
        name=name,
        params_b=params_b,
        layers=layers,
        kv_heads=kv_heads,
        head_dim=head_dim,
    )


def resolve_quant(quant_name: str, quants: list[dict[str, Any]], parser: argparse.ArgumentParser) -> dict[str, Any]:
    """Find matching quantization entry (case-insensitive)."""
    needle = quant_name.strip().lower()
    for q in quants:
        if q["name"].lower() == needle:
            return q
    available = ", ".join(q["name"] for q in quants)
    parser.error(f"Unknown quantization '{quant_name}'. Available: {available}")
    raise AssertionError("unreachable")


def print_single_report(model: ModelConfig, ctx: int, res: EstimateResult) -> None:
    """Print detailed single-quantization terminal summary."""
    rec_tag = " [Recommended]" if res.recommended else ""
    total_hw = res.vram_gb + res.ram_gb
    width = 64
    line = "=" * width
    sep = "-" * width

    print(line)
    print("  GGUF VRAM & MEMORY ESTIMATOR (OpenMadurAI)")
    print(line)
    print(f"  Model          : {model.name} ({model.params_b:g}B params)")
    print(f"  KV Architecture: {model.layers} layers | {model.kv_heads} kv_heads | {model.head_dim} head_dim")
    print(f"  Quantization   : {res.quant_name} ({res.bpw:.2f} bpw){rec_tag}")
    print(f"  Context Window : {ctx:,} tokens (FP16 KV cache)")
    print(sep)
    print("  MEMORY BREAKDOWN")
    print(f"  Model Weights  : {res.weights_gb:7.2f} GB")
    print(f"  KV Cache       : {res.kv_cache_gb:7.2f} GB")
    print(f"  Runtime Buffer : {res.overhead_gb:7.2f} GB")
    print(f"  Total Needed   : {res.total_gb:7.2f} GB")
    print(sep)
    print("  HARDWARE & FIT VERDICT")
    print(f"  GPU VRAM Limit : {res.vram_gb:7.2f} GB")
    print(f"  System RAM     : {res.ram_gb:7.2f} GB  (Combined: {total_hw:.2f} GB)")
    print(f"  GPU Offload    : {res.gpu_offload_pct:6.1f}%")
    print(f"  Fit Verdict    : {res.verdict}")
    if res.quality_note:
        print(sep)
        print(f"  Note: {res.quality_note}")
    print(line)


def print_recommend_table(
    model: ModelConfig,
    ctx: int,
    quants: list[dict[str, Any]],
    vram_gb: float,
    ram_gb: float,
    overhead_gb: float,
) -> None:
    """Print comparison table across all quantizations for the selected model & hardware."""
    results = [
        calculate_estimate(model, q, ctx, vram_gb, ram_gb, overhead_gb)
        for q in quants
    ]

    width = 92
    line = "=" * width
    sep = "-" * width
    print(line)
    print("  GGUF QUANTIZATION RECOMMENDATION MATRIX (OpenMadurAI)")
    print(line)
    print(
        f"  Model: {model.name} ({model.params_b:g}B) | "
        f"Arch: {model.layers}L/{model.kv_heads}H/{model.head_dim}D | "
        f"Ctx: {ctx:,} | Overhead: {overhead_gb:.2f} GB"
    )
    print(
        f"  Hardware: {vram_gb:g} GB VRAM + {ram_gb:g} GB RAM "
        f"(Total: {vram_gb + ram_gb:g} GB)"
    )
    print(sep)
    header = (
        f"  {'Quant':<9} {'BPW':>5} {'Weights':>8} {'KV Cache':>9} "
        f"{'Total':>8} {'GPU %':>7}  {'Verdict'}"
    )
    print(header)
    print(sep)

    for res in results:
        tag = "*" if res.recommended else " "
        print(
            f" {tag}{res.quant_name:<9} {res.bpw:>5.2f} "
            f"{res.weights_gb:>7.2f}G {res.kv_cache_gb:>8.2f}G "
            f"{res.total_gb:>7.2f}G {res.gpu_offload_pct:>6.1f}%  {res.verdict}"
        )

    print(sep)
    print("  * = General-purpose recommended quantization (Q4_K_M)")

    full_gpu = [r for r in results if r.verdict == VERDICT_FULL_GPU]
    hybrid = [r for r in results if r.verdict == VERDICT_HYBRID]

    if full_gpu:
        # Presets are ordered highest quality -> smallest size; prefer Q4_K_M or highest quality fit
        best_full = next((r for r in full_gpu if r.recommended), full_gpu[0])
        highest_full = full_gpu[0]
        if best_full.quant_name != highest_full.quant_name:
            print(
                f"  Suggested Pick: {highest_full.quant_name} (highest quality full-GPU fit, "
                f"{highest_full.total_gb:.2f} GB) or {best_full.quant_name} (fastest/balanced, "
                f"{best_full.total_gb:.2f} GB)."
            )
        else:
            print(
                f"  Suggested Pick: {best_full.quant_name} "
                f"({best_full.total_gb:.2f} GB, 100% GPU offload)."
            )
    elif hybrid:
        best_hybrid = next((r for r in hybrid if r.recommended), hybrid[0])
        print(
            f"  Suggested Pick: {best_hybrid.quant_name} via HYBRID GPU + CPU OFFLOAD "
            f"({best_hybrid.total_gb:.2f} GB, {best_hybrid.gpu_offload_pct:.1f}% GPU)."
        )
    else:
        print(
            "  Suggested Pick: None of the listed quantizations fit within your combined "
            "VRAM + RAM budget. Consider a smaller model or shorter context window."
        )
    print(line)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Estimate GGUF LLM VRAM/RAM requirements and GPU offload fit.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Optional model preset name or id from presets.json (e.g. 'Gemma 3 4B' or 'qwen-2.5-7b').",
    )
    parser.add_argument(
        "--params",
        type=float,
        default=None,
        help="Model parameter count in billions (e.g. 7.0). Overrides preset if --model is set.",
    )
    parser.add_argument(
        "--quant",
        type=str,
        default="Q4_K_M",
        help="GGUF quantization format (e.g. FP16, Q8_0, Q6_K, Q5_K_M, Q4_K_M, Q3_K_M, IQ2_XS).",
    )
    parser.add_argument(
        "--ctx",
        type=int,
        default=8192,
        help="Context window length in tokens.",
    )
    parser.add_argument(
        "--vram",
        type=float,
        default=8.0,
        help="Available GPU VRAM in GB.",
    )
    parser.add_argument(
        "--ram",
        type=float,
        default=16.0,
        help="Available system RAM in GB.",
    )
    parser.add_argument(
        "--overhead",
        type=float,
        default=DEFAULT_OVERHEAD_GB,
        help="Runtime overhead buffer in GB.",
    )
    parser.add_argument(
        "--layers",
        type=int,
        default=None,
        help="Transformer layer count for KV cache calculation.",
    )
    parser.add_argument(
        "--kv-heads",
        type=int,
        default=None,
        help="Number of key/value attention heads for KV cache calculation.",
    )
    parser.add_argument(
        "--head-dim",
        type=int,
        default=None,
        help="Attention head dimension for KV cache calculation.",
    )
    parser.add_argument(
        "--recommend",
        action="store_true",
        help="Print a comparison table across all quantizations for the selected model and hardware.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.ctx <= 0:
        parser.error("--ctx must be a positive integer.")
    if args.vram < 0 or args.ram < 0 or args.overhead < 0:
        parser.error("--vram, --ram, and --overhead must be non-negative.")

    presets = load_presets()
    models: list[dict[str, Any]] = presets["models"]
    quants: list[dict[str, Any]] = presets["quants"]

    model = resolve_model(args, models, parser)

    if args.recommend:
        print_recommend_table(model, args.ctx, quants, args.vram, args.ram, args.overhead)
    else:
        quant = resolve_quant(args.quant, quants, parser)
        result = calculate_estimate(model, quant, args.ctx, args.vram, args.ram, args.overhead)
        print_single_report(model, args.ctx, result)

    return 0


if __name__ == "__main__":
    sys.exit(main())
