#!/usr/bin/env python3
"""
Benchmark script for DeepFilterNet: MPS (Apple Silicon) vs CPU performance.
This script processes audio files with post-filter enabled for optimal
handling of impulsive noise (typing, rustles, etc.).
"""

import os
import sys
import time
import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import torch

# Add the DeepFilterNet directory to path
sys.path.insert(0, str(Path(__file__).parent / "DeepFilterNet"))

from df.enhance import init_df, df_features
from df.io import load_audio, save_audio, resample
from df.model import ModelParams
from df.config import config
from df.utils import as_complex, as_real
from torch.nn import functional as F


@torch.no_grad()
def enhance_with_device(
    model: torch.nn.Module, df_state, audio: torch.Tensor, device: torch.device, pad=True
) -> torch.Tensor:
    """
    Enhanced version that explicitly uses specified device.
    """
    model.eval()
    bs = audio.shape[0]
    if hasattr(model, "reset_h0"):
        model.reset_h0(batch_size=bs, device=device)
    orig_len = audio.shape[-1]
    n_fft, hop = 0, 0
    if pad:
        n_fft, hop = df_state.fft_size(), df_state.hop_size()
        audio = F.pad(audio, (0, n_fft))
    nb_df = getattr(model, "nb_df", getattr(model, "df_bins", ModelParams().nb_df))
    spec, erb_feat, spec_feat = df_features(audio, df_state, nb_df, device=device)
    enhanced = model(spec.clone(), erb_feat, spec_feat)[0].cpu()
    enhanced = as_complex(enhanced.squeeze(1))
    audio = torch.as_tensor(df_state.synthesis(enhanced.numpy()))
    if pad:
        assert n_fft % hop == 0
        d = n_fft - hop
        audio = audio[:, d : orig_len + d]
    return audio


def get_audio_duration(audio_tensor: torch.Tensor, sr: int) -> float:
    """Get audio duration in seconds."""
    return audio_tensor.shape[-1] / sr


def benchmark_device(
    audio_files: List[str],
    device: str,
    output_dir: str,
    post_filter: bool = True,
    warmup_runs: int = 1,
) -> Dict:
    """
    Benchmark DeepFilterNet on a specific device.

    Args:
        audio_files: List of audio file paths to process
        device: Device to use ('mps', 'cuda', 'cpu')
        output_dir: Directory to save enhanced files
        post_filter: Enable post-filter for impulsive noise
        warmup_runs: Number of warmup runs before timing

    Returns:
        Dictionary with benchmark results
    """
    # Force device via config - need to ensure config is initialized first
    if config.parser is None:
        config.use_defaults(allow_reload=True)
    if not config.parser.has_section("train"):
        config.parser.add_section("train")
    config.parser.set("train", "DEVICE", device)

    print(f"\n{'='*60}")
    print(f"Benchmarking on {device.upper()}")
    print(f"Post-filter: {'ENABLED' if post_filter else 'DISABLED'}")
    print(f"{'='*60}")

    # Initialize model
    model, df_state, suffix, epoch = init_df(
        model_base_dir="DeepFilterNet3",
        post_filter=post_filter,
        log_level="ERROR",  # Reduce logging noise
        config_allow_defaults=True,
    )

    # Move model to target device
    target_device = torch.device(device)
    model = model.to(target_device)
    print(f"Model moved to: {target_device}")

    df_sr = ModelParams().sr
    results = {
        "device": device,
        "post_filter": post_filter,
        "files": [],
        "total_audio_duration": 0.0,
        "total_processing_time": 0.0,
    }

    # Create output directory for this device
    device_output_dir = os.path.join(output_dir, device)
    os.makedirs(device_output_dir, exist_ok=True)

    for audio_file in audio_files:
        print(f"\nProcessing: {os.path.basename(audio_file)}")

        # Load audio
        audio, meta = load_audio(audio_file, df_sr, "cpu")
        audio_duration = get_audio_duration(audio, df_sr)
        print(f"  Audio duration: {audio_duration:.2f}s")

        # Warmup runs (not timed)
        if warmup_runs > 0:
            print(f"  Warmup runs: {warmup_runs}")
            for _ in range(warmup_runs):
                _ = enhance_with_device(model, df_state, audio, target_device, pad=True)

        # Synchronize before timing
        if device == "mps" and hasattr(torch.mps, "synchronize"):
            torch.mps.synchronize()
        elif device == "cuda":
            torch.cuda.synchronize()

        # Timed run
        start_time = time.perf_counter()
        enhanced = enhance_with_device(model, df_state, audio, target_device, pad=True)

        # Synchronize after processing
        if device == "mps" and hasattr(torch.mps, "synchronize"):
            torch.mps.synchronize()
        elif device == "cuda":
            torch.cuda.synchronize()

        end_time = time.perf_counter()
        processing_time = end_time - start_time

        rtf = processing_time / audio_duration
        print(f"  Processing time: {processing_time:.3f}s")
        print(f"  Real-time factor: {rtf:.4f}x")

        # Save enhanced audio
        enhanced_resampled = resample(enhanced.to("cpu"), df_sr, meta.sample_rate)
        output_name = Path(audio_file).stem + f"_{device}_enhanced.wav"
        output_path = os.path.join(device_output_dir, output_name)
        save_audio(audio_file, enhanced_resampled, sr=meta.sample_rate,
                   output_dir=device_output_dir, suffix=f"_{device}_pf", log=False)

        results["files"].append({
            "name": os.path.basename(audio_file),
            "duration": audio_duration,
            "processing_time": processing_time,
            "rtf": rtf,
        })
        results["total_audio_duration"] += audio_duration
        results["total_processing_time"] += processing_time

    results["average_rtf"] = results["total_processing_time"] / results["total_audio_duration"]

    # Clear cache
    if device == "mps" and hasattr(torch.mps, "empty_cache"):
        torch.mps.empty_cache()
    elif device == "cuda":
        torch.cuda.empty_cache()

    return results


def print_comparison(mps_results: Dict, cpu_results: Dict):
    """Print comparison table between MPS and CPU results."""
    print("\n" + "="*80)
    print("BENCHMARK COMPARISON: MPS vs CPU")
    print("="*80)

    print(f"\n{'File':<30} {'Duration':<12} {'MPS Time':<12} {'CPU Time':<12} {'Speedup':<10}")
    print("-"*80)

    for mps_file, cpu_file in zip(mps_results["files"], cpu_results["files"]):
        speedup = cpu_file["processing_time"] / mps_file["processing_time"]
        print(f"{mps_file['name']:<30} {mps_file['duration']:>8.2f}s   "
              f"{mps_file['processing_time']:>8.3f}s   {cpu_file['processing_time']:>8.3f}s   "
              f"{speedup:>6.2f}x")

    print("-"*80)

    total_speedup = cpu_results["total_processing_time"] / mps_results["total_processing_time"]
    print(f"\n{'TOTALS':<30} {mps_results['total_audio_duration']:>8.2f}s   "
          f"{mps_results['total_processing_time']:>8.3f}s   {cpu_results['total_processing_time']:>8.3f}s   "
          f"{total_speedup:>6.2f}x")

    print(f"\n{'='*80}")
    print("SUMMARY STATISTICS")
    print("="*80)
    print(f"  Total audio processed: {mps_results['total_audio_duration']:.2f} seconds "
          f"({mps_results['total_audio_duration']/60:.2f} minutes)")
    print(f"\n  MPS (Apple Silicon):")
    print(f"    Total processing time: {mps_results['total_processing_time']:.3f}s")
    print(f"    Average RTF: {mps_results['average_rtf']:.4f}x")
    print(f"    Speed: {1/mps_results['average_rtf']:.1f}x faster than real-time")

    print(f"\n  CPU:")
    print(f"    Total processing time: {cpu_results['total_processing_time']:.3f}s")
    print(f"    Average RTF: {cpu_results['average_rtf']:.4f}x")
    print(f"    Speed: {1/cpu_results['average_rtf']:.1f}x faster than real-time")

    print(f"\n  SPEEDUP: MPS is {total_speedup:.2f}x faster than CPU")
    print(f"  Time saved: {cpu_results['total_processing_time'] - mps_results['total_processing_time']:.2f}s")
    print("="*80)

    return total_speedup


def main():
    parser = argparse.ArgumentParser(description="Benchmark DeepFilterNet: MPS vs CPU")
    parser.add_argument("audio_files", nargs="+", help="Audio files to process")
    parser.add_argument("-o", "--output-dir", default="./benchmark_output",
                        help="Output directory for enhanced files")
    parser.add_argument("--warmup", type=int, default=1, help="Number of warmup runs")
    parser.add_argument("--no-pf", action="store_true", help="Disable post-filter")
    args = parser.parse_args()

    # Check MPS availability
    mps_available = (
        hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
        and torch.backends.mps.is_built()
    )

    if not mps_available:
        print("ERROR: MPS (Apple Silicon) is not available on this system.")
        print("This benchmark requires an Apple Silicon Mac.")
        sys.exit(1)

    print("DeepFilterNet MPS vs CPU Benchmark")
    print(f"PyTorch version: {torch.__version__}")
    print(f"MPS available: {mps_available}")
    print(f"Post-filter: {'DISABLED' if args.no_pf else 'ENABLED (optimal for typing/impulsive noise)'}")

    os.makedirs(args.output_dir, exist_ok=True)

    # Verify all audio files exist
    audio_files = []
    for f in args.audio_files:
        if os.path.isfile(f):
            audio_files.append(f)
        else:
            print(f"Warning: File not found: {f}")

    if not audio_files:
        print("No valid audio files provided.")
        sys.exit(1)

    # Run MPS benchmark
    mps_results = benchmark_device(
        audio_files,
        "mps",
        args.output_dir,
        post_filter=not args.no_pf,
        warmup_runs=args.warmup
    )

    # Run CPU benchmark
    cpu_results = benchmark_device(
        audio_files,
        "cpu",
        args.output_dir,
        post_filter=not args.no_pf,
        warmup_runs=args.warmup
    )

    # Print comparison
    speedup = print_comparison(mps_results, cpu_results)

    # Save results to file
    results_file = os.path.join(args.output_dir, "benchmark_results.txt")
    with open(results_file, "w") as f:
        f.write("DeepFilterNet MPS vs CPU Benchmark Results\n")
        f.write(f"PyTorch version: {torch.__version__}\n")
        f.write(f"Post-filter: {'DISABLED' if args.no_pf else 'ENABLED'}\n\n")
        f.write(f"Total audio: {mps_results['total_audio_duration']:.2f}s\n")
        f.write(f"MPS time: {mps_results['total_processing_time']:.3f}s (RTF: {mps_results['average_rtf']:.4f})\n")
        f.write(f"CPU time: {cpu_results['total_processing_time']:.3f}s (RTF: {cpu_results['average_rtf']:.4f})\n")
        f.write(f"Speedup: {speedup:.2f}x\n")

    print(f"\nResults saved to: {results_file}")


if __name__ == "__main__":
    main()
