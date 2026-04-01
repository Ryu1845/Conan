"""
Evaluation script for Conan voice conversion.

Computes objective metrics on generated [P]/[G] wav pairs from test_step output,
produces plots and serialized results.

Usage:
    uv run scripts/evaluate.py --gen-dir <path> [--output-dir <path>] [--config <yaml>]
"""

import argparse
import json
import os
import sys
from pathlib import Path

import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from pesq import pesq
from resemblyzer import VoiceEncoder, preprocess_wav
from scipy.stats import pearsonr
from tqdm import tqdm

# Add repo root to path so we can import project modules
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tasks.Conan.base_gen_task import get_pitch
from utils.audio import librosa_wav2spec
from utils.commons.hparams import hparams, set_hparams
from utils.metrics.dtw import accelerated_dtw
from utils.metrics.ssim import ssim as compute_ssim


# ---------------------------------------------------------------------------
# Metric functions
# ---------------------------------------------------------------------------

def _log_mel_to_mcep(mel, n_mcep=13):
    """Convert log mel spectrogram to mel cepstral coefficients via DCT."""
    from scipy.fft import dct
    # mel: [T, n_mels] in natural-log scale (from librosa_wav2spec)
    # DCT type-II along mel axis → mel cepstral coefficients
    mcep = dct(mel, type=2, axis=1, norm="ortho")
    return mcep[:, 1:n_mcep + 1]  # skip c0 (energy), keep n_mcep coefficients


def compute_mcd(wav_pred, wav_gt, sr, hop_size, hp):
    """Mel Cepstral Distortion (dB) with DTW alignment.

    Uses MCEPs derived from natural-log mel spectrograms (via DCT), matching
    the scale used in VC literature.  Typical good-VC values: 4-8 dB.
    """
    mel_pred = librosa_wav2spec(
        wav_pred, fft_size=hp["fft_size"], hop_size=hp["hop_size"],
        win_length=hp["win_size"], num_mels=hp["audio_num_mel_bins"],
        fmin=hp["fmin"], fmax=hp["fmax"], sample_rate=sr,
        loud_norm=hp.get("loud_norm", False),
    )["mel"]  # [T, 80], natural-log scale
    mel_gt = librosa_wav2spec(
        wav_gt, fft_size=hp["fft_size"], hop_size=hp["hop_size"],
        win_length=hp["win_size"], num_mels=hp["audio_num_mel_bins"],
        fmin=hp["fmin"], fmax=hp["fmax"], sample_rate=sr,
        loud_norm=hp.get("loud_norm", False),
    )["mel"]

    mcep_pred = _log_mel_to_mcep(mel_pred)
    mcep_gt = _log_mel_to_mcep(mel_gt)

    # DTW align
    _, _, _, path = accelerated_dtw(mcep_pred, mcep_gt, "euclidean")
    path_pred, path_gt = path
    aligned_pred = mcep_pred[path_pred]
    aligned_gt = mcep_gt[path_gt]

    # MCD in dB: (10*sqrt(2)/ln10) * mean(euclidean per frame)
    frame_dists = np.sqrt(np.sum((aligned_pred - aligned_gt) ** 2, axis=1))
    mcd = (10.0 * np.sqrt(2.0) / np.log(10.0)) * np.mean(frame_dists)
    return mcd


def compute_f0_metrics(wav_pred, wav_gt, mel_pred, mel_gt, hp):
    """F0 RMSE, Pearson correlation, V/UV accuracy, and Gross Pitch Error."""
    f0_pred = get_pitch(wav_pred, mel_pred, hp)
    f0_gt = get_pitch(wav_gt, mel_gt, hp)

    min_len = min(len(f0_pred), len(f0_gt))
    f0_pred = f0_pred[:min_len]
    f0_gt = f0_gt[:min_len]

    voiced_pred = f0_pred > 0
    voiced_gt = f0_gt > 0

    # V/UV accuracy
    vuv_accuracy = np.mean(voiced_pred == voiced_gt)

    # Metrics on mutually voiced frames
    both_voiced = voiced_pred & voiced_gt
    results = {
        "f0_rmse": np.nan,
        "f0_pearson": np.nan,
        "vuv_accuracy": vuv_accuracy,
        "gpe": np.nan,
    }

    if both_voiced.sum() < 2:
        return results, f0_pred, f0_gt

    f0_p = f0_pred[both_voiced]
    f0_g = f0_gt[both_voiced]

    results["f0_rmse"] = np.sqrt(np.mean((f0_p - f0_g) ** 2))
    results["f0_pearson"] = pearsonr(f0_p, f0_g).statistic
    # GPE: fraction of voiced frames with >20% relative error
    relative_err = np.abs(f0_p - f0_g) / f0_g
    results["gpe"] = np.mean(relative_err > 0.2)

    return results, f0_pred, f0_gt


def compute_mel_metrics(wav_pred, wav_gt, hp):
    """Mel L1 distance and SSIM."""
    mel_pred = librosa_wav2spec(
        wav_pred,
        fft_size=hp["fft_size"],
        hop_size=hp["hop_size"],
        win_length=hp["win_size"],
        num_mels=hp["audio_num_mel_bins"],
        fmin=hp["fmin"],
        fmax=hp["fmax"],
        sample_rate=hp["audio_sample_rate"],
        loud_norm=hp.get("loud_norm", False),
    )["mel"]
    mel_gt = librosa_wav2spec(
        wav_gt,
        fft_size=hp["fft_size"],
        hop_size=hp["hop_size"],
        win_length=hp["win_size"],
        num_mels=hp["audio_num_mel_bins"],
        fmin=hp["fmin"],
        fmax=hp["fmax"],
        sample_rate=hp["audio_sample_rate"],
        loud_norm=hp.get("loud_norm", False),
    )["mel"]

    min_len = min(len(mel_pred), len(mel_gt))
    mel_pred = mel_pred[:min_len]
    mel_gt = mel_gt[:min_len]

    mel_l1 = np.mean(np.abs(mel_pred - mel_gt))

    # SSIM: expects [B, C, H, W] tensors
    mel_p_t = torch.from_numpy(mel_pred).float().unsqueeze(0).unsqueeze(0)  # [1,1,T,80]
    mel_g_t = torch.from_numpy(mel_gt).float().unsqueeze(0).unsqueeze(0)
    mel_ssim = compute_ssim(mel_p_t, mel_g_t, window_size=11, size_average=True).item()

    return mel_l1, mel_ssim, mel_pred, mel_gt


def compute_pesq_score(wav_pred, wav_gt, sr):
    """PESQ score (wideband if sr >= 16kHz, else narrowband)."""
    # PESQ requires matching lengths
    min_len = min(len(wav_pred), len(wav_gt))
    wp = wav_pred[:min_len]
    wg = wav_gt[:min_len]

    mode = "wb" if sr >= 16000 else "nb"
    return pesq(sr, wg, wp, mode)


def compute_secs(wav_pred, wav_gt, sr, encoder):
    """Speaker Embedding Cosine Similarity via Resemblyzer."""
    embed_pred = encoder.embed_utterance(preprocess_wav(wav_pred, source_sr=sr))
    embed_gt = encoder.embed_utterance(preprocess_wav(wav_gt, source_sr=sr))
    cos_sim = np.dot(embed_pred, embed_gt) / (
        np.linalg.norm(embed_pred) * np.linalg.norm(embed_gt) + 1e-8
    )
    return cos_sim


# ---------------------------------------------------------------------------
# Pair discovery
# ---------------------------------------------------------------------------

def discover_pairs(wavs_dir):
    """Find matched [P]/[G] wav pairs in gen_dir/wavs/."""
    # Use os.listdir instead of glob to avoid bracket escaping issues
    all_files = sorted(os.listdir(wavs_dir))
    pred_files = [f for f in all_files if f.endswith("[P].wav")]
    pairs = []
    for pred_fn in pred_files:
        gt_fn = pred_fn.replace("[P].wav", "[G].wav")
        pred_path = os.path.join(wavs_dir, pred_fn)
        gt_path = os.path.join(wavs_dir, gt_fn)
        if os.path.exists(gt_path):
            item_name = pred_fn.replace("[P].wav", "")
            pairs.append((item_name, pred_path, gt_path))
    return pairs


def get_speaker(item_name):
    """Extract speaker prefix from item_name (e.g., 'p231' from 'p231_001_mic2')."""
    return item_name.split("_")[0]


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_metric_distributions(df, metric_cols, plots_dir):
    """Violin plots for each metric."""
    n = len(metric_cols)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 5))
    if n == 1:
        axes = [axes]
    for ax, col in zip(axes, metric_cols):
        data = df[col].dropna()
        if len(data) == 0:
            ax.set_title(col)
            continue
        parts = ax.violinplot(data, showmeans=True, showmedians=True)
        for pc in parts["bodies"]:
            pc.set_alpha(0.7)
        ax.set_title(col)
        ax.set_ylabel(col)
        ax.set_xticks([])
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "metric_distributions.png"), dpi=150)
    plt.close(fig)


def plot_per_speaker(df, metric_cols, plots_dir):
    """Grouped bar chart: mean per speaker per metric."""
    if "speaker" not in df.columns:
        return
    speakers = sorted(df["speaker"].unique())
    if len(speakers) < 2:
        return

    n_metrics = len(metric_cols)
    fig, axes = plt.subplots(1, n_metrics, figsize=(max(4 * len(speakers), 6) * n_metrics / max(n_metrics, 3), 5))
    if n_metrics == 1:
        axes = [axes]

    for ax, col in zip(axes, metric_cols):
        means = df.groupby("speaker")[col].mean()
        stds = df.groupby("speaker")[col].std()
        x = range(len(speakers))
        ax.bar(x, [means.get(s, 0) for s in speakers],
               yerr=[stds.get(s, 0) for s in speakers],
               capsize=3, alpha=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(speakers, rotation=45, ha="right")
        ax.set_title(col)
        ax.set_ylabel(col)

    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "per_speaker.png"), dpi=150)
    plt.close(fig)


def plot_f0_scatter(all_f0_pred, all_f0_gt, plots_dir):
    """Scatter plot of predicted vs GT F0 on voiced frames."""
    if len(all_f0_pred) == 0:
        return
    f0p = np.concatenate(all_f0_pred)
    f0g = np.concatenate(all_f0_gt)
    # Keep only mutually voiced
    mask = (f0p > 0) & (f0g > 0)
    f0p, f0g = f0p[mask], f0g[mask]
    if len(f0p) == 0:
        return

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(f0g, f0p, s=1, alpha=0.1)
    lo = min(f0g.min(), f0p.min())
    hi = max(f0g.max(), f0p.max())
    ax.plot([lo, hi], [lo, hi], "r--", linewidth=1, label="y=x")
    ax.set_xlabel("GT F0 (Hz)")
    ax.set_ylabel("Pred F0 (Hz)")
    ax.set_title("F0: Predicted vs Ground Truth")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "f0_scatter.png"), dpi=150)
    plt.close(fig)


def plot_summary_table(agg, plots_dir):
    """Render aggregate metrics as a table figure."""
    overall = agg.get("overall", {})
    if not overall:
        return
    rows = []
    for metric, stats in sorted(overall.items()):
        rows.append([metric, f"{stats['mean']:.4f}", f"{stats['std']:.4f}"])

    fig, ax = plt.subplots(figsize=(6, max(2, 0.4 * len(rows) + 1)))
    ax.axis("off")
    table = ax.table(
        cellText=rows,
        colLabels=["Metric", "Mean", "Std"],
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.4)
    plt.title("Evaluation Summary", fontsize=12, pad=20)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "summary_table.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def _sanitize_for_json(obj):
    """Recursively replace NaN/inf with None for JSON serialization."""
    if isinstance(obj, dict):
        return {k: _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_for_json(v) for v in obj]
    if isinstance(obj, float) and (np.isnan(obj) or np.isinf(obj)):
        return None
    return obj


def aggregate(df, metric_cols):
    """Compute overall and per-speaker mean/std."""
    result = {"overall": {}, "per_speaker": {}}

    for col in metric_cols:
        data = df[col].dropna()
        result["overall"][col] = {
            "mean": float(data.mean()) if len(data) > 0 else None,
            "std": float(data.std()) if len(data) > 0 else None,
            "count": int(len(data)),
        }

    if "speaker" in df.columns:
        for spk in sorted(df["speaker"].unique()):
            spk_df = df[df["speaker"] == spk]
            result["per_speaker"][spk] = {}
            for col in metric_cols:
                data = spk_df[col].dropna()
                result["per_speaker"][spk][col] = {
                    "mean": float(data.mean()) if len(data) > 0 else None,
                    "std": float(data.std()) if len(data) > 0 else None,
                    "count": int(len(data)),
                }

    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _build_raw_gt_map(binary_data_dir, split="test"):
    """Build item_name -> raw wav path mapping from the binary dataset."""
    from utils.commons.indexed_datasets import IndexedDataset
    ds = IndexedDataset(os.path.join(binary_data_dir, split))
    gt_map = {}
    for i in range(len(ds)):
        item = ds[i]
        name = item["item_name"]
        wav_fn = item.get("wav_fn")
        if wav_fn and os.path.exists(wav_fn):
            gt_map[name] = wav_fn
        else:
            # Try reconstructing path from naming convention
            spk = name.split("_")[0]
            candidate = f"data/audio/{spk}/{name}.wav"
            if os.path.exists(candidate):
                gt_map[name] = candidate
    return gt_map


def main():
    parser = argparse.ArgumentParser(description="Evaluate Conan VC outputs")
    parser.add_argument("--gen-dir", required=True, help="Path to generated output directory")
    parser.add_argument("--output-dir", default=None, help="Where to save eval results (default: {gen-dir}/eval)")
    parser.add_argument("--config", default="egs/conan_emformer.yaml", help="YAML config for audio params")
    parser.add_argument("--raw-gt", action="store_true",
                        help="Use raw GT audio from binary dataset instead of vocoder-resynthesized [G] wavs")
    args = parser.parse_args()

    # Load hparams from config
    hp = set_hparams(config=args.config, print_hparams=False)

    sr = hp["audio_sample_rate"]
    hop = hp["hop_size"]

    wavs_dir = os.path.join(args.gen_dir, "wavs")
    pairs = discover_pairs(wavs_dir)
    if not pairs:
        print(f"No [P]/[G] wav pairs found in {wavs_dir}")
        sys.exit(1)
    print(f"Found {len(pairs)} evaluation pairs")

    # Optionally use raw GT audio instead of vocoder-resynthesized [G]
    raw_gt_map = {}
    if args.raw_gt:
        print("Building raw GT audio mapping...")
        raw_gt_map = _build_raw_gt_map(hp["binary_data_dir"], "test")
        print(f"  Mapped {len(raw_gt_map)} items to raw GT audio")

    output_dir = args.output_dir or os.path.join(args.gen_dir, "eval")
    plots_dir = os.path.join(output_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    # Load Resemblyzer encoder once
    print("Loading speaker encoder...")
    spk_encoder = VoiceEncoder(device="cpu")

    # Per-sample evaluation
    records = []
    all_f0_pred = []
    all_f0_gt = []

    for item_name, pred_path, gt_path in tqdm(pairs, desc="Evaluating"):
        wav_pred, _ = librosa.load(pred_path, sr=sr)
        if item_name in raw_gt_map:
            wav_gt, _ = librosa.load(raw_gt_map[item_name], sr=sr)
        else:
            wav_gt, _ = librosa.load(gt_path, sr=sr)

        record = {"item_name": item_name, "speaker": get_speaker(item_name)}

        # MCD
        record["mcd"] = compute_mcd(wav_pred, wav_gt, sr, hop, hp)

        # Mel metrics (L1, SSIM)
        mel_l1, mel_ssim, mel_pred, mel_gt = compute_mel_metrics(wav_pred, wav_gt, hp)
        record["mel_l1"] = mel_l1
        record["mel_ssim"] = mel_ssim

        # F0 metrics
        f0_results, f0_pred, f0_gt = compute_f0_metrics(wav_pred, wav_gt, mel_pred, mel_gt, hp)
        record.update(f0_results)
        all_f0_pred.append(f0_pred)
        all_f0_gt.append(f0_gt)

        # PESQ
        record["pesq"] = compute_pesq_score(wav_pred, wav_gt, sr)

        # SECS
        record["secs"] = compute_secs(wav_pred, wav_gt, sr, spk_encoder)

        records.append(record)

    # Build DataFrame
    df = pd.DataFrame(records)
    metric_cols = ["mcd", "mel_l1", "mel_ssim", "f0_rmse", "f0_pearson", "vuv_accuracy", "gpe", "pesq", "secs"]

    # Aggregate
    agg = aggregate(df, metric_cols)

    # Save results
    df.to_csv(os.path.join(output_dir, "per_sample.csv"), index=False)

    npz_data = {col: df[col].values for col in metric_cols}
    npz_data["item_name"] = df["item_name"].values
    npz_data["speaker"] = df["speaker"].values
    np.savez(os.path.join(output_dir, "per_sample.npz"), **npz_data)

    with open(os.path.join(output_dir, "metrics.json"), "w") as f:
        json.dump(_sanitize_for_json(agg), f, indent=2)

    # Plots
    plot_metric_distributions(df, metric_cols, plots_dir)
    plot_per_speaker(df, metric_cols, plots_dir)
    plot_f0_scatter(all_f0_pred, all_f0_gt, plots_dir)
    plot_summary_table(agg, plots_dir)

    # Print summary
    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)
    for metric in metric_cols:
        stats = agg["overall"].get(metric, {})
        mean = stats.get("mean")
        std = stats.get("std")
        if mean is not None:
            print(f"  {metric:<15s}  {mean:>8.4f} +/- {std:>7.4f}")
        else:
            print(f"  {metric:<15s}  N/A")
    print("=" * 60)
    print(f"\nResults saved to {output_dir}")


if __name__ == "__main__":
    main()
