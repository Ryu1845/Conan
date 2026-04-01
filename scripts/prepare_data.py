"""
Full data preparation pipeline for Conan voice conversion.
Steps:
  1. Discover and resample audio to 16kHz
  2. Extract HuBERT tokens via s3prl (streaming, no batching)
  3. Extract speaker embeddings via Resemblyzer
  4. Build metadata.json and spker_set.json

Designed to handle 248K+ files without OOM.
"""

import argparse
import json
import os
import math
import glob
import gc
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
import torchaudio
from tqdm import tqdm


def discover_audio_files(raw_dir):
    """Find all wav/flac files from VCTK and LibriTTS-R."""
    files = []
    for ext in ("*.wav", "*.flac"):
        files.extend(glob.glob(os.path.join(raw_dir, "**", ext), recursive=True))
    mic1_files = {f for f in files if "_mic1" in os.path.basename(f)}
    if mic1_files:
        files = [f for f in files if f not in mic1_files]
    return sorted(files)


def get_item_name(filepath):
    return Path(filepath).stem


def get_speaker_prefix(item_name):
    return item_name.split("_", 1)[0]


def resample_and_save(src_path, dst_path, target_sr=16000):
    if os.path.exists(dst_path):
        return dst_path
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    wav, sr = librosa.load(src_path, sr=target_sr, mono=True)
    sf.write(dst_path, wav, target_sr)
    return dst_path


def prepare_16k_audio(raw_dir, out_dir, target_sr=16000):
    audio_files = discover_audio_files(raw_dir)
    print(f"Found {len(audio_files)} audio files")
    results = []
    for fpath in tqdm(audio_files, desc="Resampling to 16kHz"):
        item_name = get_item_name(fpath)
        spk = get_speaker_prefix(item_name)
        dst = os.path.join(out_dir, spk, f"{item_name}.wav")
        resample_and_save(fpath, dst, target_sr)
        results.append((item_name, dst))
    return results


def extract_hubert_tokens(wav_paths, token_cache, device="cuda",
                          n_clusters=100, kmeans_sample_rate=10,
                          save_every=10000):
    """
    Extract HuBERT features one file at a time, fit k-means incrementally,
    then assign tokens. Saves progress to avoid re-doing work on crash.
    """
    import s3prl.hub as hub
    from sklearn.cluster import MiniBatchKMeans

    # Phase 1: Extract features and fit k-means incrementally
    feat_dir = token_cache + "_feats"
    kmeans_path = token_cache + "_kmeans.npy"
    os.makedirs(feat_dir, exist_ok=True)

    print("Loading HuBERT model...")
    model = getattr(hub, "hubert")().to(device)
    model.eval()

    # Fit k-means incrementally while extracting
    kmeans = MiniBatchKMeans(n_clusters=n_clusters, batch_size=5000,
                            random_state=42, n_init=3)
    kmeans_fitted = False
    kmeans_buffer = []
    kmeans_buffer_size = 0
    KMEANS_FLUSH = 50000  # partial_fit every N frames

    extracted = 0
    skipped = 0
    for item_name, wpath in tqdm(wav_paths, desc="Extracting HuBERT"):
        npy_path = os.path.join(feat_dir, f"{item_name}.npy")
        if os.path.exists(npy_path):
            # Already extracted, but still feed subsampled frames to k-means
            if not kmeans_fitted:
                feat = np.load(npy_path)
                kmeans_buffer.append(feat[::kmeans_sample_rate])
                kmeans_buffer_size += len(feat[::kmeans_sample_rate])
            skipped += 1
        else:
            try:
                wav, sr = torchaudio.load(wpath)
                if sr != 16000:
                    wav = torchaudio.functional.resample(wav, sr, 16000)
                wav = wav.squeeze(0)
                n_samples = wav.shape[0]

                with torch.no_grad():
                    out = model([wav.to(device)])
                    hidden = out["hidden_states"][-1][0].cpu().numpy()

                n_frames = math.ceil(n_samples / 320)
                feat = hidden[:n_frames]
                np.save(npy_path, feat.astype(np.float16))

                if not kmeans_fitted:
                    kmeans_buffer.append(feat[::kmeans_sample_rate])
                    kmeans_buffer_size += len(feat[::kmeans_sample_rate])

                extracted += 1
            except Exception as e:
                print(f"  Skip {item_name}: {e}")
                continue

        # Partial fit k-means periodically
        if not kmeans_fitted and kmeans_buffer_size >= KMEANS_FLUSH:
            buf = np.concatenate(kmeans_buffer, axis=0)
            kmeans.partial_fit(buf)
            kmeans_buffer = []
            kmeans_buffer_size = 0

        # Free GPU cache periodically
        if (extracted + skipped) % 1000 == 0:
            torch.cuda.empty_cache()

    # Final k-means fit
    if kmeans_buffer:
        buf = np.concatenate(kmeans_buffer, axis=0)
        kmeans.partial_fit(buf)

    del model
    torch.cuda.empty_cache()
    gc.collect()

    print(f"HuBERT extraction: {extracted} new, {skipped} cached")
    print(f"K-means fitted with {n_clusters} clusters")

    # Phase 2: Assign tokens
    print("Assigning HuBERT tokens...")
    token_dict = {}
    for item_name, wpath in tqdm(wav_paths, desc="Quantizing"):
        npy_path = os.path.join(feat_dir, f"{item_name}.npy")
        if not os.path.exists(npy_path):
            continue
        feat = np.load(npy_path).astype(np.float32)
        tokens = kmeans.predict(feat)
        token_dict[item_name] = " ".join(str(t) for t in tokens)

    # Save
    with open(token_cache, "w") as f:
        json.dump(token_dict, f)
    print(f"Saved {len(token_dict)} token entries to {token_cache}")

    return token_dict


def extract_speaker_embeddings(wav_paths, embed_cache, device="cuda",
                                save_every=5000):
    """Extract speaker embeddings one at a time, saving progress."""
    from resemblyzer import VoiceEncoder, preprocess_wav

    # Load partial progress
    if os.path.exists(embed_cache):
        with open(embed_cache) as f:
            results = json.load(f)
        print(f"Resuming speaker embeddings: {len(results)} already done")
    else:
        results = {}

    print("Loading Resemblyzer VoiceEncoder...")
    encoder = VoiceEncoder(device)

    count = 0
    for item_name, wpath in tqdm(wav_paths, desc="Extracting speaker embeddings"):
        if item_name in results:
            continue
        try:
            wav = preprocess_wav(wpath)
            if len(wav) < 1600:
                continue
            embed = encoder.embed_utterance(wav)
            results[item_name] = " ".join(f"{x}" for x in embed)
            count += 1
        except Exception as e:
            print(f"  Skip {item_name}: {e}")
            continue

        if count % save_every == 0 and count > 0:
            with open(embed_cache, "w") as f:
                json.dump(results, f)
            print(f"  Checkpoint: {len(results)} embeddings saved")

    with open(embed_cache, "w") as f:
        json.dump(results, f)
    print(f"Saved {len(results)} speaker embeddings")

    return results


def build_metadata(wav_paths, hubert_tokens, spk_embeds):
    metadata = []
    for item_name, wpath in wav_paths:
        if item_name not in hubert_tokens:
            continue
        dur = librosa.get_duration(filename=wpath)
        if dur < 0.5 or dur > 30.0:
            continue
        entry = {
            "item_name": item_name,
            "wav_fn": os.path.abspath(wpath),
            "hubert": hubert_tokens[item_name],
            "duration": round(dur, 3),
            "spk_embed": spk_embeds.get(item_name, "0.0 0.0"),
        }
        metadata.append(entry)
    return metadata


def build_spker_set(metadata):
    speakers = sorted(set(get_speaker_prefix(e["item_name"]) for e in metadata))
    return {spk: idx for idx, spk in enumerate(speakers)}


def main():
    parser = argparse.ArgumentParser(description="Prepare data for Conan training")
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--out-dir", default="data/audio")
    parser.add_argument("--processed-dir", default="data/processed/vc")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--skip-resample", action="store_true",
                        help="Skip resampling if audio already at 16kHz")
    parser.add_argument("--n-clusters", type=int, default=100,
                        help="Number of k-means clusters for HuBERT quantization")
    args = parser.parse_args()

    os.makedirs(args.processed_dir, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)

    # Step 1: Resample audio
    print("=" * 60)
    print("Step 1: Discovering and resampling audio to 16kHz")
    print("=" * 60)
    if args.skip_resample:
        wav_paths = []
        for f in sorted(glob.glob(os.path.join(args.out_dir, "**", "*.wav"), recursive=True)):
            wav_paths.append((get_item_name(f), f))
        print(f"Found {len(wav_paths)} pre-resampled files")
    else:
        wav_paths = prepare_16k_audio(args.raw_dir, args.out_dir)
    print(f"Total audio files: {len(wav_paths)}")

    # Step 2: Extract HuBERT tokens (streaming, no batching)
    print("=" * 60)
    print("Step 2: Extracting HuBERT tokens")
    print("=" * 60)
    token_cache = os.path.join(args.processed_dir, "_hubert_tokens.json")

    if os.path.exists(token_cache):
        print(f"Loading cached HuBERT tokens from {token_cache}")
        with open(token_cache) as f:
            hubert_tokens = json.load(f)
    else:
        hubert_tokens = extract_hubert_tokens(
            wav_paths, token_cache, device=args.device,
            n_clusters=args.n_clusters
        )

    # Step 3: Extract speaker embeddings
    print("=" * 60)
    print("Step 3: Extracting speaker embeddings")
    print("=" * 60)
    embed_cache = os.path.join(args.processed_dir, "_spk_embeds.json")
    spk_embeds = extract_speaker_embeddings(wav_paths, embed_cache, device=args.device)

    # Step 4: Build metadata
    print("=" * 60)
    print("Step 4: Building metadata.json and spker_set.json")
    print("=" * 60)
    metadata = build_metadata(wav_paths, hubert_tokens, spk_embeds)
    spker_set = build_spker_set(metadata)

    meta_path = os.path.join(args.processed_dir, "metadata_vctk_librittsr_gt.json")
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"Saved {len(metadata)} entries to {meta_path}")

    with open(os.path.join(args.processed_dir, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    spker_path = os.path.join(args.processed_dir, "spker_set.json")
    with open(spker_path, "w") as f:
        json.dump(spker_set, f, indent=2)
    print(f"Saved {len(spker_set)} speakers to {spker_path}")

    print("=" * 60)
    print("Done! Next steps:")
    print("  1. Extract F0: PYTHONPATH=. uv run python utils/extract_f0_rmvpe.py --config egs/conan.yaml --batch-size 80")
    print("  2. Binarize:   PYTHONPATH=. uv run python data_gen/tts/runs/binarize.py --config egs/conan.yaml")
    print("=" * 60)


if __name__ == "__main__":
    main()
