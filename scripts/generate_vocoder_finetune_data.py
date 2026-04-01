"""
Generate vocoder fine-tuning data by running Conan inference on training data.

Produces a new binary dataset where:
  - mel = Conan's predicted mel (what the vocoder will see at inference time)
  - wav = original ground-truth audio (what the vocoder should produce)

This closes the train-test mismatch: the vocoder learns to handle Conan's
output distribution instead of only clean GT mels.

Usage:
    CUDA_VISIBLE_DEVICES=0 uv run python scripts/generate_vocoder_finetune_data.py \
        --config egs/conan_emformer.yaml --exp_name conan_training \
        --out-dir data/binary/vc_vocoder_ft
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils.commons.hparams import hparams, set_hparams
from utils.commons.ckpt_utils import load_ckpt
from utils.commons.indexed_datasets import IndexedDataset, IndexedDatasetBuilder
from modules.Conan.Conan import Conan


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--exp_name", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--splits", default="train,valid,test", help="Comma-separated splits")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    hp = set_hparams(config=args.config, exp_name=args.exp_name, print_hparams=False)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Build and load Conan model
    print("Loading Conan model...")
    model = Conan(0, hp)
    load_ckpt(model, hp["work_dir"], strict=False)
    model.eval().to(device)

    src_dir = hp["binary_data_dir"]
    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)

    for split in args.splits.split(","):
        split = split.strip()
        src_ds = IndexedDataset(f"{src_dir}/{split}")
        lengths_path = f"{src_dir}/{split}_lengths.npy"
        spk_ids_path = f"{src_dir}/{split}_spk_ids.npy"

        n = len(src_ds)
        print(f"\n=== Processing {split}: {n} items ===")

        builder = IndexedDatasetBuilder(f"{out_dir}/{split}")
        new_lengths = []
        new_spk_ids = []

        has_spk_ids = os.path.exists(spk_ids_path)
        if has_spk_ids:
            orig_spk_ids = np.load(spk_ids_path)

        for i in tqdm(range(n), desc=split):
            item = src_ds[i]
            content = item.get("content")
            if content is None:
                # Fall back to hubert tokens if content field is named differently
                content = item.get("hubert")
            if content is None:
                # No content tokens — can't run Conan, skip
                continue

            mel_gt = item["mel"]  # [T, 80]
            wav_gt = item["wav"]  # [T_audio]

            # Prepare input tensors
            if isinstance(content, np.ndarray):
                content_t = torch.from_numpy(content).long().unsqueeze(0).to(device)
            else:
                content_t = torch.LongTensor(content).unsqueeze(0).to(device)

            mel_t = torch.from_numpy(mel_gt).float().unsqueeze(0).to(device)

            with torch.no_grad():
                output = model(
                    content=content_t,
                    spk_embed=None,
                    target=mel_t,
                    ref=mel_t,
                    f0=None,
                    uv=None,
                    infer=True,
                    global_steps=200000,
                )
                mel_pred = output["mel_out"][0].cpu().numpy()  # [T_pred, 80]

            # Align mel_pred length to match wav: T_mel = len(wav) // hop_size
            hop = hp["hop_size"]
            expected_mel_len = len(wav_gt) // hop
            if len(mel_pred) >= expected_mel_len:
                mel_pred = mel_pred[:expected_mel_len]
            else:
                # Pad with last frame if prediction is shorter
                pad_len = expected_mel_len - len(mel_pred)
                mel_pred = np.concatenate(
                    [mel_pred, np.tile(mel_pred[-1:], (pad_len, 1))], axis=0
                )
            # Trim wav to match mel exactly
            wav_aligned = wav_gt[: expected_mel_len * hop]

            new_item = {
                "item_name": item["item_name"],
                "mel": mel_pred.astype(np.float32),
                "wav": wav_aligned,
            }
            if "f0" in item:
                f0 = item["f0"]
                if len(f0) >= expected_mel_len:
                    new_item["f0"] = f0[:expected_mel_len]
                else:
                    new_item["f0"] = np.pad(f0, (0, expected_mel_len - len(f0)))

            builder.add_item(new_item)
            new_lengths.append(expected_mel_len)
            if has_spk_ids and i < len(orig_spk_ids):
                new_spk_ids.append(orig_spk_ids[i])

        builder.finalize()
        np.save(f"{out_dir}/{split}_lengths.npy", np.array(new_lengths))
        if new_spk_ids:
            np.save(f"{out_dir}/{split}_spk_ids.npy", np.array(new_spk_ids))

        print(f"  Wrote {len(new_lengths)} items to {out_dir}/{split}")

    print(f"\nDone. Fine-tuning data at: {out_dir}")


if __name__ == "__main__":
    main()
