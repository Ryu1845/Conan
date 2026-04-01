# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Conan is a chunkwise online zero-shot voice conversion system (ASRU 2025 paper). It converts source speech to match a target speaker's voice in real-time (~80ms latency) using three components:
1. **Stream Content Extractor** (Emformer) — low-latency streaming content encoding
2. **Adaptive Style Encoder** — fine-grained style extraction from reference speech
3. **Causal Shuffle Vocoder** — causal HiFi-GAN with pixel-shuffle upsampling

## Commands

All commands require `PYTHONPATH` to include the repo root. Set with:
```bash
export PYTHONPATH=$(pwd):$PYTHONPATH
```

### Training (3-stage pipeline)

```bash
# Stage 1: Emformer (content extractor)
CUDA_VISIBLE_DEVICES=0 python tasks/run.py --config egs/emformer.yaml --exp_name emformer_training --reset

# Stage 2: Main Conan model (fixes Emformer + Vocoder, trains conversion network)
CUDA_VISIBLE_DEVICES=0 python tasks/run.py --config egs/conan_emformer.yaml --exp_name conan_training --reset

# Stage 3: HiFi-GAN vocoder
CUDA_VISIBLE_DEVICES=0 python tasks/run.py --config egs/hifi_16k320_shuffle.yaml --exp_name hifigan_training --reset
```

### Data Preprocessing

```bash
# Extract F0 features (needed for Stage 2)
python trials/extract_f0_rmvpe.py --config egs/conan.yaml --batch-size 80 --save-dir /path/to/audio

# Binarize dataset (same config works for all stages)
python data_gen/tts/runs/binarize.py --config egs/conan.yaml
```

### Inference

```bash
CUDA_VISIBLE_DEVICES=0 python inference/Conan.py --config egs/conan_emformer.yaml --exp_name conan
```

### CLI flags for tasks/run.py

- `--config`: YAML config file path
- `--exp_name`: experiment name (determines checkpoint directory under `checkpoints/`)
- `--reset`: start training from scratch
- `--infer`: run inference mode
- `--validate`: run validation
- `--remove`: remove old checkpoints
- `--debug`: debug mode
- `-hp`: override hparams inline (e.g., `-hp "lr=0.001"`)

## Architecture

### Code Organization

- **`modules/`** — Neural network model definitions (forward pass, layers)
  - `Conan/Conan.py` — Main model extending FastSpeech; includes content projection, global reference encoder, prosody aligner, causal conv decoder
  - `Emformer/emformer.py` — Emformer distillation model wrapping PyTorch Audio's Emformer; handles streaming state
  - `vocoder/hifigan/` — HiFi-GAN with causal convolutions (`hifigan_causal.py`) and pixel-shuffle upsampling
  - `pe/rmvpe/` — RMVPE pitch extraction

- **`tasks/`** — Training logic (loss computation, optimization, data loading)
  - `run.py` — Entry point; dynamically loads task class from config's `task_cls` field
  - `Conan/Conan.py` → `ConanTask` — Stage 2 training (mel loss, F0 diffusion loss, discriminator)
  - `Emformer/Emformer.py` → `EmformerTask` — Stage 1 training (HuBERT distillation)
  - `vocoder/hifigan.py` → `HifiGanTask` — Stage 3 training

- **`inference/`** — Inference scripts
  - `Conan.py` — `StreamingVoiceConversion` class with chunk-wise streaming inference
  - `Conan_previous.py` — Legacy inference script for separately-trained Emformer

- **`egs/`** — YAML config files; configs inherit via `base_config` key (e.g., `egs/egs_bases/tts/fs.yaml`)

- **`utils/`** — Shared utilities
  - `commons/trainer.py` — Main training loop
  - `commons/hparams.py` — Global hyperparameter dict loaded from YAML configs with inheritance
  - `commons/ckpt_utils.py` — Checkpoint save/load
  - `audio/` — Audio I/O, pitch extraction, alignment

- **`data_gen/`** — Data preprocessing and binarization
  - `conan_binarizer.py` — Converts metadata.json + audio into indexed binary format

### Key Design Patterns

- **Config inheritance**: YAML configs chain via `base_config` field. The global `hparams` dict (from `utils/commons/hparams.py`) is used everywhere — accessed as a module-level dict, not passed as arguments.
- **Task dispatch**: `tasks/run.py` dynamically imports and runs the class specified by `task_cls` in config.
- **Streaming state**: Emformer maintains hidden state across chunks during inference. The sliding context window strategy reprocesses previous context to ensure smooth chunk boundaries.
- **Separation of model vs task**: `modules/` defines architectures (forward pass); `tasks/` defines training procedures (loss, optimizer, data pipeline). Both mirror the same directory structure.

### Audio Parameters (16kHz pipeline)

- Sample rate: 16000 Hz
- Hop size: 320 samples (20ms per frame)
- FFT/window size: 1024
- Mel bins: 80
- Chunk size: 80 frames (~1.6s); 4 HuBERT tokens ≈ 80ms

### Data Format

Metadata is a JSON array in `data/processed/vc/metadata.json`. Each entry has `item_name`, `wav_fn`, `spk_embed` (space-separated floats), `duration`, and `hubert` (space-separated token IDs). See `data/processed/vc/example_metadata.json` for reference.

## Dependencies

Python 3.10+, PyTorch 2.5.1, torchaudio 2.5.1. Full list in `requirements.txt`. Key packages: `s3prl` (HuBERT), `librosa`, `einops`, `torchdyn`, `praat-parselmouth`.
