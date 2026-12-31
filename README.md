# Accent classification with frozen YAMNet (AI 360 group project)

Can a small, general audio model — Google's [YAMNet](https://github.com/tensorflow/models/tree/master/research/audioset/yamnet) —
tell English accents apart, especially non-native ones, **for speakers it has never heard**?

We train small heads (MLP, LSTM, Bi-LSTM + attention, Transformer) on **frozen** YAMNet features from
13 accent classes of [GLOBE V3](https://huggingface.co/datasets/MushanW/GLOBE_V3) (79,745 clips, 113.8 h),
and compare them with frozen **wav2vec 2.0** features and with **AccentNet**, our own small CNN (616k parameters) trained from scratch
on log-mel spectrograms.

## Main results (speaker-disjoint test set, 13 classes, chance = 0.077)

| Features | Head | Test acc | Test bal. acc | Test macro-F1 |
|---|---|---|---|---|
| YAMNet final embedding (1024) | MLP (baseline) | 0.198 | 0.114 | 0.103 |
| YAMNet layer 5 (2048) | MLP | 0.349 | 0.206 | 0.186 |
| YAMNet layer 5 (2048) | LSTM | 0.264 | 0.174 | 0.148 |
| YAMNet layer 5 (2048) | Bi-LSTM + attention | 0.313 | 0.188 | 0.165 |
| YAMNet layer 5 (2048) | Transformer (1 layer) | 0.326 | 0.178 | 0.166 |
| YAMNet layer 9 (2048) | MLP | 0.320 | 0.179 | 0.168 |
| wav2vec2-base layer 8 (768) | MLP | **0.528** | **0.342** | **0.328** |
| log-mel, from scratch | AccentNet (ours, mean ± std of 3 seeds) | 0.426 ± 0.020 | 0.283 ± 0.030 | 0.250 ± 0.017 |

![Confusion matrices for AccentNet and wav2vec2](figures/confusion_matrices.png)

Findings:
- On **unseen speakers** the standard recipe (final YAMNet embedding + MLP) is weak. Much higher scores on
  splits that share speakers between train and test come from recognising *voices*, not accents.
- An **inner YAMNet layer** (layer 5) clearly beats the final embedding.
- **Sequence heads** (LSTM, Bi-LSTM + attention, Transformer) do not clearly beat an MLP.
- **wav2vec2** features with the same MLP are ~3× better than the YAMNet baseline: the frozen YAMNet features are the bottleneck.
- **AccentNet** beats every YAMNet setup while being about 150× smaller than wav2vec2.

Full write-up: [`report/final_report.pdf`](report/final_report.pdf) (student IDs and teammates' names removed). Raw numbers: `results/`.

## Repository layout

| Path | What it is |
|---|---|
| `download_dataset.py` | **Teammates start here.** Downloads exactly the team's 79,745 clips listed in `data/manifest.csv.gz` (same files, same order, same processing). Resumable. |
| `prepare_data.py` | (How the subset was originally made.) Picks the 13 accent classes from GLOBE V3 (keyword rules on the self-reported accent), max 10k clips per class, downloads only those clips, saves 16 kHz mono FLAC + `globe_v3/manifest.csv`. Resumable. |
| `extract_embeddings.py` | Frozen YAMNet (TF Hub) → `(frames, 1024)` per clip → `globe_v3/emb/`. CPU, ~1 h. Resumable. |
| `extract_yamnet_layers.py` | Inner YAMNet layers (default 5 and 9) from Google's Keras YAMNet, averaged over time → `(frames, 2048)` → `globe_v3/ylayers/`. Checks it matches the TF Hub embedding. |
| `extract_wav2vec.py` | Frozen wav2vec2-base, all 13 layers averaged over time → `(clips, 13, 768)` → `globe_v3/w2v/means.npy`. GPU. Resumable. |
| `accent_lib.py` | PyTorch: split, batching with padding masks, per-epoch class cap, weighted loss, training loop (early stopping on val macro-F1), models (MLP, Bi-LSTM + attention, Transformer). |
| `train_accentnet.py` | AccentNet: model, training and ablations. The version in the table is `--conv full`. Resumable. |
| `train_mel_cnn.py` | Earlier from-scratch 2D ResNet; also provides the log-mel front end that `train_accentnet.py` imports. |
| `01_globe_v2_pilot.ipynb` | First experiments on GLOBE V2 (Colab/Keras), incl. the random-split vs speaker-split comparison. |
| `02_globe_v3_experiments.ipynb` | Main experiments on GLOBE V3: label scan, baselines, deeper MLPs, wav2vec2 layers, LSTM/Transformer, YAMNet inner layers. |
| `data/manifest.csv.gz` | The exact 79,745 clips used (class, raw label, official split, Common Voice file name, …). |
| `results/` | Result tables: AccentNet runs, wav2vec2 layer sweep, YAMNet layer 5 heads, per-class recall. |
| `figures/` | Confusion matrices and the layer 5 model comparison. |
| `report/` | Final report (PDF). |

Audio, embeddings and model caches are **not** in the repo (about 14 GB); the scripts recreate them.

## How to reproduce

```bash
python -m venv .venv && .venv/Scripts/activate          # Windows (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
# PyTorch with CUDA: get the exact command from https://pytorch.org/get-started/locally/

# 1. download the exact same 13-class subset (16 kHz FLAC, ~7 GB on disk, reads ~37 GB, resumable)
python download_dataset.py
# 2. features
python extract_embeddings.py        # YAMNet final embedding (CPU)
python extract_yamnet_layers.py     # YAMNet layers 5 and 9 (CPU)
python extract_wav2vec.py           # wav2vec2-base (GPU)
# 3. train / evaluate: run the cells of 02_globe_v3_experiments.ipynb, then AccentNet (GPU, ~30 min per seed)
python train_accentnet.py --conv full --seed 0
```

**Split.** GLOBE V3 has no speaker IDs. Test = the official Common Voice dev + test clips (different speakers
from train). Validation = 10 % of the train *recording sessions* per class (clips whose Common Voice IDs are close);
it can share speakers with train, so it is only used to pick the epoch — always report the test numbers.

## Team

Ajitesh Singh and two teammates — group project for UBC AI 360: Deep Learning.

## Data and model licences

GLOBE V3 is CC0 (built from Mozilla Common Voice). YAMNet is Apache-2.0 (TensorFlow Model Garden).
wav2vec2-base (`facebook/wav2vec2-base`) is Apache-2.0.
