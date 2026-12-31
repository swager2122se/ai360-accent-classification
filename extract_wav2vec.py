"""wav2vec2-base features for every clip, on the GPU.

For each clip: run wav2vec2-base (frozen), take ALL 13 hidden layers (input layer + 12 transformer layers),
average each layer over time -> (13, 768) per clip. Same clip order as the YAMNet embeddings
(globe_v3/emb/manifest.csv), so the same split and labels apply.

Saved in shards of 2000 clips, so you can stop and rerun (finished shards are skipped). Final output:
    globe_v3/w2v/means.npy    float16 (clips, 13, 768)   clip i, layer L = means[i, L]

    pip install transformers
    .venv/Scripts/python.exe extract_wav2vec.py
"""
import os, sys, time
import numpy as np, pandas as pd, soundfile as sf, torch

MODEL = "facebook/wav2vec2-base"
OUT = "globe_v3"
W2V = os.path.join(OUT, "w2v")
SHARD = 2000
os.makedirs(W2V, exist_ok=True)
device = "cuda" if torch.cuda.is_available() else "cpu"


def load_model():
    from transformers import Wav2Vec2Model
    return Wav2Vec2Model.from_pretrained(MODEL).to(device).eval()


@torch.no_grad()
def clip_means(model, x):
    x = (x - x.mean()) / np.sqrt(x.var() + 1e-7)                  # wav2vec2-base expects zero-mean, unit-variance audio
    inp = torch.from_numpy(x.astype(np.float32))[None].to(device)
    with torch.autocast(device, dtype=torch.float16, enabled=(device == "cuda")):
        hs = model(inp, output_hidden_states=True).hidden_states     # 13 x (1, frames, 768), one frame per 20 ms
    return torch.stack([h[0].float().mean(0) for h in hs]).cpu().numpy().astype(np.float16)   # (13, 768)


def main():
    man = pd.read_csv(os.path.join(OUT, "emb", "manifest.csv"))   # same order as YAMNet embeddings
    n_shards = (len(man) + SHARD - 1) // SHARD
    shard_path = lambda s: os.path.join(W2V, f"shard_{s:03d}.npy")
    todo = [s for s in range(n_shards) if not os.path.exists(shard_path(s))]
    print(f"{len(man)} clips, {n_shards} shards, {len(todo)} to do, device {device}", flush=True)

    if todo:
        model = load_model()
        t0, done = time.time(), 0
        for s in todo:
            out = []
            for p in man.path.iloc[s * SHARD:(s + 1) * SHARD]:
                x, sr = sf.read(os.path.join(OUT, p), dtype="float32")
                if x.ndim > 1: x = x.mean(axis=1)
                assert sr == 16000, f"{p}: {sr} Hz, expected 16000"
                out.append(clip_means(model, x))
            tmp = shard_path(s) + ".tmp.npy"
            np.save(tmp, np.stack(out))
            os.replace(tmp, shard_path(s))                       # atomic "done" marker
            done += 1; el = time.time() - t0
            print(f"[{done}/{len(todo)}] shard {s:03d} ok | {el / 60:.1f} min, "
                  f"eta {el / done * (len(todo) - done) / 60:.0f} min", flush=True)

    means = np.concatenate([np.load(shard_path(s)) for s in range(n_shards)])
    if len(means) != len(man): sys.exit(f"shards hold {len(means)} clips, manifest has {len(man)}")
    np.save(os.path.join(W2V, "means.npy"), means)
    print(f"\ndone: {means.shape} -> {os.path.join(W2V, 'means.npy')}")


if __name__ == "__main__":
    main()
