"""YAMNet embeddings for every clip in globe_v3/manifest.csv.

Audio is already 16 kHz mono FLAC (from prepare_data.py), so it goes straight into YAMNet.
Each clip -> (frames, 1024) float16. Saved in shards of 1000 clips, so you can stop and rerun:
finished shards are skipped. At the end all shards are joined into:

    globe_v3/emb/embeddings.npy   (all frames of all clips, stacked)  float16 (total_frames, 1024)
    globe_v3/emb/offsets.npy      clip i = embeddings[offsets[i]:offsets[i+1]]
    globe_v3/emb/manifest.csv     same rows/order as the embeddings (+ n_frames column)

    .venv/Scripts/python.exe extract_embeddings.py
"""
import os, sys, time
import numpy as np, pandas as pd, soundfile as sf

OUT = "globe_v3"
EMB = os.path.join(OUT, "emb")
SHARD = 1000
os.makedirs(EMB, exist_ok=True)


def load_model():
    import tensorflow as tf, tensorflow_hub as hub
    yam = hub.load("https://tfhub.dev/google/yamnet/1")
    fn = tf.function(lambda x: yam(x)[1], input_signature=[tf.TensorSpec([None], tf.float32)])  # no retracing per length
    return lambda x: fn(x).numpy()


def main():
    man = pd.read_csv(os.path.join(OUT, "manifest.csv"))
    n_shards = (len(man) + SHARD - 1) // SHARD
    shard_path = lambda s: os.path.join(EMB, f"shard_{s:04d}.npz")
    todo = [s for s in range(n_shards) if not os.path.exists(shard_path(s))]
    print(f"{len(man)} clips, {n_shards} shards, {len(todo)} to do", flush=True)

    if todo:
        yamnet = load_model()
        t0, done = time.time(), 0
        for s in todo:
            embs, lens = [], []
            for p in man.path.iloc[s * SHARD:(s + 1) * SHARD]:
                x, sr = sf.read(os.path.join(OUT, p), dtype="float32")
                if x.ndim > 1: x = x.mean(axis=1)
                assert sr == 16000, f"{p}: {sr} Hz, expected 16000"
                e = yamnet(x).astype(np.float16)                 # (frames, 1024)
                embs.append(e); lens.append(len(e))
            tmp = shard_path(s) + ".tmp.npz"
            np.savez(tmp, emb=np.concatenate(embs), lens=np.array(lens))
            os.replace(tmp, shard_path(s))                       # atomic "done" marker
            done += 1; el = time.time() - t0
            print(f"[{done}/{len(todo)}] shard {s:04d} ok | {el / 60:.1f} min, "
                  f"eta {el / done * (len(todo) - done) / 60:.0f} min", flush=True)

    # join shards
    embs, lens = [], []
    for s in range(n_shards):
        z = np.load(shard_path(s)); embs.append(z["emb"]); lens.append(z["lens"])
    lens = np.concatenate(lens)
    if len(lens) != len(man): sys.exit(f"shards hold {len(lens)} clips, manifest has {len(man)}")
    np.save(os.path.join(EMB, "embeddings.npy"), np.concatenate(embs))
    np.save(os.path.join(EMB, "offsets.npy"), np.concatenate([[0], np.cumsum(lens)]))
    man.assign(n_frames=lens).to_csv(os.path.join(EMB, "manifest.csv"), index=False)
    print(f"\ndone: {len(man)} clips, {lens.sum()} frames, frames per clip min {lens.min()} / "
          f"mean {lens.mean():.1f} / max {lens.max()}")


if __name__ == "__main__":
    main()
