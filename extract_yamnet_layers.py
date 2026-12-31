"""Outputs of INNER YAMNet layers (not only the final 1024 embedding), for every clip.

Uses Google's Keras version of YAMNet (same weights as the TF Hub one), where every layer can be read:
    https://github.com/tensorflow/models/tree/master/research/audioset/yamnet
Files are downloaded once into models/yamnet_keras/.

Per 0.96 s patch, layer L gives (time, freq, channels), e.g. layer 5 = 12 x 8 x 256.
We average over TIME only and keep the frequency bands -> freq * channels numbers per frame
(layer 5: 8 * 256 = 2048). Same frames and clip order as globe_v3/emb, so the same split applies.

Output per layer (offsets are the same as globe_v3/emb/offsets.npy):
    globe_v3/ylayers/layer5.npy   float16 (total_frames, 2048)
    globe_v3/ylayers/layer9.npy   float16 (total_frames, 2048)

    .venv/Scripts/python.exe extract_yamnet_layers.py
"""
import os, sys, time, urllib.request
import numpy as np, pandas as pd, soundfile as sf

LAYERS = [5, 9]                       # which YAMNet layers to save (1-14)
OUT = "globe_v3"
DST = os.path.join(OUT, "ylayers")
SRC = os.path.join("models", "yamnet_keras")
SHARD = 1000
FILES = {
    "yamnet.py":   "https://raw.githubusercontent.com/tensorflow/models/master/research/audioset/yamnet/yamnet.py",
    "params.py":   "https://raw.githubusercontent.com/tensorflow/models/master/research/audioset/yamnet/params.py",
    "features.py": "https://raw.githubusercontent.com/tensorflow/models/master/research/audioset/yamnet/features.py",
    "yamnet.h5":   "https://storage.googleapis.com/audioset/yamnet.h5",
}
os.makedirs(DST, exist_ok=True); os.makedirs(SRC, exist_ok=True)


def download():
    for name, url in FILES.items():
        p = os.path.join(SRC, name)
        if not os.path.exists(p):
            print("downloading", name); urllib.request.urlretrieve(url, p)


def load_model(weights=True):
    sys.path.insert(0, SRC)
    import tensorflow as tf
    import params as yparams, yamnet as ymodel
    from tf_keras import Model
    P = yparams.Params()
    frames = ymodel.yamnet_frames_model(P)
    if weights: frames.load_weights(os.path.join(SRC, "yamnet.h5"))
    outs = [frames.get_layer(f"layer{L}/pointwise_conv/relu" if L > 1 else "layer1/relu").output for L in LAYERS]
    model = Model(frames.input, outs + [frames.outputs[1]])            # chosen layers + final embedding (for checking)
    fn = tf.function(model, input_signature=[tf.TensorSpec([None], tf.float32)])
    def run(x):
        res = [r.numpy() for r in fn(x)]
        feats = [r.mean(axis=1).reshape(len(r), -1) for r in res[:-1]]  # (patches, t, f, c) -> mean over t -> (patches, f*c)
        return feats, res[-1]
    return run


def main():
    man = pd.read_csv(os.path.join(OUT, "emb", "manifest.csv"))      # same clips/order as YAMNet embeddings
    O = np.load(os.path.join(OUT, "emb", "offsets.npy"))
    n_shards = (len(man) + SHARD - 1) // SHARD
    shard_path = lambda s: os.path.join(DST, f"shard_{s:04d}.npz")
    todo = [s for s in range(n_shards) if not os.path.exists(shard_path(s))]
    print(f"{len(man)} clips, layers {LAYERS}, {n_shards} shards, {len(todo)} to do", flush=True)

    if todo:
        download()
        run = load_model()
        # check: Keras YAMNet must give the same final embedding as the TF Hub one you already have
        E_hub = np.load(os.path.join(OUT, "emb", "embeddings.npy"), mmap_mode="r")
        x, _ = sf.read(os.path.join(OUT, man.path[0]), dtype="float32")
        _, e = run(x if x.ndim == 1 else x.mean(1))
        ref = np.asarray(E_hub[O[0]:O[1]], np.float32)
        diff = np.abs(e - ref).max() if e.shape == ref.shape else float("inf")
        print(f"check vs TF Hub embeddings: shapes {e.shape} / {ref.shape}, max diff {diff:.4f}", flush=True)
        if not diff < 0.05: sys.exit("Keras YAMNet does not match the TF Hub embeddings, stopping.")

        t0, done = time.time(), 0
        for s in todo:
            per_layer = [[] for _ in LAYERS]
            for k, p in enumerate(man.path.iloc[s * SHARD:(s + 1) * SHARD]):
                i = s * SHARD + k
                x, sr = sf.read(os.path.join(OUT, p), dtype="float32")
                if x.ndim > 1: x = x.mean(axis=1)
                feats, _ = run(x)
                assert len(feats[0]) == O[i + 1] - O[i], f"{p}: frame count differs from embeddings"
                for j, f in enumerate(feats): per_layer[j].append(f.astype(np.float16))
            tmp = shard_path(s) + ".tmp.npz"
            np.savez(tmp, **{f"layer{L}": np.concatenate(per_layer[j]) for j, L in enumerate(LAYERS)})
            os.replace(tmp, shard_path(s))
            done += 1; el = time.time() - t0
            print(f"[{done}/{len(todo)}] shard {s:04d} ok | {el / 60:.1f} min, "
                  f"eta {el / done * (len(todo) - done) / 60:.0f} min", flush=True)

    for L in LAYERS:
        A = np.concatenate([np.load(shard_path(s))[f"layer{L}"] for s in range(n_shards)])
        if len(A) != O[-1]: sys.exit(f"layer{L}: {len(A)} frames, embeddings have {O[-1]}")
        np.save(os.path.join(DST, f"layer{L}.npy"), A)
        print(f"done: layer{L} {A.shape} -> {os.path.join(DST, f'layer{L}.npy')}")


if __name__ == "__main__":
    main()
