"""Download EXACTLY the same 13-class GLOBE V3 subset the team uses (79,745 clips), from data/manifest.csv.gz.

The manifest stores, for every clip, which GLOBE V3 parquet file / row group / row it comes from.
This script downloads only those row groups, checks every clip by its Common Voice file name,
and processes the audio exactly like prepare_data.py (mono, 16 kHz, FLAC). Same files, same order,
so embeddings and splits are identical for everyone.

Resumable: each source file writes globe_v3/parts_dl/fXXX.done when finished; rerun to continue.
Output: globe_v3/audio16k/<class>/*.flac  +  globe_v3/manifest.csv  (~7 GB on disk; reads ~37 GB from Hugging Face)

    pip install numpy pandas scipy soundfile pyarrow huggingface_hub
    python download_dataset.py
    python download_dataset.py --classes US England SouthAsia      # optional: only some classes
"""
import argparse, io, os, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from math import gcd

import numpy as np, pandas as pd, pyarrow.parquet as pq, soundfile as sf
from scipy.signal import resample_poly

REPO = "datasets/MushanW/GLOBE_V3"
OUT = "globe_v3"
DONE = os.path.join(OUT, "parts_dl")
SR, N_FILES = 16_000, 187          # 187 parquet files in GLOBE V3 when the manifest was made


def get_fs():
    from huggingface_hub import HfFileSystem
    return HfFileSystem()


def retry(fn, *a, tries=8):
    for t in range(tries):
        try:
            return fn(*a)
        except Exception as e:
            if t == tries - 1:
                raise
            print(f"  retry {t + 1} ({type(e).__name__}: {str(e)[:80]})", flush=True)
            time.sleep(10 * (t + 1))


def to16k(raw):                     # identical to prepare_data.py
    x, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != SR:
        g = gcd(sr, SR)
        x = resample_poly(x, SR // g, sr // g).astype(np.float32)
    return np.clip(x, -1, 1)


def process_file(fs, path, fi, want):
    """Download the needed row groups of one source file and write its clips."""
    with fs.open(path, block_size=8 * 2**20) as fh:
        pf = pq.ParquetFile(fh)
        for g, wg in want.groupby("src_rg"):
            t = pf.read_row_group(int(g), columns=["audio", "common_voice_path"])
            names, audio = t.column("common_voice_path"), t.column("audio")
            for _, w in wg.iterrows():
                r = int(w.src_row)
                if names[r].as_py() != w.cv_path:
                    raise RuntimeError(f"file {fi} rg {g} row {r}: expected {w.cv_path}, got {names[r].as_py()}")
                out = os.path.join(OUT, w.path)
                os.makedirs(os.path.dirname(out), exist_ok=True)
                sf.write(out, to16k(audio[r].as_py()["bytes"]), SR, subtype="PCM_16")
    open(os.path.join(DONE, f"f{fi:03d}.done"), "w").close()   # "finished" marker
    return len(want)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=os.path.join("data", "manifest.csv.gz"))
    ap.add_argument("--classes", nargs="*", help="only these classes (default: all 13)")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()

    man = pd.read_csv(a.manifest)
    sel = man[man.cls.isin(a.classes)] if a.classes else man
    print(f"{len(sel)} clips, {sel.duration_s.sum() / 3600:.1f} h:\n{sel.cls.value_counts().to_string()}", flush=True)
    os.makedirs(DONE, exist_ok=True)

    fs = get_fs()
    files = sorted(fs.glob(f"{REPO}/data/*.parquet"))
    if len(files) != N_FILES:
        sys.exit(f"GLOBE V3 now has {len(files)} files (expected {N_FILES}); the dataset changed, row positions may not match.")
    todo = [fi for fi in sorted(sel.src_file.unique()) if not os.path.exists(os.path.join(DONE, f"f{fi:03d}.done"))]
    print(f"{len(todo)} of {sel.src_file.nunique()} source files to go", flush=True)

    t0, done, n = time.time(), 0, 0
    with ThreadPoolExecutor(a.threads) as ex:
        futs = {ex.submit(retry, process_file, fs, files[fi], fi, sel[sel.src_file == fi]): fi for fi in todo}
        for f in as_completed(futs):
            n += f.result(); done += 1; el = time.time() - t0
            print(f"[{done}/{len(todo)}] file {futs[f]:03d} ok | {n} clips | {el / 60:.1f} min, "
                  f"eta {el / done * (len(todo) - done) / 60:.0f} min", flush=True)

    missing = [p for p in sel.path if not os.path.exists(os.path.join(OUT, p))]
    if missing:
        sys.exit(f"{len(missing)} clips missing, rerun to resume (e.g. {missing[0]})")
    sel.to_csv(os.path.join(OUT, "manifest.csv"), index=False)   # same rows, same order as the team's
    print(f"\ndone: {len(sel)} clips in {OUT}/audio16k, manifest at {OUT}/manifest.csv")


if __name__ == "__main__":
    main()
