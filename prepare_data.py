"""Download the GLOBE_V3 accent subset used for the project.

13 accent classes (9 non-native-leaning + 4 native references), at most 10k clips per class.
Clips are picked at random (not densest-first) so each class spans many recordings/speakers.
Audio is decoded, mixed to mono, resampled to 16 kHz (YAMNet's input rate) and saved as FLAC.

Resumable: each source parquet file writes globe_v3/parts/fXXX.parquet when it is done;
rerunning skips finished files. Final output: globe_v3/manifest.csv + globe_v3/audio16k/<class>/*.flac

    .venv/Scripts/python.exe prepare_data.py
"""
import io, os, re, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from math import gcd

import numpy as np, pandas as pd, pyarrow.parquet as pq, soundfile as sf
from scipy.signal import resample_poly
from huggingface_hub import HfFileSystem

OUT = "globe_v3"
AUDIO, PARTS = os.path.join(OUT, "audio16k"), os.path.join(OUT, "parts")
CAP, SR, THREADS, SEED = 10_000, 16_000, 8, 0

# keyword groups for non-native-leaning accents; a label matching two groups is dropped as ambiguous
GROUPS = {
    "SouthAsia": r"india|pakistan|sri lanka|south asia|bangladesh|nepal",
    "German": r"german|austria|swiss",
    "Filipino": r"filipin|philippin",
    "HongKong": r"hong kong|cantonese",
    "Singapore": r"singapor",
    "Malaysia": r"malaysia",
    "EasternEurope": r"polish|poland|russia|ukrain|slav|czech|slovak|bulgaria|croatia|serbia|latvia|lithuania|eston|hungar|romania|belarus|kazakh|eastern europe",
    "WesternEurope": r"french|france|dutch|netherland|belgi|italia|spanish|spain|portug|swed|norw|danish|denmark|finn|greek|scandinav",
    "Africa": r"niger|kenya|ghana|east africa|ethiop|uganda|tanzan|camero|zimbab|south africa|namibia|african",
}
# native references: exact single labels only (no "United States English,Midwestern,..." variants)
NATIVE = {"United States English": "US", "England English": "England",
          "Canadian English": "Canada", "Australian English": "Australia"}


def accent_class(s):
    hits = {k for k, p in GROUPS.items() if re.search(p, s.lower())}
    if len(hits) == 1:
        return hits.pop()
    return None if hits else NATIVE.get(s)


def select(lab):
    lab = lab.assign(accent=lab.common_voice_accents.replace({"nan": None, "": None}))
    s = lab[lab.accent.notna()].copy()
    s["cls"] = s.accent.map(accent_class)
    s = s[s.cls.notna()]
    s["k"] = list(zip(s._f, s._g))
    picked, rgs = [], set()
    # smallest classes first: they are taken whole, and bigger classes reuse their row groups for free
    for c, g in sorted(s.groupby("cls"), key=lambda x: len(x[1])):
        if len(g) > CAP:
            g = g.sample(frac=1, random_state=SEED)
            keys = pd.Series(g.k.unique()).sample(frac=1, random_state=SEED + 1)
            order = {k: i for i, k in enumerate(list(keys[keys.isin(rgs)]) + list(keys[~keys.isin(rgs)]))}
            g = g.assign(o=g.k.map(order)).sort_values("o", kind="stable").head(CAP).drop(columns="o")
        picked.append(g)
        rgs |= set(g.k)
    return pd.concat(picked).drop(columns="k")


def retry(fn, *a, tries=8):
    for t in range(tries):
        try:
            return fn(*a)
        except Exception as e:
            if t == tries - 1:
                raise
            print(f"  retry {t + 1} ({type(e).__name__}: {str(e)[:80]})", flush=True)
            time.sleep(10 * (t + 1))


def to16k(raw):
    x, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != SR:
        g = gcd(sr, SR)
        x = resample_poly(x, SR // g, sr // g).astype(np.float32)
    return np.clip(x, -1, 1), sr


def process_file(fs, path, fi, want):
    """want: selection rows belonging to this source file."""
    rows = []
    with fs.open(path, block_size=8 * 2**20) as fh:
        pf = pq.ParquetFile(fh)
        for g, wg in want.groupby("_g"):
            t = pf.read_row_group(int(g)).to_pandas()
            for _, w in wg.iterrows():
                r = t.iloc[int(w._r)]
                assert r.common_voice_path == w.common_voice_path, "row index mismatch"
                x, sr0 = to16k(r.audio["bytes"])
                stem = os.path.splitext(r.common_voice_path)[0]
                rel = os.path.join("audio16k", w.cls, stem + ".flac")
                sf.write(os.path.join(OUT, rel), x, SR, subtype="PCM_16")
                rows.append({
                    "path": rel.replace("\\", "/"), "cls": w.cls, "accent_raw": w.accent,
                    "globe_split": w.split, "duration_s": len(x) / SR, "orig_sr": sr0,
                    "cv_path": r.common_voice_path, "sentence_id": r.common_voice_sentence_id,
                    "sentence": r.common_voice_sentence, "whisper": r.whisper_transcription_large_v3,
                    "age": r.common_voice_age, "gender": r.common_voice_gender,
                    "pred_accent": r.predicted_accent, "pred_gender": r.predicted_gender,
                    "pred_age": r.predicted_age, "snr": r.snr, "utmos": r.utmos, "wer": r.wer, "cer": r.cer,
                    "src_file": fi, "src_rg": int(g), "src_row": int(w._r),
                })
    tmp = os.path.join(PARTS, f"f{fi:03d}.tmp")
    pd.DataFrame(rows).to_parquet(tmp)
    os.replace(tmp, os.path.join(PARTS, f"f{fi:03d}.parquet"))  # atomic "done" marker
    return len(rows)


def main():
    lab = pd.read_parquet(os.path.join(OUT, "_labels.parquet"))
    sel_path = os.path.join(OUT, "selection.parquet")
    if os.path.exists(sel_path):
        sel = pd.read_parquet(sel_path)
    else:
        sel = select(lab)
        sel.to_parquet(sel_path)
    print(sel.cls.value_counts().to_string(), f"\n{len(sel)} clips selected", flush=True)
    for c in sel.cls.unique():
        os.makedirs(os.path.join(AUDIO, c), exist_ok=True)
    os.makedirs(PARTS, exist_ok=True)

    fs = HfFileSystem()
    files = sorted(fs.glob("datasets/MushanW/GLOBE_V3/data/*.parquet"))
    assert len(files) == lab._f.max() + 1, "file list changed since _labels.parquet was built"
    todo = [fi for fi in sorted(sel._f.unique()) if not os.path.exists(os.path.join(PARTS, f"f{fi:03d}.parquet"))]
    rg = lab.drop_duplicates(["_f", "_g"]).set_index(["_f", "_g"]).rg_mb
    need = sel[sel._f.isin(todo)].drop_duplicates(["_f", "_g"])
    print(f"{len(todo)} source files to go, ~{rg.loc[list(zip(need._f, need._g))].sum() / 1e3:.1f} GB to download", flush=True)

    t0, done, n = time.time(), 0, 0
    with ThreadPoolExecutor(THREADS) as ex:
        futs = {ex.submit(retry, process_file, fs, files[fi], fi, sel[sel._f == fi]): fi for fi in todo}
        for f in as_completed(futs):
            n += f.result(); done += 1
            el = time.time() - t0
            print(f"[{done}/{len(todo)}] file {futs[f]:03d} ok | {n} clips | {el / 60:.1f} min, "
                  f"eta {el / done * (len(todo) - done) / 60:.0f} min", flush=True)

    man = pd.concat([pd.read_parquet(os.path.join(PARTS, p)) for p in sorted(os.listdir(PARTS)) if p.endswith(".parquet")],
                    ignore_index=True)
    man.to_csv(os.path.join(OUT, "manifest.csv"), index=False)
    print(f"\nmanifest: {len(man)} clips, {man.duration_s.sum() / 3600:.1f} h")
    print(man.groupby("cls").agg(clips=("path", "size"), hours=("duration_s", lambda d: d.sum() / 3600)).round(1).to_string())
    if len(man) != len(sel):
        sys.exit(f"WARNING: {len(sel) - len(man)} selected clips missing — rerun to resume")


if __name__ == "__main__":
    main()
