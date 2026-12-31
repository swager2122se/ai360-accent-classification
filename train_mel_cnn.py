"""From-scratch 2D ResNet + Statistics Pooling on 64-bin log-mel spectrograms (GLOBE V3).

Resumable across epochs with disk-cached val/test log-mels. Uses the exact same 13-class
split (val_from="train", seed=0), per-epoch class cap (2000), soft class weights (power=0.5),
10-epoch budget (matching HANDOFF.md), and metrics as accent_lib.py.

Usage:
    .venv\Scripts\python.exe -u train_mel_cnn.py              # run all remaining epochs
    .venv\Scripts\python.exe -u train_mel_cnn.py --cache-only # pre-cache val/test log-mels
    .venv\Scripts\python.exe -u train_mel_cnn.py --one-epoch  # run 1 epoch and save ckpt
"""
import argparse
import copy
import os
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, classification_report

from accent_lib import sessions

DATA_DIR = "globe_v3"
EMB_MANIFEST = os.path.join(DATA_DIR, "emb", "manifest.csv")
VAL_CACHE_PATH = os.path.join(DATA_DIR, "mel_val_cache.pt")
TEST_CACHE_PATH = os.path.join(DATA_DIR, "mel_test_cache.pt")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SR = 16000


# ----------------------------------------------------------------------------- split (exact match to accent_lib.load_data)
def load_manifest_and_split(val_from="train", val_frac=0.1, seed=0):
    man = pd.read_csv(EMB_MANIFEST)
    classes = sorted(man.cls.unique())
    cid = {c: i for i, c in enumerate(classes)}
    y = man.cls.map(cid).values.astype(np.int64)
    man["session"] = sessions(man)
    rng = np.random.default_rng(seed)

    held = man.globe_split.isin(["dev", "test"]).values
    split = np.where(held, "test", "train").astype(object)
    for c in classes:
        if val_from == "heldout":
            sub = man[held & (man.cls == c)]
            sizes = (
                sub.groupby("session")
                .size()
                .sample(frac=1, random_state=seed)
                .sort_values(ascending=False, kind="stable")
            )
            n = {"val": 0, "test": 0}
            for sess, k in sizes.items():
                to = "val" if n["val"] < n["test"] else "test"
                split[(man.session == sess).values & held] = to
                n[to] += k
        else:
            s_ = man.session[(man.cls == c) & (split == "train")].unique()
            val_s = rng.choice(s_, max(1, int(round(val_frac * len(s_)))), replace=False)
            split[man.session.isin(val_s) & (split == "train")] = "val"

    man["split"] = split
    idx = {s: np.flatnonzero(split == s) for s in ["train", "val", "test"]}
    paths = [os.path.join(DATA_DIR, p) for p in man.path.values]
    print(f"{len(man)} clips, {len(classes)} classes, device {DEVICE}", flush=True)
    return dict(paths=paths, y=y, classes=classes, idx=idx, man=man)


def epoch_rows(data, cap, rng):
    tr, y = data["idx"]["train"], data["y"]
    out = [rng.permutation(tr[y[tr] == k])[:cap] for k in range(len(data["classes"]))]
    return rng.permutation(np.concatenate(out))


def class_weights(data, cap, power=0.5):
    tr, y = data["idx"]["train"], data["y"]
    n = np.minimum(np.bincount(y[tr], minlength=len(data["classes"])), cap).astype(float)
    w = (1.0 / n) ** power
    return torch.tensor(w / w.mean(), dtype=torch.float32)


# ----------------------------------------------------------------------------- fast partial FLAC reader
def read_clip(path, max_len, is_train):
    with sf.SoundFile(path) as f:
        total = len(f)
        if total == 0:
            return np.zeros(1600, dtype=np.float32), 1600
        if total > max_len:
            if is_train:
                f.seek(np.random.randint(0, total - max_len + 1))
            wav = f.read(frames=max_len, dtype="float32", always_2d=False)
        else:
            wav = f.read(dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    n = len(wav)
    if n == 0:
        return np.zeros(1600, dtype=np.float32), 1600
    return wav, n


def load_batch_np(paths, labels, batch_rows, max_len, is_train, pool):
    futs = [pool.submit(read_clip, paths[i], max_len, is_train) for i in batch_rows]
    items = [f.result() for f in futs]
    lens = [n for _, n in items]
    max_n = max(lens)
    X = np.zeros((len(batch_rows), max_n), dtype=np.float32)
    for k, (w, n) in enumerate(items):
        X[k, :n] = w
    ys = labels[batch_rows]
    return torch.from_numpy(X), torch.tensor(lens, dtype=torch.long), torch.from_numpy(ys)


def iter_batches(paths, labels, rows, batch_size, max_sec, is_train, io_pool):
    max_len = int(round(max_sec * SR))
    chunks = [rows[s : s + batch_size] for s in range(0, len(rows), batch_size)]
    with ThreadPoolExecutor(max_workers=2) as pref:
        pending = []
        for ch in chunks:
            pending.append(pref.submit(load_batch_np, paths, labels, ch, max_len, is_train, io_pool))
            if len(pending) >= 2:
                yield pending.pop(0).result()
        while pending:
            yield pending.pop(0).result()


# ----------------------------------------------------------------------------- GPU log-mel + SpecAugment
def hz_to_mel(hz):
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def mel_to_hz(mel):
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def build_mel_filterbank(sr=16000, n_fft=400, n_mels=64, fmin=60.0, fmax=7600.0):
    n_freqs = n_fft // 2 + 1
    mels = np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2)
    hz = mel_to_hz(mels)
    bins = np.floor((n_fft + 1) * hz / sr).astype(int)
    fb = np.zeros((n_freqs, n_mels), dtype=np.float32)
    for m in range(n_mels):
        left, center, right = bins[m], bins[m + 1], bins[m + 2]
        if center > left:
            fb[left:center, m] = (np.arange(left, center) - left) / (center - left)
        if right > center:
            fb[center:right, m] = (right - np.arange(center, right)) / (right - center)
    return torch.from_numpy(fb)


class LogMelFrontend(nn.Module):
    def __init__(self, sr=16000, n_fft=400, hop=160, n_mels=64, fmin=60.0, fmax=7600.0,
                 freq_masks=2, freq_width=8, time_masks=2, time_width=30):
        super().__init__()
        self.n_fft = n_fft
        self.hop = hop
        self.freq_masks = freq_masks
        self.freq_width = freq_width
        self.time_masks = time_masks
        self.time_width = time_width
        self.register_buffer("window", torch.hann_window(n_fft))
        self.register_buffer("mel_fb", build_mel_filterbank(sr, n_fft, n_mels, fmin, fmax))

    def forward(self, wav, lens, augment=False):
        stft = torch.stft(
            wav,
            n_fft=self.n_fft,
            hop_length=self.hop,
            win_length=self.n_fft,
            window=self.window,
            center=True,
            return_complex=True,
        )
        power = stft.abs().pow(2)
        mel = torch.matmul(power.transpose(1, 2), self.mel_fb).transpose(1, 2)
        log_mel = torch.log(mel.clamp(min=1e-6))

        T = log_mel.shape[2]
        frame_lens = (lens // self.hop + 1).clamp(min=1, max=T)
        mask = torch.arange(T, device=wav.device).unsqueeze(0) < frame_lens.unsqueeze(1)
        m3 = mask.unsqueeze(1).float()

        denom = m3.sum(dim=2, keepdim=True).clamp(min=1.0)
        mean = (log_mel * m3).sum(dim=2, keepdim=True) / denom
        var = (((log_mel - mean) * m3).pow(2).sum(dim=2, keepdim=True) / denom).clamp(min=1e-5)
        x = ((log_mel - mean) / var.sqrt()) * m3

        if augment:
            B, M, T_cur = x.shape
            for _ in range(self.freq_masks):
                f = torch.randint(0, self.freq_width + 1, (B,), device=x.device)
                f0 = torch.randint(0, M, (B,), device=x.device)
                f_idx = torch.arange(M, device=x.device).unsqueeze(0)
                f_mask = (f_idx >= f0.unsqueeze(1)) & (f_idx < (f0 + f).unsqueeze(1))
                x = x.masked_fill(f_mask.unsqueeze(2), 0.0)
            for _ in range(self.time_masks):
                max_tw = min(self.time_width, max(1, T_cur // 5))
                t = torch.randint(0, max_tw + 1, (B,), device=x.device)
                t0 = torch.randint(0, max(1, T_cur), (B,), device=x.device)
                t_idx = torch.arange(T_cur, device=x.device).unsqueeze(0)
                t_mask = (t_idx >= t0.unsqueeze(1)) & (t_idx < (t0 + t).unsqueeze(1))
                x = x.masked_fill(t_mask.unsqueeze(1), 0.0)

        return x.unsqueeze(1), frame_lens


# ----------------------------------------------------------------------------- Option A: Compact 2D ResNet + Stats Pooling
class ResBlock2D(nn.Module):
    def __init__(self, c_in, c_out, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        self.shortcut = (
            nn.Sequential(
                nn.Conv2d(c_in, c_out, 1, stride=stride, bias=False),
                nn.BatchNorm2d(c_out),
            )
            if stride != 1 or c_in != c_out
            else nn.Identity()
        )

    def forward(self, x):
        h = F.relu(self.bn1(self.conv1(x)), inplace=True)
        h = self.bn2(self.conv2(h))
        return F.relu(h + self.shortcut(x), inplace=True)


class MelResNet2D(nn.Module):
    def __init__(self, num_classes, drop=0.4):
        super().__init__()
        self.frontend = LogMelFrontend()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.stage1 = nn.Sequential(ResBlock2D(32, 32, stride=1), nn.MaxPool2d(2))
        self.stage2 = ResBlock2D(32, 64, stride=2)
        self.stage3 = ResBlock2D(64, 128, stride=2)
        self.stage4 = ResBlock2D(128, 256, stride=2)
        self.head = nn.Sequential(
            nn.LayerNorm(512),
            nn.Dropout(drop),
            nn.Linear(512, num_classes),
        )

    def forward_mel(self, x, frame_lens):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)

        h = x.mean(dim=2)
        T_out = h.shape[2]
        out_lens = ((frame_lens + 15) // 16).clamp(min=1, max=T_out)
        mask = (torch.arange(T_out, device=h.device).unsqueeze(0) < out_lens.unsqueeze(1)).unsqueeze(1).float()
        denom = mask.sum(dim=2).clamp(min=1.0)
        mean = (h * mask).sum(dim=2) / denom
        var = (((h - mean.unsqueeze(2)) * mask).pow(2).sum(dim=2) / denom).clamp(min=1e-5)
        std = var.sqrt()
        stats = torch.cat([mean, std], dim=1)
        return self.head(stats)

    def forward(self, wav, lens, augment=False):
        x, frame_lens = self.frontend(wav, lens, augment=augment)
        return self.forward_mel(x, frame_lens)


# ----------------------------------------------------------------------------- disk-cached eval
@torch.no_grad()
def load_or_build_eval_cache(frontend, data, split, cache_path, io_pool, batch=64, max_sec=10.0):
    if os.path.exists(cache_path):
        t0 = time.time()
        cache = torch.load(cache_path, map_location="cpu", weights_only=False)
        print(f"Loaded {split} cache ({len(cache)} batches) in {time.time() - t0:.1f}s", flush=True)
        return cache
    t0 = time.time()
    rows = data["idx"][split]
    cache = []
    for wav, lens, y in iter_batches(data["paths"], data["y"], rows, batch, max_sec, False, io_pool):
        wav = wav.to(DEVICE, non_blocking=True)
        lens = lens.to(DEVICE, non_blocking=True)
        x, frame_lens = frontend(wav, lens, augment=False)
        cache.append((x.half().cpu(), frame_lens.cpu(), y))
    torch.save(cache, cache_path)
    print(f"Built & saved {split} cache ({len(rows)} clips) in {time.time() - t0:.1f}s", flush=True)
    return cache


@torch.no_grad()
def evaluate_cache(model, cache):
    model.eval()
    preds, trues = [], []
    for x, frame_lens, y in cache:
        x = x.to(DEVICE, non_blocking=True)
        frame_lens = frame_lens.to(DEVICE, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(DEVICE == "cuda")):
            logits = model.forward_mel(x.float(), frame_lens)
        preds.append(logits.argmax(1).cpu().numpy())
        trues.append(y.numpy())
    P = np.concatenate(preds)
    Y = np.concatenate(trues)
    return dict(
        acc=accuracy_score(Y, P),
        bal_acc=balanced_accuracy_score(Y, P),
        macro_f1=f1_score(Y, P, average="macro"),
        pred=P,
        true=Y,
    )


def save_plot(h_df, test_res, C, out_path="figures/mel_resnet2d_history.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    best = h_df.val_macro_f1.idxmax()
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(h_df.epoch, h_df.train_loss, lw=2, color="#2563eb", label="train")
    ax[0].axhline(np.log(C), ls=":", lw=1, color="gray")
    ax[0].text(h_df.epoch.iloc[-1], np.log(C), " ln(C) = guessing", va="bottom", ha="right", fontsize=8, color="gray")
    ax[0].set(title="MelResNet2D (from scratch): train loss (lower = better)", xlabel="epoch", ylabel="weighted cross-entropy")

    for col, lab, c in [
        ("val_acc", "val accuracy", "#ea580c"),
        ("val_bal_acc", "val balanced acc", "#16a34a"),
        ("val_macro_f1", "val macro-F1", "#7c3aed"),
    ]:
        ax[1].plot(h_df.epoch, h_df[col], lw=2, color=c, label=lab)
    for k, c in [("acc", "#ea580c"), ("bal_acc", "#16a34a"), ("macro_f1", "#7c3aed")]:
        ax[1].plot(h_df.epoch.iloc[best], test_res[k], "o", ms=8, color=c, mec="white")
    ax[1].text(h_df.epoch.iloc[best], test_res["macro_f1"], "  test (dots)", va="center", fontsize=8)
    ax[1].axhline(1 / C, ls=":", lw=1, color="gray")
    ax[1].text(h_df.epoch.iloc[-1], 1 / C, " chance", va="bottom", ha="right", fontsize=8, color="gray")
    ax[1].set(title="MelResNet2D (from scratch): validation scores (higher = better)", xlabel="epoch", ylabel="score", ylim=(0, 1))

    for a in ax:
        a.axvline(h_df.epoch.iloc[best], ls="--", lw=1, color="black")
        a.text(h_df.epoch.iloc[best], a.get_ylim()[1], " best (kept)", va="top", fontsize=8)
        a.legend(frameon=False, fontsize=9)
        a.grid(alpha=0.2)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def cosine_lr(ep, total_epochs=10, lr_max=1.5e-3, lr_min=5e-5, start_ep=3):
    t = max(0, ep - start_ep)
    T = max(1, total_epochs - start_ep)
    return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + np.cos(np.pi * t / T))


def main(seed=0, epochs=10, cap=2000, power=0.5, wd=1e-2, batch=64, io_workers=14,
         cache_only=False, one_epoch=False):
    torch.manual_seed(seed)
    np.random.seed(seed)

    data = load_manifest_and_split(val_from="train", val_frac=0.1, seed=0)
    C = len(data["classes"])
    model = MelResNet2D(C, drop=0.4).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"MelResNet2D trainable params: {n_params:,}", flush=True)

    with ThreadPoolExecutor(max_workers=io_workers) as io_pool:
        val_cache = load_or_build_eval_cache(model.frontend, data, "val", VAL_CACHE_PATH, io_pool, batch=batch, max_sec=10.0)
        test_cache = load_or_build_eval_cache(model.frontend, data, "test", TEST_CACHE_PATH, io_pool, batch=batch, max_sec=10.0)
        if cache_only:
            return

        w = class_weights(data, cap, power).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=wd)
        scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE == "cuda"))

        os.makedirs("models", exist_ok=True)
        best_path = f"models/mel_resnet2d_seed{seed}.pt"
        ckpt_path = f"models/mel_resnet2d_ckpt_seed{seed}.pt"

        start_ep = 1
        hist, best, best_state = [], -1.0, None

        if os.path.exists(ckpt_path):
            ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
            model.load_state_dict(ckpt["model"])
            opt.load_state_dict(ckpt["opt"])
            scaler.load_state_dict(ckpt["scaler"])
            hist = ckpt["hist"]
            best = ckpt["best"]
            best_state = ckpt["best_state"]
            start_ep = ckpt["epoch"] + 1
            print(f"Resumed full checkpoint from epoch {ckpt['epoch']} (best val macro-F1={best:.3f})", flush=True)
        elif os.path.exists(best_path):
            state = torch.load(best_path, map_location=DEVICE, weights_only=False)
            model.load_state_dict(state)
            best_state = copy.deepcopy(state)
            hist = [
                dict(epoch=1, train_loss=2.166, val_acc=0.238, val_bal_acc=0.247, val_macro_f1=0.183, lr=1e-3, sec=216.6),
                dict(epoch=2, train_loss=1.776, val_acc=0.409, val_bal_acc=0.319, val_macro_f1=0.270, lr=1e-3, sec=166.8),
            ]
            best = 0.270
            start_ep = 3
            print("Loaded Epoch 2 weights from models/mel_resnet2d_seed0.pt, resuming at Epoch 3", flush=True)

        end_ep = min(epochs, start_ep) if one_epoch else epochs

        for ep in range(start_ep, end_ep + 1):
            t0 = time.time()
            cur_lr = float(cosine_lr(ep, total_epochs=epochs))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            rng = np.random.default_rng(seed * 1000 + ep)
            model.train()
            rows = epoch_rows(data, cap, rng)
            tl = 0.0
            for wav, lens, y in iter_batches(data["paths"], data["y"], rows, batch, 4.0, True, io_pool):
                wav = wav.to(DEVICE, non_blocking=True)
                lens = lens.to(DEVICE, non_blocking=True)
                y = y.to(DEVICE, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=(DEVICE == "cuda")):
                    logits = model(wav, lens, augment=True)
                    loss = F.cross_entropy(logits, y, weight=w)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                tl += loss.item() * len(y)

            v = evaluate_cache(model, val_cache)
            dt = time.time() - t0
            hist.append(
                dict(
                    epoch=ep,
                    train_loss=tl / len(rows),
                    val_acc=v["acc"],
                    val_bal_acc=v["bal_acc"],
                    val_macro_f1=v["macro_f1"],
                    lr=cur_lr,
                    sec=round(dt, 1),
                )
            )
            print(
                f"[MelResNet2D] ep {ep:2d}/{epochs} ({dt:.1f}s)  train loss {tl / len(rows):.3f}  "
                f"val acc {v['acc']:.3f}  bal {v['bal_acc']:.3f}  macro-F1 {v['macro_f1']:.3f}  "
                f"lr {cur_lr:.1e}",
                flush=True,
            )
            if v["macro_f1"] > best:
                best = v["macro_f1"]
                best_state = copy.deepcopy(model.state_dict())
                torch.save(best_state, best_path)

            torch.save(
                dict(
                    epoch=ep,
                    model=model.state_dict(),
                    opt=opt.state_dict(),
                    scaler=scaler.state_dict(),
                    hist=hist,
                    best=best,
                    best_state=best_state,
                ),
                ckpt_path,
            )
            pd.DataFrame(hist).to_csv(f"results_mel_cnn_history_seed{seed}.csv", index=False)

        if end_ep < epochs:
            print(f"Completed epoch {end_ep}/{epochs} (--one-epoch mode).", flush=True)
            return

        model.load_state_dict(best_state)
        t = evaluate_cache(model, test_cache)

    print(
        f"\n[MelResNet2D] TEST acc {t['acc']:.4f}  balanced acc {t['bal_acc']:.4f}  "
        f"macro-F1 {t['macro_f1']:.4f}  (chance {1 / C:.4f})",
        flush=True,
    )
    print("\nPer-class test report:", flush=True)
    print(classification_report(t["true"], t["pred"], target_names=data["classes"], digits=3, zero_division=0), flush=True)

    h_df = pd.DataFrame(hist)
    h_df.to_csv(f"results_mel_cnn_history_seed{seed}.csv", index=False)
    save_plot(h_df, t, C, out_path="figures/mel_resnet2d_history.png")

    best_idx = h_df.val_macro_f1.idxmax()
    res_df = pd.DataFrame(
        [
            dict(
                model="MelResNet2D (from scratch)",
                seed=seed,
                params=n_params,
                best_epoch=int(h_df.loc[best_idx, "epoch"]),
                best_val_acc=float(h_df.loc[best_idx, "val_acc"]),
                best_val_bal_acc=float(h_df.loc[best_idx, "val_bal_acc"]),
                best_val_macro_f1=float(h_df.loc[best_idx, "val_macro_f1"]),
                test_acc=float(t["acc"]),
                test_bal_acc=float(t["bal_acc"]),
                test_macro_f1=float(t["macro_f1"]),
            )
        ]
    )
    res_df.to_csv("results_mel_cnn.csv", index=False)
    np.savez(f"results_mel_cnn_test_seed{seed}.npz", pred=t["pred"], true=t["true"], classes=np.array(data["classes"]))
    print("Saved results_mel_cnn.csv, results_mel_cnn_test_seed0.npz, figures/mel_resnet2d_history.png", flush=True)

    import add_mel_cnn_to_notebook
    add_mel_cnn_to_notebook.main()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-only", action="store_true")
    ap.add_argument("--one-epoch", action="store_true")
    ap.add_argument("--epochs", type=int, default=10)
    args = ap.parse_args()
    main(epochs=args.epochs, cache_only=args.cache_only, one_epoch=args.one_epoch)
