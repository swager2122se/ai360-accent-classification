"""AccentNet: our own lightweight architecture for accent classification, trained from scratch.

Design (each part targets one property of accents):
  log-mel 64 x T (10 ms steps) + per-clip CMVN + SpecAugment      <- same front end as MelResNet2D
  [A] frequency encoder : 2D conv stem + 3 depthwise-separable conv blocks
                          frequency 64 -> 8, time only 4x (10 ms -> 40 ms steps)   -> vowel/consonant shapes
      flatten frequency into channels + 1x1 conv -> D channels x T/4
  [B] temporal encoder  : 3 residual 1D conv blocks, dilation 1, 2, 4, with squeeze-excitation
                          each output step sees ~0.6 s                              -> rhythm, intonation
  [C] attentive statistics pooling: attention-weighted mean + std over time -> 2D   -> which moments matter
  LayerNorm -> Dropout -> Linear -> classes

Same data, split (val_from="train"), class cap, class weights, LR schedule, epochs and metrics as
train_mel_cnn.py, so results compare directly. Reuses its val/test log-mel caches.

Ablations (one switch each, results saved under their own tag):
  --no-temporal     drop [B]                              (tag: notemp)
  --pool stats      plain mean + std instead of [C]        (tag: statspool)
  --conv full       normal 3x3 convs instead of depthwise-separable in [A]  (tag: fullconv)

Usage:
    .venv\\Scripts\\python.exe -u train_accentnet.py                 # full model, seed 0
    .venv\\Scripts\\python.exe -u train_accentnet.py --seed 1        # another seed
    .venv\\Scripts\\python.exe -u train_accentnet.py --no-temporal   # ablation
Resumable: rerun the same command after a stop (checkpoint after every epoch).
"""
import argparse
import copy
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import classification_report

from train_mel_cnn import (DEVICE, TEST_CACHE_PATH, VAL_CACHE_PATH, LogMelFrontend, class_weights, cosine_lr,
                           epoch_rows, evaluate_cache, iter_batches, load_manifest_and_split,
                           load_or_build_eval_cache)


# ----------------------------------------------------------------------------- building blocks
def time_mask(lens, T, device):
    """(B, T) bool, True = real step."""
    return torch.arange(T, device=device).unsqueeze(0) < lens.unsqueeze(1)


class ConvBlock2D(nn.Module):
    """[A] block. 'ds': depthwise 3x3 (stride) -> BN -> ReLU -> pointwise 1x1 -> BN -> ReLU (MobileNet style).
    'full': normal 3x3 conv (stride) -> BN -> ReLU (for the ablation)."""

    def __init__(self, c_in, c_out, stride, kind="ds"):
        super().__init__()
        if kind == "ds":
            self.net = nn.Sequential(
                nn.Conv2d(c_in, c_in, 3, stride=stride, padding=1, groups=c_in, bias=False),
                nn.BatchNorm2d(c_in), nn.ReLU(inplace=True),
                nn.Conv2d(c_in, c_out, 1, bias=False),
                nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
            )
        else:
            self.net = nn.Sequential(
                nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1, bias=False),
                nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
            )

    def forward(self, x):
        return self.net(x)


class SE1D(nn.Module):
    """Squeeze-excitation: average each channel over real steps, learn a 0-1 weight per channel."""

    def __init__(self, d, r=4):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(d, d // r), nn.ReLU(inplace=True), nn.Linear(d // r, d), nn.Sigmoid())

    def forward(self, h, m):                                   # h (B, D, T), m (B, T)
        mf = m.unsqueeze(1).to(h.dtype)
        s = (h * mf).sum(2) / mf.sum(2).clamp(min=1)
        return h * self.fc(s).unsqueeze(2)


class TemporalBlock(nn.Module):
    """[B] block: dilated conv k=3 -> BN -> ReLU -> 1x1 conv -> BN -> SE, plus residual, then ReLU."""

    def __init__(self, d, dilation):
        super().__init__()
        self.conv1 = nn.Conv1d(d, d, 3, padding=dilation, dilation=dilation, bias=False)
        self.bn1 = nn.BatchNorm1d(d)
        self.conv2 = nn.Conv1d(d, d, 1, bias=False)
        self.bn2 = nn.BatchNorm1d(d)
        self.se = SE1D(d)

    def forward(self, h, m):
        mf = m.unsqueeze(1).to(h.dtype)
        y = F.relu(self.bn1(self.conv1(h)), inplace=True)
        y = self.se(self.bn2(self.conv2(y)), m)
        return F.relu(h + y, inplace=True) * mf               # keep padding at exactly 0


class AttentiveStatsPool(nn.Module):
    """[C] Per-channel attention over time (ECAPA style): weighted mean and weighted std -> 2D."""

    def __init__(self, d, hidden=64):
        super().__init__()
        self.att = nn.Sequential(nn.Conv1d(d, hidden, 1), nn.Tanh(), nn.Conv1d(hidden, d, 1))

    def forward(self, h, m):
        h = h.float()
        s = self.att(h).float().masked_fill(~m.unsqueeze(1), -1e9)
        a = torch.softmax(s, dim=2)                            # (B, D, T), sums to 1 over real steps
        mu = (a * h).sum(2)
        sd = ((a * h * h).sum(2) - mu * mu).clamp(min=1e-5).sqrt()
        return torch.cat([mu, sd], dim=1)


class StatsPool(nn.Module):
    """Ablation for [C]: plain mean + std over real steps."""

    def forward(self, h, m):
        h = h.float(); mf = m.unsqueeze(1).float()
        n = mf.sum(2).clamp(min=1)
        mu = (h * mf).sum(2) / n
        sd = (((h - mu.unsqueeze(2)) * mf).pow(2).sum(2) / n).clamp(min=1e-5).sqrt()
        return torch.cat([mu, sd], dim=1)


class AccentNet(nn.Module):
    def __init__(self, num_classes, d=128, temporal=True, pool="attn", conv="ds", drop=0.4):
        super().__init__()
        self.frontend = LogMelFrontend()                       # identical to MelResNet2D (and its caches)
        # [A] frequency encoder: (1, 64, T) -> (128, 8, T/4)
        self.stem = nn.Sequential(nn.Conv2d(1, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True))
        self.freq = nn.ModuleList([
            ConvBlock2D(32, 64, stride=(2, 2), kind=conv),    # freq 64->32, time /2
            ConvBlock2D(64, 128, stride=(2, 2), kind=conv),   # freq 32->16, time /4
            ConvBlock2D(128, 128, stride=(2, 1), kind=conv),  # freq 16->8,  time /4
        ])
        self.proj = nn.Sequential(nn.Conv1d(128 * 8, d, 1, bias=False), nn.BatchNorm1d(d), nn.ReLU(inplace=True))
        # [B] temporal encoder
        self.temporal = nn.ModuleList([TemporalBlock(d, dl) for dl in (1, 2, 4)]) if temporal else nn.ModuleList()
        # [C] pooling + head
        self.pool = AttentiveStatsPool(d) if pool == "attn" else StatsPool()
        self.head = nn.Sequential(nn.LayerNorm(2 * d), nn.Dropout(drop), nn.Linear(2 * d, num_classes))

    @staticmethod
    def _mask2d(z, lens):
        """Zero the padded time steps again (BatchNorm turns padding zeros into non-zero values,
        and the next 3x3 conv would mix them into the real frames)."""
        T = z.shape[-1]
        lens = lens.clamp(min=1, max=T)
        return z * time_mask(lens, T, z.device)[:, None, None, :].to(z.dtype), lens

    def forward_mel(self, x, frame_lens):                      # x (B, 1, 64, T), frame_lens at 10 ms steps
        z, lens = self._mask2d(self.stem(x), frame_lens)
        for blk in self.freq:
            st = blk.net[0].stride[1]                          # time stride of this block (2 or 1)
            z, lens = self._mask2d(blk(z), (lens + st - 1) // st)
        B, Cc, Fq, T = z.shape                                 # (B, 128, 8, T/4)
        h = self.proj(z.reshape(B, Cc * Fq, T))                # (B, d, T/4)
        m = time_mask(lens, T, h.device)
        h = h * m.unsqueeze(1).to(h.dtype)
        for blk in self.temporal:
            h = blk(h, m)
        return self.head(self.pool(h, m))

    def forward(self, wav, lens, augment=False):
        x, frame_lens = self.frontend(wav, lens, augment=augment)
        return self.forward_mel(x, frame_lens)


# ----------------------------------------------------------------------------- plotting
def save_plot(h_df, test_res, C, name, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    best = h_df.val_macro_f1.idxmax()
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(h_df.epoch, h_df.train_loss, lw=2, color="#2563eb", label="train")
    ax[0].axhline(np.log(C), ls=":", lw=1, color="gray")
    ax[0].text(h_df.epoch.iloc[-1], np.log(C), " ln(C) = guessing", va="bottom", ha="right", fontsize=8, color="gray")
    ax[0].set(title=f"{name}: train loss (lower = better)", xlabel="epoch", ylabel="weighted cross-entropy")
    for col, lab, c in [("val_acc", "val accuracy", "#ea580c"), ("val_bal_acc", "val balanced acc", "#16a34a"),
                        ("val_macro_f1", "val macro-F1", "#7c3aed")]:
        ax[1].plot(h_df.epoch, h_df[col], lw=2, color=c, label=lab)
    for k, c in [("acc", "#ea580c"), ("bal_acc", "#16a34a"), ("macro_f1", "#7c3aed")]:
        ax[1].plot(h_df.epoch.iloc[best], test_res[k], "o", ms=8, color=c, mec="white")
    ax[1].text(h_df.epoch.iloc[best], test_res["macro_f1"], "  test (dots)", va="center", fontsize=8)
    ax[1].axhline(1 / C, ls=":", lw=1, color="gray")
    ax[1].text(h_df.epoch.iloc[-1], 1 / C, " chance", va="bottom", ha="right", fontsize=8, color="gray")
    ax[1].set(title=f"{name}: validation scores (higher = better)", xlabel="epoch", ylabel="score", ylim=(0, 1))
    for a in ax:
        a.axvline(h_df.epoch.iloc[best], ls="--", lw=1, color="black")
        a.legend(frameon=False, fontsize=9); a.grid(alpha=0.2)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
    plt.tight_layout(); plt.savefig(out_path, dpi=150, bbox_inches="tight"); plt.close(fig)


# ----------------------------------------------------------------------------- training
def main(seed=0, epochs=10, cap=2000, power=0.5, wd=1e-2, batch=64, io_workers=14,
         temporal=True, pool="attn", conv="ds", d=128):
    torch.manual_seed(seed); np.random.seed(seed)
    tag = "full" if (temporal and pool == "attn" and conv == "ds") else "_".join(
        t for t, on in [("notemp", not temporal), ("statspool", pool != "attn"), ("fullconv", conv != "ds")] if on)
    name = f"AccentNet[{tag}]"

    data = load_manifest_and_split(val_from="train", val_frac=0.1, seed=0)    # same split as everything else
    C = len(data["classes"])
    model = AccentNet(C, d=d, temporal=temporal, pool=pool, conv=conv).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"{name} trainable params: {n_params:,}", flush=True)

    os.makedirs("models", exist_ok=True)
    best_path = f"models/accentnet_{tag}_seed{seed}.pt"
    ckpt_path = f"models/accentnet_{tag}_ckpt_seed{seed}.pt"
    hist_path = f"results_accentnet_{tag}_history_seed{seed}.csv"

    with ThreadPoolExecutor(max_workers=io_workers) as io_pool:
        val_cache = load_or_build_eval_cache(model.frontend, data, "val", VAL_CACHE_PATH, io_pool, batch=batch, max_sec=10.0)
        test_cache = load_or_build_eval_cache(model.frontend, data, "test", TEST_CACHE_PATH, io_pool, batch=batch, max_sec=10.0)

        w = class_weights(data, cap, power).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=wd)
        scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE == "cuda"))
        start_ep, hist, best, best_state = 1, [], -1.0, None
        if os.path.exists(ckpt_path):
            ck = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
            model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); scaler.load_state_dict(ck["scaler"])
            hist, best, best_state, start_ep = ck["hist"], ck["best"], ck["best_state"], ck["epoch"] + 1
            print(f"Resumed from epoch {ck['epoch']} (best val macro-F1 {best:.3f})", flush=True)

        for ep in range(start_ep, epochs + 1):
            t0 = time.time()
            cur_lr = float(cosine_lr(ep, total_epochs=epochs))          # same schedule as MelResNet2D
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            rng = np.random.default_rng(seed * 1000 + ep)
            model.train(); rows = epoch_rows(data, cap, rng); tl = 0.0
            for wav, lens, y in iter_batches(data["paths"], data["y"], rows, batch, 4.0, True, io_pool):
                wav, lens, y = wav.to(DEVICE, non_blocking=True), lens.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=(DEVICE == "cuda")):
                    loss = F.cross_entropy(model(wav, lens, augment=True), y, weight=w)
                scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
                tl += loss.item() * len(y)

            v = evaluate_cache(model, val_cache); dt = time.time() - t0
            hist.append(dict(epoch=ep, train_loss=tl / len(rows), val_acc=v["acc"], val_bal_acc=v["bal_acc"],
                             val_macro_f1=v["macro_f1"], lr=cur_lr, sec=round(dt, 1)))
            print(f"[{name}] ep {ep:2d}/{epochs} ({dt:.0f}s)  train loss {tl / len(rows):.3f}  val acc {v['acc']:.3f}  "
                  f"bal {v['bal_acc']:.3f}  macro-F1 {v['macro_f1']:.3f}  lr {cur_lr:.1e}", flush=True)
            if v["macro_f1"] > best:
                best, best_state = v["macro_f1"], copy.deepcopy(model.state_dict())
                torch.save(best_state, best_path)
            torch.save(dict(epoch=ep, model=model.state_dict(), opt=opt.state_dict(), scaler=scaler.state_dict(),
                            hist=hist, best=best, best_state=best_state), ckpt_path)
            pd.DataFrame(hist).to_csv(hist_path, index=False)

        model.load_state_dict(best_state)                              # epoch picked by validation only
        t = evaluate_cache(model, test_cache)

    print(f"\n[{name}] TEST acc {t['acc']:.4f}  balanced acc {t['bal_acc']:.4f}  macro-F1 {t['macro_f1']:.4f}  "
          f"(chance {1 / C:.4f})", flush=True)
    print(classification_report(t["true"], t["pred"], target_names=data["classes"], digits=3, zero_division=0), flush=True)

    h_df = pd.DataFrame(hist); h_df.to_csv(hist_path, index=False)
    save_plot(h_df, t, C, name, f"figures/accentnet_{tag}_seed{seed}_history.png")
    b = h_df.val_macro_f1.idxmax()
    row = dict(model=name, tag=tag, seed=seed, params=n_params, best_epoch=int(h_df.loc[b, "epoch"]),
               best_val_macro_f1=float(h_df.loc[b, "val_macro_f1"]), test_acc=float(t["acc"]),
               test_bal_acc=float(t["bal_acc"]), test_macro_f1=float(t["macro_f1"]))
    res_path = "results_accentnet.csv"                                 # one row per (tag, seed), appended
    res = pd.read_csv(res_path) if os.path.exists(res_path) else pd.DataFrame()
    if len(res):
        res = res[~((res.tag == tag) & (res.seed == seed))]
    pd.concat([res, pd.DataFrame([row])], ignore_index=True).to_csv(res_path, index=False)
    np.savez(f"results_accentnet_{tag}_test_seed{seed}.npz", pred=t["pred"], true=t["true"], classes=np.array(data["classes"]))
    print(f"Saved {res_path}, {hist_path}, results_accentnet_{tag}_test_seed{seed}.npz, "
          f"figures/accentnet_{tag}_seed{seed}_history.png", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--no-temporal", action="store_true")
    ap.add_argument("--pool", choices=["attn", "stats"], default="attn")
    ap.add_argument("--conv", choices=["ds", "full"], default="ds")
    ap.add_argument("--width", type=int, default=128)
    a = ap.parse_args()
    main(seed=a.seed, epochs=a.epochs, temporal=not a.no_temporal, pool=a.pool, conv=a.conv, d=a.width)
