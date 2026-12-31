"""Data, split, sampler, training loop and models for the GLOBE_V3 accent project (PyTorch).

Uses the YAMNet embeddings from extract_embeddings.py:
    globe_v3/emb/embeddings.npy, offsets.npy, manifest.csv
"""
import copy, os
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

EMB_DIR = os.path.join("globe_v3", "emb")
device = "cuda" if torch.cuda.is_available() else "cpu"


# ----------------------------------------------------------------------------- data
def sessions(man, gap=500):
    """Pseudo-speaker groups: clips of the same raw accent whose Common Voice numbers are
    within `gap` of each other are one recording session (no speaker ID in V3)."""
    cvid = man.cv_path.str.extract(r"(\d+)")[0].astype(np.int64)
    order = np.lexsort((cvid.values, man.accent_raw.values))
    a, c = man.accent_raw.values[order], cvid.values[order]
    new = np.r_[True, (a[1:] != a[:-1]) | (np.diff(c) > gap)]
    grp = np.empty(len(man), np.int64); grp[order] = np.cumsum(new)
    return grp


def load_data(val_from="heldout", val_frac=0.1, seed=0, emb_dir=EMB_DIR):
    """Train = official train split.
    val_from="heldout" (default): official dev+test clips are split per class, by session, into
        half val / half test -> both have speakers the model never trained on.
    val_from="train": old version, val = val_frac of train sessions (leaky: same speakers as train)."""
    E = np.load(os.path.join(emb_dir, "embeddings.npy"))            # (total_frames, 1024) float16, ~1.6 GB RAM
    O = np.load(os.path.join(emb_dir, "offsets.npy"))
    man = pd.read_csv(os.path.join(emb_dir, "manifest.csv"))
    classes = sorted(man.cls.unique()); cid = {c: i for i, c in enumerate(classes)}
    y = man.cls.map(cid).values
    man["session"] = sessions(man)
    rng = np.random.default_rng(seed)

    held = man.globe_split.isin(["dev", "test"]).values
    split = np.where(held, "test", "train").astype(object)
    for c in classes:
        if val_from == "heldout":                                   # sessions of held-out clips -> val or test
            sub = man[held & (man.cls == c)]
            sizes = sub.groupby("session").size().sample(frac=1, random_state=seed).sort_values(ascending=False, kind="stable")
            n = {"val": 0, "test": 0}
            for sess, k in sizes.items():                           # biggest first, into the smaller half
                to = "val" if n["val"] < n["test"] else "test"
                split[(man.session == sess).values & held] = to; n[to] += k
        else:                                                        # old: val from train sessions
            s_ = man.session[(man.cls == c) & (split == "train")].unique()
            val_s = rng.choice(s_, max(1, int(round(val_frac * len(s_)))), replace=False)
            split[man.session.isin(val_s) & (split == "train")] = "val"
    man["split"] = split

    mu, sd = norm_stats(E, O, np.flatnonzero(split == "train"), seed)

    idx = {s: np.flatnonzero(split == s) for s in ["train", "val", "test"]}
    print(f"{len(man)} clips, {len(classes)} classes, device {device}")
    print(man.pivot_table(index="cls", columns="split", values="path", aggfunc="size", fill_value=0)
             [["train", "val", "test"]].to_string())
    return dict(E=E, O=O, man=man, y=y, classes=classes, idx=idx,
                mu=torch.tensor(mu), sd=torch.tensor(sd))


def norm_stats(E, O, train_rows, seed=0):
    """Mean/std per feature from (a sample of) train frames only."""
    rng = np.random.default_rng(seed)
    pick = rng.choice(train_rows, min(5000, len(train_rows)), replace=False)
    F = np.concatenate([E[O[i]:O[i + 1]] for i in pick]).astype(np.float32)
    return F.mean(0), F.std(0) + 1e-6


def with_features(data, E, O=None):
    """Same clips, labels and split, different features.
    E: (total_frames, d) with offsets O, or (clips, d) for one vector per clip (then O is not needed)."""
    if O is None: O = np.arange(len(E) + 1)
    assert len(O) == len(data["y"]) + 1, "features must have one entry per clip, in manifest order"
    mu, sd = norm_stats(E, O, data["idx"]["train"])
    return {**data, "E": E, "O": O, "mu": torch.tensor(mu), "sd": torch.tensor(sd)}


def make_batch(data, rows, max_t=20, train=False, rng=None):
    """Pad a list of clips to the longest one in the batch (cut to max_t frames ~ 10 s).
    Train: random max_t window of long clips; eval: first max_t frames."""
    E, O = data["E"], data["O"]
    segs = []
    for i in rows:
        a, b = O[i], O[i + 1]
        if b - a > max_t:
            a = a + (rng.integers(0, b - a - max_t + 1) if train else 0); b = a + max_t
        segs.append(E[a:b])
    T = max(len(s) for s in segs)
    X = np.zeros((len(rows), T, E.shape[1]), np.float32); M = np.zeros((len(rows), T), bool)
    for k, s in enumerate(segs): X[k, :len(s)] = s; M[k, :len(s)] = True
    X = (torch.from_numpy(X) - data["mu"]) / data["sd"] * torch.from_numpy(M).unsqueeze(-1)  # padding stays 0
    return X, torch.from_numpy(M), torch.from_numpy(data["y"][rows])


def epoch_rows(data, cap, rng):
    """Class cap per epoch: at most `cap` random train clips per class, new draw every epoch."""
    tr, y = data["idx"]["train"], data["y"]
    out = [rng.permutation(tr[y[tr] == k])[:cap] for k in range(len(data["classes"]))]
    return rng.permutation(np.concatenate(out))


def class_weights(data, cap, power=0.5):
    """Soft weights: (1 / clips per epoch) ** power, mean 1. power=1 -> full balancing, 0 -> none."""
    tr, y = data["idx"]["train"], data["y"]
    n = np.minimum(np.bincount(y[tr], minlength=len(data["classes"])), cap).astype(float)
    w = (1 / n) ** power
    return torch.tensor(w / w.mean(), dtype=torch.float32)


# ----------------------------------------------------------------------------- train / eval
def evaluate(model, data, split, batch=256, max_t=20):
    model.eval(); rows = data["idx"][split]; P = []
    with torch.no_grad():
        for s in range(0, len(rows), batch):
            X, M, _ = make_batch(data, rows[s:s + batch], max_t)
            P.append(model(X.to(device), M.to(device)).argmax(1).cpu())
    P, Y = torch.cat(P).numpy(), data["y"][rows]
    return dict(acc=accuracy_score(Y, P), bal_acc=balanced_accuracy_score(Y, P),
                macro_f1=f1_score(Y, P, average="macro"), pred=P, true=Y)


def train(model, data, name="model", cap=2000, power=0.5, epochs=10, lr=1e-3, wd=1e-2,
          batch=64, patience=8, max_t=20, seed=0):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    model.to(device)
    w = class_weights(data, cap, power).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=3)
    hist, best, best_state, wait = [], -1, None, 0
    for ep in range(1, epochs + 1):
        model.train(); rows = epoch_rows(data, cap, rng); tl = 0.0
        for s in range(0, len(rows), batch):
            X, M, Y = make_batch(data, rows[s:s + batch], max_t, train=True, rng=rng)
            loss = nn.functional.cross_entropy(model(X.to(device), M.to(device)), Y.to(device), weight=w)
            opt.zero_grad(); loss.backward(); opt.step()
            tl += loss.item() * len(Y)
        v = evaluate(model, data, "val", max_t=max_t); sched.step(v["macro_f1"])
        hist.append(dict(epoch=ep, train_loss=tl / len(rows), val_acc=v["acc"], val_bal_acc=v["bal_acc"],
                         val_macro_f1=v["macro_f1"], lr=opt.param_groups[0]["lr"]))
        print(f"[{name}] ep {ep:2d}  train loss {tl / len(rows):.3f}  val acc {v['acc']:.3f}  "
              f"bal {v['bal_acc']:.3f}  macro-F1 {v['macro_f1']:.3f}", flush=True)
        if v["macro_f1"] > best: best, best_state, wait = v["macro_f1"], copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience: print(f"[{name}] early stop, best val macro-F1 {best:.3f}"); break
    model.load_state_dict(best_state)
    t = evaluate(model, data, "test", max_t=max_t)
    print(f"[{name}] TEST acc {t['acc']:.3f}  balanced acc {t['bal_acc']:.3f}  macro-F1 {t['macro_f1']:.3f}  "
          f"(chance {1 / len(data['classes']):.3f})")
    return model, pd.DataFrame(hist), t


# ----------------------------------------------------------------------------- models
def masked_mean(x, m):
    m = m.unsqueeze(-1).float()
    return (x * m).sum(1) / m.sum(1).clamp(min=1)


class MLP(nn.Module):
    """Baseline: average of the frames -> 1 hidden layer."""
    def __init__(self, C, hidden=256, drop=0.4, d_in=1024):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(), nn.Dropout(drop), nn.Linear(hidden, C))
    def forward(self, x, m):
        return self.net(masked_mean(x, m))


class AttnPool(nn.Module):
    """Score each frame, softmax over real frames, weighted average."""
    def __init__(self, d):
        super().__init__(); self.score = nn.Linear(d, 1)
    def forward(self, h, m):
        a = torch.softmax(self.score(h).squeeze(-1).masked_fill(~m, -1e9), dim=1)
        return (h * a.unsqueeze(-1)).sum(1), a


class BiLSTMAttn(nn.Module):
    def __init__(self, C, d_proj=256, hidden=128, layers=1, drop=0.3, d_in=1024):
        super().__init__()
        self.proj = nn.Sequential(nn.Dropout(drop), nn.Linear(d_in, d_proj), nn.ReLU())
        self.lstm = nn.LSTM(d_proj, hidden, num_layers=layers, batch_first=True, bidirectional=True,
                            dropout=drop if layers > 1 else 0)
        self.pool = AttnPool(2 * hidden)
        self.head = nn.Sequential(nn.BatchNorm1d(2 * hidden), nn.Dropout(0.4), nn.Linear(2 * hidden, C))
    def forward(self, x, m, return_attn=False):
        lens = m.sum(1).clamp(min=1).cpu()
        h = pack_padded_sequence(self.proj(x), lens, batch_first=True, enforce_sorted=False)
        h, _ = pad_packed_sequence(self.lstm(h)[0], batch_first=True, total_length=x.shape[1])
        z, a = self.pool(h, m)
        return (self.head(z), a) if return_attn else self.head(z)


class TransformerAttn(nn.Module):
    def __init__(self, C, d_model=256, heads=4, layers=2, drop=0.3, max_len=64, d_in=1024):
        super().__init__()
        self.proj = nn.Sequential(nn.Dropout(drop), nn.Linear(d_in, d_model))
        self.pos = nn.Parameter(torch.zeros(1, max_len, d_model))
        layer = nn.TransformerEncoderLayer(d_model, heads, 2 * d_model, drop, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.pool = AttnPool(d_model)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Dropout(0.4), nn.Linear(d_model, C))
    def forward(self, x, m, return_attn=False):
        h = self.enc(self.proj(x) + self.pos[:, :x.shape[1]], src_key_padding_mask=~m)
        z, a = self.pool(h, m)
        return (self.head(z), a) if return_attn else self.head(z)
