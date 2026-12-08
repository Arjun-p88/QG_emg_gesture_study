"""Two model families behind one interface.

classical : RandomForest on hand-crafted features        (uses = "F")
nn        : 1D CNN (PyTorch) on raw windows              (uses = "W")
            or, for CPU smoke tests only, an sklearn MLP on flattened windows.

Interface: fit(W, F, y) / proba(W, F) / adapted(...)  -> a NEW adapted model (base is untouched).
"""
from __future__ import annotations

import copy
import time
import warnings

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupShuffleSplit

RF_SPACE = dict(n_estimators=[100, 200], max_depth=[8, 12, 16, None],
                min_samples_leaf=[1, 3, 5], max_features=["sqrt", 0.3])
CNN_SPACE = dict(width=[16, 32, 64], dropout=[0.0, 0.2, 0.4],
                 lr=[3e-4, 1e-3, 3e-3], weight_decay=[0.0, 1e-4, 1e-3])
MLP_SPACE = dict(hidden=[64, 128, 256], alpha=[1e-5, 1e-4, 1e-3])


def sample_configs(space, n, seed):
    rng = np.random.default_rng(seed)
    keys, out = list(space), []
    for _ in range(1000):
        if len(out) >= n:
            break
        cfg = {k: space[k][int(rng.integers(len(space[k])))] for k in keys}
        if cfg not in out:
            out.append(cfg)
    return out


def _full_proba(p, classes_, n_classes):
    full = np.zeros((len(p), n_classes), dtype=np.float32)
    full[:, classes_] = p
    return full


class RFModel:
    uses = "F"

    def __init__(self, params, n_classes, seed, n_jobs=-1):
        self.params, self.n_classes, self.seed, self.n_jobs = params, n_classes, seed, n_jobs

    def fit(self, W, F, y, sample_weight=None):
        self.clf = RandomForestClassifier(**self.params, n_jobs=self.n_jobs, random_state=self.seed)
        self.clf.fit(F, y, sample_weight=sample_weight)
        return self

    def proba(self, W, F):
        return _full_proba(self.clf.predict_proba(F), self.clf.classes_, self.n_classes)

    def adapted(self, Wc, Fc, yc, Ws, Fs, ys, cfg):
        """Refit on a source subset plus the labelled target windows (up-weighted)."""
        F = np.concatenate([Fs, Fc])
        y = np.concatenate([ys, yc])
        w = np.r_[np.ones(len(Fs)), np.full(len(Fc), cfg["cal_weight"])]
        return RFModel(self.params, self.n_classes, self.seed, self.n_jobs).fit(None, F, y, w)


class MLPModel:
    """CPU-friendly stand-in for the CNN (smoke tests); same interface."""
    uses = "W"

    def __init__(self, params, n_classes, seed, epochs=15):
        self.params, self.n_classes, self.seed, self.epochs = params, n_classes, seed, epochs

    def fit(self, W, F, y, sample_weight=None):
        from sklearn.neural_network import MLPClassifier
        self.clf = MLPClassifier(hidden_layer_sizes=(self.params["hidden"],), alpha=self.params["alpha"],
                                 max_iter=self.epochs, random_state=self.seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.clf.fit(W.reshape(len(W), -1), y)
        return self

    def proba(self, W, F):
        return _full_proba(self.clf.predict_proba(W.reshape(len(W), -1)), self.clf.classes_, self.n_classes)

    def adapted(self, Wc, Fc, yc, Ws, Fs, ys, cfg):
        m = copy.deepcopy(self)
        rng = np.random.default_rng(self.seed)
        sel = rng.choice(len(Ws), min(len(Ws), 2000), replace=False)
        X = np.concatenate([Ws[sel], Wc]).reshape(len(sel) + len(Wc), -1)
        y = np.concatenate([ys[sel], yc])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for _ in range(cfg["adapt_steps"]):
                m.clf.partial_fit(X, y)
        return m


def _make_net(in_ch, n_classes, width, dropout):
    import torch.nn as nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.body = nn.Sequential(
                nn.Conv1d(in_ch, width, 5, padding=2), nn.BatchNorm1d(width), nn.ReLU(),
                nn.Conv1d(width, 2 * width, 5, padding=2), nn.BatchNorm1d(2 * width), nn.ReLU(),
                nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(dropout))
            self.head = nn.Linear(2 * width, n_classes)

        def forward(self, x):          # x: (B, T, C)
            return self.head(self.body(x.transpose(1, 2)))

    return Net()


class CNNModel:
    uses = "W"

    def __init__(self, params, n_classes, seed, epochs=12, batch=256):
        self.params, self.n_classes, self.seed, self.epochs, self.batch = params, n_classes, seed, epochs, batch

    @staticmethod
    def _dev():
        import torch
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def fit(self, W, F, y, sample_weight=None):
        import torch
        import torch.nn.functional as Fn
        torch.manual_seed(self.seed)
        dev = self._dev()
        net = _make_net(W.shape[2], self.n_classes, self.params["width"], self.params["dropout"]).to(dev)
        opt = torch.optim.Adam(net.parameters(), lr=self.params["lr"], weight_decay=self.params["weight_decay"])
        X, Y = torch.from_numpy(W).float(), torch.from_numpy(y).long()
        g = torch.Generator().manual_seed(self.seed)
        for _ in range(self.epochs):
            net.train()
            perm = torch.randperm(len(X), generator=g)
            for i in range(0, len(X), self.batch):
                idx = perm[i:i + self.batch]
                opt.zero_grad()
                Fn.cross_entropy(net(X[idx].to(dev)), Y[idx].to(dev)).backward()
                opt.step()
        self.net = net
        return self

    def proba(self, W, F):
        import torch
        dev = self._dev()
        self.net.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(W), 4096):
                xb = torch.from_numpy(W[i:i + 4096]).float().to(dev)
                out.append(torch.softmax(self.net(xb), dim=1).cpu().numpy())
        return np.concatenate(out).astype(np.float32)

    def adapted(self, Wc, Fc, yc, Ws, Fs, ys, cfg):
        """Fine-tune only the final linear layer (BatchNorm/Dropout frozen) on the k labelled
        windows mixed with an equal number of source windows."""
        import torch
        import torch.nn.functional as Fn
        m = copy.deepcopy(self)
        dev = self._dev()
        net = m.net
        net.eval()
        for p in net.parameters():
            p.requires_grad = False
        for p in net.head.parameters():
            p.requires_grad = True
        opt = torch.optim.Adam(net.head.parameters(), lr=1e-3)
        rng = np.random.default_rng(self.seed)
        Xc, Yc = torch.from_numpy(Wc).float().to(dev), torch.from_numpy(yc).long().to(dev)
        for _ in range(cfg["adapt_steps"]):
            sel = rng.choice(len(Ws), min(len(Ws), max(len(Wc), 32)), replace=False)
            xb = torch.cat([Xc, torch.from_numpy(Ws[sel]).float().to(dev)])
            yb = torch.cat([Yc, torch.from_numpy(ys[sel]).long().to(dev)])
            opt.zero_grad()
            Fn.cross_entropy(net(xb), yb).backward()
            opt.step()
        return m


def sub(W, F, idx, uses):
    """Slice only the input the model actually uses (saves memory)."""
    return (W[idx] if uses == "W" else None), (F[idx] if uses == "F" else None)


def tune_and_fit(make, space, n_trials, W, F, y, subj, seed):
    """Random search scored on ONE inner subject-grouped validation split (never the test subjects),
    then refit the best config on all training data. Returns (model, info)."""
    configs = sample_configs(space, n_trials, seed)
    uses = make(configs[0]).uses
    ref = F if uses == "F" else W
    itr, iva = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
                    .split(np.zeros(len(y)), y, groups=subj))
    t0, best, log = time.time(), None, []
    for cfg in configs:
        m = make(cfg).fit(*sub(W, F, itr, uses), y[itr])
        score = f1_score(y[iva], m.proba(*sub(W, F, iva, uses)).argmax(1), average="macro")
        log.append(dict(cfg=cfg, val_macro_f1=float(score)))
        if best is None or score > best[1]:
            best = (cfg, score)
    final = make(best[0]).fit(W if uses == "W" else None, F if uses == "F" else None, y)
    return final, dict(best=best[0], val_macro_f1=float(best[1]), n_trials=len(configs),
                       trials=log, seconds=time.time() - t0)
