"""Compact networks. Nothing here has more than about 150k parameters, so that one fold trains in
minutes on a laptop and the sample size is not absurdly small for the model."""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

# Inference batch. The wide convolution outputs of one batch of 4096 take several gigabytes.
EVAL_BATCH = 256


def release() -> None:
    """Hands cached accelerator memory back, so that one model's peak is not kept by the next."""
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def limit_memory(fraction: float = 0.25) -> None:
    """Fails rather than swaps: past this share of the recommended working set MPS raises."""
    if torch.backends.mps.is_available():
        torch.mps.set_per_process_memory_fraction(fraction)


def device(prefer: str = "auto") -> torch.device:
    if prefer == "auto":
        prefer = "mps" if torch.backends.mps.is_available() else "cpu"
    return torch.device(prefer)


def seed_all(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)  # noqa: NPY002  some torch internals still read it


class GRUNet(nn.Module):
    def __init__(self, channels: int, outputs: int, hidden: int = 48, dropout: float = 0.1):
        super().__init__()
        self.inp = nn.Linear(channels, hidden)
        self.rnn = nn.GRU(hidden, hidden, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hidden, outputs)

    def forward(self, x):
        h, _ = self.rnn(torch.tanh(self.inp(x)))
        return self.out(self.drop(h[:, -1]))


class LSTMNet(GRUNet):
    def __init__(self, channels: int, outputs: int, hidden: int = 48, dropout: float = 0.1):
        super().__init__(channels, outputs, hidden, dropout)
        self.rnn = nn.LSTM(hidden, hidden, batch_first=True)


def _conv(i, o, k, stride=(1, 1), act=nn.LeakyReLU):
    pad = "same" if stride == (1, 1) and k[1] == 1 else 0
    a = act(0.01) if act is nn.LeakyReLU else act()
    return nn.Sequential(nn.Conv2d(i, o, k, stride=stride, padding=pad), a, nn.BatchNorm2d(o))


class DeepLOB(nn.Module):
    """Zhang, Zohren and Roberts (2019): convolutions across (price, size), then (ask, bid), then
    levels; an inception block over time; an LSTM. `width` 32 with `hidden` 64 is the paper's size."""

    def __init__(self, outputs: int, width: int = 32, hidden: int = 64, features: int = 40):
        super().__init__()
        w = width
        self.b1 = nn.Sequential(
            _conv(1, w, (1, 2), (1, 2)), _conv(w, w, (4, 1)), _conv(w, w, (4, 1))
        )
        self.b2 = nn.Sequential(
            _conv(w, w, (1, 2), (1, 2), nn.Tanh),
            _conv(w, w, (4, 1), act=nn.Tanh),
            _conv(w, w, (4, 1), act=nn.Tanh),
        )
        self.b3 = nn.Sequential(
            _conv(w, w, (1, features // 4)), _conv(w, w, (4, 1)), _conv(w, w, (4, 1))
        )
        self.i1 = nn.Sequential(_conv(w, 2 * w, (1, 1)), _conv(2 * w, 2 * w, (3, 1)))
        self.i2 = nn.Sequential(_conv(w, 2 * w, (1, 1)), _conv(2 * w, 2 * w, (5, 1)))
        self.pool = nn.MaxPool2d((3, 1), stride=1, padding=(1, 0))
        self.i3 = _conv(w, 2 * w, (1, 1))
        self.rnn = nn.LSTM(6 * w, hidden, batch_first=True)
        self.out = nn.Linear(hidden, outputs)

    def forward(self, x):
        z = self.b3(self.b2(self.b1(x.unsqueeze(1))))
        z = torch.cat([self.i1(z), self.i2(z), self.i3(self.pool(z))], dim=1)
        h, _ = self.rnn(z.squeeze(3).transpose(1, 2))
        return self.out(h[:, -1])


class LatencyNet(nn.Module):
    """Mean and variance of the mid move over every horizon, given features and the latency with
    which the trader will act. The latency modulates the hidden layer (feature-wise scale and shift),
    so one network covers the whole latency axis, including values between the training grid's."""

    def __init__(self, features: int, horizons: int, hidden: int = 96, dropout: float = 0.1):
        super().__init__()
        self.horizons = horizons
        self.a = nn.Linear(features, hidden)
        self.film = nn.Sequential(nn.Linear(2, 32), nn.SiLU(), nn.Linear(32, 2 * hidden))
        self.b = nn.Linear(hidden, hidden)
        self.drop = nn.Dropout(dropout)
        self.mu = nn.Linear(hidden, horizons)
        self.lv = nn.Linear(hidden, horizons)
        nn.init.zeros_(self.film[-1].weight)
        nn.init.zeros_(self.film[-1].bias)
        nn.init.zeros_(self.mu.weight)
        nn.init.zeros_(self.lv.weight)
        nn.init.zeros_(self.lv.bias)

    def forward(self, x, lat):
        h = nn.functional.silu(self.a(x))
        g, s = self.film(encode_latency(lat)).chunk(2, dim=-1)
        h = self.drop(h * (1 + g) + s)
        h = self.drop(nn.functional.silu(self.b(h)) + h)
        return self.mu(h), self.lv(h).clamp(-6, 4)


def encode_latency(ns: torch.Tensor) -> torch.Tensor:
    v = torch.log10(1 + ns / 1e4) / 5  # 0 at zero latency, about 1 at one second
    return torch.stack([v, v * v], dim=-1)


def beta_nll(mu, lv, y, beta: float = 0.5):
    """Gaussian NLL weighted by variance^beta (Seitzer et al., 2022). Plain NLL lets the network
    explain hard rows away by raising their variance and stop learning their mean."""
    v = lv.exp()
    return ((0.5 * lv + 0.5 * (y - mu) ** 2 / v) * v.detach() ** beta).mean()


@dataclass
class TrainConfig:
    epochs: int = 15
    batch: int = 512
    lr: float = 1e-3
    weight_decay: float = 1e-4
    patience: int = 3
    seed: int = 0
    device: str = "auto"


def train_loop(model, cfg: TrainConfig, n_train: int, loss_fn, valid_fn) -> dict:
    """`loss_fn(model, index_tensor)` on shuffled training rows, `valid_fn(model)` to a float. Keeps
    the weights of the best validation epoch."""
    dev = device(cfg.device)
    model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    gen = torch.Generator().manual_seed(cfg.seed)
    best, state, bad, history = float("inf"), None, 0, []
    for _ in range(cfg.epochs):
        model.train()
        order = torch.randperm(n_train, generator=gen)
        for k in range(0, n_train - cfg.batch + 1, cfg.batch):
            loss = loss_fn(model, order[k : k + cfg.batch].to(dev))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            v = valid_fn(model)
        history.append(v)
        if v < best - 1e-6:
            best, bad = v, 0
            state = copy.deepcopy({k: t.detach().cpu() for k, t in model.state_dict().items()})
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    if state is not None:
        model.load_state_dict(state)
    model.eval()
    return {"best": best, "epochs": len(history), "history": history}


def count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


# ---- windows over an event stream ----------------------------------------------------------


@dataclass
class Windows:
    """Batches of [len(rows), T, C] gathered from one long [N, C] array. Positions before the start
    of a row's own symbol are zero."""

    stream: torch.Tensor
    first: torch.Tensor  # start of each row's symbol in the stream
    at: torch.Tensor  # stream position of each row
    length: int

    def __call__(self, k: torch.Tensor) -> torch.Tensor:
        off = torch.arange(-self.length + 1, 1, device=self.stream.device)
        pos = self.at[k][:, None] + off
        ok = pos >= self.first[k][:, None]
        return self.stream[pos.clamp(min=0)] * ok.unsqueeze(-1)


def fit_windows(
    model: nn.Module, win: Windows, y: np.ndarray, train, valid, cfg: TrainConfig
) -> dict:
    """Regression of all horizons at once, mean squared error on clipped standardised labels."""
    dev = device(cfg.device)
    t = torch.as_tensor(y, dtype=torch.float32, device=dev)
    tr = torch.as_tensor(train, device=dev)
    va = torch.as_tensor(valid, device=dev)

    def loss(m, k):
        r = tr[k]
        return ((m(win(r)) - t[r]) ** 2).mean()

    def val(m):
        s = sum(((m(win(r)) - t[r]) ** 2).sum().item() for r in va.split(EVAL_BATCH))
        return s / (len(va) * t.shape[1])

    return train_loop(model, cfg, len(tr), loss, val)


@torch.no_grad()
def predict_windows(model, win: Windows, rows, dev) -> np.ndarray:
    r = torch.as_tensor(rows, device=dev)
    return torch.cat([model(win(k)).cpu() for k in r.split(EVAL_BATCH)]).numpy().astype(np.float64)


# ---- latency-conditioned ensemble -----------------------------------------------------------


@dataclass
class LatencyEnsemble:
    latencies: tuple[int, ...]
    members: int = 5
    hidden: int = 96
    conditioned: bool = True  # False: train at zero latency only
    heteroscedastic: bool = True
    horizons: tuple[int, ...] | None = None  # restrict the targets, for ablation
    cfg: TrainConfig = None

    def fit(self, x, y, xv, yv):
        """y is [n, H, L] standardised and clipped."""
        cfg = self.cfg or TrainConfig(epochs=25, batch=1024, device="cpu")
        use = list(self.horizons) if self.horizons else list(range(y.shape[1]))
        tx, ty = torch.as_tensor(x), torch.as_tensor(y[:, use])
        vx, vy = torch.as_tensor(xv), torch.as_tensor(yv[:, use])
        grid = torch.tensor(self.latencies, dtype=torch.float32)
        n_lat = len(grid) if self.conditioned else 1
        self.models, self.info = [], []
        for m in range(self.members):
            seed = cfg.seed * 1000 + m
            seed_all(seed)
            net = LatencyNet(x.shape[1], len(use), self.hidden)
            pick = torch.Generator().manual_seed(seed)

            def loss(model, k, pick=pick):
                j = torch.randint(0, n_lat, (len(k),), generator=pick)
                mu, lv = model(tx[k], grid[j])
                t = ty[k, :, j]
                return beta_nll(mu, lv, t) if self.heteroscedastic else ((mu - t) ** 2).mean()

            def val(model):
                tot = 0.0
                for j in range(n_lat):
                    mu, lv = model(vx, grid[j].expand(len(vx)))
                    if self.heteroscedastic:
                        # The proper score. The weighted loss is for gradients only: its weights
                        # move with the predicted variance, so its value is not comparable
                        # between epochs.
                        tot += beta_nll(mu, lv, vy[:, :, j], beta=0.0).item()
                    else:
                        tot += ((mu - vy[:, :, j]) ** 2).mean().item()
                return tot / n_lat

            c = copy.copy(cfg)
            c.seed = seed
            self.info.append(train_loop(net, c, len(tx), loss, val))
            self.models.append(net)
        self.const_var = None
        if not self.heteroscedastic:
            mu, _, _ = self.predict(xv, 0)
            self.const_var = ((yv[:, use, 0] - mu) ** 2).mean(axis=0)
        return self

    @torch.no_grad()
    def predict(self, x, latency_ns: float):
        """Mean, aleatoric variance and epistemic variance (spread of the members' means)."""
        tx = torch.as_tensor(x)
        lat = torch.full((len(tx),), float(latency_ns if self.conditioned else 0))
        out = [m(tx, lat) for m in self.models]
        mu = torch.stack([o[0] for o in out]).double().numpy()
        va = torch.stack([o[1].exp() for o in out]).double().numpy()
        alea = (
            va.mean(axis=0)
            if self.heteroscedastic
            else (
                np.broadcast_to(self.const_var, mu.shape[1:])
                if self.const_var is not None
                else np.ones(mu.shape[1:])
            )
        )
        epi = mu.var(axis=0, ddof=1) if len(out) > 1 else np.zeros(mu.shape[1:])
        return mu.mean(axis=0), alea, epi
