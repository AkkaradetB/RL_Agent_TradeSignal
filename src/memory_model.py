"""Memory model: an online pattern memory that forecasts the 5-day direction only when it recognises
a familiar, trustworthy pattern, and abstains otherwise. Its daily signal (up / down / none) is one
part of the RL agent's state."""
from __future__ import annotations

import math
from collections import deque
from dataclasses import replace

import numpy as np
import pandas as pd

from .config import Config
from .evaluate import metrics, period
from .features import build_features, feature_cols


def _phi(x: float) -> float:
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


class PatternMemory:
    """Online cluster memory: each cluster stores a centroid and decayed outcome statistics."""

    def __init__(self, dim: int, cfg: Config):
        self.cfg, self.dim = cfg, dim
        cap = 256
        self.C = np.zeros((cap, dim))
        self.alive = np.zeros(cap, bool)
        z = lambda: np.zeros(cap)  # noqa: E731
        self.count, self.w, self.w2, self.m, self.S = z(), z(), z(), z(), z()
        self.sa, self.sb, self.last, self.cus = z(), z(), z(), z()
        self.n = 0
        self.n_created = self.n_removed = self.n_merged = self.n_aged = self.n_util_merged = 0

    def _grow(self):
        cap = len(self.alive) * 2
        b = np.zeros((cap, self.dim)); b[:len(self.C)] = self.C; self.C = b
        for name in ("alive", "count", "w", "w2", "m", "S", "sa", "sb", "last", "cus"):
            a = getattr(self, name)
            b = np.zeros(cap, a.dtype); b[:len(a)] = a; setattr(self, name, b)

    def size(self) -> int:
        return int(self.alive[:self.n].sum())

    def nearest(self, x: np.ndarray) -> tuple[int, float]:
        if self.n == 0 or not self.alive[:self.n].any():
            return -1, math.inf
        d = np.sqrt(((self.C[:self.n] - x) ** 2).sum(1) / self.dim)
        d[~self.alive[:self.n]] = math.inf
        j = int(np.argmin(d))
        return j, float(d[j])

    def stats(self, j: int) -> tuple[float, float, float]:
        """(mean outcome, effective n, t-stat)."""
        w, w2 = self.w[j], self.w2[j]
        if w <= 0:
            return 0.0, 0.0, 0.0
        neff = w * w / w2
        k = self.cfg.var_prior_n
        var = (self.S[j] + k * 1.0) / (w + k)
        t = self.m[j] / math.sqrt(var / neff)
        return float(self.m[j]), float(neff), float(t)

    def utility(self, j: int) -> tuple[float, float]:
        """(P(hit rate > 0.5) under a Beta posterior on the shadow track record, observations)."""
        a, b = self.sa[j] + 1, self.sb[j] + 1
        mean = a / (a + b)
        sd = math.sqrt(a * b / ((a + b) ** 2 * (a + b + 1)))
        return _phi((mean - 0.5) / sd), float(self.sa[j] + self.sb[j])

    def learn(self, x: np.ndarray, y: float, t: int) -> int:
        j, d = self.nearest(x)
        if j < 0 or d > self.cfg.r_new:
            if self.n >= len(self.alive):
                self._grow()
            j = self.n; self.n += 1
            self.C[j] = x; self.alive[j] = True
            self.n_created += 1
        else:
            a = max(1.0 / (self.count[j] + 1), self.cfg.centroid_alpha)
            self.C[j] += a * (x - self.C[j])
        dec = self.cfg.outcome_decay
        self.count[j] += 1
        w_new = dec * self.w[j] + 1
        delta = y - self.m[j]
        self.m[j] += delta / w_new
        self.S[j] = dec * self.S[j] + delta * (y - self.m[j])
        self.w[j] = w_new
        self.w2[j] = dec * dec * self.w2[j] + 1
        self.last[j] = t
        return j

    def shadow_score(self, j: int, hit: bool):
        if j < 0 or j >= self.n or not self.alive[j]:
            return
        d = self.cfg.shadow_decay
        self.sa[j] = d * self.sa[j] + (1.0 if hit else 0.0)
        self.sb[j] = d * self.sb[j] + (0.0 if hit else 1.0)
        self.cus[j] = max(0.0, self.cus[j] + (0.0 if hit else 1.0) - 0.5 - self.cfg.cusum_delta)

    def retract(self, t: int):
        """Forget patterns that stopped working: remove, merge, age out, size cap."""
        cfg = self.cfg
        idx = np.flatnonzero(self.alive[:self.n])
        if cfg.retract_remove or cfg.retract_merge:
            for j in idx:
                if not self.alive[j]:
                    continue
                p, obs = self.utility(j)
                if cfg.retract_remove and self.cus[j] > cfg.cusum_h:        # drift alarm
                    self.alive[j] = False; self.n_removed += 1
                    continue
                if obs >= cfg.retract_min_obs and p < cfg.merge_util_prob:  # deteriorating utility
                    if cfg.retract_merge:
                        d = np.sqrt(((self.C[:self.n] - self.C[j]) ** 2).sum(1) / self.dim)
                        d[~self.alive[:self.n]] = math.inf; d[j] = math.inf
                        k = int(np.argmin(d))
                        if d[k] < cfg.r_new:
                            self._merge(k, j); self.n_util_merged += 1
                            continue
                    if cfg.retract_remove and p < cfg.retract_prob:
                        self.alive[j] = False; self.n_removed += 1
        if cfg.retract_age:
            stale = idx[(t - self.last[idx]) > cfg.max_age]
            for j in stale:
                if self.alive[j]:
                    self.alive[j] = False; self.n_aged += 1
        if cfg.retract_merge:
            idx = np.flatnonzero(self.alive[:self.n])
            if len(idx) > 1:
                C = self.C[idx]
                D = np.sqrt(((C[:, None, :] - C[None, :, :]) ** 2).sum(-1) / self.dim)
                np.fill_diagonal(D, math.inf)
                ii, jj = np.where(np.triu(D < cfg.merge_radius))
                for a, b in zip(idx[ii], idx[jj]):
                    if self.alive[a] and self.alive[b]:
                        self._merge(a, b)
        alive = np.flatnonzero(self.alive[:self.n])
        if len(alive) > cfg.max_clusters:
            drop = alive[np.argsort(self.last[alive])[: len(alive) - cfg.max_clusters]]
            self.alive[drop] = False; self.n_aged += len(drop)

    def _merge(self, a: int, b: int):
        wa, wb = self.w[a], self.w[b]
        W = wa + wb
        if W > 0:
            ma, mb = self.m[a], self.m[b]
            self.C[a] = (wa * self.C[a] + wb * self.C[b]) / W
            self.m[a] = (wa * ma + wb * mb) / W
            self.S[a] = self.S[a] + self.S[b] + wa * wb / W * (ma - mb) ** 2
        self.w[a] = W; self.w2[a] += self.w2[b]; self.count[a] += self.count[b]
        self.sa[a] += self.sa[b]; self.sb[a] += self.sb[b]; self.cus[a] = max(self.cus[a], self.cus[b])
        self.last[a] = max(self.last[a], self.last[b])
        self.alive[b] = False; self.n_merged += 1


def run_memory_model(feat: pd.DataFrame, cfg: Config) -> tuple[pd.DataFrame, dict]:
    """Strict walk-forward run. At day t the memory knows only outcomes y_s with s + h <= t.
    A forecast is ACCEPTED only if all three gate checks pass: similarity, confidence, utility."""
    cols = feature_cols(feat)
    X = feat[cols].to_numpy()
    y = feat["y"].to_numpy()
    vol_pct = feat["vol_pct"].to_numpy()
    n = len(feat)
    valid = ~np.isnan(X).any(1) & ~np.isnan(vol_pct)

    mem = PatternMemory(len(cols), cfg)
    pending: deque = deque()
    rec = {k: np.full(n, np.nan) for k in
           ("cluster", "dist", "radius", "pred_mean", "pred_sign", "neff", "tstat", "util_p", "util_obs")}
    accepted = np.zeros(n, bool)
    predicted = np.zeros(n, bool)
    reason = np.full(n, "", dtype=object)
    mem_size = np.zeros(n)

    for t in range(n):
        # 1. learn every outcome that has become observable by the close of day t
        while pending and pending[0][0] + cfg.h <= t:
            s, j, psign = pending.popleft()
            if np.isnan(y[s]):
                continue
            if psign != 0:
                mem.shadow_score(j, psign * y[s] > 0)
            mem.learn(X[s], y[s], t)
        if cfg.retraction and t % cfg.retract_every == 0:
            mem.retract(t)
        mem_size[t] = mem.size()
        if not valid[t]:
            continue

        # 2. match, gate, forecast
        x = X[t]
        j, d = mem.nearest(x)
        radius = cfg.r_gate
        if cfg.vol_gate:
            radius = cfg.r_gate / (1 + cfg.vol_shrink * max(0.0, 2 * (vol_pct[t] - 0.5)))
        rec["radius"][t] = radius
        psign_shadow = 0
        if j >= 0:
            m, neff, tstat = mem.stats(j)
            up, uobs = mem.utility(j)
            sign = 1.0 if m > 0 else -1.0
            rec["cluster"][t] = j
            rec["dist"][t], rec["pred_mean"][t], rec["pred_sign"][t] = d, m, sign
            rec["neff"][t], rec["tstat"][t] = neff, tstat
            rec["util_p"][t], rec["util_obs"][t] = up, uobs
            predicted[t] = True
            if d <= cfg.r_new and mem.count[j] >= cfg.shadow_min_n:
                psign_shadow = int(sign)
            sim_ok = d <= radius
            conf_ok = neff >= cfg.n_min and abs(tstat) >= cfg.t_min
            util_ok = (not cfg.util_gate) or (uobs >= cfg.util_min_obs and up >= cfg.util_prob)
            if not cfg.gating:
                accepted[t], reason[t] = True, "accepted"
            elif not sim_ok:
                reason[t] = "novel_pattern"
            elif not conf_ok:
                reason[t] = "low_confidence"
            elif not util_ok:
                reason[t] = "poor_track_record"
            else:
                accepted[t], reason[t] = True, "accepted"
        else:
            reason[t] = "empty_memory"
        pending.append((t, j, psign_shadow))

    out = pd.DataFrame(rec, index=feat.index)
    out["valid"] = valid
    out["predicted"] = predicted
    out["accepted"] = accepted
    out["reason"] = reason
    out["mem_size"] = mem_size
    out["y"] = y
    out["fwd_ret"] = feat["fwd_ret"].to_numpy()
    out["vol_pct"] = vol_pct
    info = {"clusters_alive": mem.size(), "created": mem.n_created, "removed": mem.n_removed,
            "merged": mem.n_merged, "merged_for_poor_utility": mem.n_util_merged, "aged": mem.n_aged}
    return out, info


def tune_gate(close: pd.Series, base: Config, cross: dict | None,
              cov_target=(0.10, 0.20)) -> tuple[Config, pd.DataFrame]:
    """3 x 3 grid over the gate thresholds, scored ONLY on the train split (2000-2012).
    Picks the best hit rate among settings whose coverage is 10-20%."""
    rows = []
    feat = build_features(close, base, cross)
    for r_gate in (0.35, 0.45, 0.55):
        for t_min in (1.0, 1.5, 2.0):
            cfg = replace(base, r_gate=r_gate, t_min=t_min)
            out, _ = run_memory_model(feat, cfg)
            m = metrics(period(out, "train"))
            rows.append({"r_gate": r_gate, "t_min": t_min, **{k: m.get(k) for k in
                         ("coverage", "hit_rate", "z_vs_50", "mean_signed_outcome")}})
    grid = pd.DataFrame(rows)
    ok = grid[(grid["coverage"] >= cov_target[0]) & (grid["coverage"] <= cov_target[1])]
    pick = (ok if len(ok) else grid.assign(gap=(grid["coverage"] - np.mean(cov_target)).abs())
            .nsmallest(3, "gap")).sort_values("hit_rate", ascending=False).iloc[0]
    grid["chosen"] = (grid["r_gate"] == pick["r_gate"]) & (grid["t_min"] == pick["t_min"])
    return replace(base, r_gate=float(pick["r_gate"]), t_min=float(pick["t_min"])), grid
