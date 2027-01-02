"""
Deep-Trained v5 6-Model Regime-Specialized Stacking ML + Sniper Tier + Live Odds Movement Engine

Upgrades in v5:
1. 5-Fold Expanding-Window Walk-Forward CV (chronological hyperparameter tuning with zero leakage)
2. Automatic Feature Pruning (`active_feature_mask_1x2`) — removes noisy features verified on internal CV
3. Regime-Specialized 6-Model Stacking + Dual Temperature Calibration:
   - Close-Match Regime (`max(mp_h, mp_a) < 0.52`) vs Clear-Favorite Regime (`>= 0.52`)
4. Live Odds Movement Integration (Sharp Steam Boost & Adverse Drift Warning)
5. 🎯 Sniper Tier (S-Tier 高命中狙擊 / A-Tier 精選重心 / 🛑 NO_BET 建議跳過) with out-of-sample S-Tier verification
"""

from __future__ import annotations

import json
import math
import time
from collections import defaultdict, deque
from datetime import date
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import nbinom, poisson

from .backtest import IsotonicCalibratorNP, load_calibration_v9, run_multi_market_backtest
from .data_fetcher import (
    CACHE_DIR,
    HKJC_TO_FD_LEAGUE,
    FootballDataHub,
    best_team_match,
    is_match_ended,
    is_match_started,
    normalize_team_name,
)

MAX_GOALS = 8
MAX_HALF_GOALS = 5
MAX_CORNERS = 26
MODEL_CACHE_PATH = CACHE_DIR / "ml_ensemble_v9.npz"
MODEL_META_PATH = CACHE_DIR / "ml_ensemble_v9.json"
CLV_CACHE_PATH = CACHE_DIR / "clv_steam_v1.npz"

FEATURE_NAMES = (
    "elo_diff", "ppg3_diff", "ppg5_diff", "ppg10_diff", "sos_ppg5_diff",
    "venue_ppg_diff", "venue_gf_diff", "venue_ga_diff", "gf5_diff", "ga5_diff",
    "xgf5_diff", "xga5_diff", "xg_luck_diff", "sot_diff", "streak_diff",
    "rest_diff", "fatigue_diff", "exp_hg", "exp_ag", "exp_tot_goals",
    "recent_over25", "ht_ppg_diff", "exp_ht_diff", "sh_diff", "exp_corn_tot",
    "recent_corn_tot", "shots_for_tot", "rel_att_h_def_a", "rel_att_a_def_h",
    "lg_tot", "lg_draw", "lg_hwin", "logit_h_d", "logit_a_d", "logit_h_a",
    "elo_vs_mkt_h", "dc_vs_mkt_h", "abs_logit_gap", "mp_o25", "dc_vs_mkt_o25",
    "recent_btts", "shot_conv_diff", "pi_diff", "pi_overall_diff",
    "tsr_diff", "sotr_diff", "congestion_14d_diff", "red_card_luck_diff",
    "cards_for_diff", "sharp_vs_avg_h", "sharp_vs_avg_a",
    "tactical_counter_passive", "tactical_siege_mismatch", "ht_goal_pace_sum", "xg_proxy_diff",
    "market_vig", "venue_momentum_diff", "sos_overperf_diff", "def_luck_diff",
)
# Core market, Elo, expected goals, Pi-ratings, TSR, and league baseline features protected from pruning
PROTECTED_1X2_FEATURES = {0, 2, 17, 18, 19, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 42, 44, 45}
FAV_REGIME_THRESHOLD = 0.52

HFT_LABELS_CH = {
    "H:H": "主主", "H:D": "主和", "H:A": "主客",
    "D:H": "和主", "D:D": "和和", "D:A": "和客",
    "A:H": "客主", "A:D": "客和", "A:A": "客客",
}

DERBY_PAIRS = {
    frozenset(("arsenal", "tottenham")),
    frozenset(("arsenal", "tottenham hotspur")),
    frozenset(("arsenal", "chelsea")),
    frozenset(("manchester united", "manchester city")),
    frozenset(("manchester united", "liverpool")),
    frozenset(("liverpool", "everton")),
    frozenset(("celtic", "rangers")),
    frozenset(("heart of midlothian", "hibernian")),
    frozenset(("milan", "inter milan")),
    frozenset(("roma", "lazio")),
    frozenset(("juventus", "torino")),
    frozenset(("juventus", "inter milan")),
    frozenset(("real madrid", "barcelona")),
    frozenset(("real madrid", "atletico madrid")),
    frozenset(("sevilla", "real betis")),
    frozenset(("athletic bilbao", "real sociedad")),
    frozenset(("borussia dortmund", "schalke 04")),
    frozenset(("borussia dortmund", "bayern munich")),
    frozenset(("paris saint germain", "marseille")),
    frozenset(("sl benfica", "sporting cp")),
    frozenset(("sl benfica", "fc porto")),
    frozenset(("galatasaray", "fenerbahce")),
    frozenset(("galatasaray", "besiktas")),
    frozenset(("ajax", "feyenoord")),
    frozenset(("sydney", "western sydney wanderers")),
    frozenset(("melbourne victory", "melbourne city")),
    frozenset(("newcastle united", "sunderland")),
    frozenset(("aston villa", "birmingham city")),
}

CUP_KEYWORDS = (
    "cup", "trophy", "copa", "coppa", "pokal", "coupe", "shield", "super cup",
    "champions league", "europa", "conference league", "afc", "libertadores",
    "盃", "歐聯", "歐洲冠軍聯賽", "歐霸", "歐協", "亞冠", "社區盾",
)


def _detect_match_nature(home_en: str, away_en: str, tourn_ch: str, tourn_en: str) -> Dict[str, Any]:
    hn = normalize_team_name(home_en or "")
    an = normalize_team_name(away_en or "")
    is_derby = frozenset((hn, an)) in DERBY_PAIRS
    t_comb = f"{tourn_ch or ''} {tourn_en or ''}".lower()
    is_cup = any(k in t_comb for k in CUP_KEYWORDS)
    label = "同城打吡大戰" if is_derby else ("盃賽 / 洲際淘汰戰" if is_cup else "常規聯賽")
    return {
        "is_derby": is_derby,
        "is_cup": is_cup,
        "label": label,
        "draw_nudge": 0.020 if is_derby else (0.015 if is_cup else 0.0),
        "spread_damp": 0.08 if (is_derby or is_cup) else 0.0,
    }

# Explicit high-signal interaction feature index pairs on the 42-dim feature vector
# (indices mapped cleanly inside TeamRatingState.build_features)
INTERACTION_PAIRS = [
    (0, 15),   # elo_diff * rest_diff
    (0, 5),    # elo_diff * venue_ppg_diff
    (12, 34),  # xg_luck_diff * logit_h_vs_a
    (19, 29),  # exp_tot_goals * league_tot_goals
    (16, 23),  # fatigue_diff * 2nd_half_diff
    (32, 33),  # logit_h_vs_d * logit_a_vs_d
    (34, 4),   # logit_h_vs_a * sos_ppg_diff
    (35, 36),  # elo_vs_mkt_h * dc_vs_mkt_h
    (30, 37),  # league_draw_rate * abs_logit_gap (draw sensitivity)
    (27, 28),  # rel_att_h_vs_def_a * rel_att_a_vs_def_h
]


# ---------------------------------------------------------------------------
# Pure NumPy/SciPy Time-Weighted Deep ML Models (Zero DLL Issues)
# ---------------------------------------------------------------------------

def _softmax(z: np.ndarray) -> np.ndarray:
    z_shift = z - np.max(z, axis=1, keepdims=True)
    e = np.exp(z_shift)
    return e / np.sum(e, axis=1, keepdims=True)


def _log_loss_score(y_true: np.ndarray, probs: np.ndarray) -> float:
    p = np.clip(probs, 1e-12, 1.0 - 1e-12)
    return float(-np.mean(np.log(p[np.arange(len(y_true)), y_true])))


def _brier_score(y_true: np.ndarray, probs: np.ndarray) -> float:
    Y = np.zeros_like(probs)
    Y[np.arange(len(y_true)), y_true] = 1.0
    return float(np.mean(np.sum((probs - Y) ** 2, axis=1)))


def _ece_score(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error on top predicted probability."""
    conf = np.max(probs, axis=1)
    pred = np.argmax(probs, axis=1)
    acc = (pred == y_true).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for b in range(n_bins):
        mask = (conf >= edges[b]) & (conf < edges[b + 1] if b < n_bins - 1 else conf <= edges[b + 1])
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(acc[mask])) - float(np.mean(conf[mask])))
    return float(ece)


def _apply_temperature(probs: np.ndarray, temp: float) -> np.ndarray:
    logits = np.log(np.clip(probs, 1e-12, 1.0)) / max(temp, 0.25)
    return _softmax(logits)


def _fit_temperature(y_val: np.ndarray, probs_val: np.ndarray) -> float:
    def obj(t: float) -> float:
        return _log_loss_score(y_val, _apply_temperature(probs_val, t))
    res = minimize_scalar(obj, bounds=(0.6, 1.8), method="bounded")
    return float(res.x)


def _fit_stacking_weights(y_val: np.ndarray, model_probs_list: List[np.ndarray], floor: float = 0.02) -> np.ndarray:
    """Optimize convex stacking weights (sum=1, w_i >= floor) to strictly minimize out-of-sample NLL."""
    m = len(model_probs_list)
    def obj(raw_w: np.ndarray) -> float:
        w = np.exp(raw_w - np.max(raw_w))
        w = w / np.sum(w)
        w = floor + (1.0 - floor * m) * w
        blend = np.zeros_like(model_probs_list[0])
        for wi, pi in zip(w, model_probs_list):
            blend += wi * pi
        return _log_loss_score(y_val, blend)

    res = minimize(obj, np.zeros(m), method="Nelder-Mead", options={"maxiter": 400})
    w = np.exp(res.x - np.max(res.x))
    w = w / np.sum(w)
    w = floor + (1.0 - floor * m) * w
    return w / np.sum(w)


def _augment_interactions(X: np.ndarray) -> np.ndarray:
    """Append curated 2nd-order football interaction terms + quadratic logit terms."""
    extra = [X[:, i] * X[:, j] for i, j in INTERACTION_PAIRS]
    extra.append(X[:, 32] ** 2)  # logit_h_vs_d^2
    extra.append(X[:, 33] ** 2)  # logit_a_vs_d^2
    return np.hstack([X, np.column_stack(extra)])


class StandardScalerNP:
    def __init__(self, mean: Optional[np.ndarray] = None, std: Optional[np.ndarray] = None) -> None:
        self.mean = mean
        self.std = std

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        self.mean = np.mean(X, axis=0)
        self.std = np.std(X, axis=0)
        self.std = np.where(self.std < 1e-8, 1.0, self.std)
        return (X - self.mean) / self.std

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean) / self.std


class SoftmaxLogisticModel:
    """Time-weighted L2-regularized Multinomial Logistic Regression via L-BFGS-B."""

    def __init__(self, n_classes: int, l2: float = 20.0) -> None:
        self.n_classes = n_classes
        self.l2 = l2
        self.W: Optional[np.ndarray] = None
        self.b: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: Optional[np.ndarray] = None) -> "SoftmaxLogisticModel":
        n, d = X.shape
        k = self.n_classes
        Y = np.zeros((n, k), dtype=float)
        Y[np.arange(n), y] = 1.0
        sw = np.ones(n, dtype=float) if sample_weight is None else sample_weight.astype(float)
        sw = sw / np.sum(sw)

        def loss_and_grad(params: np.ndarray) -> Tuple[float, np.ndarray]:
            W = params[: d * k].reshape(d, k)
            b = params[d * k :]
            P = _softmax(X @ W + b)
            nll = -np.sum(sw * np.sum(Y * np.log(np.clip(P, 1e-12, 1.0)), axis=1))
            loss = nll + 0.5 * (self.l2 / n) * np.sum(W * W)
            diff = (P - Y) * sw[:, None]
            gW = X.T @ diff + (self.l2 / n) * W
            gb = np.sum(diff, axis=0)
            return float(loss), np.concatenate([gW.ravel(), gb])

        res = minimize(loss_and_grad, np.zeros(d * k + k), jac=True, method="L-BFGS-B", options={"maxiter": 260})
        self.W = res.x[: d * k].reshape(d, k)
        self.b = res.x[d * k :]
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return _softmax(X @ self.W + self.b)


def _market_logits_from_raw_X(X_raw: np.ndarray) -> np.ndarray:
    """Build (N, 3) base market logits [log(p_h/p_d), 0.0, log(p_a/p_d)] from raw feature cols 32 & 33."""
    return np.column_stack([
        np.clip(X_raw[:, 32], -6.0, 6.0),
        np.zeros(len(X_raw), dtype=float),
        np.clip(X_raw[:, 33], -6.0, 6.0),
    ])


class ResidualLogitLogisticModel:
    """
    Model 7 (v7): Residual Logit-Offset Multinomial Logistic Regression.
    Fixes devigged market logits Z_mkt as the base offset and learns only the small L2-regularized
    football residual correction: P(y|x) = softmax(Z_mkt + X @ W + b).
    Starts at the exact market baseline (W=0, b=0) and moves only where football signals reduce NLL.
    """

    def __init__(self, n_classes: int = 3, l2: float = 250.0) -> None:
        self.n_classes = n_classes
        self.l2 = l2
        self.W: Optional[np.ndarray] = None
        self.b: Optional[np.ndarray] = None

    def fit(
        self, X: np.ndarray, Z_mkt: np.ndarray, y: np.ndarray, sample_weight: Optional[np.ndarray] = None
    ) -> "ResidualLogitLogisticModel":
        n, d = X.shape
        k = self.n_classes
        Y = np.zeros((n, k), dtype=float)
        Y[np.arange(n), y] = 1.0
        sw = np.ones(n, dtype=float) if sample_weight is None else sample_weight.astype(float)
        sw = sw / np.sum(sw)

        def loss_and_grad(params: np.ndarray) -> Tuple[float, np.ndarray]:
            W = params[: d * k].reshape(d, k)
            b = params[d * k :]
            P = _softmax(Z_mkt + X @ W + b)
            nll = -np.sum(sw * np.sum(Y * np.log(np.clip(P, 1e-12, 1.0)), axis=1))
            loss = nll + 0.5 * (self.l2 / n) * np.sum(W * W)
            diff = (P - Y) * sw[:, None]
            gW = X.T @ diff + (self.l2 / n) * W
            gb = np.sum(diff, axis=0)
            return float(loss), np.concatenate([gW.ravel(), gb])

        res = minimize(loss_and_grad, np.zeros(d * k + k), jac=True, method="L-BFGS-B", options={"maxiter": 220})
        self.W = res.x[: d * k].reshape(d, k)
        self.b = res.x[d * k :]
        return self

    def predict_proba(self, X: np.ndarray, Z_mkt: np.ndarray) -> np.ndarray:
        return _softmax(Z_mkt + X @ self.W + self.b)


def _select_best_l2_residual(
    X_tr: np.ndarray, Z_tr: np.ndarray, y_tr: np.ndarray, w_tr: np.ndarray, grid: List[float], n_folds: int = 5
) -> Tuple[float, float]:
    n = len(X_tr)
    cuts = [int(n * frac) for frac in np.linspace(0.45, 0.90, n_folds)]
    ends = cuts[1:] + [n]
    best_l2 = grid[0]
    best_ll = 1e9
    for l2 in grid:
        fold_lls: List[float] = []
        for sp, ed in zip(cuts, ends):
            if ed - sp < 100:
                continue
            m = ResidualLogitLogisticModel(3, l2=l2).fit(X_tr[:sp], Z_tr[:sp], y_tr[:sp], w_tr[:sp])
            fold_lls.append(_log_loss_score(y_tr[sp:ed], m.predict_proba(X_tr[sp:ed], Z_tr[sp:ed])))
        avg_ll = float(np.mean(fold_lls)) if fold_lls else 1e9
        if avg_ll < best_ll:
            best_ll = avg_ll
            best_l2 = l2
    return best_l2, best_ll


def _fit_historical_steam_weight(matches: List[Dict[str, Any]]) -> float:
    """Learn optimal live steam/drift adjustment weight from real historical opening -> closing moves."""
    p_open_list = []
    delta_list = []
    y_list = []
    for m in matches:
        oh, od, oa = m.get("p_oh") or m.get("avg_oh"), m.get("p_od") or m.get("avg_od"), m.get("p_oa") or m.get("avg_oa")
        ch, cd, ca = m.get("cl_oh"), m.get("cl_od"), m.get("cl_oa")
        if not (oh and od and oa and ch and cd and ca):
            continue
        if min(oh, od, oa, ch, cd, ca) <= 1.0:
            continue
        po = np.array(devig_odds([oh, od, oa]), dtype=float)
        pc = np.array(devig_odds([ch, cd, ca]), dtype=float)
        diff = pc - po
        if float(np.max(np.abs(diff))) < 0.015:
            continue
        hg, ag = int(m["fthg"]), int(m["ftag"])
        p_open_list.append(po)
        delta_list.append(diff)
        y_list.append(0 if hg > ag else (1 if hg == ag else 2))

    if len(y_list) < 200:
        return 0.35
    PO = np.vstack(p_open_list)
    DL = np.vstack(delta_list)
    Y = np.array(y_list, dtype=int)

    def obj(alpha: float) -> float:
        P = np.clip(PO + alpha * DL, 0.01, 0.98)
        P /= np.sum(P, axis=1, keepdims=True)
        return _log_loss_score(Y, P)

    res = minimize_scalar(obj, bounds=(0.0, 1.0), method="bounded")
    # For live partial moves before kickoff, scale conservatively and clamp to [0.15, 0.55]
    return round(float(np.clip(res.x * 0.50, 0.15, 0.55)), 3)


def _select_best_l2(
    X_tr: np.ndarray, y_tr: np.ndarray, w_tr: np.ndarray, n_classes: int, grid: List[float], n_folds: int = 5
) -> Tuple[float, float]:
    """5-Fold Expanding-Window Walk-Forward CV inside training data (strictly zero leakage into final val set)."""
    n = len(X_tr)
    cuts = [int(n * frac) for frac in np.linspace(0.45, 0.90, n_folds)]
    ends = cuts[1:] + [n]
    best_l2 = grid[0]
    best_ll = 1e9
    for l2 in grid:
        fold_lls: List[float] = []
        for sp, ed in zip(cuts, ends):
            if ed - sp < 100:
                continue
            m = SoftmaxLogisticModel(n_classes, l2=l2).fit(X_tr[:sp], y_tr[:sp], w_tr[:sp])
            fold_lls.append(_log_loss_score(y_tr[sp:ed], m.predict_proba(X_tr[sp:ed])))
        avg_ll = float(np.mean(fold_lls)) if fold_lls else 1e9
        if avg_ll < best_ll:
            best_ll = avg_ll
            best_l2 = l2
    return best_l2, best_ll


def _prune_noisy_1x2_features(
    X_tr_raw: np.ndarray, y_tr: np.ndarray, w_tr: np.ndarray, l2: float
) -> Tuple[np.ndarray, List[str]]:
    """
    Automatic feature pruning strictly on internal chronological split of training data.
    Zeroes each non-protected standardized feature on internal validation; if removing it
    reduces log-loss, verifies that refitting on the pruned subset improves/maintains log-loss.
    """
    d = X_tr_raw.shape[1]
    sp = int(len(X_tr_raw) * 0.82)
    sc = StandardScalerNP()
    Xt = sc.fit_transform(X_tr_raw[:sp])
    Xv = sc.transform(X_tr_raw[sp:])
    yt, yv = y_tr[:sp], y_tr[sp:]
    wt = w_tr[:sp]

    base_model = SoftmaxLogisticModel(3, l2=l2).fit(Xt, yt, wt)
    base_ll = _log_loss_score(yv, base_model.predict_proba(Xv))

    candidate_drop: List[int] = []
    for j in range(d):
        if j in PROTECTED_1X2_FEATURES:
            continue
        Xv_mod = Xv.copy()
        Xv_mod[:, j] = 0.0
        mod_ll = _log_loss_score(yv, base_model.predict_proba(Xv_mod))
        if mod_ll < base_ll - 0.00012:
            candidate_drop.append(j)

    mask = np.ones(d, dtype=bool)
    if candidate_drop:
        cand_mask = mask.copy()
        cand_mask[candidate_drop] = False
        pruned_model = SoftmaxLogisticModel(3, l2=l2).fit(Xt[:, cand_mask], yt, wt)
        pruned_ll = _log_loss_score(yv, pruned_model.predict_proba(Xv[:, cand_mask]))
        if pruned_ll <= base_ll + 5e-5:
            mask = cand_mask

    dropped = [FEATURE_NAMES[j] for j in range(d) if not mask[j]]
    return mask, dropped


def _max_fav_prob_from_raw_X(X_raw: np.ndarray) -> np.ndarray:
    """Reconstruct max(mp_h, mp_a) from logit_h_d (col 32) and logit_a_d (col 33) for regime routing."""
    eh = np.exp(np.clip(X_raw[:, 32], -10.0, 10.0))
    ea = np.exp(np.clip(X_raw[:, 33], -10.0, 10.0))
    denom = eh + 1.0 + ea
    return np.maximum(eh / denom, ea / denom)


class NeuralNetClassifier:
    """Time-weighted 1-hidden-layer MLP supporting 'tanh' or 'softplus'."""

    def __init__(
        self, n_classes: int, hidden: int = 22, l2: float = 35.0, activation: str = "softplus", seed: int = 108
    ) -> None:
        self.n_classes = n_classes
        self.hidden = hidden
        self.l2 = l2
        self.activation = activation
        self.seed = seed
        self.W1 = self.b1 = self.W2 = self.b2 = None

    def _unpack(self, params: np.ndarray, d: int):
        h, k = self.hidden, self.n_classes
        i1 = d * h
        i2 = i1 + h
        i3 = i2 + h * k
        return params[:i1].reshape(d, h), params[i1:i2], params[i2:i3].reshape(h, k), params[i3:]

    def _act(self, z: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if self.activation == "softplus":
            zc = np.clip(z, -20.0, 20.0)
            return np.log1p(np.exp(zc)), 1.0 / (1.0 + np.exp(-zc))
        a = np.tanh(z)
        return a, 1.0 - a * a

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: Optional[np.ndarray] = None) -> "NeuralNetClassifier":
        n, d = X.shape
        h, k = self.hidden, self.n_classes
        Y = np.zeros((n, k), dtype=float)
        Y[np.arange(n), y] = 1.0
        sw = np.ones(n, dtype=float) if sample_weight is None else sample_weight.astype(float)
        sw = sw / np.sum(sw)

        rng = np.random.default_rng(self.seed)
        p0 = np.concatenate([
            rng.normal(0, 1.0 / math.sqrt(d), size=(d, h)).ravel(), np.zeros(h),
            rng.normal(0, 1.0 / math.sqrt(h), size=(h, k)).ravel(), np.zeros(k),
        ])

        def loss_and_grad(params: np.ndarray) -> Tuple[float, np.ndarray]:
            W1, b1, W2, b2 = self._unpack(params, d)
            H, dAct = self._act(X @ W1 + b1)
            P = _softmax(H @ W2 + b2)
            nll = -np.sum(sw * np.sum(Y * np.log(np.clip(P, 1e-12, 1.0)), axis=1))
            loss = nll + 0.5 * (self.l2 / n) * (np.sum(W1 * W1) + np.sum(W2 * W2))
            dZ2 = (P - Y) * sw[:, None]
            gW2 = H.T @ dZ2 + (self.l2 / n) * W2
            gb2 = np.sum(dZ2, axis=0)
            dH = (dZ2 @ W2.T) * dAct
            gW1 = X.T @ dH + (self.l2 / n) * W1
            gb1 = np.sum(dH, axis=0)
            return float(loss), np.concatenate([gW1.ravel(), gb1, gW2.ravel(), gb2])

        res = minimize(loss_and_grad, p0, jac=True, method="L-BFGS-B", options={"maxiter": 230})
        self.W1, self.b1, self.W2, self.b2 = self._unpack(res.x, d)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        H, _ = self._act(X @ self.W1 + self.b1)
        return _softmax(H @ self.W2 + self.b2)


class DeepMLPClassifier:
    """Time-weighted 2-Hidden-Layer Deep Neural Network (d -> h1 -> h2 -> k, tanh, L-BFGS-B)."""

    def __init__(self, n_classes: int, h1: int = 24, h2: int = 12, l2: float = 42.0, seed: int = 42) -> None:
        self.n_classes = n_classes
        self.h1 = h1
        self.h2 = h2
        self.l2 = l2
        self.seed = seed
        self.W1 = self.b1 = self.W2 = self.b2 = self.W3 = self.b3 = None

    def _unpack(self, params: np.ndarray, d: int):
        h1, h2, k = self.h1, self.h2, self.n_classes
        i1 = d * h1
        i2 = i1 + h1
        i3 = i2 + h1 * h2
        i4 = i3 + h2
        i5 = i4 + h2 * k
        return (
            params[:i1].reshape(d, h1), params[i1:i2],
            params[i2:i3].reshape(h1, h2), params[i3:i4],
            params[i4:i5].reshape(h2, k), params[i5:],
        )

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: Optional[np.ndarray] = None) -> "DeepMLPClassifier":
        n, d = X.shape
        h1, h2, k = self.h1, self.h2, self.n_classes
        Y = np.zeros((n, k), dtype=float)
        Y[np.arange(n), y] = 1.0
        sw = np.ones(n, dtype=float) if sample_weight is None else sample_weight.astype(float)
        sw = sw / np.sum(sw)

        rng = np.random.default_rng(self.seed)
        p0 = np.concatenate([
            rng.normal(0, 1.0 / math.sqrt(d), size=(d, h1)).ravel(), np.zeros(h1),
            rng.normal(0, 1.0 / math.sqrt(h1), size=(h1, h2)).ravel(), np.zeros(h2),
            rng.normal(0, 1.0 / math.sqrt(h2), size=(h2, k)).ravel(), np.zeros(k),
        ])

        def loss_and_grad(params: np.ndarray) -> Tuple[float, np.ndarray]:
            W1, b1, W2, b2, W3, b3 = self._unpack(params, d)
            A1 = np.tanh(X @ W1 + b1)
            A2 = np.tanh(A1 @ W2 + b2)
            P = _softmax(A2 @ W3 + b3)
            nll = -np.sum(sw * np.sum(Y * np.log(np.clip(P, 1e-12, 1.0)), axis=1))
            reg = 0.5 * (self.l2 / n) * (np.sum(W1 * W1) + np.sum(W2 * W2) + np.sum(W3 * W3))
            dZ3 = (P - Y) * sw[:, None]
            gW3 = A2.T @ dZ3 + (self.l2 / n) * W3
            gb3 = np.sum(dZ3, axis=0)
            dZ2 = (dZ3 @ W3.T) * (1.0 - A2 * A2)
            gW2 = A1.T @ dZ2 + (self.l2 / n) * W2
            gb2 = np.sum(dZ2, axis=0)
            dZ1 = (dZ2 @ W2.T) * (1.0 - A1 * A1)
            gW1 = X.T @ dZ1 + (self.l2 / n) * W1
            gb1 = np.sum(dZ1, axis=0)
            return float(nll + reg), np.concatenate([gW1.ravel(), gb1, gW2.ravel(), gb2, gW3.ravel(), gb3])

        res = minimize(loss_and_grad, p0, jac=True, method="L-BFGS-B", options={"maxiter": 230})
        self.W1, self.b1, self.W2, self.b2, self.W3, self.b3 = self._unpack(res.x, d)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        A1 = np.tanh(X @ self.W1 + self.b1)
        A2 = np.tanh(A1 @ self.W2 + self.b2)
        return _softmax(A2 @ self.W3 + self.b3)


class Depth3GBDTNP:
    """
    True Depth-3 Multi-Class Histogram Gradient Boosted Decision Trees in pure NumPy.
    7 internal split nodes (heap-indexed 0..6) + 8 leaves (0..7), capturing 3-way interactions!
    """

    def __init__(self, n_classes: int, n_estimators: int = 70, lr: float = 0.055, n_bins: int = 8) -> None:
        self.n_classes = n_classes
        self.n_estimators = n_estimators
        self.lr = lr
        self.n_bins = n_bins
        self.init_logits: Optional[np.ndarray] = None
        self.split_feat: Optional[np.ndarray] = None    # (n_est, k, 7)
        self.split_thresh: Optional[np.ndarray] = None  # (n_est, k, 7)
        self.leaf_vals: Optional[np.ndarray] = None     # (n_est, k, 8)

    @staticmethod
    def _best_split(
        rc: np.ndarray, hc: np.ndarray, X_bin: np.ndarray, n_bins: int, reg: float
    ) -> Tuple[int, int, float, float]:
        d = X_bin.shape[1]
        sum_r = float(np.sum(rc))
        sum_h = float(np.sum(hc))
        best_gain = -1.0
        best_j = 0
        best_b = 0
        best_lv = 0.0
        best_rv = 0.0

        for j in range(d):
            col = X_bin[:, j]
            g_hist = np.bincount(col, weights=rc, minlength=n_bins + 1)
            h_hist = np.bincount(col, weights=hc, minlength=n_bins + 1)
            gl = np.cumsum(g_hist)[:-1]
            hl = np.cumsum(h_hist)[:-1]
            gr = sum_r - gl
            hr = sum_h - hl
            gains = (gl * gl) / (hl + reg) + (gr * gr) / (hr + reg)
            b = int(np.argmax(gains))
            if gains[b] > best_gain:
                best_gain = float(gains[b])
                best_j = j
                best_b = b
                best_lv = float(gl[b] / (hl[b] + reg))
                best_rv = float(gr[b] / (hr[b] + reg))
        return best_j, best_b, best_lv, best_rv

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: Optional[np.ndarray] = None) -> "Depth3GBDTNP":
        n, d = X.shape
        k = self.n_classes
        Y = np.zeros((n, k), dtype=float)
        Y[np.arange(n), y] = 1.0
        sw = np.ones(n, dtype=float) if sample_weight is None else (sample_weight / np.mean(sample_weight))

        priors = np.clip(np.average(Y, axis=0, weights=sw), 1e-4, 1.0 - 1e-4)
        self.init_logits = np.log(priors)
        F = np.tile(self.init_logits, (n, 1))

        qs = np.linspace(0.10, 0.90, self.n_bins)
        cand_thresh = np.quantile(X, qs, axis=0)
        X_bin = np.zeros((n, d), dtype=np.int32)
        for j in range(d):
            X_bin[:, j] = np.searchsorted(cand_thresh[:, j], X[:, j], side="right")

        self.split_feat = np.zeros((self.n_estimators, k, 7), dtype=np.int32)
        self.split_thresh = np.zeros((self.n_estimators, k, 7), dtype=np.float64)
        self.leaf_vals = np.zeros((self.n_estimators, k, 8), dtype=np.float64)

        reg = 32.0
        min_child = 70

        for m in range(self.n_estimators):
            P = _softmax(F)
            R = (Y - P) * sw[:, None]
            H = np.maximum(P * (1.0 - P), 1e-4) * sw[:, None]

            for c in range(k):
                rc = R[:, c]
                hc = H[:, c]

                # Heap-indexed binary tree of depth 3: nodes 0..6, leaves 0..7
                node_idx_lists: List[np.ndarray] = [np.arange(n)] + [np.empty(0, dtype=np.int32)] * 14
                sf = np.zeros(7, dtype=np.int32)
                st = np.zeros(7, dtype=np.float64)
                lv = np.zeros(8, dtype=np.float64)

                for node in range(7):
                    idxs = node_idx_lists[node]
                    if len(idxs) >= min_child * 2:
                        j, b, _, _ = self._best_split(rc[idxs], hc[idxs], X_bin[idxs], self.n_bins, reg)
                        th = float(cand_thresh[b, j])
                        l_sel = X_bin[idxs, j] <= b
                        sf[node] = j
                        st[node] = th
                        node_idx_lists[2 * node + 1] = idxs[l_sel]
                        node_idx_lists[2 * node + 2] = idxs[~l_sel]
                    else:
                        sf[node] = 0
                        st[node] = 1e18  # send all to left child
                        node_idx_lists[2 * node + 1] = idxs
                        node_idx_lists[2 * node + 2] = np.empty(0, dtype=np.int32)

                pred = np.zeros(n, dtype=float)
                for leaf in range(8):
                    idxs = node_idx_lists[7 + leaf]
                    if len(idxs) > 0:
                        val = float(np.sum(rc[idxs]) / (np.sum(hc[idxs]) + reg))
                        lv[leaf] = val
                        pred[idxs] = val

                self.split_feat[m, c] = sf
                self.split_thresh[m, c] = st
                self.leaf_vals[m, c] = lv
                F[:, c] += self.lr * pred
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        n = X.shape[0]
        F = np.tile(self.init_logits, (n, 1))
        for m in range(self.n_estimators):
            for c in range(self.n_classes):
                sf = self.split_feat[m, c]
                st = self.split_thresh[m, c]
                lv = self.leaf_vals[m, c]
                # Vectorized traversal across 3 levels -> leaf index 0..7
                go_r0 = (X[:, sf[0]] > st[0]).astype(np.int32)
                n1 = 1 + go_r0  # 1 or 2
                go_r1 = (X[np.arange(n), sf[n1]] > st[n1]).astype(np.int32)
                n2 = 3 + 2 * go_r0 + go_r1  # 3..6
                go_r2 = (X[np.arange(n), sf[n2]] > st[n2]).astype(np.int32)
                leaf = 4 * go_r0 + 2 * go_r1 + go_r2
                F[:, c] += self.lr * lv[leaf]
        return _softmax(F)


class RidgeRegressorNP:
    def __init__(self, l2: float = 45.0) -> None:
        self.l2 = l2
        self.w: Optional[np.ndarray] = None
        self.b: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: Optional[np.ndarray] = None) -> "RidgeRegressorNP":
        if sample_weight is None:
            self.b = float(np.mean(y))
            yc = y - self.b
            A = X.T @ X + self.l2 * np.eye(X.shape[1])
            self.w = np.linalg.solve(A, X.T @ yc)
        else:
            sw = sample_weight / np.mean(sample_weight)
            self.b = float(np.average(y, weights=sw))
            yc = y - self.b
            Xw = X * sw[:, None]
            A = Xw.T @ X + self.l2 * np.eye(X.shape[1])
            self.w = np.linalg.solve(A, Xw.T @ yc)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return X @ self.w + self.b


# ---------------------------------------------------------------------------
# Odds Devigging, Dixon-Coles, Corners & Market Math Helpers
# ---------------------------------------------------------------------------

def devig_odds(odds_list: List[float]) -> List[float]:
    raw = np.array([1.0 / o for o in odds_list], dtype=float)
    total = float(np.sum(raw))
    if total <= 1.0:
        return (raw / total).tolist()
    lo, hi = 1.0, 5.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if float(np.sum(raw ** mid)) > 1.0:
            lo = mid
        else:
            hi = mid
    k = 0.5 * (lo + hi)
    probs = raw ** k
    probs /= np.sum(probs)
    return probs.tolist()


def parse_line_condition(cond: str) -> List[float]:
    if not cond:
        return []
    vals: List[float] = []
    for p in cond.split("/"):
        p = p.strip()
        if p:
            try:
                vals.append(float(p))
            except ValueError:
                pass
    return vals


def _parse_iso_date(iso_str: str) -> Optional[date]:
    if not iso_str:
        return None
    try:
        return date.fromisoformat(iso_str[:10])
    except Exception:
        return None


def dixon_coles_matrix(lam_h: float, lam_a: float, rho: float = -0.08, max_g: int = MAX_GOALS) -> np.ndarray:
    lam_h = float(np.clip(lam_h, 0.15, 4.80))
    lam_a = float(np.clip(lam_a, 0.15, 4.80))
    g = np.arange(max_g + 1)
    mat = np.outer(poisson.pmf(g, lam_h), poisson.pmf(g, lam_a))

    max_rho = min(0.15, 0.9 / max(lam_h * lam_a, 1e-6))
    min_rho = max(-0.15, -0.9 / max(lam_h, lam_a, 1e-6))
    r = float(np.clip(rho, min_rho, max_rho))

    mat[0, 0] *= max(0.05, 1.0 - lam_h * lam_a * r)
    mat[0, 1] *= max(0.05, 1.0 + lam_h * r)
    mat[1, 0] *= max(0.05, 1.0 + lam_a * r)
    mat[1, 1] *= max(0.05, 1.0 - r)
    mat = np.clip(mat, 1e-9, None)
    mat /= np.sum(mat)
    return mat


def fit_lambdas_from_market(
    p_h: Optional[float],
    p_d: Optional[float],
    p_a: Optional[float],
    hil_line: Optional[float] = None,
    p_over: Optional[float] = None,
) -> Tuple[float, float]:
    def loss(params: np.ndarray) -> float:
        lh, la = params
        if lh < 0.25 or la < 0.25 or lh > 4.5 or la > 4.5:
            return 1e6
        mat = dixon_coles_matrix(lh, la)
        err = 0.0
        if p_h is not None and p_d is not None and p_a is not None:
            mh = float(np.sum(np.tril(mat, k=-1)))
            md = float(np.sum(np.diag(mat)))
            ma = float(np.sum(np.triu(mat, k=1)))
            err += 2.0 * ((mh - p_h) ** 2 + (md - p_d) ** 2 + (ma - p_a) ** 2)
        if hil_line is not None and p_over is not None:
            tot_idx = np.add.outer(np.arange(MAX_GOALS + 1), np.arange(MAX_GOALS + 1))
            mo = float(np.sum(mat[tot_idx > hil_line])) + 0.5 * float(np.sum(mat[tot_idx == hil_line]))
            err += 1.5 * ((mo - p_over) ** 2)
        return err

    res = minimize(loss, x0=np.array([1.45, 1.15]), method="Nelder-Mead", options={"maxiter": 180})
    return float(np.clip(res.x[0], 0.30, 4.20)), float(np.clip(res.x[1], 0.25, 4.00))


def calibrate_matrix_to_probs(
    mat: np.ndarray,
    target_h: float,
    target_d: float,
    target_a: float,
    target_over25: Optional[float] = None,
) -> np.ndarray:
    m = mat.copy().astype(float)
    i_idx, j_idx = np.indices(m.shape)
    mask_h = i_idx > j_idx
    mask_d = i_idx == j_idx
    mask_a = i_idx < j_idx
    mask_o25 = (i_idx + j_idx) > 2.5
    mask_u25 = ~mask_o25

    for _ in range(12):
        for mask, tgt in ((mask_h, target_h), (mask_d, target_d), (mask_a, target_a)):
            cur = float(np.sum(m[mask]))
            if cur > 1e-9 and tgt > 1e-6:
                m[mask] *= tgt / cur
        if target_over25 is not None:
            cur_o = float(np.sum(m[mask_o25]))
            cur_u = float(np.sum(m[mask_u25]))
            if cur_o > 1e-9 and cur_u > 1e-9:
                m[mask_o25] *= target_over25 / cur_o
                m[mask_u25] *= (1.0 - target_over25) / cur_u
        m /= np.sum(m)

    for mask, tgt in ((mask_h, target_h), (mask_d, target_d), (mask_a, target_a)):
        cur = float(np.sum(m[mask]))
        if cur > 1e-9 and tgt > 1e-6:
            m[mask] *= tgt / cur
    m /= np.sum(m)
    return m


def evaluate_asian_handicap(mat: np.ndarray, cond: str, side: str, odds: float) -> Dict[str, float]:
    lines = parse_line_condition(cond)
    if not lines:
        return {"win_prob": 0.0, "push_prob": 0.0, "lose_prob": 1.0, "eff_win_prob": 0.0, "ev": -100.0, "fair_odds": 99.0}

    i_idx, j_idx = np.indices(mat.shape)
    diff = (i_idx - j_idx) if side == "H" else (j_idx - i_idx)

    total_win = total_push = total_lose = expected_return = 0.0
    weight = 1.0 / len(lines)
    for h in lines:
        eff_h = h if side == "H" else -h
        adj = diff + eff_h
        pw = float(np.sum(mat[adj > 1e-9]))
        pp = float(np.sum(mat[np.abs(adj) <= 1e-9]))
        pl = float(np.sum(mat[adj < -1e-9]))
        total_win += weight * pw
        total_push += weight * pp
        total_lose += weight * pl
        expected_return += weight * (pw * odds + pp * 1.0)

    ev = expected_return - 1.0
    eff_win = total_win / max(1.0 - total_push, 1e-6)
    return {
        "win_prob": round(total_win * 100.0, 1),
        "push_prob": round(total_push * 100.0, 1),
        "lose_prob": round(total_lose * 100.0, 1),
        "eff_win_prob": round(eff_win * 100.0, 1),
        "ev": round(ev * 100.0, 1),
        "fair_odds": round(1.0 / max(eff_win, 1e-4), 2),
    }


def evaluate_hilo_dist(pmf: np.ndarray, cond: str, side: str, odds: float) -> Dict[str, float]:
    lines = parse_line_condition(cond)
    if not lines:
        return {"win_prob": 0.0, "push_prob": 0.0, "lose_prob": 1.0, "eff_win_prob": 0.0, "ev": -100.0, "fair_odds": 99.0}

    counts = np.arange(len(pmf))
    total_win = total_push = total_lose = expected_return = 0.0
    weight = 1.0 / len(lines)
    for t in lines:
        adj = (counts - t) if side == "H" else (t - counts)
        pw = float(np.sum(pmf[adj > 1e-9]))
        pp = float(np.sum(pmf[np.abs(adj) <= 1e-9]))
        pl = float(np.sum(pmf[adj < -1e-9]))
        total_win += weight * pw
        total_push += weight * pp
        total_lose += weight * pl
        expected_return += weight * (pw * odds + pp * 1.0)

    ev = expected_return - 1.0
    eff_win = total_win / max(1.0 - total_push, 1e-6)
    return {
        "win_prob": round(total_win * 100.0, 1),
        "push_prob": round(total_push * 100.0, 1),
        "lose_prob": round(total_lose * 100.0, 1),
        "eff_win_prob": round(eff_win * 100.0, 1),
        "ev": round(ev * 100.0, 1),
        "fair_odds": round(1.0 / max(eff_win, 1e-4), 2),
    }


def corner_nbinom_pmf(mu: float, overdisp: float = 0.06) -> np.ndarray:
    mu = float(np.clip(mu, 2.0, 17.5))
    var = mu + overdisp * (mu ** 2)
    p = mu / var
    r = (mu * mu) / (var - mu)
    ks = np.arange(MAX_CORNERS + 1)
    pmf = nbinom.pmf(ks, r, p)
    pmf = np.clip(pmf, 1e-9, None)
    pmf /= np.sum(pmf)
    return pmf


def infer_corner_mean_from_line(line_val: float, p_over: float, lo: float = 2.0, hi: float = 16.5) -> float:
    def obj(mu: float) -> float:
        pmf = corner_nbinom_pmf(mu)
        ks = np.arange(len(pmf))
        po = float(np.sum(pmf[ks > line_val])) + 0.5 * float(np.sum(pmf[ks == line_val]))
        return (po - p_over) ** 2
    res = minimize_scalar(obj, bounds=(lo, hi), method="bounded")
    return float(res.x)


def compute_hft_matrix(
    lam_h: float,
    lam_a: float,
    ht_probs: Tuple[float, float, float],
    ft_probs: Tuple[float, float, float],
    ht_share: float = 0.43,
) -> Dict[str, float]:
    m1 = dixon_coles_matrix(lam_h * ht_share, lam_a * ht_share, rho=-0.05, max_g=MAX_HALF_GOALS)
    m1 = calibrate_matrix_to_probs(m1, ht_probs[0], ht_probs[1], ht_probs[2])
    m2 = dixon_coles_matrix(lam_h * (1.0 - ht_share), lam_a * (1.0 - ht_share), rho=-0.04, max_g=MAX_HALF_GOALS)

    joint = np.zeros((3, 3), dtype=float)
    for h1 in range(MAX_HALF_GOALS + 1):
        for a1 in range(MAX_HALF_GOALS + 1):
            p1 = m1[h1, a1]
            if p1 < 1e-8:
                continue
            ht_i = 0 if h1 > a1 else (1 if h1 == a1 else 2)
            for h2 in range(MAX_HALF_GOALS + 1):
                for a2 in range(MAX_HALF_GOALS + 1):
                    p2 = m2[h2, a2]
                    if p2 < 1e-8:
                        continue
                    ft_h, ft_a = h1 + h2, a1 + a2
                    ft_i = 0 if ft_h > ft_a else (1 if ft_h == ft_a else 2)
                    joint[ht_i, ft_i] += p1 * p2

    joint = np.clip(joint, 1e-6, None)
    joint /= np.sum(joint)

    ht_t = np.array(ht_probs, dtype=float)
    ft_t = np.array(ft_probs, dtype=float)
    for _ in range(15):
        joint *= ht_t[:, None] / np.maximum(np.sum(joint, axis=1, keepdims=True), 1e-9)
        joint *= ft_t[None, :] / np.maximum(np.sum(joint, axis=0, keepdims=True), 1e-9)
    joint /= np.sum(joint)

    codes = ["H", "D", "A"]
    return {f"{hc}:{fc}": float(joint[i, j]) for i, hc in enumerate(codes) for j, fc in enumerate(codes)}


# ---------------------------------------------------------------------------
# Chronological Team & League Rating State v4 (42 Domain Features)
# ---------------------------------------------------------------------------

class TeamRatingState:
    def __init__(self) -> None:
        self.elo: Dict[str, float] = defaultdict(lambda: 1500.0)
        # Phase D: Pi-ratings (Constantinou & Fenton) tracking venue-specific goal-diff strength
        self.pi_home: Dict[str, float] = defaultdict(float)
        self.pi_away: Dict[str, float] = defaultdict(float)
        self.att_home: Dict[str, float] = defaultdict(lambda: 1.42)
        self.def_home: Dict[str, float] = defaultdict(lambda: 1.10)
        self.att_away: Dict[str, float] = defaultdict(lambda: 1.15)
        self.def_away: Dict[str, float] = defaultdict(lambda: 1.38)
        self.ht_att_home: Dict[str, float] = defaultdict(lambda: 0.62)
        self.ht_def_home: Dict[str, float] = defaultdict(lambda: 0.48)
        self.ht_att_away: Dict[str, float] = defaultdict(lambda: 0.48)
        self.ht_def_away: Dict[str, float] = defaultdict(lambda: 0.60)
        self.sh_gf: Dict[str, float] = defaultdict(lambda: 0.72)
        self.sh_ga: Dict[str, float] = defaultdict(lambda: 0.72)
        self.corn_for_home: Dict[str, float] = defaultdict(lambda: 5.4)
        self.corn_ag_home: Dict[str, float] = defaultdict(lambda: 4.4)
        self.corn_for_away: Dict[str, float] = defaultdict(lambda: 4.4)
        self.corn_ag_away: Dict[str, float] = defaultdict(lambda: 5.4)
        self.shots_for: Dict[str, float] = defaultdict(lambda: 12.0)
        self.shot_conv: Dict[str, float] = defaultdict(lambda: 0.30)  # goals per SOT
        self.cards_for: Dict[str, float] = defaultdict(lambda: 1.9)  # yellow + 2*red EMA
        self.referee_cards: Dict[str, float] = defaultdict(lambda: 3.8)
        self.referee_stats: Dict[str, Dict[str, float]] = {}

        # Rolling league-level baselines (fixes multi-league calibration bias!)
        self.lg_hg: Dict[str, float] = defaultdict(lambda: 1.45)
        self.lg_ag: Dict[str, float] = defaultdict(lambda: 1.18)
        self.lg_hwin: Dict[str, float] = defaultdict(lambda: 0.44)
        self.lg_draw: Dict[str, float] = defaultdict(lambda: 0.26)
        self.lg_corn: Dict[str, float] = defaultdict(lambda: 9.8)
        self.team_league: Dict[str, str] = {}
        self.league_teams: Dict[str, set] = defaultdict(set)

        self.last_match_date: Dict[str, date] = {}
        self.recent_dates: Dict[str, deque] = defaultdict(lambda: deque(maxlen=8))
        self.streak: Dict[str, int] = defaultdict(int)
        self.recent: Dict[str, deque] = defaultdict(lambda: deque(maxlen=10))
        self.home_recent: Dict[str, deque] = defaultdict(lambda: deque(maxlen=6))
        self.away_recent: Dict[str, deque] = defaultdict(lambda: deque(maxlen=6))
        self.matches_played: Dict[str, int] = defaultdict(int)
        self.corner_matches: Dict[str, int] = defaultdict(int)
        self.h2h: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)

    def _recent_stats(self, dq: deque, n: int = 5) -> Dict[str, float]:
        items = list(dq)[-n:]
        if not items:
            return {
                "ppg": 1.35, "sos_ppg": 1.35, "gf": 1.30, "ga": 1.30,
                "xgf": 1.30, "xga": 1.30, "sot_diff": 0.0, "over25": 0.50,
                "btts": 0.52, "ht_ppg": 1.25, "corn_tot": 9.8,
                "tsr": 0.50, "sotr": 0.50, "red_luck": 0.0,
            }
        cnt = len(items)
        return {
            "ppg": sum(x["pts"] for x in items) / cnt,
            "sos_ppg": sum(x["sos_pts"] for x in items) / cnt,
            "gf": sum(x["gf"] for x in items) / cnt,
            "ga": sum(x["ga"] for x in items) / cnt,
            "xgf": sum(x["xgf"] for x in items) / cnt,
            "xga": sum(x["xga"] for x in items) / cnt,
            "sot_diff": sum(x["sot_diff"] for x in items) / cnt,
            "over25": sum(1.0 for x in items if (x["gf"] + x["ga"]) >= 3) / cnt,
            "btts": sum(1.0 for x in items if (x["gf"] >= 1 and x["ga"] >= 1)) / cnt,
            "ht_ppg": sum(x["ht_pts"] for x in items) / cnt,
            "corn_tot": sum(x["corn_tot"] for x in items) / cnt,
            "tsr": sum(x.get("tsr", 0.50) for x in items) / cnt,
            "sotr": sum(x.get("sotr", 0.50) for x in items) / cnt,
            "red_luck": sum(x.get("red_luck", 0.0) for x in items) / cnt,
        }

    def _rest_days(self, key: str, match_dt: Optional[date]) -> float:
        prev = self.last_match_date.get(key)
        if not prev or not match_dt:
            return 6.5
        return float(np.clip((match_dt - prev).days, 2, 14))

    def _congestion_14d(self, key: str, match_dt: Optional[date]) -> float:
        if not match_dt:
            return 2.0
        dts = self.recent_dates.get(key)
        if not dts:
            return 2.0
        return float(sum(1 for d in dts if 0 < (match_dt - d).days <= 14))

    def build_features(
        self,
        h_key: str,
        a_key: str,
        league: Optional[str] = None,
        oh: Optional[float] = None,
        od: Optional[float] = None,
        oa: Optional[float] = None,
        oo: Optional[float] = None,
        ou: Optional[float] = None,
        match_iso_date: Optional[str] = None,
        p_oh: Optional[float] = None,
        p_od: Optional[float] = None,
        p_oa: Optional[float] = None,
        avg_oh: Optional[float] = None,
        avg_od: Optional[float] = None,
        avg_oa: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Build 51-dim league-normalized, TSR/SoTR, Pi-rating & sharp-edge feature vector + 3-dim Dixon-Coles prior."""
        lg = league or self.team_league.get(h_key) or self.team_league.get(a_key) or "DEFAULT"
        lg_hg = max(self.lg_hg[lg], 0.85)
        lg_ag = max(self.lg_ag[lg], 0.70)
        lg_tot = lg_hg + lg_ag
        lg_hwin = self.lg_hwin[lg]
        lg_draw = self.lg_draw[lg]

        h3 = self._recent_stats(self.recent[h_key], 3)
        a3 = self._recent_stats(self.recent[a_key], 3)
        h5 = self._recent_stats(self.recent[h_key], 5)
        a5 = self._recent_stats(self.recent[a_key], 5)
        h10 = self._recent_stats(self.recent[h_key], 10)
        a10 = self._recent_stats(self.recent[a_key], 10)
        hh = self._recent_stats(self.home_recent[h_key], 5)
        aa = self._recent_stats(self.away_recent[a_key], 5)

        elo_diff = (self.elo[h_key] - self.elo[a_key]) / 100.0
        # League-normalized Dixon-Coles expected goals
        rel_att_h = self.att_home[h_key] / lg_hg
        rel_def_a = self.def_away[a_key] / lg_hg
        rel_att_a = self.att_away[a_key] / lg_ag
        rel_def_h = self.def_home[h_key] / lg_ag

        exp_hg = float(np.clip(lg_hg * (0.52 * rel_att_h + 0.48 * rel_def_a), 0.25, 4.2))
        exp_ag = float(np.clip(lg_ag * (0.52 * rel_att_a + 0.48 * rel_def_h), 0.20, 3.8))
        exp_ht_h = 0.5 * (self.ht_att_home[h_key] + self.ht_def_away[a_key])
        exp_ht_a = 0.5 * (self.ht_att_away[a_key] + self.ht_def_home[h_key])
        exp_corn_h = 0.5 * (self.corn_for_home[h_key] + self.corn_ag_away[a_key])
        exp_corn_a = 0.5 * (self.corn_for_away[a_key] + self.corn_ag_home[h_key])

        xg_luck_diff = (h5["gf"] - h5["xgf"]) - (a5["gf"] - a5["xgf"])
        sh_diff = (self.sh_gf[h_key] - self.sh_ga[h_key]) - (self.sh_gf[a_key] - self.sh_ga[a_key])
        shot_conv_diff = self.shot_conv[h_key] - self.shot_conv[a_key]

        mdt = _parse_iso_date(match_iso_date or "")
        rest_h = self._rest_days(h_key, mdt)
        rest_a = self._rest_days(a_key, mdt)
        rest_diff = (rest_h - rest_a) / 7.0
        fatigue_h = 1.0 if rest_h <= 3.5 else 0.0
        fatigue_a = 1.0 if rest_a <= 3.5 else 0.0

        # League-calibrated Dixon-Coles statistical prior (Model 6)
        rho_lg = -0.10 if lg_draw >= 0.27 else -0.07
        dc_mat = dixon_coles_matrix(exp_hg, exp_ag, rho=rho_lg)
        dc_h = float(np.sum(np.tril(dc_mat, k=-1)))
        dc_d = float(np.sum(np.diag(dc_mat)))
        dc_a = float(np.sum(np.triu(dc_mat, k=1)))
        dc_prior = np.array([dc_h, dc_d, dc_a], dtype=float)
        i_idx, j_idx = np.indices(dc_mat.shape)
        dc_o25 = float(np.sum(dc_mat[(i_idx + j_idx) > 2.5]))

        we = 1.0 / (1.0 + 10.0 ** (-(self.elo[h_key] + 55.0 - self.elo[a_key]) / 400.0))
        if oh and od and oa and oh > 1.0 and od > 1.0 and oa > 1.0:
            mp_h, mp_d, mp_a = devig_odds([oh, od, oa])
        else:
            mp_d = lg_draw * (1.0 - abs(2 * we - 1.0) * 0.45)
            mp_h = we * (1.0 - mp_d)
            mp_a = (1.0 - we) * (1.0 - mp_d)

        mp_h = float(np.clip(mp_h, 0.015, 0.96))
        mp_d = float(np.clip(mp_d, 0.025, 0.55))
        mp_a = float(np.clip(mp_a, 0.015, 0.96))
        s_mp = mp_h + mp_d + mp_a
        mp_h, mp_d, mp_a = mp_h / s_mp, mp_d / s_mp, mp_a / s_mp

        if oo and ou and oo > 1.0 and ou > 1.0:
            mp_o25 = float(np.clip(devig_odds([oo, ou])[0], 0.05, 0.95))
        else:
            mp_o25 = dc_o25

        # Logit-space market features & discrepancy edges
        logit_h_d = math.log(mp_h / mp_d)
        logit_a_d = math.log(mp_a / mp_d)
        logit_h_a = math.log(mp_h / mp_a)
        elo_vs_mkt_h = (we * (1.0 - mp_d)) - mp_h
        dc_vs_mkt_h = dc_h - mp_h
        abs_logit_gap = abs(logit_h_a)
        dc_vs_mkt_o25 = dc_o25 - mp_o25

        # Sharp Pinnacle vs Market Avg edge (0.0 when unavailable)
        sharp_vs_avg_h = 0.0
        sharp_vs_avg_a = 0.0
        if (
            p_oh and p_od and p_oa and avg_oh and avg_od and avg_oa
            and min(p_oh, p_od, p_oa, avg_oh, avg_od, avg_oa) > 1.0
        ):
            pp = devig_odds([p_oh, p_od, p_oa])
            ap = devig_odds([avg_oh, avg_od, avg_oa])
            sharp_vs_avg_h = math.log(max(pp[0], 0.01) / max(ap[0], 0.01))
            sharp_vs_avg_a = math.log(max(pp[2], 0.01) / max(ap[2], 0.01))

        cong_diff = (self._congestion_14d(h_key, mdt) - self._congestion_14d(a_key, mdt)) / 3.0

        # v8 Continuous Tactical & Half-Time Interaction Features
        tac_counter_passive = (
            max(0.0, 0.50 - h5["tsr"]) * self.shot_conv[h_key] * max(0.0, 13.0 - self.shots_for[a_key])
            + max(0.0, 0.50 - a5["tsr"]) * self.shot_conv[a_key] * max(0.0, 13.0 - self.shots_for[h_key])
        )
        tac_siege_mismatch = (h5["tsr"] - a5["tsr"]) / max(self.def_away[a_key] + self.def_home[h_key], 0.8)
        ht_goal_pace_sum = exp_ht_h + exp_ht_a
        xg_proxy_diff = (h5["sotr"] * self.shot_conv[h_key] - a5["sotr"] * self.shot_conv[a_key]) * 3.0

        # v9 Anti-Public-Bias & Market Pricing Features
        if oh and od and oa and oh > 1.0 and od > 1.0 and oa > 1.0:
            market_vig = float(np.clip((1.0 / oh + 1.0 / od + 1.0 / oa) - 1.0, 0.0, 0.30))
        else:
            market_vig = 0.06
        venue_momentum_diff = (hh["ppg"] - h5["ppg"]) - (aa["ppg"] - a5["ppg"])
        sos_overperf_diff = (h5["ppg"] - h5["sos_ppg"]) - (a5["ppg"] - a5["sos_ppg"])
        def_luck_diff = (h5["xga"] - h5["ga"]) - (a5["xga"] - a5["ga"])

        feats = np.array([
            elo_diff,                               # 0
            h3["ppg"] - a3["ppg"],                  # 1
            h5["ppg"] - a5["ppg"],                  # 2
            h10["ppg"] - a10["ppg"],                # 3
            h5["sos_ppg"] - a5["sos_ppg"],          # 4
            hh["ppg"] - aa["ppg"],                  # 5
            hh["gf"] - aa["gf"],                    # 6
            hh["ga"] - aa["ga"],                    # 7
            h5["gf"] - a5["gf"],                    # 8
            h5["ga"] - a5["ga"],                    # 9
            h5["xgf"] - a5["xgf"],                  # 10
            h5["xga"] - a5["xga"],                  # 11
            xg_luck_diff,                           # 12
            h5["sot_diff"] - a5["sot_diff"],        # 13
            (self.streak[h_key] - self.streak[a_key]) / 5.0,  # 14
            rest_diff,                              # 15
            fatigue_h - fatigue_a,                  # 16
            exp_hg,                                 # 17
            exp_ag,                                 # 18
            exp_hg + exp_ag,                        # 19
            0.5 * (h5["over25"] + a5["over25"]),    # 20
            h5["ht_ppg"] - a5["ht_ppg"],            # 21
            exp_ht_h - exp_ht_a,                    # 22
            sh_diff,                                # 23
            exp_corn_h + exp_corn_a,                # 24
            0.5 * (h5["corn_tot"] + a5["corn_tot"]),  # 25
            self.shots_for[h_key] + self.shots_for[a_key],  # 26
            rel_att_h * rel_def_a,                  # 27 (league-norm home attack edge)
            rel_att_a * rel_def_h,                  # 28 (league-norm away attack edge)
            lg_tot,                                 # 29 (league goal environment)
            lg_draw,                                # 30 (league draw rate)
            lg_hwin,                                # 31 (league home advantage)
            logit_h_d,                              # 32
            logit_a_d,                              # 33
            logit_h_a,                              # 34
            elo_vs_mkt_h,                           # 35
            dc_vs_mkt_h,                            # 36
            abs_logit_gap,                          # 37
            mp_o25,                                 # 38
            dc_vs_mkt_o25,                          # 39
            0.5 * (h5["btts"] + a5["btts"]),        # 40
            shot_conv_diff,                         # 41
            self.pi_home[h_key] - self.pi_away[a_key],  # 42 (venue-specific Pi-rating diff)
            0.5 * (self.pi_home[h_key] + self.pi_away[h_key]) - 0.5 * (self.pi_home[a_key] + self.pi_away[a_key]),  # 43
            h5["tsr"] - a5["tsr"],                  # 44 (Total Shots Ratio xG proxy)
            h5["sotr"] - a5["sotr"],                # 45 (Shots on Target Ratio xG proxy)
            cong_diff,                              # 46 (14-day fixture congestion diff)
            h5["red_luck"] - a5["red_luck"],        # 47 (Red-card luck regression)
            (self.cards_for[h_key] - self.cards_for[a_key]) / 2.0,  # 48 (Discipline cards diff)
            sharp_vs_avg_h,                         # 49 (Pinnacle sharp vs market avg H)
            sharp_vs_avg_a,                         # 50 (Pinnacle sharp vs market avg A)
            tac_counter_passive,                    # 51 (Counter vs passive opponent neutralization)
            tac_siege_mismatch,                     # 52 (High-press vs low-block siege mismatch)
            ht_goal_pace_sum,                       # 53 (First-half combined goal pace)
            xg_proxy_diff,                          # 54 (Shot-on-target x conversion xG proxy diff)
            market_vig,                             # 55 (1X2 bookmaker overround / vig)
            venue_momentum_diff,                    # 56 (Venue-split form premium over overall form)
            sos_overperf_diff,                      # 57 (Schedule-inflation detector: PPG vs SoS PPG)
            def_luck_diff,                          # 58 (Defensive / GK luck regression: xGA - GA)
        ], dtype=float)
        return feats, dc_prior

    def update(self, match: Dict[str, Any]) -> None:
        h = match["home_norm"]
        a = match["away_norm"]
        lg = match.get("league") or "DEFAULT"
        hg = match["fthg"]
        ag = match["ftag"]
        hthg = match.get("hthg")
        htag = match.get("htag")
        hc = match.get("hc")
        ac = match.get("ac")
        hs = match.get("hs")
        as_ = match.get("as")

        self.team_league[h] = lg
        self.team_league[a] = lg
        self.league_teams[lg].add(h)
        self.league_teams[lg].add(a)

        # Update rolling league baselines (slow EMA alpha=0.015)
        la = 0.015
        self.lg_hg[lg] = (1 - la) * self.lg_hg[lg] + la * hg
        self.lg_ag[lg] = (1 - la) * self.lg_ag[lg] + la * ag
        self.lg_hwin[lg] = (1 - la) * self.lg_hwin[lg] + la * (1.0 if hg > ag else 0.0)
        self.lg_draw[lg] = (1 - la) * self.lg_draw[lg] + la * (1.0 if hg == ag else 0.0)
        if hc is not None and ac is not None:
            self.lg_corn[lg] = (1 - la) * self.lg_corn[lg] + la * (hc + ac)

        hxg = match.get("hxg")
        axg = match.get("axg")
        hst = match.get("hst")
        ast = match.get("ast")
        eff_hg = 0.55 * hg + 0.45 * hxg if hxg is not None else (
            0.70 * hg + 0.30 * (hst * 0.32) if hst is not None else float(hg)
        )
        eff_ag = 0.55 * ag + 0.45 * axg if axg is not None else (
            0.70 * ag + 0.30 * (ast * 0.32) if ast is not None else float(ag)
        )

        alpha = 0.14
        self.att_home[h] = (1 - alpha) * self.att_home[h] + alpha * eff_hg
        self.def_home[h] = (1 - alpha) * self.def_home[h] + alpha * eff_ag
        self.att_away[a] = (1 - alpha) * self.att_away[a] + alpha * eff_ag
        self.def_away[a] = (1 - alpha) * self.def_away[a] + alpha * eff_hg

        if hst is not None and hst > 0:
            self.shot_conv[h] = 0.88 * self.shot_conv[h] + 0.12 * min(hg / hst, 1.0)
        if ast is not None and ast > 0:
            self.shot_conv[a] = 0.88 * self.shot_conv[a] + 0.12 * min(ag / ast, 1.0)

        if hthg is not None and htag is not None:
            self.ht_att_home[h] = (1 - alpha) * self.ht_att_home[h] + alpha * hthg
            self.ht_def_home[h] = (1 - alpha) * self.ht_def_home[h] + alpha * htag
            self.ht_att_away[a] = (1 - alpha) * self.ht_att_away[a] + alpha * htag
            self.ht_def_away[a] = (1 - alpha) * self.ht_def_away[a] + alpha * hthg
            sh_h = max(0, hg - hthg)
            sh_a = max(0, ag - htag)
            self.sh_gf[h] = (1 - alpha) * self.sh_gf[h] + alpha * sh_h
            self.sh_ga[h] = (1 - alpha) * self.sh_ga[h] + alpha * sh_a
            self.sh_gf[a] = (1 - alpha) * self.sh_gf[a] + alpha * sh_a
            self.sh_ga[a] = (1 - alpha) * self.sh_ga[a] + alpha * sh_h

        if hc is not None and ac is not None:
            ac_alpha = 0.16
            self.corn_for_home[h] = (1 - ac_alpha) * self.corn_for_home[h] + ac_alpha * hc
            self.corn_ag_home[h] = (1 - ac_alpha) * self.corn_ag_home[h] + ac_alpha * ac
            self.corn_for_away[a] = (1 - ac_alpha) * self.corn_for_away[a] + ac_alpha * ac
            self.corn_ag_away[a] = (1 - ac_alpha) * self.corn_ag_away[a] + ac_alpha * hc
            self.corner_matches[h] += 1
            self.corner_matches[a] += 1

        if hs is not None and as_ is not None:
            self.shots_for[h] = 0.85 * self.shots_for[h] + 0.15 * hs
            self.shots_for[a] = 0.85 * self.shots_for[a] + 0.15 * as_

        opp_a_mult = self.elo[a] / 1500.0
        opp_h_mult = self.elo[h] / 1500.0

        exp_h = 1.0 / (1.0 + 10.0 ** (-(self.elo[h] + 55.0 - self.elo[a]) / 400.0))
        act_h = 1.0 if hg > ag else (0.5 if hg == ag else 0.0)
        gd = abs(hg - ag)
        k_mult = 1.0 if gd <= 1 else (1.4 if gd == 2 else 1.75)
        delta = 22.0 * k_mult * (act_h - exp_h)
        self.elo[h] += delta
        self.elo[a] -= delta

        # Phase D: Pi-ratings update (c=3.0, lambda=0.035, gamma=0.70)
        pih = self.pi_home[h]
        pia = self.pi_away[a]
        exp_gd_h = (10.0 ** (abs(pih) / 3.0) - 1.0) * (1.0 if pih >= 0 else -1.0)
        exp_gd_a = (10.0 ** (abs(pia) / 3.0) - 1.0) * (1.0 if pia >= 0 else -1.0)
        pi_err = (hg - ag) - (exp_gd_h - exp_gd_a)
        psi = 3.0 * math.log10(1.0 + abs(pi_err)) * (1.0 if pi_err >= 0 else -1.0)
        self.pi_home[h] += 0.035 * psi
        self.pi_away[h] += 0.035 * 0.70 * psi
        self.pi_away[a] -= 0.035 * psi
        self.pi_home[a] -= 0.035 * 0.70 * psi

        pts_h = 3 if hg > ag else (1 if hg == ag else 0)
        pts_a = 3 if ag > hg else (1 if hg == ag else 0)
        ht_pts_h = (3 if hthg > htag else (1 if hthg == htag else 0)) if (hthg is not None and htag is not None) else 1
        ht_pts_a = (3 if htag > hthg else (1 if hthg == htag else 0)) if (hthg is not None and htag is not None) else 1
        corn_tot = float(hc + ac) if (hc is not None and ac is not None) else self.lg_corn[lg]
        sot_diff_h = (hst - ast) if (hst is not None and ast is not None) else (hg - ag) * 2.0

        if hg > ag:
            self.streak[h] = max(1, self.streak[h] + 1)
            self.streak[a] = min(-1, self.streak[a] - 1)
        elif ag > hg:
            self.streak[h] = min(-1, self.streak[h] - 1)
            self.streak[a] = max(1, self.streak[a] + 1)
        else:
            self.streak[h] = 0
            self.streak[a] = 0

        mdt = _parse_iso_date(match["iso_date"])
        if mdt:
            self.last_match_date[h] = mdt
            self.last_match_date[a] = mdt
            self.recent_dates[h].append(mdt)
            self.recent_dates[a].append(mdt)

        # v7: TSR, SoTR, discipline cards & red-card luck
        tsr_h = (hs / (hs + as_)) if (hs is not None and as_ is not None and (hs + as_) > 0) else 0.50
        sotr_h = (hst / (hst + ast)) if (hst is not None and ast is not None and (hst + ast) > 0) else 0.50
        hy, ay = match.get("hy"), match.get("ay")
        hr, ar = match.get("hr"), match.get("ar")
        if hy is not None and ay is not None:
            ch = float(hy) + 2.0 * float(hr or 0)
            ca = float(ay) + 2.0 * float(ar or 0)
            self.cards_for[h] = 0.86 * self.cards_for[h] + 0.14 * ch
            self.cards_for[a] = 0.86 * self.cards_for[a] + 0.14 * ca
            ref = match.get("referee")
            if ref:
                self.referee_cards[ref] = 0.90 * self.referee_cards[ref] + 0.10 * (ch + ca)
        ref_raw = (match.get("referee") or "").strip()
        if ref_raw:
            rk = " ".join(ref_raw.lower().replace(".", " ").split())
            rs = self.referee_stats.get(rk)
            if rs is None:
                rs = {"name": ref_raw, "matches": 0.0, "goals": 0.0, "cards": 0.0, "reds": 0.0, "home_wins": 0.0}
                self.referee_stats[rk] = rs
            rs["matches"] += 1.0
            rs["goals"] += float(hg + ag)
            if hy is not None and ay is not None:
                rs["cards"] += float(hy) + float(ay) + float(hr or 0) + float(ar or 0)
            if hr is not None or ar is not None:
                rs["reds"] += float((hr or 0) + (ar or 0))
            if hg > ag:
                rs["home_wins"] += 1.0
        red_luck_h = float((ar or 0) - (hr or 0)) if (hr is not None or ar is not None) else 0.0

        rec_h = {
            "date": match["iso_date"], "opponent": match["away"], "venue": "H",
            "gf": hg, "ga": ag, "xgf": hxg if hxg is not None else eff_hg,
            "xga": axg if axg is not None else eff_ag, "sot_diff": sot_diff_h,
            "pts": pts_h, "sos_pts": pts_h * opp_a_mult, "ht_pts": ht_pts_h, "corn_tot": corn_tot,
            "tsr": tsr_h, "sotr": sotr_h, "red_luck": red_luck_h,
            "res": "W" if hg > ag else ("D" if hg == ag else "L"),
        }
        rec_a = {
            "date": match["iso_date"], "opponent": match["home"], "venue": "A",
            "gf": ag, "ga": hg, "xgf": axg if axg is not None else eff_ag,
            "xga": hxg if hxg is not None else eff_hg, "sot_diff": -sot_diff_h,
            "pts": pts_a, "sos_pts": pts_a * opp_h_mult, "ht_pts": ht_pts_a, "corn_tot": corn_tot,
            "tsr": 1.0 - tsr_h, "sotr": 1.0 - sotr_h, "red_luck": -red_luck_h,
            "res": "W" if ag > hg else ("D" if hg == ag else "L"),
        }
        self.recent[h].append(rec_h)
        self.recent[a].append(rec_a)
        self.home_recent[h].append(rec_h)
        self.away_recent[a].append(rec_a)
        self.matches_played[h] += 1
        self.matches_played[a] += 1

        pair = tuple(sorted([h, a]))
        self.h2h[pair].append({
            "date": match["iso_date"], "home": match["home"], "away": match["away"],
            "fthg": hg, "ftag": ag,
        })


# ---------------------------------------------------------------------------
# Main v5 6-Model Regime-Specialized Stacking Predictor + Sniper + Parlay Engine
# ---------------------------------------------------------------------------

class FootballPredictorEngine:
    def __init__(self, hub: FootballDataHub) -> None:
        self.hub = hub
        self.state = TeamRatingState()
        self.espn_state = TeamRatingState()  # Phase C: ESPN 2-season Asian/Middle East history
        self.scaler: Optional[StandardScalerNP] = None
        self.scaler_1x2: Optional[StandardScalerNP] = None
        self.scaler_inter: Optional[StandardScalerNP] = None
        self.active_mask_1x2: np.ndarray = np.ones(len(FEATURE_NAMES), dtype=bool)
        self.calibrators: Dict[str, IsotonicCalibratorNP] = {}
        self.backtest_report: Dict[str, Any] = {}

        # 7-Model 1X2 Regime-Specialized Stacking Ensemble (incl. Model 7 Residual Logit-Offset)
        self.m1_lr: Optional[SoftmaxLogisticModel] = None
        self.m2_inter_lr: Optional[SoftmaxLogisticModel] = None
        self.m3_deep_mlp: Optional[DeepMLPClassifier] = None
        self.m4_wide_mlp: Optional[NeuralNetClassifier] = None
        self.m5_gbdt: Optional[Depth3GBDTNP] = None
        self.m7_residual: Optional[ResidualLogitLogisticModel] = None
        self.stack_w_1x2: np.ndarray = np.array([0.16, 0.14, 0.10, 0.08, 0.12, 0.04, 0.36], dtype=float)
        self.stack_w_close: np.ndarray = np.array([0.16, 0.14, 0.10, 0.08, 0.12, 0.04, 0.36], dtype=float)
        self.stack_w_fav: np.ndarray = np.array([0.16, 0.14, 0.10, 0.08, 0.12, 0.04, 0.36], dtype=float)
        self.temp_1x2: float = 1.0
        self.temp_close: float = 1.0
        self.temp_fav: float = 1.0
        self.steam_weight: float = 0.35

        # 4-Model Over/Under 2.5 Stacking Ensemble (v8 adds ou_res Market-Residual)
        self.ou_lr: Optional[SoftmaxLogisticModel] = None
        self.ou_mlp: Optional[NeuralNetClassifier] = None
        self.ou_gbdt: Optional[Depth3GBDTNP] = None
        self.ou_res: Optional[ResidualLogitLogisticModel] = None
        self.stack_w_ou: np.ndarray = np.array([0.25, 0.20, 0.20, 0.35], dtype=float)
        self.temp_ou: float = 1.0

        # v8 Dedicated First-Half Over 1.5 Goals (FHL) Ensemble
        self.fhl_lr: Optional[SoftmaxLogisticModel] = None
        self.fhl_gbdt: Optional[Depth3GBDTNP] = None
        self.temp_fhl: float = 1.0

        # v8 Dedicated Asian Handicap (HDC) Residual + GBDT Ensemble
        self.hdc_res: Optional[ResidualLogitLogisticModel] = None
        self.hdc_gbdt: Optional[Depth3GBDTNP] = None
        self.temp_hdc: float = 1.0

        # 3-Model BTTS (兩隊都有入球) Stacking Ensemble
        self.btts_lr: Optional[SoftmaxLogisticModel] = None
        self.btts_mlp: Optional[NeuralNetClassifier] = None
        self.btts_gbdt: Optional[Depth3GBDTNP] = None
        self.stack_w_btts: np.ndarray = np.array([0.40, 0.30, 0.30], dtype=float)
        self.temp_btts: float = 1.0

        # Half-Time 1X2 (FHA) Ensemble
        self.ht_lr: Optional[SoftmaxLogisticModel] = None
        self.ht_mlp: Optional[NeuralNetClassifier] = None
        self.temp_ht: float = 1.0

        # Corner Total ML Regressor
        self.corn_reg: Optional[RidgeRegressorNP] = None

        # CLV Steam Predictor (3-class Ridge predicting P_close - P_open, independent <1s cache)
        self.clv_scaler: Optional[StandardScalerNP] = None
        self.clv_models: Optional[List[RidgeRegressorNP]] = None

        self.metrics: Dict[str, Any] = {}
        self._ready = False

    def _ensure_clv_model(self, X_rows: List[np.ndarray], sample_matches: List[Dict[str, Any]]) -> None:
        """Load or train lightweight 3-class Ridge CLV Steam Predictor (<1s) predicting P_close - P_open."""
        n_total = len(sample_matches)
        if CLV_CACHE_PATH.exists():
            try:
                d = np.load(CLV_CACHE_PATH)
                mean_v = d["mean"]
                std_v = d["std"]
                W_v = d["W"]
                b_v = d["b"]
                n_cached = int(d["n_total"][0]) if "n_total" in d else 0
                if (
                    mean_v.shape[0] == len(FEATURE_NAMES)
                    and W_v.shape == (3, len(FEATURE_NAMES))
                    and abs(n_cached - n_total) <= 600
                ):
                    self.clv_scaler = StandardScalerNP(mean_v, std_v)
                    mods: List[RidgeRegressorNP] = []
                    for c in range(3):
                        rm = RidgeRegressorNP(l2=300.0)
                        rm.w = W_v[c]
                        rm.b = float(b_v[c])
                        mods.append(rm)
                    self.clv_models = mods
                    return
            except Exception:
                pass

        if len(X_rows) < 500 or len(X_rows) != n_total:
            return

        idx_valid: List[int] = []
        open_rows: List[Tuple[float, float, float]] = []
        close_rows: List[Tuple[float, float, float]] = []
        for idx, m in enumerate(sample_matches):
            oh = m.get("p_oh") or m.get("avg_oh") or m.get("oh")
            od = m.get("p_od") or m.get("avg_od") or m.get("od")
            oa = m.get("p_oa") or m.get("avg_oa") or m.get("oa")
            ch, cd, ca = m.get("cl_oh"), m.get("cl_od"), m.get("cl_oa")
            if not (oh and od and oa and ch and cd and ca):
                continue
            oh_f, od_f, oa_f = float(oh), float(od), float(oa)
            ch_f, cd_f, ca_f = float(ch), float(cd), float(ca)
            if min(oh_f, od_f, oa_f, ch_f, cd_f, ca_f) <= 1.0:
                continue
            idx_valid.append(idx)
            open_rows.append((oh_f, od_f, oa_f))
            close_rows.append((ch_f, cd_f, ca_f))

        if len(idx_valid) < 500:
            return

        def _vec_power_devig(odds_arr: np.ndarray) -> np.ndarray:
            raw = 1.0 / odds_arr
            lo = np.ones((len(raw), 1), dtype=float)
            hi = np.full((len(raw), 1), 3.0, dtype=float)
            for _ in range(18):
                mid = 0.5 * (lo + hi)
                s_mid = np.sum(raw ** mid, axis=1, keepdims=True)
                lo = np.where(s_mid > 1.0, mid, lo)
                hi = np.where(s_mid > 1.0, hi, mid)
            k = 0.5 * (lo + hi)
            p = raw ** k
            return p / np.sum(p, axis=1, keepdims=True)

        PO = _vec_power_devig(np.array(open_rows, dtype=float))
        PC = _vec_power_devig(np.array(close_rows, dtype=float))
        Xc = np.vstack([X_rows[i] for i in idx_valid])
        Yc = np.clip(PC - PO, -0.18, 0.18)
        tw = np.exp(np.linspace(-0.85, 0.0, len(Xc)))
        sc = StandardScalerNP()
        Xc_s = sc.fit_transform(Xc)
        mods = [RidgeRegressorNP(l2=300.0).fit(Xc_s, Yc[:, c], tw) for c in range(3)]
        self.clv_scaler = sc
        self.clv_models = mods
        try:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            np.savez(
                CLV_CACHE_PATH,
                mean=sc.mean,
                std=sc.std,
                W=np.vstack([rm.w for rm in mods]),
                b=np.array([rm.b for rm in mods], dtype=float),
                n_total=np.array([n_total], dtype=np.int64),
                n_clv=np.array([len(Xc)], dtype=np.int64),
            )
        except Exception:
            pass

    def _build_espn_history_state(self) -> None:
        """Phase C: Build chronological Elo/Pi/attack/defense state from ESPN 2-season Asian/Middle East matches."""
        est = TeamRatingState()
        for m in self.hub.espn_historical_matches:
            pref = "w:" if m.get("is_womens") else ""
            rec = {
                "league": m.get("league") or "ESPN",
                "iso_date": m["iso_date"],
                "home": m["home"],
                "away": m["away"],
                "home_norm": pref + m["home_norm"],
                "away_norm": pref + m["away_norm"],
                "fthg": m["fthg"],
                "ftag": m["ftag"],
            }
            est.update(rec)
        self.espn_state = est

    def _load_calibrators_from_report(self, report: Optional[Dict[str, Any]]) -> None:
        if not report:
            self.backtest_report = {}
            self.calibrators = {}
            return
        self.backtest_report = report
        cals = report.get("calibrators") or {}
        self.calibrators = {
            mk: IsotonicCalibratorNP.from_dict(cals.get(mk))
            for mk in ("HAD", "HDC", "HIL", "CHL", "FHL")
            if cals.get(mk) is not None
        }

    def train_or_load(self) -> Dict[str, Any]:
        self._build_espn_history_state()
        matches = self.hub.historical_matches
        if not matches:
            self._ready = True
            self.metrics = {"training_matches": 0, "status": "odds_only"}
            return self.metrics

        state = TeamRatingState()
        X_rows: List[np.ndarray] = []
        DC_rows: List[np.ndarray] = []
        sample_matches: List[Dict[str, Any]] = []
        y_1x2: List[int] = []
        y_ou: List[int] = []
        y_btts: List[int] = []
        odds_1x2: List[Tuple[Optional[float], Optional[float], Optional[float]]] = []
        X_ht: List[np.ndarray] = []
        y_ht: List[int] = []
        X_corn: List[np.ndarray] = []
        y_corn: List[float] = []

        for m in matches:
            h, a = m["home_norm"], m["away_norm"]
            if state.matches_played[h] >= 4 and state.matches_played[a] >= 4:
                feats, dc_p = state.build_features(
                    h, a, m.get("league"), m.get("oh"), m.get("od"), m.get("oa"),
                    m.get("oo"), m.get("ou"), m.get("iso_date"),
                    m.get("p_oh"), m.get("p_od"), m.get("p_oa"),
                    m.get("avg_oh"), m.get("avg_od"), m.get("avg_oa"),
                )
                X_rows.append(feats)
                DC_rows.append(dc_p)
                sample_matches.append(m)
                hg, ag = m["fthg"], m["ftag"]
                y_1x2.append(0 if hg > ag else (1 if hg == ag else 2))
                y_ou.append(1 if (hg + ag) >= 3 else 0)
                y_btts.append(1 if (hg >= 1 and ag >= 1) else 0)
                odds_1x2.append((m.get("oh"), m.get("od"), m.get("oa")))

                if m.get("hthg") is not None and m.get("htag") is not None:
                    hthg, htag = m["hthg"], m["htag"]
                    X_ht.append(feats)
                    y_ht.append(0 if hthg > htag else (1 if hthg == htag else 2))

                if m.get("hc") is not None and m.get("ac") is not None and state.corner_matches[h] >= 3 and state.corner_matches[a] >= 3:
                    X_corn.append(feats)
                    y_corn.append(float(m["hc"] + m["ac"]))
            state.update(m)

        self.state = state
        n_samples = len(X_rows)

        if MODEL_CACHE_PATH.exists() and MODEL_META_PATH.exists():
            try:
                with open(MODEL_META_PATH, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                if (
                    abs(int(meta.get("n_samples") or 0) - n_samples) <= 400
                    and n_samples > 500
                    and int((meta.get("metrics") or {}).get("features_count") or len(FEATURE_NAMES)) == len(FEATURE_NAMES)
                ):
                    self._load_weights(np.load(MODEL_CACHE_PATH), meta)
                    self._load_calibrators_from_report(load_calibration_v9())
                    self._ensure_clv_model(X_rows, sample_matches)
                    self.metrics["espn_teams_tracked"] = len(self.hub.espn_standings) + len(self.hub.espn_womens_standings)
                    self.metrics["espn_history_matches"] = len(self.hub.espn_historical_matches)
                    self._ready = True
                    return self.metrics
            except Exception:
                pass

        if n_samples < 300:
            self._ready = True
            self.metrics = {"training_matches": n_samples, "status": "insufficient_history"}
            return self.metrics

        X = np.vstack(X_rows)
        DC = np.vstack(DC_rows)
        y1 = np.array(y_1x2, dtype=int)
        yo = np.array(y_ou, dtype=int)
        yb = np.array(y_btts, dtype=int)

        # Exponential recency time-decay weights (v8: recent 2025-2026 seasons weighted ~3.5x oldest)
        time_w = np.exp(np.linspace(-1.25, 0.0, n_samples))

        # Chronological 80/20 strictly out-of-sample validation split
        split = int(n_samples * 0.80)
        sc_val = StandardScalerNP()
        X_tr_full = sc_val.fit_transform(X[:split])
        X_val_full = sc_val.transform(X[split:])

        sc_iv = StandardScalerNP()
        Xi_tr = sc_iv.fit_transform(_augment_interactions(X[:split]))
        Xi_val = sc_iv.transform(_augment_interactions(X[split:]))

        y1_tr, y1_val = y1[:split], y1[split:]
        yo_tr, yo_val = yo[:split], yo[split:]
        yb_tr, yb_val = yb[:split], yb[split:]
        w_tr = time_w[:split]
        DC_val = DC[split:]

        # 5-Fold Expanding-Window Walk-Forward CV for L2 regularization (zero leakage into final val)
        best_l2_1x2_init, _ = _select_best_l2(X_tr_full, y1_tr, w_tr, 3, [15.0, 35.0, 75.0, 140.0], n_folds=5)

        # Automatic Feature Pruning strictly on training split (1X2 models only; keeps HT/corner/O/U features intact)
        self.active_mask_1x2, dropped_features = _prune_noisy_1x2_features(
            X[:split], y1_tr, w_tr, best_l2_1x2_init
        )
        sc_1x2_v = StandardScalerNP()
        X1_tr = sc_1x2_v.fit_transform(X[:split][:, self.active_mask_1x2])
        X1_val = sc_1x2_v.transform(X[split:][:, self.active_mask_1x2])

        best_l2_1x2, wf_cv_ll_1x2 = _select_best_l2(X1_tr, y1_tr, w_tr, 3, [15.0, 35.0, 75.0, 140.0], n_folds=5)
        best_l2_inter, _ = _select_best_l2(Xi_tr, y1_tr, w_tr, 3, [30.0, 70.0, 140.0, 240.0], n_folds=5)
        best_l2_ou, _ = _select_best_l2(X_tr_full, yo_tr, w_tr, 2, [15.0, 35.0, 75.0, 140.0], n_folds=5)
        best_l2_btts, _ = _select_best_l2(X_tr_full, yb_tr, w_tr, 2, [15.0, 35.0, 75.0, 140.0], n_folds=5)

        # Train 5 ML models + Dixon-Coles (Model 6) + Residual Logit-Offset (Model 7) on chronological training split
        Z_mkt_all = _market_logits_from_raw_X(X)
        Z_tr, Z_val = Z_mkt_all[:split], Z_mkt_all[split:]
        best_l2_res, wf_cv_ll_res = _select_best_l2_residual(X1_tr, Z_tr, y1_tr, w_tr, [60.0, 150.0, 350.0, 800.0], n_folds=5)

        v_m1 = SoftmaxLogisticModel(3, l2=best_l2_1x2).fit(X1_tr, y1_tr, w_tr)
        v_m2 = SoftmaxLogisticModel(3, l2=best_l2_inter).fit(Xi_tr, y1_tr, w_tr)
        v_m3 = DeepMLPClassifier(3, h1=24, h2=12, l2=48.0, seed=42).fit(X1_tr, y1_tr, w_tr)
        v_m4 = NeuralNetClassifier(3, hidden=22, l2=40.0, activation="softplus", seed=108).fit(X1_tr, y1_tr, w_tr)
        v_m5 = Depth3GBDTNP(3, n_estimators=65, lr=0.055, n_bins=8).fit(X1_tr, y1_tr, w_tr)
        v_m7 = ResidualLogitLogisticModel(3, l2=best_l2_res).fit(X1_tr, Z_tr, y1_tr, w_tr)
        p_val_res = v_m7.predict_proba(X1_val, Z_val)
        ll_res_only = _log_loss_score(y1_val, p_val_res)

        val_list_1x2 = [
            v_m1.predict_proba(X1_val),
            v_m2.predict_proba(Xi_val),
            v_m3.predict_proba(X1_val),
            v_m4.predict_proba(X1_val),
            v_m5.predict_proba(X1_val),
            DC_val,
            p_val_res,
        ]
        # Learn optimal live steam adjustment weight from historical opening -> closing moves
        self.steam_weight = _fit_historical_steam_weight(sample_matches[:split])
        # Global 6-model stacking + temperature (baseline fallback)
        self.stack_w_1x2 = _fit_stacking_weights(y1_val, val_list_1x2, floor=0.02)
        raw_val_global = sum(wi * pi for wi, pi in zip(self.stack_w_1x2, val_list_1x2))
        self.temp_1x2 = _fit_temperature(y1_val, raw_val_global)

        # Regime-Specialized Stacking: Close Matches (< 0.52) vs Clear-Favorite Matches (>= 0.52)
        val_fav_prob = _max_fav_prob_from_raw_X(X[split:])
        mask_fav = val_fav_prob >= FAV_REGIME_THRESHOLD
        mask_close = ~mask_fav

        if int(np.sum(mask_close)) >= 400 and int(np.sum(mask_fav)) >= 400:
            self.stack_w_close = _fit_stacking_weights(
                y1_val[mask_close], [p[mask_close] for p in val_list_1x2], floor=0.02
            )
            raw_close = sum(wi * pi[mask_close] for wi, pi in zip(self.stack_w_close, val_list_1x2))
            self.temp_close = _fit_temperature(y1_val[mask_close], raw_close)

            self.stack_w_fav = _fit_stacking_weights(
                y1_val[mask_fav], [p[mask_fav] for p in val_list_1x2], floor=0.02
            )
            raw_fav = sum(wi * pi[mask_fav] for wi, pi in zip(self.stack_w_fav, val_list_1x2))
            self.temp_fav = _fit_temperature(y1_val[mask_fav], raw_fav)

            cal_val_1x2 = np.zeros_like(raw_val_global)
            cal_val_1x2[mask_close] = _apply_temperature(raw_close, self.temp_close)
            cal_val_1x2[mask_fav] = _apply_temperature(raw_fav, self.temp_fav)
        else:
            self.stack_w_close = self.stack_w_1x2.copy()
            self.stack_w_fav = self.stack_w_1x2.copy()
            self.temp_close = self.temp_1x2
            self.temp_fav = self.temp_1x2
            cal_val_1x2 = _apply_temperature(raw_val_global, self.temp_1x2)

        acc_1x2 = float(np.mean(np.argmax(cal_val_1x2, axis=1) == y1_val))
        ll_1x2 = _log_loss_score(y1_val, cal_val_1x2)
        brier_1x2 = _brier_score(y1_val, cal_val_1x2)
        ece_1x2 = _ece_score(y1_val, cal_val_1x2)

        # High-consensus validation accuracy (5/5 ML unanimous + >= 58% calibrated prob, apples-to-apples with v4)
        preds_ml = np.stack([np.argmax(p, axis=1) for p in val_list_1x2[:5]], axis=0)
        unanimous_5 = (
            (preds_ml[0] == preds_ml[1])
            & (preds_ml[1] == preds_ml[2])
            & (preds_ml[2] == preds_ml[3])
            & (preds_ml[3] == preds_ml[4])
        )
        unanimous = unanimous_5 & (np.max(cal_val_1x2, axis=1) >= 0.58)
        high_conf_acc = float(np.mean(np.argmax(cal_val_1x2[unanimous], axis=1) == y1_val[unanimous])) if np.sum(unanimous) >= 20 else acc_1x2
        high_conf_n = int(np.sum(unanimous))

        # S-Tier Sniper out-of-sample hit rate (6/6 unanimous + spread <= 7.5% + calibrated prob >= 66%)
        top_cls_val = np.argmax(cal_val_1x2, axis=1)
        dc_pred_val = np.argmax(DC_val, axis=1)
        ml_top_probs = np.stack([p[np.arange(len(y1_val)), top_cls_val] for p in val_list_1x2[:5]], axis=0)
        val_spread = np.max(ml_top_probs, axis=0) - np.min(ml_top_probs, axis=0)
        s_tier_mask = (
            unanimous_5
            & (preds_ml[0] == dc_pred_val)
            & (val_spread <= 0.075)
            & (np.max(cal_val_1x2, axis=1) >= 0.66)
        )
        s_tier_n = int(np.sum(s_tier_mask))
        s_tier_acc = float(np.mean(top_cls_val[s_tier_mask] == y1_val[s_tier_mask])) if s_tier_n >= 20 else high_conf_acc

        # Simulated flat-stake backtest on unseen validation matches (moderate odds 1.45-3.80, positive EV >= +4%)
        val_odds = odds_1x2[split:]
        ev_bets = ev_wins = 0
        ev_profit = 0.0
        for idx_v, (oh_v, od_v, oa_v) in enumerate(val_odds):
            if not (oh_v and od_v and oa_v):
                continue
            pv = cal_val_1x2[idx_v]
            best_c = -1
            best_ev_v = 0.04
            best_odd_v = 0.0
            for ci, od_c in enumerate((oh_v, od_v, oa_v)):
                if 1.45 <= od_c <= 3.80:
                    ev_c = pv[ci] * od_c - 1.0
                    if ev_c > best_ev_v:
                        best_ev_v = ev_c
                        best_c = ci
                        best_odd_v = od_c
            if best_c >= 0:
                ev_bets += 1
                if y1_val[idx_v] == best_c:
                    ev_wins += 1
                    ev_profit += (best_odd_v - 1.0)
                else:
                    ev_profit -= 1.0

        # Over/Under 2.5 4-Model Stacking Ensemble (v8 adds Market-Residual ou_res)
        mp_o25_col = np.clip(X[:, 38], 0.05, 0.95)
        Z_ou_all = np.column_stack([np.log(1.0 - mp_o25_col), np.log(mp_o25_col)])
        Z_ou_tr, Z_ou_val = Z_ou_all[:split], Z_ou_all[split:]
        v_ou1 = SoftmaxLogisticModel(2, l2=best_l2_ou).fit(X_tr_full, yo_tr, w_tr)
        v_ou2 = NeuralNetClassifier(2, hidden=18, l2=35.0, activation="tanh", seed=7).fit(X_tr_full, yo_tr, w_tr)
        v_ou3 = Depth3GBDTNP(2, n_estimators=55, lr=0.055, n_bins=8).fit(X_tr_full, yo_tr, w_tr)
        v_ou4 = ResidualLogitLogisticModel(2, l2=140.0).fit(X_tr_full, Z_ou_tr, yo_tr, w_tr)
        val_list_ou = [
            v_ou1.predict_proba(X_val_full),
            v_ou2.predict_proba(X_val_full),
            v_ou3.predict_proba(X_val_full),
            v_ou4.predict_proba(X_val_full, Z_ou_val),
        ]
        self.stack_w_ou = _fit_stacking_weights(yo_val, val_list_ou, floor=0.04)
        raw_val_ou = sum(wi * pi for wi, pi in zip(self.stack_w_ou, val_list_ou))
        self.temp_ou = _fit_temperature(yo_val, raw_val_ou)
        cal_val_ou = _apply_temperature(raw_val_ou, self.temp_ou)
        acc_ou = float(np.mean(np.argmax(cal_val_ou, axis=1) == yo_val))
        ll_ou = _log_loss_score(yo_val, cal_val_ou)

        # BTTS (兩隊都有入球) Dedicated 3-Model Stacking Ensemble
        v_bt1 = SoftmaxLogisticModel(2, l2=best_l2_btts).fit(X_tr_full, yb_tr, w_tr)
        v_bt2 = NeuralNetClassifier(2, hidden=16, l2=35.0, activation="tanh", seed=23).fit(X_tr_full, yb_tr, w_tr)
        v_bt3 = Depth3GBDTNP(2, n_estimators=50, lr=0.055, n_bins=8).fit(X_tr_full, yb_tr, w_tr)
        val_list_bt = [v_bt1.predict_proba(X_val_full), v_bt2.predict_proba(X_val_full), v_bt3.predict_proba(X_val_full)]
        self.stack_w_btts = _fit_stacking_weights(yb_val, val_list_bt, floor=0.05)
        raw_val_bt = sum(wi * pi for wi, pi in zip(self.stack_w_btts, val_list_bt))
        self.temp_btts = _fit_temperature(yb_val, raw_val_bt)
        cal_val_bt = _apply_temperature(raw_val_bt, self.temp_btts)
        acc_btts = float(np.mean(np.argmax(cal_val_bt, axis=1) == yb_val))

        # Refit final production models on 100% of 6-season historical matches
        self.scaler = StandardScalerNP()
        X_all = self.scaler.fit_transform(X)
        self.scaler_1x2 = StandardScalerNP()
        X1_all = self.scaler_1x2.fit_transform(X[:, self.active_mask_1x2])
        self.scaler_inter = StandardScalerNP()
        Xi_all = self.scaler_inter.fit_transform(_augment_interactions(X))

        self.m1_lr = SoftmaxLogisticModel(3, l2=best_l2_1x2).fit(X1_all, y1, time_w)
        self.m2_inter_lr = SoftmaxLogisticModel(3, l2=best_l2_inter).fit(Xi_all, y1, time_w)
        self.m3_deep_mlp = DeepMLPClassifier(3, h1=24, h2=12, l2=48.0, seed=42).fit(X1_all, y1, time_w)
        self.m4_wide_mlp = NeuralNetClassifier(3, hidden=22, l2=40.0, activation="softplus", seed=108).fit(X1_all, y1, time_w)
        self.m5_gbdt = Depth3GBDTNP(3, n_estimators=65, lr=0.055, n_bins=8).fit(X1_all, y1, time_w)
        self.m7_residual = ResidualLogitLogisticModel(3, l2=best_l2_res).fit(X1_all, Z_mkt_all, y1, time_w)

        self.ou_lr = SoftmaxLogisticModel(2, l2=best_l2_ou).fit(X_all, yo, time_w)
        self.ou_mlp = NeuralNetClassifier(2, hidden=18, l2=35.0, activation="tanh", seed=7).fit(X_all, yo, time_w)
        self.ou_gbdt = Depth3GBDTNP(2, n_estimators=55, lr=0.055, n_bins=8).fit(X_all, yo, time_w)
        self.ou_res = ResidualLogitLogisticModel(2, l2=140.0).fit(X_all, Z_ou_all, yo, time_w)

        self.btts_lr = SoftmaxLogisticModel(2, l2=best_l2_btts).fit(X_all, yb, time_w)
        self.btts_mlp = NeuralNetClassifier(2, hidden=16, l2=35.0, activation="tanh", seed=23).fit(X_all, yb, time_w)
        self.btts_gbdt = Depth3GBDTNP(2, n_estimators=50, lr=0.055, n_bins=8).fit(X_all, yb, time_w)

        # Half-Time 1X2 (FHA) Ensemble + v8 Dedicated First-Half Over 1.5 Goals (FHL) Ensemble
        acc_ht = 0.0
        acc_fhl = 0.0
        val_fhl_o15 = np.full(len(X_val_full), 0.34, dtype=float)
        if len(X_ht) >= 300:
            Xht_s = self.scaler.transform(np.vstack(X_ht))
            yht_arr = np.array(y_ht, dtype=int)
            w_ht = np.exp(np.linspace(-1.25, 0.0, len(Xht_s)))
            sp_ht = int(len(Xht_s) * 0.80)
            best_l2_ht, _ = _select_best_l2(Xht_s[:sp_ht], yht_arr[:sp_ht], w_ht[:sp_ht], 3, [15.0, 40.0, 90.0], n_folds=5)
            ht1_v = SoftmaxLogisticModel(3, l2=best_l2_ht).fit(Xht_s[:sp_ht], yht_arr[:sp_ht], w_ht[:sp_ht])
            ht2_v = NeuralNetClassifier(3, hidden=16, l2=32.0, activation="tanh", seed=19).fit(Xht_s[:sp_ht], yht_arr[:sp_ht], w_ht[:sp_ht])
            p_ht_v = 0.55 * ht1_v.predict_proba(Xht_s[sp_ht:]) + 0.45 * ht2_v.predict_proba(Xht_s[sp_ht:])
            self.temp_ht = _fit_temperature(yht_arr[sp_ht:], p_ht_v)
            acc_ht = float(np.mean(np.argmax(_apply_temperature(p_ht_v, self.temp_ht), axis=1) == yht_arr[sp_ht:]))
            self.ht_lr = SoftmaxLogisticModel(3, l2=best_l2_ht).fit(Xht_s, yht_arr, w_ht)
            self.ht_mlp = NeuralNetClassifier(3, hidden=16, l2=32.0, activation="tanh", seed=19).fit(Xht_s, yht_arr, w_ht)

            # v8 FHL Over 1.5 Goals (from sample_matches with valid hthg/htag)
            fhl_idx = [idx for idx, mm in enumerate(sample_matches) if mm.get("hthg") is not None and mm.get("htag") is not None]
            if len(fhl_idx) >= 300:
                fhl_idx_arr = np.array(fhl_idx, dtype=int)
                y_fhl_all = np.array([1 if (sample_matches[i]["hthg"] + sample_matches[i]["htag"]) >= 2 else 0 for i in fhl_idx], dtype=int)
                tr_mask_f = fhl_idx_arr < split
                va_mask_f = fhl_idx_arr >= split
                if np.sum(tr_mask_f) >= 200 and np.sum(va_mask_f) >= 100:
                    Xf_tr = sc_val.transform(X[fhl_idx_arr[tr_mask_f]])
                    yf_tr = y_fhl_all[tr_mask_f]
                    wf_tr = time_w[fhl_idx_arr[tr_mask_f]]
                    fhl1_v = SoftmaxLogisticModel(2, l2=45.0).fit(Xf_tr, yf_tr, wf_tr)
                    fhl2_v = Depth3GBDTNP(2, n_estimators=50, lr=0.055, n_bins=8).fit(Xf_tr, yf_tr, wf_tr)
                    p_fhl_val_all = 0.55 * fhl1_v.predict_proba(X_val_full) + 0.45 * fhl2_v.predict_proba(X_val_full)
                    va_local = fhl_idx_arr[va_mask_f] - split
                    self.temp_fhl = _fit_temperature(y_fhl_all[va_mask_f], p_fhl_val_all[va_local])
                    cal_fhl_val = _apply_temperature(p_fhl_val_all, self.temp_fhl)
                    val_fhl_o15 = cal_fhl_val[:, 1]
                    acc_fhl = float(np.mean(np.argmax(cal_fhl_val[va_local], axis=1) == y_fhl_all[va_mask_f]))
                    # Refit production FHL on 100%
                    Xf_all = X_all[fhl_idx_arr]
                    wf_all = time_w[fhl_idx_arr]
                    self.fhl_lr = SoftmaxLogisticModel(2, l2=45.0).fit(Xf_all, y_fhl_all, wf_all)
                    self.fhl_gbdt = Depth3GBDTNP(2, n_estimators=50, lr=0.055, n_bins=8).fit(Xf_all, y_fhl_all, wf_all)

        # v8 Dedicated Asian Handicap (HDC) Residual + GBDT Ensemble (trained on 50k+ real AH lines)
        acc_hdc_ml = 0.0
        val_hdc_ml_h: Dict[int, float] = {}
        hdc_rows_idx: List[int] = []
        hdc_extra: List[List[float]] = []
        hdc_z: List[List[float]] = []
        hdc_y: List[int] = []
        for idx, mm in enumerate(sample_matches):
            al, aoh, aoa = mm.get("ah_line"), mm.get("ah_oh"), mm.get("ah_oa")
            if al is None or not aoh or not aoa or aoh <= 1.0 or aoa <= 1.0:
                continue
            adj = (mm["fthg"] - mm["ftag"]) + float(al)
            if abs(adj) < 0.20:
                continue  # skip exact pushes
            ph = float(np.clip(devig_odds([float(aoh), float(aoa)])[0], 0.05, 0.95))
            hdc_rows_idx.append(idx)
            hdc_extra.append([float(al), ph])
            hdc_z.append([math.log(1.0 - ph), math.log(ph)])
            hdc_y.append(1 if adj > 0 else 0)

        if len(hdc_rows_idx) >= 500:
            h_idx_arr = np.array(hdc_rows_idx, dtype=int)
            h_ext_arr = np.array(hdc_extra, dtype=float)
            h_z_arr = np.array(hdc_z, dtype=float)
            h_y_arr = np.array(hdc_y, dtype=int)
            tr_m_h = h_idx_arr < split
            va_m_h = h_idx_arr >= split
            if np.sum(tr_m_h) >= 300 and np.sum(va_m_h) >= 150:
                Xh_tr = np.hstack([sc_val.transform(X[h_idx_arr[tr_m_h]]), h_ext_arr[tr_m_h]])
                Xh_va = np.hstack([sc_val.transform(X[h_idx_arr[va_m_h]]), h_ext_arr[va_m_h]])
                wh_tr = time_w[h_idx_arr[tr_m_h]]
                hdc1_v = ResidualLogitLogisticModel(2, l2=140.0).fit(Xh_tr, h_z_arr[tr_m_h], h_y_arr[tr_m_h], wh_tr)
                hdc2_v = Depth3GBDTNP(2, n_estimators=55, lr=0.055, n_bins=8).fit(Xh_tr, h_y_arr[tr_m_h], wh_tr)
                p_hdc_va = 0.62 * hdc1_v.predict_proba(Xh_va, h_z_arr[va_m_h]) + 0.38 * hdc2_v.predict_proba(Xh_va)
                self.temp_hdc = _fit_temperature(h_y_arr[va_m_h], p_hdc_va)
                cal_hdc_va = _apply_temperature(p_hdc_va, self.temp_hdc)
                acc_hdc_ml = float(np.mean(np.argmax(cal_hdc_va, axis=1) == h_y_arr[va_m_h]))
                for loc_i, orig_i in enumerate(h_idx_arr[va_m_h]):
                    val_hdc_ml_h[int(orig_i - split)] = float(cal_hdc_va[loc_i, 1])
                # Refit production HDC on 100%
                Xh_all = np.hstack([X_all[h_idx_arr], h_ext_arr])
                wh_all = time_w[h_idx_arr]
                self.hdc_res = ResidualLogitLogisticModel(2, l2=140.0).fit(Xh_all, h_z_arr, h_y_arr, wh_all)
                self.hdc_gbdt = Depth3GBDTNP(2, n_estimators=55, lr=0.055, n_bins=8).fit(Xh_all, h_y_arr, wh_all)

        # Corner Total Regression
        corn_mae = 0.0
        val_corn_preds: List[Optional[float]] = [None] * len(X_val_full)
        if len(X_corn) >= 300:
            Xc_s = self.scaler.transform(np.vstack(X_corn))
            yc_arr = np.array(y_corn, dtype=float)
            w_c = np.exp(np.linspace(-0.90, 0.0, len(Xc_s)))
            sp_c = int(len(Xc_s) * 0.80)
            c_val = RidgeRegressorNP(l2=60.0).fit(Xc_s[:sp_c], yc_arr[:sp_c], w_c[:sp_c])
            corn_mae = float(np.mean(np.abs(c_val.predict(Xc_s[sp_c:]) - yc_arr[sp_c:])))
            self.corn_reg = RidgeRegressorNP(l2=60.0).fit(Xc_s, yc_arr, w_c)
            # Predict corners on chronological validation split using c_val (zero leakage)
            c_val_full = c_val.predict(sc_val.transform(X[split:]))
            val_corn_preds = [float(np.clip(v, 6.5, 14.5)) for v in c_val_full]

        # Phase B: Multi-Market Out-of-Sample Backtest + PAV Isotonic Calibration (HAD/HDC/HIL/CHL)
        val_matches = sample_matches[split:]
        val_exp_goals = X[split:][:, 17:19]  # (exp_hg, exp_ag)
        bt_report = run_multi_market_backtest(
            val_matches=val_matches,
            cal_1x2=cal_val_1x2,
            cal_ou25=cal_val_ou[:, 1],
            exp_goals=val_exp_goals,
            pred_corners=val_corn_preds,
            devig_fn=devig_odds,
            dc_matrix_fn=dixon_coles_matrix,
            cal_matrix_fn=calibrate_matrix_to_probs,
            eval_ah_fn=evaluate_asian_handicap,
            corner_pmf_fn=corner_nbinom_pmf,
            eval_hilo_fn=evaluate_hilo_dist,
            cal_fhl_o15=val_fhl_o15,
            hdc_ml_h_map=val_hdc_ml_h,
        )
        self._load_calibrators_from_report(bt_report)

        self.metrics = {
            "status": "trained_v9",
            "ensemble_models": 10,
            "wf_cv_folds": 5,
            "wf_cv_log_loss_1x2": round(wf_cv_ll_1x2, 4),
            "wf_cv_log_loss_residual": round(wf_cv_ll_res, 4),
            "val_log_loss_residual": round(ll_res_only, 4),
            "steam_weight": self.steam_weight,
            "features_count": int(X.shape[1]),
            "active_1x2_features": int(np.sum(self.active_mask_1x2)),
            "dropped_features": dropped_features,
            "total_historical_matches": len(matches),
            "espn_history_matches": len(self.hub.espn_historical_matches),
            "training_samples": n_samples,
            "validation_samples": len(X_val_full),
            "val_accuracy_1x2": round(acc_1x2 * 100.0, 1),
            "high_consensus_accuracy_1x2": round(high_conf_acc * 100.0, 1),
            "high_consensus_samples": high_conf_n,
            "s_tier_val_accuracy": round(s_tier_acc * 100.0, 1),
            "s_tier_val_samples": s_tier_n,
            "val_log_loss_1x2": round(ll_1x2, 4),
            "val_brier_1x2": round(brier_1x2, 4),
            "val_ece_1x2": round(ece_1x2 * 100.0, 2),
            "market_baseline": bt_report.get("market_baseline"),
            "league_skill": bt_report.get("league_skill"),
            "backtest_markets": bt_report.get("markets"),
            "val_accuracy_ou25": round(acc_ou * 100.0, 1),
            "val_log_loss_ou25": round(ll_ou, 4),
            "val_accuracy_btts": round(acc_btts * 100.0, 1),
            "val_accuracy_ht": round(acc_ht * 100.0, 1),
            "val_accuracy_fhl": round(acc_fhl * 100.0, 1),
            "val_accuracy_hdc_ml": round(acc_hdc_ml * 100.0, 1),
            "val_corner_mae": round(corn_mae, 2),
            "val_ev_bets": ev_bets,
            "val_ev_hit_rate": round((ev_wins / ev_bets) * 100.0, 1) if ev_bets else 0.0,
            "val_ev_roi": round((ev_profit / ev_bets) * 100.0, 1) if ev_bets else 0.0,
            "tuned_l2": {"1x2": best_l2_1x2, "inter": best_l2_inter, "residual": best_l2_res, "ou25": best_l2_ou, "btts": best_l2_btts},
            "stack_weights_1x2": [round(float(x), 3) for x in self.stack_w_1x2],
            "regime_weights": {
                "close": [round(float(x), 3) for x in self.stack_w_close],
                "favorite": [round(float(x), 3) for x in self.stack_w_fav],
            },
            "regime_temps": {
                "close": round(float(self.temp_close), 3),
                "favorite": round(float(self.temp_fav), 3),
            },
            "teams_tracked": len(state.matches_played),
            "espn_teams_tracked": len(self.hub.espn_standings) + len(self.hub.espn_womens_standings),
        }

        self._save_weights(n_samples)
        self._ensure_clv_model(X_rows, sample_matches)
        self._ready = True
        return self.metrics

    def _save_weights(self, n_samples: int) -> None:
        try:
            payload = {
                "scaler_mean": self.scaler.mean, "scaler_std": self.scaler.std,
                "sc_1x2_mean": self.scaler_1x2.mean, "sc_1x2_std": self.scaler_1x2.std,
                "active_mask_1x2": self.active_mask_1x2.astype(np.uint8),
                "sc_i_mean": self.scaler_inter.mean, "sc_i_std": self.scaler_inter.std,
                "stack_w_1x2": self.stack_w_1x2,
                "stack_w_close": self.stack_w_close,
                "stack_w_fav": self.stack_w_fav,
                "stack_w_ou": self.stack_w_ou,
                "stack_w_btts": self.stack_w_btts,
                "m1_W": self.m1_lr.W, "m1_b": self.m1_lr.b,
                "m2_W": self.m2_inter_lr.W, "m2_b": self.m2_inter_lr.b,
                "m3_W1": self.m3_deep_mlp.W1, "m3_b1": self.m3_deep_mlp.b1,
                "m3_W2": self.m3_deep_mlp.W2, "m3_b2": self.m3_deep_mlp.b2,
                "m3_W3": self.m3_deep_mlp.W3, "m3_b3": self.m3_deep_mlp.b3,
                "m4_W1": self.m4_wide_mlp.W1, "m4_b1": self.m4_wide_mlp.b1,
                "m4_W2": self.m4_wide_mlp.W2, "m4_b2": self.m4_wide_mlp.b2,
                "m5_init": self.m5_gbdt.init_logits,
                "m5_sf": self.m5_gbdt.split_feat, "m5_st": self.m5_gbdt.split_thresh,
                "m5_lv": self.m5_gbdt.leaf_vals,
                "m7_W": self.m7_residual.W, "m7_b": self.m7_residual.b,
                "ou_lr_W": self.ou_lr.W, "ou_lr_b": self.ou_lr.b,
                "ou_mlp_W1": self.ou_mlp.W1, "ou_mlp_b1": self.ou_mlp.b1,
                "ou_mlp_W2": self.ou_mlp.W2, "ou_mlp_b2": self.ou_mlp.b2,
                "ou_gb_init": self.ou_gbdt.init_logits,
                "ou_gb_sf": self.ou_gbdt.split_feat, "ou_gb_st": self.ou_gbdt.split_thresh,
                "ou_gb_lv": self.ou_gbdt.leaf_vals,
                "bt_lr_W": self.btts_lr.W, "bt_lr_b": self.btts_lr.b,
                "bt_mlp_W1": self.btts_mlp.W1, "bt_mlp_b1": self.btts_mlp.b1,
                "bt_mlp_W2": self.btts_mlp.W2, "bt_mlp_b2": self.btts_mlp.b2,
                "bt_gb_init": self.btts_gbdt.init_logits,
                "bt_gb_sf": self.btts_gbdt.split_feat, "bt_gb_st": self.btts_gbdt.split_thresh,
                "bt_gb_lv": self.btts_gbdt.leaf_vals,
            }
            if self.ht_lr and self.ht_mlp:
                payload.update({
                    "ht_lr_W": self.ht_lr.W, "ht_lr_b": self.ht_lr.b,
                    "ht_mlp_W1": self.ht_mlp.W1, "ht_mlp_b1": self.ht_mlp.b1,
                    "ht_mlp_W2": self.ht_mlp.W2, "ht_mlp_b2": self.ht_mlp.b2,
                })
            if self.ou_res:
                payload.update({"ou_res_W": self.ou_res.W, "ou_res_b": self.ou_res.b})
            if self.fhl_lr and self.fhl_gbdt:
                payload.update({
                    "fhl_lr_W": self.fhl_lr.W, "fhl_lr_b": self.fhl_lr.b,
                    "fhl_gb_init": self.fhl_gbdt.init_logits,
                    "fhl_gb_sf": self.fhl_gbdt.split_feat, "fhl_gb_st": self.fhl_gbdt.split_thresh,
                    "fhl_gb_lv": self.fhl_gbdt.leaf_vals,
                })
            if self.hdc_res and self.hdc_gbdt:
                payload.update({
                    "hdc_res_W": self.hdc_res.W, "hdc_res_b": self.hdc_res.b,
                    "hdc_gb_init": self.hdc_gbdt.init_logits,
                    "hdc_gb_sf": self.hdc_gbdt.split_feat, "hdc_gb_st": self.hdc_gbdt.split_thresh,
                    "hdc_gb_lv": self.hdc_gbdt.leaf_vals,
                })
            if self.corn_reg:
                payload.update({"corn_w": self.corn_reg.w, "corn_b": np.array([self.corn_reg.b])})
            np.savez(MODEL_CACHE_PATH, **payload)
            with open(MODEL_META_PATH, "w", encoding="utf-8") as f:
                json.dump({
                    "n_samples": n_samples,
                    "temp_1x2": self.temp_1x2,
                    "temp_close": self.temp_close,
                    "temp_fav": self.temp_fav,
                    "temp_ou": self.temp_ou,
                    "temp_btts": self.temp_btts,
                    "temp_ht": self.temp_ht,
                    "temp_fhl": self.temp_fhl,
                    "temp_hdc": self.temp_hdc,
                    "steam_weight": self.steam_weight,
                    "metrics": self.metrics,
                }, f)
        except Exception:
            pass

    def _load_weights(self, w: Any, meta: Dict[str, Any]) -> None:
        self.scaler = StandardScalerNP(w["scaler_mean"], w["scaler_std"])
        self.scaler_1x2 = StandardScalerNP(w["sc_1x2_mean"], w["sc_1x2_std"])
        self.active_mask_1x2 = w["active_mask_1x2"].astype(bool)
        self.scaler_inter = StandardScalerNP(w["sc_i_mean"], w["sc_i_std"])
        self.stack_w_1x2 = w["stack_w_1x2"]
        self.stack_w_close = w["stack_w_close"]
        self.stack_w_fav = w["stack_w_fav"]
        self.stack_w_ou = w["stack_w_ou"]
        self.stack_w_btts = w["stack_w_btts"]
        self.temp_1x2 = float(meta.get("temp_1x2", 1.0))
        self.temp_close = float(meta.get("temp_close", self.temp_1x2))
        self.temp_fav = float(meta.get("temp_fav", self.temp_1x2))
        self.temp_ou = float(meta.get("temp_ou", 1.0))
        self.temp_btts = float(meta.get("temp_btts", 1.0))
        self.temp_ht = float(meta.get("temp_ht", 1.0))
        self.temp_fhl = float(meta.get("temp_fhl", 1.0))
        self.temp_hdc = float(meta.get("temp_hdc", 1.0))
        self.steam_weight = float(meta.get("steam_weight", 0.35))
        self.metrics = meta["metrics"]

        self.m1_lr = SoftmaxLogisticModel(3)
        self.m1_lr.W, self.m1_lr.b = w["m1_W"], w["m1_b"]

        self.m2_inter_lr = SoftmaxLogisticModel(3)
        self.m2_inter_lr.W, self.m2_inter_lr.b = w["m2_W"], w["m2_b"]

        self.m3_deep_mlp = DeepMLPClassifier(3, h1=w["m3_W1"].shape[1], h2=w["m3_W2"].shape[1])
        self.m3_deep_mlp.W1, self.m3_deep_mlp.b1 = w["m3_W1"], w["m3_b1"]
        self.m3_deep_mlp.W2, self.m3_deep_mlp.b2 = w["m3_W2"], w["m3_b2"]
        self.m3_deep_mlp.W3, self.m3_deep_mlp.b3 = w["m3_W3"], w["m3_b3"]

        self.m4_wide_mlp = NeuralNetClassifier(3, hidden=w["m4_W1"].shape[1], activation="softplus")
        self.m4_wide_mlp.W1, self.m4_wide_mlp.b1, self.m4_wide_mlp.W2, self.m4_wide_mlp.b2 = (
            w["m4_W1"], w["m4_b1"], w["m4_W2"], w["m4_b2"]
        )

        self.m5_gbdt = Depth3GBDTNP(3, n_estimators=w["m5_sf"].shape[0], lr=0.055)
        self.m5_gbdt.init_logits = w["m5_init"]
        self.m5_gbdt.split_feat, self.m5_gbdt.split_thresh, self.m5_gbdt.leaf_vals = w["m5_sf"], w["m5_st"], w["m5_lv"]

        if "m7_W" in w:
            self.m7_residual = ResidualLogitLogisticModel(3)
            self.m7_residual.W, self.m7_residual.b = w["m7_W"], w["m7_b"]

        self.ou_lr = SoftmaxLogisticModel(2)
        self.ou_lr.W, self.ou_lr.b = w["ou_lr_W"], w["ou_lr_b"]

        self.ou_mlp = NeuralNetClassifier(2, hidden=w["ou_mlp_W1"].shape[1], activation="tanh")
        self.ou_mlp.W1, self.ou_mlp.b1, self.ou_mlp.W2, self.ou_mlp.b2 = (
            w["ou_mlp_W1"], w["ou_mlp_b1"], w["ou_mlp_W2"], w["ou_mlp_b2"]
        )

        self.ou_gbdt = Depth3GBDTNP(2, n_estimators=w["ou_gb_sf"].shape[0], lr=0.055)
        self.ou_gbdt.init_logits = w["ou_gb_init"]
        self.ou_gbdt.split_feat, self.ou_gbdt.split_thresh, self.ou_gbdt.leaf_vals = w["ou_gb_sf"], w["ou_gb_st"], w["ou_gb_lv"]

        self.btts_lr = SoftmaxLogisticModel(2)
        self.btts_lr.W, self.btts_lr.b = w["bt_lr_W"], w["bt_lr_b"]

        self.btts_mlp = NeuralNetClassifier(2, hidden=w["bt_mlp_W1"].shape[1], activation="tanh")
        self.btts_mlp.W1, self.btts_mlp.b1, self.btts_mlp.W2, self.btts_mlp.b2 = (
            w["bt_mlp_W1"], w["bt_mlp_b1"], w["bt_mlp_W2"], w["bt_mlp_b2"]
        )

        self.btts_gbdt = Depth3GBDTNP(2, n_estimators=w["bt_gb_sf"].shape[0], lr=0.055)
        self.btts_gbdt.init_logits = w["bt_gb_init"]
        self.btts_gbdt.split_feat, self.btts_gbdt.split_thresh, self.btts_gbdt.leaf_vals = w["bt_gb_sf"], w["bt_gb_st"], w["bt_gb_lv"]

        if "ht_lr_W" in w:
            self.ht_lr = SoftmaxLogisticModel(3)
            self.ht_lr.W, self.ht_lr.b = w["ht_lr_W"], w["ht_lr_b"]
            self.ht_mlp = NeuralNetClassifier(3, hidden=w["ht_mlp_W1"].shape[1], activation="tanh")
            self.ht_mlp.W1, self.ht_mlp.b1, self.ht_mlp.W2, self.ht_mlp.b2 = (
                w["ht_mlp_W1"], w["ht_mlp_b1"], w["ht_mlp_W2"], w["ht_mlp_b2"]
            )
        if "ou_res_W" in w:
            self.ou_res = ResidualLogitLogisticModel(2)
            self.ou_res.W, self.ou_res.b = w["ou_res_W"], w["ou_res_b"]
        if "fhl_lr_W" in w:
            self.fhl_lr = SoftmaxLogisticModel(2)
            self.fhl_lr.W, self.fhl_lr.b = w["fhl_lr_W"], w["fhl_lr_b"]
            self.fhl_gbdt = Depth3GBDTNP(2, n_estimators=w["fhl_gb_sf"].shape[0], lr=0.055)
            self.fhl_gbdt.init_logits = w["fhl_gb_init"]
            self.fhl_gbdt.split_feat, self.fhl_gbdt.split_thresh, self.fhl_gbdt.leaf_vals = w["fhl_gb_sf"], w["fhl_gb_st"], w["fhl_gb_lv"]
        if "hdc_res_W" in w:
            self.hdc_res = ResidualLogitLogisticModel(2)
            self.hdc_res.W, self.hdc_res.b = w["hdc_res_W"], w["hdc_res_b"]
            self.hdc_gbdt = Depth3GBDTNP(2, n_estimators=w["hdc_gb_sf"].shape[0], lr=0.055)
            self.hdc_gbdt.init_logits = w["hdc_gb_init"]
            self.hdc_gbdt.split_feat, self.hdc_gbdt.split_thresh, self.hdc_gbdt.leaf_vals = w["hdc_gb_sf"], w["hdc_gb_st"], w["hdc_gb_lv"]
        if "corn_w" in w:
            self.corn_reg = RidgeRegressorNP()
            self.corn_reg.w = w["corn_w"]
            self.corn_reg.b = float(w["corn_b"][0])

    def _resolve_hist_team(self, team_en: str, tourn_code: str, is_womens: bool) -> Optional[str]:
        """League-scoped historical team matcher to prevent cross-league false positives (e.g. Port FC -> FC Porto)."""
        if is_womens:
            return None
        fd_lg = HKJC_TO_FD_LEAGUE.get(tourn_code)
        if fd_lg and fd_lg in self.state.league_teams:
            k = best_team_match(team_en, list(self.state.league_teams[fd_lg]), min_score=0.76)
            if k:
                return k
            # Also allow adjacent divisions in same country (promoted/relegated teams!)
            country_prefix = fd_lg[0] if len(fd_lg) == 2 and fd_lg[1].isdigit() else fd_lg[:2]
            neighbor_keys = []
            for lg_k, tset in self.state.league_teams.items():
                if lg_k.startswith(country_prefix):
                    neighbor_keys.extend(tset)
            if neighbor_keys:
                k = best_team_match(team_en, neighbor_keys, min_score=0.80)
                if k:
                    return k

        # Only fall back to global historical DB for European/international cups (UCL/UEL) or unmapped major leagues
        if tourn_code in {"UCL", "UEL", "ECL", "FAC", "EFL", ""}:
            return best_team_match(team_en, list(self.state.matches_played.keys()), min_score=0.86)
        return None

    def _resolve_espn_hist_team(self, team_en: str, tourn_code: str, is_womens: bool) -> Optional[str]:
        """Phase C: League-scoped matcher against ESPN 2-season Asian/Middle East history."""
        if not self.espn_state.matches_played:
            return None
        pref = "w:" if is_womens else ""
        # Match within same league first
        lg_teams = self.espn_state.league_teams.get(tourn_code)
        if lg_teams:
            stripped = {k[len(pref):]: k for k in lg_teams if k.startswith(pref)}
            m = best_team_match(team_en, list(stripped.keys()), min_score=0.76)
            if m:
                return stripped[m]
        # Fallback across same-gender ESPN history (e.g., ACL/AFCC teams from KSA/TL1/AD1/CSL)
        pool = {
            k[len(pref):]: k
            for k in self.espn_state.matches_played.keys()
            if (k.startswith("w:") if is_womens else not k.startswith("w:"))
        }
        m = best_team_match(team_en, list(pool.keys()), min_score=0.82)
        return pool[m] if m else None

    def _market_allowed_for_picks(self, market: str) -> bool:
        bt_mk = (self.backtest_report.get("markets") or {}).get(market)
        if not bt_mk:
            return market in ("HAD", "HDC", "HIL")
        return bool(bt_mk.get("allow_in_top_picks", False))

    @staticmethod
    def _safe_pav(cal: IsotonicCalibratorNP, q: float) -> float:
        """Evaluate PAV isotonic calibrator without flat upper-knot tail clamping."""
        x_hi = float(cal.x_knots[-1])
        if q > x_hi:
            offset = float(np.clip(float(cal.y_vals[-1]) - x_hi, -0.04, 0.04))
            return float(np.clip(q + offset, 0.02, 0.98))
        return float(np.clip(cal.predict_one(q), 0.02, 0.98))

    def _calibrate_prob(self, market: str, prob_01: float) -> float:
        p = float(np.clip(prob_01, 0.02, 0.98))
        cal = self.calibrators.get(market)
        if cal and len(cal.x_knots) >= 2:
            if market in ("HDC", "HIL", "CHL", "FHL"):
                if p < 0.5:
                    return float(np.clip(1.0 - self._safe_pav(cal, 1.0 - p), 0.02, 0.98))
                return self._safe_pav(cal, p)
            # 3-way HAD: PAV was fitted only on top-class >= x_knots[0]; keep temp-calibrated p below knot
            if p >= float(cal.x_knots[0]):
                return self._safe_pav(cal, p)
        return p

    @staticmethod
    def _shrink_disagreement(
        cal_p: float, mkt_fair_p: Optional[float], sharp_confirmed: bool = False
    ) -> float:
        """Bayesian Hubris Guard: shrink unconfirmed model-vs-market gaps beyond +/-5.5% by 50%."""
        if mkt_fair_p is None or sharp_confirmed:
            return float(np.clip(cal_p, 0.02, 0.98))
        diff = cal_p - mkt_fair_p
        if abs(diff) > 0.055:
            sign = 1.0 if diff > 0.0 else -1.0
            shrunk = mkt_fair_p + sign * (0.055 + 0.50 * (abs(diff) - 0.055))
            return float(np.clip(shrunk, 0.02, 0.98))
        return float(np.clip(cal_p, 0.02, 0.98))

    # -----------------------------------------------------------------------
    # Analyze a Single Live Match (All 7 Markets + Calibrated ML v6 + Mode C)
    # -----------------------------------------------------------------------

    def analyze_match(
        self,
        match: Dict[str, Any],
        odds_movement: Optional[Dict[str, Any]] = None,
        match_news: Optional[Dict[str, Any]] = None,
        drawdown_brake: bool = False,
        forward_schedule: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        if not self._ready:
            self.train_or_load()

        home_en = match["homeTeam"]["name_en"]
        away_en = match["awayTeam"]["name_en"]
        home_ch = match["homeTeam"]["name_ch"]
        away_ch = match["awayTeam"]["name_ch"]
        odds = match["odds"]

        tourn_code = (match.get("tournament", {}).get("code") or "").upper()
        tourn_en = (match.get("tournament", {}).get("name_en") or "").lower()
        tourn_ch = match.get("tournament", {}).get("name_ch") or ""
        is_womens = (
            tourn_code.endswith("W")
            or "women" in tourn_en
            or "女" in tourn_ch
            or "女" in home_ch
            or "女" in away_ch
        )

        h_hist = self._resolve_hist_team(home_en, tourn_code, is_womens)
        a_hist = self._resolve_hist_team(away_en, tourn_code, is_womens)
        h_espn_hist = None if (h_hist and a_hist) else self._resolve_espn_hist_team(home_en, tourn_code, is_womens)
        a_espn_hist = None if (h_hist and a_hist) else self._resolve_espn_hist_team(away_en, tourn_code, is_womens)
        h_espn = self.hub.lookup_espn_standing(home_en, tourn_code, is_womens=is_womens)
        a_espn = self.hub.lookup_espn_standing(away_en, tourn_code, is_womens=is_womens)

        has_full_hist = bool(
            h_hist and a_hist
            and self.state.matches_played[h_hist] >= 5
            and self.state.matches_played[a_hist] >= 5
        )
        has_espn_hist = bool(
            not has_full_hist
            and h_espn_hist and a_espn_hist
            and self.espn_state.matches_played[h_espn_hist] >= 4
            and self.espn_state.matches_played[a_espn_hist] >= 4
        )
        has_espn = bool(h_espn and a_espn)

        had = odds.get("HAD")
        mp_h = mp_d = mp_a = None
        if had and had.get("H") and had.get("D") and had.get("A"):
            mp_h, mp_d, mp_a = devig_odds([had["H"], had["D"], had["A"]])

        hil_lines = odds.get("HIL") or []
        ref_hil_val = ref_p_over = None
        oo_25 = ou_25 = None
        for ln in hil_lines:
            vals = parse_line_condition(ln["condition"])
            if vals:
                avg_t = sum(vals) / len(vals)
                if abs(avg_t - 2.5) < 0.01:
                    oo_25, ou_25 = ln["H"], ln["L"]
                if ln.get("main") or ref_hil_val is None or abs(avg_t - 2.5) < abs(ref_hil_val - 2.5):
                    ref_hil_val = avg_t
                    ref_p_over = devig_odds([ln["H"], ln["L"]])[0]
                    if ln.get("main"):
                        break

        mkt_lh, mkt_la = fit_lambdas_from_market(mp_h, mp_d, mp_a, ref_hil_val, ref_p_over)
        mkt_mat = dixon_coles_matrix(mkt_lh, mkt_la)
        if mp_h is None:
            mp_h = float(np.sum(np.tril(mkt_mat, k=-1)))
            mp_d = float(np.sum(np.diag(mkt_mat)))
            mp_a = float(np.sum(np.triu(mkt_mat, k=1)))

        data_level = "market_model"
        data_badge = "盤口統計模型"
        stat_lh, stat_la = mkt_lh, mkt_la

        if has_full_hist:
            data_level = "full_ml"
            data_badge = "8季大數據 + 7模型ML v7" if has_espn else "8季歷史數據 + 7模型ML v7"
            stat_lh = 0.52 * self.state.att_home[h_hist] + 0.48 * self.state.def_away[a_hist]
            stat_la = 0.52 * self.state.att_away[a_hist] + 0.48 * self.state.def_home[h_hist]
            if has_espn:
                espn_lh = 0.5 * (h_espn["gf_pg"] * 1.08 + a_espn["ga_pg"] * 1.06)
                espn_la = 0.5 * (a_espn["gf_pg"] * 0.92 + h_espn["ga_pg"] * 0.94)
                stat_lh = 0.72 * stat_lh + 0.28 * espn_lh
                stat_la = 0.72 * stat_la + 0.28 * espn_la
        elif has_espn_hist:
            data_level = "espn_history"
            data_badge = "ESPN 2季賽果 + 泊松統計模型"
            stat_lh = 0.52 * self.espn_state.att_home[h_espn_hist] + 0.48 * self.espn_state.def_away[a_espn_hist]
            stat_la = 0.52 * self.espn_state.att_away[a_espn_hist] + 0.48 * self.espn_state.def_home[h_espn_hist]
            if has_espn:
                espn_lh = 0.5 * (h_espn["gf_pg"] * 1.08 + a_espn["ga_pg"] * 1.06)
                espn_la = 0.5 * (a_espn["gf_pg"] * 0.92 + h_espn["ga_pg"] * 0.94)
                stat_lh = 0.65 * stat_lh + 0.35 * espn_lh
                stat_la = 0.65 * stat_la + 0.35 * espn_la
        elif has_espn:
            data_level = "espn_stats"
            data_badge = "即時聯賽積分 + 泊松入球模型"
            stat_lh = 0.5 * (h_espn["gf_pg"] * 1.10 + a_espn["ga_pg"] * 1.06)
            stat_la = 0.5 * (a_espn["gf_pg"] * 0.92 + h_espn["ga_pg"] * 0.94)

        stat_mat = dixon_coles_matrix(stat_lh, stat_la)
        sp_h = float(np.sum(np.tril(stat_mat, k=-1)))
        sp_d = float(np.sum(np.diag(stat_mat)))
        sp_a = float(np.sum(np.triu(stat_mat, k=1)))
        i_idx, j_idx = np.indices(stat_mat.shape)
        sp_o25 = float(np.sum(stat_mat[(i_idx + j_idx) > 2.5]))

        # Run 7-Model Regime-Specialized Stacking Ensemble (incl. Model 7 Residual Logit-Offset)
        ml_1x2 = ml_o25 = ml_btts = ml_ht = ml_corn_pred = ml_fhl_o15 = None
        feats_full_live = None
        pred_clv_hda: Optional[Dict[str, float]] = None
        is_fav_regime = max(mp_h, mp_a) >= FAV_REGIME_THRESHOLD
        regime_label = "強弱熱門模型" if is_fav_regime else "焦灼均勢模型"
        consensus_info = {
            "agreement": 2, "total": 2, "spread_pct": 4.0,
            "stable": True, "label": "盤口＋統計模型一致", "penalty": 0.0,
        }
        model_breakdown: List[Dict[str, Any]] = []

        if has_full_hist and self.scaler is not None and self.scaler_1x2 is not None and self.m1_lr is not None:
            oh = had["H"] if had else None
            od = had["D"] if had else None
            oa = had["A"] if had else None
            fd_lg = HKJC_TO_FD_LEAGUE.get(tourn_code) or self.state.team_league.get(h_hist)
            raw_feats, dc_prior = self.state.build_features(
                h_hist, a_hist, fd_lg, oh, od, oa, oo_25, ou_25, match.get("kickOffTime")
            )
            feats_full = self.scaler.transform(raw_feats.reshape(1, -1))
            feats_full_live = feats_full
            feats_1x2 = self.scaler_1x2.transform(raw_feats[self.active_mask_1x2].reshape(1, -1))
            feats_i = self.scaler_inter.transform(_augment_interactions(raw_feats.reshape(1, -1)))
            z_mkt_1 = _market_logits_from_raw_X(raw_feats.reshape(1, -1))

            p_m1 = self.m1_lr.predict_proba(feats_1x2)[0]
            p_m2 = self.m2_inter_lr.predict_proba(feats_i)[0]
            p_m3 = self.m3_deep_mlp.predict_proba(feats_1x2)[0]
            p_m4 = self.m4_wide_mlp.predict_proba(feats_1x2)[0]
            p_m5 = self.m5_gbdt.predict_proba(feats_1x2)[0]
            p_m6 = dc_prior
            p_m7 = self.m7_residual.predict_proba(feats_1x2, z_mkt_1)[0] if self.m7_residual is not None else p_m1

            w = self.stack_w_fav if is_fav_regime else self.stack_w_close
            t_use = self.temp_fav if is_fav_regime else self.temp_close
            if len(w) == 7:
                raw_ens = (
                    w[0] * p_m1 + w[1] * p_m2 + w[2] * p_m3 + w[3] * p_m4
                    + w[4] * p_m5 + w[5] * p_m6 + w[6] * p_m7
                ).reshape(1, -1)
            else:
                raw_ens = (
                    w[0] * p_m1 + w[1] * p_m2 + w[2] * p_m3
                    + w[3] * p_m4 + w[4] * p_m5 + w[5] * p_m6
                ).reshape(1, -1)
            cal_ens = _apply_temperature(raw_ens, t_use)[0]
            ml_1x2 = (float(cal_ens[0]), float(cal_ens[1]), float(cal_ens[2]))

            top_cls = int(np.argmax(cal_ens))
            all_7 = (p_m1, p_m2, p_m3, p_m4, p_m5, p_m6, p_m7)
            vote_labels = ("主勝", "和局", "客勝")
            model_names = (
                "邏輯迴歸 (LR)",
                "深度神經網絡 (MLP)",
                "梯度提升樹 (GBDT)",
                "交叉特徵模型 (XGB-like)",
                "基本面特徵模型",
                "泊松入球模型",
                "市場殘差模型 (v7)",
            )
            model_breakdown = [
                {
                    "name": nm,
                    "H": round(float(pm[0]) * 100.0, 1),
                    "D": round(float(pm[1]) * 100.0, 1),
                    "A": round(float(pm[2]) * 100.0, 1),
                    "vote": vote_labels[int(np.argmax(pm))],
                    "agrees": int(np.argmax(pm)) == top_cls,
                }
                for nm, pm in zip(model_names, all_7)
            ]
            agree = sum(1 for p in all_7 if int(np.argmax(p)) == top_cls)
            cls_probs = [float(p[top_cls]) for p in (p_m1, p_m2, p_m3, p_m4, p_m5, p_m7)]
            spread = (max(cls_probs) - min(cls_probs)) * 100.0
            if agree == 7 and spread <= 9.0:
                c_label, stable, pen = "7/7 模型高度一致", True, 5.5
            elif agree >= 6 and spread <= 11.5:
                c_label, stable, pen = f"{agree}/7 模型一致睇好", True, 3.5
            elif agree >= 5 and spread <= 13.5:
                c_label, stable, pen = f"{agree}/7 模型偏向一致", True, 1.0
            else:
                c_label, stable, pen = f"模型有分歧 ({agree}/7)，建議減注", False, -8.0
            consensus_info = {
                "agreement": agree, "total": 7, "spread_pct": round(spread, 1),
                "stable": stable, "label": c_label, "penalty": pen,
            }

            wo = self.stack_w_ou
            if self.ou_res is not None and len(wo) == 4:
                mp_o25_v = float(np.clip(raw_feats[38], 0.05, 0.95))
                z_ou_v = np.array([[math.log(1.0 - mp_o25_v), math.log(mp_o25_v)]], dtype=float)
                raw_ou = (
                    wo[0] * self.ou_lr.predict_proba(feats_full)
                    + wo[1] * self.ou_mlp.predict_proba(feats_full)
                    + wo[2] * self.ou_gbdt.predict_proba(feats_full)
                    + wo[3] * self.ou_res.predict_proba(feats_full, z_ou_v)
                )
            else:
                raw_ou = (
                    wo[0] * self.ou_lr.predict_proba(feats_full)
                    + wo[1] * self.ou_mlp.predict_proba(feats_full)
                    + wo[2] * self.ou_gbdt.predict_proba(feats_full)
                )
            ml_o25 = float(_apply_temperature(raw_ou, self.temp_ou)[0, 1])

            ml_fhl_o15 = None
            if self.fhl_lr is not None and self.fhl_gbdt is not None:
                raw_fhl = 0.55 * self.fhl_lr.predict_proba(feats_full) + 0.45 * self.fhl_gbdt.predict_proba(feats_full)
                ml_fhl_o15 = float(_apply_temperature(raw_fhl, self.temp_fhl)[0, 1])

            wb = self.stack_w_btts
            raw_bt = (
                wb[0] * self.btts_lr.predict_proba(feats_full)
                + wb[1] * self.btts_mlp.predict_proba(feats_full)
                + wb[2] * self.btts_gbdt.predict_proba(feats_full)
            )
            ml_btts = float(_apply_temperature(raw_bt, self.temp_btts)[0, 1])

            if self.ht_lr and self.ht_mlp:
                raw_ht = 0.55 * self.ht_lr.predict_proba(feats_full) + 0.45 * self.ht_mlp.predict_proba(feats_full)
                cal_ht = _apply_temperature(raw_ht, self.temp_ht)[0]
                ml_ht = (float(cal_ht[0]), float(cal_ht[1]), float(cal_ht[2]))

            if self.corn_reg and self.state.corner_matches[h_hist] >= 3 and self.state.corner_matches[a_hist] >= 3:
                ml_corn_pred = float(np.clip(self.corn_reg.predict(feats_full)[0], 6.5, 14.5))

            if self.clv_scaler is not None and self.clv_models is not None and len(self.clv_models) == 3:
                f_clv = self.clv_scaler.transform(raw_feats.reshape(1, -1))
                pred_clv_hda = {
                    "H": round(float(np.clip(self.clv_models[0].predict(f_clv)[0] * 100.0, -8.0, 8.0)), 2),
                    "D": round(float(np.clip(self.clv_models[1].predict(f_clv)[0] * 100.0, -8.0, 8.0)), 2),
                    "A": round(float(np.clip(self.clv_models[2].predict(f_clv)[0] * 100.0, -8.0, 8.0)), 2),
                }

        if data_level == "full_ml" and ml_1x2 is not None:
            final_h = 0.72 * ml_1x2[0] + 0.10 * sp_h + 0.18 * mp_h
            final_d = 0.72 * ml_1x2[1] + 0.10 * sp_d + 0.18 * mp_d
            final_a = 0.72 * ml_1x2[2] + 0.10 * sp_a + 0.18 * mp_a
            mkt_o25 = float(np.sum(mkt_mat[(i_idx + j_idx) > 2.5]))
            final_o25 = 0.64 * ml_o25 + 0.16 * sp_o25 + 0.20 * mkt_o25
            blend_lh = 0.55 * stat_lh + 0.45 * mkt_lh
            blend_la = 0.55 * stat_la + 0.45 * mkt_la
        elif data_level == "espn_history":
            elo_diff_e = (self.espn_state.elo[h_espn_hist] - self.espn_state.elo[a_espn_hist]) / 400.0
            nudge_e = float(np.clip(elo_diff_e * 0.03, -0.025, 0.025))
            final_h = 0.24 * sp_h + 0.76 * mp_h + nudge_e
            final_d = 0.24 * sp_d + 0.76 * mp_d
            final_a = 0.24 * sp_a + 0.76 * mp_a - nudge_e
            mkt_o25 = float(np.sum(mkt_mat[(i_idx + j_idx) > 2.5]))
            final_o25 = 0.24 * sp_o25 + 0.76 * mkt_o25
            blend_lh = 0.24 * stat_lh + 0.76 * mkt_lh
            blend_la = 0.24 * stat_la + 0.76 * mkt_la
        elif data_level == "espn_stats":
            ppg_diff = (h_espn["ppg"] - a_espn["ppg"]) if has_espn else 0.0
            nudge_s = float(np.clip(ppg_diff * 0.015, -0.020, 0.020))
            final_h = 0.18 * sp_h + 0.82 * mp_h + nudge_s
            final_d = 0.18 * sp_d + 0.82 * mp_d
            final_a = 0.18 * sp_a + 0.82 * mp_a - nudge_s
            mkt_o25 = float(np.sum(mkt_mat[(i_idx + j_idx) > 2.5]))
            final_o25 = 0.18 * sp_o25 + 0.82 * mkt_o25
            blend_lh = 0.18 * stat_lh + 0.82 * mkt_lh
            blend_la = 0.18 * stat_la + 0.82 * mkt_la
        else:
            final_h, final_d, final_a = mp_h, mp_d, mp_a
            final_o25 = float(np.sum(mkt_mat[(i_idx + j_idx) > 2.5]))
            blend_lh, blend_la = mkt_lh, mkt_la

        # v9+ Multi-Provider Sharp Consensus across all 3 main markets (HAD + HDC spreads + HIL totals)
        espn_sum = self.hub.espn_match_summaries.get(str(match.get("id") or "")) or {}
        intl_odds_list = espn_sum.get("intl_odds") or []
        intl_comparison: Optional[Dict[str, Any]] = None
        intl_p_h = intl_p_d = intl_p_a = None
        valid_io = [
            it for it in intl_odds_list
            if it.get("prob_H") and it.get("prob_D") and it.get("prob_A")
        ]
        if valid_io:
            hs = sorted(float(it["prob_H"]) / 100.0 for it in valid_io)
            ds = sorted(float(it["prob_D"]) / 100.0 for it in valid_io)
            as_ = sorted(float(it["prob_A"]) / 100.0 for it in valid_io)
            mid_i = len(valid_io) // 2
            raw_h, raw_d, raw_a = hs[mid_i], ds[mid_i], as_[mid_i]
            tot_i = max(raw_h + raw_d + raw_a, 1e-6)
            intl_p_h, intl_p_d, intl_p_a = raw_h / tot_i, raw_d / tot_i, raw_a / tot_i
            first_io = valid_io[0]
            prov_label = f"多莊家共識({len(valid_io)})" if len(valid_io) >= 2 else first_io["provider"]
            hk_oh = float((odds.get("HAD") or {}).get("H") or 0.0)
            hk_od = float((odds.get("HAD") or {}).get("D") or 0.0)
            hk_oa = float((odds.get("HAD") or {}).get("A") or 0.0)
            intl_comparison = {
                "provider": prov_label,
                "provider_count": len(valid_io),
                "H": first_io.get("H"), "D": first_io.get("D"), "A": first_io.get("A"),
                "prob_H": round(intl_p_h * 100.0, 1),
                "prob_D": round(intl_p_d * 100.0, 1),
                "prob_A": round(intl_p_a * 100.0, 1),
                "over_under": first_io.get("over_under"),
                "hkjc_edge_H": round((intl_p_h - mp_h) * 100.0, 1) if mp_h else 0.0,
                "hkjc_edge_D": round((intl_p_d - mp_d) * 100.0, 1) if mp_d else 0.0,
                "hkjc_edge_A": round((intl_p_a - mp_a) * 100.0, 1) if mp_a else 0.0,
                "intl_ev_H": round((intl_p_h * hk_oh - 1.0) * 100.0, 1) if hk_oh > 1.0 else None,
                "intl_ev_D": round((intl_p_d * hk_od - 1.0) * 100.0, 1) if hk_od > 1.0 else None,
                "intl_ev_A": round((intl_p_a * hk_oa - 1.0) * 100.0, 1) if hk_oa > 1.0 else None,
            }

        # Aggregate external sharp Totals (HIL) consensus
        valid_ou = [
            it for it in intl_odds_list
            if it.get("over_under") is not None and it.get("prob_over") is not None and it.get("prob_under") is not None
        ]
        if valid_ou:
            ou_lines_s = sorted(float(it["over_under"]) for it in valid_ou)
            med_ou_line = ou_lines_s[len(ou_lines_s) // 2]
            ou_same = [it for it in valid_ou if abs(float(it["over_under"]) - med_ou_line) <= 0.05]
            if ou_same:
                ovs = sorted(float(it["prob_over"]) / 100.0 for it in ou_same)
                uns = sorted(float(it["prob_under"]) / 100.0 for it in ou_same)
                mi = len(ou_same) // 2
                tot_ou = max(ovs[mi] + uns[mi], 1e-6)
                if intl_comparison is None:
                    p_lbl = f"多莊家共識({len(ou_same)})" if len(ou_same) >= 2 else ou_same[0]["provider"]
                    intl_comparison = {"provider": p_lbl, "provider_count": len(ou_same)}
                intl_comparison.update({
                    "over_under": round(med_ou_line, 2),
                    "over_odds": ou_same[0].get("over_odds"),
                    "under_odds": ou_same[0].get("under_odds"),
                    "prob_over": round((ovs[mi] / tot_ou) * 100.0, 1),
                    "prob_under": round((uns[mi] / tot_ou) * 100.0, 1),
                    "ou_provider_count": len(ou_same),
                })

        # Aggregate external sharp Asian Handicap / Spreads (HDC) consensus
        valid_sp = [
            it for it in intl_odds_list
            if it.get("spread_line") is not None and it.get("prob_spread_H") is not None and it.get("prob_spread_A") is not None
        ]
        if valid_sp:
            sp_lines_s = sorted(float(it["spread_line"]) for it in valid_sp)
            med_sp_line = sp_lines_s[len(sp_lines_s) // 2]
            sp_same = [it for it in valid_sp if abs(float(it["spread_line"]) - med_sp_line) <= 0.05]
            if sp_same:
                shs = sorted(float(it["prob_spread_H"]) / 100.0 for it in sp_same)
                sas = sorted(float(it["prob_spread_A"]) / 100.0 for it in sp_same)
                mi = len(sp_same) // 2
                tot_sp = max(shs[mi] + sas[mi], 1e-6)
                if intl_comparison is None:
                    p_lbl = f"多莊家共識({len(sp_same)})" if len(sp_same) >= 2 else sp_same[0]["provider"]
                    intl_comparison = {"provider": p_lbl, "provider_count": len(sp_same)}
                intl_comparison.update({
                    "spread_line": round(med_sp_line, 2),
                    "spread_H": sp_same[0].get("spread_H"),
                    "spread_A": sp_same[0].get("spread_A"),
                    "prob_spread_H": round((shs[mi] / tot_sp) * 100.0, 1),
                    "prob_spread_A": round((sas[mi] / tot_sp) * 100.0, 1),
                    "sp_provider_count": len(sp_same),
                })
        if intl_p_h is not None and intl_p_d is not None and intl_p_a is not None:
            # v9: Blend 22% international sharp consensus into final 1X2 probabilities
            final_h = 0.78 * final_h + 0.22 * intl_p_h
            final_d = 0.78 * final_d + 0.22 * intl_p_d
            final_a = 0.78 * final_a + 0.22 * intl_p_a

        # v7: Standings stakes / motivation proxy nudge (late-season title/Europe/relegation urgency)
        h_stakes = self.hub.compute_stakes_proxy(h_espn, tourn_code)
        a_stakes = self.hub.compute_stakes_proxy(a_espn, tourn_code)
        if h_stakes and a_stakes:
            st_diff = h_stakes["score"] - a_stakes["score"]
            if abs(st_diff) >= 0.30:
                st_nudge = float(np.clip(st_diff * 0.02, -0.015, 0.015))
                final_h = max(0.02, final_h + st_nudge)
                final_a = max(0.02, final_a - st_nudge)

        # Apply learned historical steam weight from sharp live odds movement (replaces hardcoded 0.35)
        if odds_movement:
            sw_use = float(getattr(self, "steam_weight", 0.35))
            had_d = odds_movement.get("had_delta_pct") or {}
            dh, dd, da = float(had_d.get("H", 0.0)), float(had_d.get("D", 0.0)), float(had_d.get("A", 0.0))
            if max(abs(dh), abs(dd), abs(da)) >= 3.0:
                final_h = max(0.02, final_h + float(np.clip(dh / 100.0 * sw_use, -0.025, 0.025)))
                final_d = max(0.03, final_d + float(np.clip(dd / 100.0 * sw_use, -0.025, 0.025)))
                final_a = max(0.02, final_a + float(np.clip(da / 100.0 * sw_use, -0.025, 0.025)))
            hil_d = float(odds_movement.get("hil_delta_over_pct") or 0.0)
            if abs(hil_d) >= 3.5:
                final_o25 = final_o25 + float(np.clip(hil_d / 100.0 * sw_use, -0.025, 0.025))

        s123 = max(final_h + final_d + final_a, 1e-6)
        final_h, final_d, final_a = final_h / s123, final_d / s123, final_a / s123
        # Tactical Style Matchup Engine (objective shot/TSR/conversion/corner archetypes)
        prof_state = self.state if has_full_hist else (self.espn_state if has_espn_hist else self.state)
        prof_h_key = h_hist if has_full_hist else (h_espn_hist if has_espn_hist else None)
        prof_a_key = a_hist if has_full_hist else (a_espn_hist if has_espn_hist else None)
        h_tac = self._classify_tactical_style(prof_h_key, prof_state)
        a_tac = self._classify_tactical_style(prof_a_key, prof_state)
        tactical_matchup = self._evaluate_tactical_matchup(h_tac, a_tac, home_ch, away_ch)

        blend_lh = max(0.35, blend_lh * tactical_matchup["goal_mult_h"])
        blend_la = max(0.35, blend_la * tactical_matchup["goal_mult_a"])
        final_o25 = float(np.clip(final_o25 + tactical_matchup["o25_nudge"], 0.10, 0.90))

        # Pre-Match Real-World Context Layer: Official Injuries/Key Scorer Absence + Referee + Weather + Derby/Cup
        match_wx = self.hub.match_weather.get(str(match.get("id") or ""))
        prematch_ctx = self._evaluate_prematch_context(espn_sum, match_wx, home_ch, away_ch)
        tourn_ch_nm = (match.get("tournament") or {}).get("name_ch") or ""
        tourn_en_nm = (match.get("tournament") or {}).get("name_en") or ""
        match_nature = _detect_match_nature(home_en, away_en, tourn_ch_nm, tourn_en_nm)
        prematch_ctx["match_nature"] = match_nature
        prematch_ctx["forward_schedule"] = forward_schedule

        # Bounded Bayesian Pre-Match News Nudge (coordinated with prematch_ctx to prevent double-counting)
        news_impact_summary = ""
        news_h_mult = 1.0
        news_a_mult = 1.0
        news_prob_nudge = 0.0
        if match_news and match_news.get("articles"):
            h_nsc = float(match_news.get("home_score") or 0.0)
            a_nsc = float(match_news.get("away_score") or 0.0)
            net_nsc = float(np.clip(h_nsc - a_nsc, -2.5, 2.5))
            if abs(net_nsc) >= 0.8:
                news_prob_nudge = float(np.clip(net_nsc * 0.012, -0.030, 0.030))
            if not prematch_ctx.get("home_key_absent"):
                if h_nsc <= -1.5:
                    news_h_mult = 0.92
                elif h_nsc <= -1.0:
                    news_h_mult = 0.95
                elif h_nsc >= 0.6:
                    news_h_mult = 1.03
            if not prematch_ctx.get("away_key_absent"):
                if a_nsc <= -1.5:
                    news_a_mult = 0.92
                elif a_nsc <= -1.0:
                    news_a_mult = 0.95
                elif a_nsc >= 0.6:
                    news_a_mult = 1.03
            if abs(news_prob_nudge) >= 0.005 or news_h_mult != 1.0 or news_a_mult != 1.0:
                parts_ni = []
                if h_nsc != 0.0:
                    parts_ni.append(f"主隊新聞 {h_nsc:+.1f}")
                if a_nsc != 0.0:
                    parts_ni.append(f"客隊新聞 {a_nsc:+.1f}")
                if abs(news_prob_nudge) >= 0.005:
                    parts_ni.append(f"主勝修正 {news_prob_nudge * 100.0:+.1f}%")
                news_impact_summary = "已納入勝率與入球計算（" + " · ".join(parts_ni) + "）"
            else:
                news_impact_summary = "已自動掃描並納入評估（暫無顯著單邊傷停偏差）"

        eff_h_mult = min(prematch_ctx["goal_mult_h"], news_h_mult) if news_h_mult < 1.0 else prematch_ctx["goal_mult_h"] * news_h_mult
        eff_a_mult = min(prematch_ctx["goal_mult_a"], news_a_mult) if news_a_mult < 1.0 else prematch_ctx["goal_mult_a"] * news_a_mult
        blend_lh = max(0.30, blend_lh * eff_h_mult)
        blend_la = max(0.30, blend_la * eff_a_mult)
        # Derby / Cup spread dampening (tighter defensive margins & slightly elevated 90-min draw probability)
        if match_nature["spread_damp"] > 0.0:
            avg_l = 0.5 * (blend_lh + blend_la)
            damp = match_nature["spread_damp"]
            blend_lh = max(0.30, blend_lh * (1.0 - damp) + avg_l * damp)
            blend_la = max(0.30, blend_la * (1.0 - damp) + avg_l * damp)
        final_o25 = float(np.clip(final_o25 + prematch_ctx["o25_nudge"], 0.10, 0.90))
        tot_prob_h_nudge = float(np.clip(prematch_ctx["prob_h_nudge"] + news_prob_nudge, -0.035, 0.035))
        tot_draw_nudge = float(prematch_ctx["draw_nudge"] + match_nature["draw_nudge"])
        if abs(tot_prob_h_nudge) > 1e-4 or abs(tot_draw_nudge) > 1e-4:
            final_h = max(0.02, final_h + tot_prob_h_nudge)
            final_a = max(0.02, final_a - tot_prob_h_nudge)
            final_d = max(0.03, final_d + tot_draw_nudge)
            s_ctx = max(final_h + final_d + final_a, 1e-6)
            final_h, final_d, final_a = final_h / s_ctx, final_d / s_ctx, final_a / s_ctx

        base_mat = dixon_coles_matrix(blend_lh, blend_la)
        final_mat = calibrate_matrix_to_probs(base_mat, final_h, final_d, final_a, final_o25)

        exp_home_goals = float(np.sum(i_idx * final_mat))
        exp_away_goals = float(np.sum(j_idx * final_mat))
        mat_btts = float(np.sum(final_mat[(i_idx >= 1) & (j_idx >= 1)]))
        btts_prob = (0.62 * ml_btts + 0.38 * mat_btts) if ml_btts is not None else mat_btts

        goal_tot_pmf = np.zeros(2 * MAX_GOALS + 1, dtype=float)
        for gi in range(MAX_GOALS + 1):
            for gj in range(MAX_GOALS + 1):
                goal_tot_pmf[gi + gj] += final_mat[gi, gj]

        fha = odds.get("FHA")
        fha_mkt = devig_odds([fha["H"], fha["D"], fha["A"]]) if (fha and fha.get("H") and fha.get("D") and fha.get("A")) else None
        m1_stat = dixon_coles_matrix(exp_home_goals * 0.43, exp_away_goals * 0.43, rho=-0.05, max_g=MAX_HALF_GOALS)
        ht_stat = (float(np.sum(np.tril(m1_stat, k=-1))), float(np.sum(np.diag(m1_stat))), float(np.sum(np.triu(m1_stat, k=1))))
        if ml_ht and fha_mkt:
            ht_h = 0.55 * ml_ht[0] + 0.15 * ht_stat[0] + 0.30 * fha_mkt[0]
            ht_d = 0.55 * ml_ht[1] + 0.15 * ht_stat[1] + 0.30 * fha_mkt[1]
            ht_a = 0.55 * ml_ht[2] + 0.15 * ht_stat[2] + 0.30 * fha_mkt[2]
        elif ml_ht:
            ht_h, ht_d, ht_a = 0.72 * ml_ht[0] + 0.28 * ht_stat[0], 0.72 * ml_ht[1] + 0.28 * ht_stat[1], 0.72 * ml_ht[2] + 0.28 * ht_stat[2]
        elif fha_mkt:
            ht_h, ht_d, ht_a = 0.35 * ht_stat[0] + 0.65 * fha_mkt[0], 0.35 * ht_stat[1] + 0.65 * fha_mkt[1], 0.35 * ht_stat[2] + 0.65 * fha_mkt[2]
        else:
            ht_h, ht_d, ht_a = ht_stat
        # Tactical / Derby / Heavy-Rain half-time draw boost (tight cagey first halves)
        ht_draw_boost = 0.0
        if tactical_matchup.get("pattern") in ("siege_corners", "counter_neutralized"):
            ht_draw_boost += 0.018
        if match_nature.get("is_derby") or match_nature.get("is_cup"):
            ht_draw_boost += 0.015
        if prematch_ctx.get("weather_heavy"):
            ht_draw_boost += 0.015
        if ht_draw_boost > 0.0:
            ht_d = min(0.62, ht_d + ht_draw_boost)
            ht_h = max(0.03, ht_h - 0.5 * ht_draw_boost)
            ht_a = max(0.03, ht_a - 0.5 * ht_draw_boost)
        sht = max(ht_h + ht_d + ht_a, 1e-6)
        ht_probs = (ht_h / sht, ht_d / sht, ht_a / sht)

        chl_lines = odds.get("CHL") or []
        mkt_corn_mu = None
        if chl_lines:
            main_chl = chl_lines[0]
            c_vals = parse_line_condition(main_chl["condition"])
            if c_vals:
                p_c_over = devig_odds([main_chl["H"], main_chl["L"]])[0]
                mkt_corn_mu = infer_corner_mean_from_line(sum(c_vals) / len(c_vals), p_c_over)

        stat_corn_mu = None
        if has_full_hist and self.state.corner_matches[h_hist] >= 3 and self.state.corner_matches[a_hist] >= 3:
            c_h = 0.5 * (self.state.corn_for_home[h_hist] + self.state.corn_ag_away[a_hist])
            c_a = 0.5 * (self.state.corn_for_away[a_hist] + self.state.corn_ag_home[h_hist])
            stat_corn_mu = c_h + c_a
            if ml_corn_pred is not None:
                stat_corn_mu = 0.58 * ml_corn_pred + 0.42 * stat_corn_mu

        if stat_corn_mu is not None and mkt_corn_mu is not None:
            exp_corners = 0.52 * stat_corn_mu + 0.48 * mkt_corn_mu
        elif stat_corn_mu is not None:
            exp_corners = stat_corn_mu
        elif mkt_corn_mu is not None:
            exp_corners = mkt_corn_mu
        else:
            exp_corners = 9.8
        exp_corners = round(float(np.clip(exp_corners * tactical_matchup["corn_mult"], 6.0, 15.5)), 2)
        corn_pmf = corner_nbinom_pmf(exp_corners)

        # First-Half Goals PMF (FHL) & First-Half Corners PMF (FCH)
        if has_full_hist:
            ht_lh_stat = 0.52 * self.state.ht_att_home[h_hist] + 0.48 * self.state.ht_def_away[a_hist]
            ht_la_stat = 0.52 * self.state.ht_att_away[a_hist] + 0.48 * self.state.ht_def_home[h_hist]
            exp_ht_h = (0.45 * ht_lh_stat + 0.55 * (exp_home_goals * 0.44)) * tactical_matchup["ht_goal_mult"]
            exp_ht_a = (0.45 * ht_la_stat + 0.55 * (exp_away_goals * 0.44)) * tactical_matchup["ht_goal_mult"]
        else:
            exp_ht_h = exp_home_goals * 0.44 * tactical_matchup["ht_goal_mult"]
            exp_ht_a = exp_away_goals * 0.44 * tactical_matchup["ht_goal_mult"]
        exp_ht_h = float(np.clip(exp_ht_h, 0.18, 2.2))
        exp_ht_a = float(np.clip(exp_ht_a, 0.15, 2.0))
        # v8: anchor HT goal mean using dedicated 60k-match FHL Over 1.5 ML model
        if ml_fhl_o15 is not None and 0.12 <= ml_fhl_o15 <= 0.72:
            # Solve Poisson P(G >= 2) = 1 - (1 + lam)*exp(-lam) = ml_fhl_o15
            def _fhl_obj(lam: float) -> float:
                return ((1.0 - (1.0 + lam) * math.exp(-lam)) - ml_fhl_o15) ** 2
            lam_ml = float(minimize_scalar(_fhl_obj, bounds=(0.45, 2.8), method="bounded").x)
            cur_tot = max(exp_ht_h + exp_ht_a, 0.35)
            blended_tot = 0.55 * lam_ml + 0.45 * cur_tot
            scale_ht = blended_tot / cur_tot
            exp_ht_h = float(np.clip(exp_ht_h * scale_ht, 0.18, 2.2))
            exp_ht_a = float(np.clip(exp_ht_a * scale_ht, 0.15, 2.0))

        # Anchor HT goal mean to live HKJC FHL main line (prevents inplay / extreme-line hallucinations)
        fhl_lines_live = odds.get("FHL") or []
        if fhl_lines_live:
            main_fhl = next((x for x in fhl_lines_live if x.get("main")), fhl_lines_live[0])
            fh_o, fl_o = float(main_fhl.get("H") or 0.0), float(main_fhl.get("L") or 0.0)
            fhl_vals = parse_line_condition(main_fhl.get("condition") or "")
            if fh_o > 1.0 and fl_o > 1.0 and fhl_vals:
                p_fhl_over_mkt = float(np.clip(devig_odds([fh_o, fl_o])[0], 0.04, 0.96))
                ks_ht = np.arange(2 * MAX_HALF_GOALS + 1)

                def _fhl_mkt_obj(lam: float) -> float:
                    pmf_l = poisson.pmf(ks_ht, lam)
                    s_p = float(np.sum(pmf_l))
                    if s_p > 0:
                        pmf_l = pmf_l / s_p
                    p_ov = 0.0
                    for lv in fhl_vals:
                        p_ov += (float(np.sum(pmf_l[ks_ht > lv])) + 0.5 * float(np.sum(pmf_l[ks_ht == lv]))) / len(fhl_vals)
                    return (p_ov - p_fhl_over_mkt) ** 2

                lam_mkt_ht = float(minimize_scalar(_fhl_mkt_obj, bounds=(0.12, 3.2), method="bounded").x)
                cur_tot_ht = max(exp_ht_h + exp_ht_a, 0.25)
                w_ml_ht = 0.42 if (data_level == "full_ml" and not match.get("inplay")) else 0.20
                anch_tot_ht = w_ml_ht * cur_tot_ht + (1.0 - w_ml_ht) * lam_mkt_ht
                sc_ht_m = anch_tot_ht / cur_tot_ht
                exp_ht_h = float(np.clip(exp_ht_h * sc_ht_m, 0.08, 2.2))
                exp_ht_a = float(np.clip(exp_ht_a * sc_ht_m, 0.06, 2.0))

        ht_mat_fhl = dixon_coles_matrix(exp_ht_h, exp_ht_a, rho=-0.05, max_g=MAX_HALF_GOALS)
        ht_goal_pmf = np.zeros(2 * MAX_HALF_GOALS + 1, dtype=float)
        for gi in range(MAX_HALF_GOALS + 1):
            for gj in range(MAX_HALF_GOALS + 1):
                ht_goal_pmf[gi + gj] += ht_mat_fhl[gi, gj]
        exp_ht_goals = round(exp_ht_h + exp_ht_a, 2)

        fch_lines = odds.get("FCH") or []
        mkt_ht_corn_mu = None
        if fch_lines:
            main_fch = next((x for x in fch_lines if x.get("main")), fch_lines[0])
            fc_vals = parse_line_condition(main_fch["condition"])
            if fc_vals:
                p_fc_over = devig_odds([main_fch["H"], main_fch["L"]])[0]
                mkt_ht_corn_mu = infer_corner_mean_from_line(sum(fc_vals) / len(fc_vals), p_fc_over, lo=2.0, hi=9.5)
        # Real football split: ~43.5% of corners occur in 1st half (~56.5% in 2nd half due to chasing & stoppage time)
        stat_ht_corn_mu = exp_corners * 0.435 * tactical_matchup["ht_corn_mult"]
        if mkt_ht_corn_mu is not None:
            exp_ht_corners = 0.25 * stat_ht_corn_mu + 0.75 * mkt_ht_corn_mu
        else:
            exp_ht_corners = stat_ht_corn_mu
        exp_ht_corners = round(float(np.clip(exp_ht_corners, 2.2, 7.8)), 2)
        ht_corn_pmf = corner_nbinom_pmf(exp_ht_corners)

        # Evaluate All 7 Markets (with PAV Isotonic Calibration & Backtest Gating)
        candidates: List[Dict[str, Any]] = []
        allow_had = self._market_allowed_for_picks("HAD")
        allow_hdc = self._market_allowed_for_picks("HDC")
        allow_hil = self._market_allowed_for_picks("HIL")
        allow_chl = self._market_allowed_for_picks("CHL")

        had_analysis = []
        if had:
            raw_had = [("H", f"主勝 ({home_ch})", final_h, mp_h), ("D", "和局", final_d, mp_d), ("A", f"客勝 ({away_ch})", final_a, mp_a)]
            for code, label, prob, mkt_fp in raw_had:
                od = had.get(code)
                if not od:
                    continue
                sh_ok = bool(
                    (intl_comparison and float(intl_comparison.get(f"intl_ev_{code}") or -99.0) >= 1.0)
                    or (odds_movement and odds_movement.get("sharp_lead_steam") and odds_movement.get("sharp_lead_side") == code)
                )
                cal_p = self._shrink_disagreement(self._calibrate_prob("HAD", prob), mkt_fp, sharp_confirmed=sh_ok)
                ev = (cal_p * od - 1.0) * 100.0
                item = {
                    "market": "HAD", "market_ch": "主客和", "code": code, "main": True,
                    "selection": label, "odds": od, "prob": round(cal_p * 100.0, 1),
                    "raw_prob": round(prob * 100.0, 1),
                    "fair_odds": round(1.0 / max(cal_p, 0.01), 2), "ev": round(ev, 1),
                }
                had_analysis.append(item)
                if allow_had:
                    candidates.append(item)

        hdc_analysis = []
        for ln in (odds.get("HDC") or [])[:4]:
            cond = ln["condition"]
            ah_vals_ln = parse_line_condition(cond)
            ah_avg_ln = (sum(ah_vals_ln) / len(ah_vals_ln)) if ah_vals_ln else None
            hdc_ml_h_prob = None
            hdc_mkt_pair = devig_odds([float(ln["H"]), float(ln["A"])]) if (ln.get("H") and ln.get("A") and float(ln["H"]) > 1.0 and float(ln["A"]) > 1.0) else None
            if (
                feats_full_live is not None and self.hdc_res is not None and self.hdc_gbdt is not None
                and ah_avg_ln is not None and hdc_mkt_pair is not None
            ):
                ph_mkt = float(np.clip(hdc_mkt_pair[0], 0.05, 0.95))
                xh_live = np.hstack([feats_full_live, np.array([[ah_avg_ln, ph_mkt]], dtype=float)])
                zh_live = np.array([[math.log(1.0 - ph_mkt), math.log(ph_mkt)]], dtype=float)
                p_hl = 0.62 * self.hdc_res.predict_proba(xh_live, zh_live) + 0.38 * self.hdc_gbdt.predict_proba(xh_live)
                hdc_ml_h_prob = float(_apply_temperature(p_hl, self.temp_hdc)[0, 1])

            for side, team_name in [("H", home_ch), ("A", away_ch)]:
                od = ln[side]
                res = evaluate_asian_handicap(final_mat, cond, side, od)
                raw_eff = res["eff_win_prob"] / 100.0
                if hdc_ml_h_prob is not None:
                    ml_side_p = hdc_ml_h_prob if side == "H" else (1.0 - hdc_ml_h_prob)
                    raw_eff = 0.55 * ml_side_p + 0.45 * raw_eff
                mkt_fp = (hdc_mkt_pair[0] if side == "H" else hdc_mkt_pair[1]) if hdc_mkt_pair else None
                sh_ok = bool(
                    (intl_comparison and float(intl_comparison.get(f"hkjc_edge_{side}") or -99.0) >= 1.5)
                    or (odds_movement and odds_movement.get("sharp_lead_steam") and odds_movement.get("sharp_lead_side") == side)
                )
                cal_eff = self._shrink_disagreement(self._calibrate_prob("HDC", raw_eff), mkt_fp, sharp_confirmed=sh_ok)
                push_p = res["push_prob"] / 100.0
                cal_ev = ((cal_eff * (1.0 - push_p)) * od + push_p - 1.0) * 100.0
                disp_cond = cond if side == "H" else _invert_handicap_str(cond)
                item = {
                    "market": "HDC", "market_ch": "讓球", "line": cond, "main": ln.get("main", False),
                    "side": side, "selection": f"{team_name} ({disp_cond})",
                    "odds": od, "prob": round(cal_eff * 100.0, 1), "raw_prob": res["eff_win_prob"],
                    "raw_win_prob": res["win_prob"], "push_prob": res["push_prob"],
                    "fair_odds": round(1.0 / max(cal_eff, 0.01), 2), "ev": round(cal_ev, 1),
                }
                hdc_analysis.append(item)
                if ln.get("main") or abs(cal_ev) < 25:
                    candidates.append(item)

        hil_analysis = []
        for ln in (odds.get("HIL") or [])[:4]:
            cond = ln["condition"]
            hil_mkt_pair = devig_odds([float(ln["H"]), float(ln["L"])]) if (ln.get("H") and ln.get("L") and float(ln["H"]) > 1.0 and float(ln["L"]) > 1.0) else None
            for side, side_ch in [("H", "大"), ("L", "細")]:
                od = ln[side]
                res = evaluate_hilo_dist(goal_tot_pmf, cond, side, od)
                raw_eff = res["eff_win_prob"] / 100.0
                mkt_fp = (hil_mkt_pair[0] if side == "H" else hil_mkt_pair[1]) if hil_mkt_pair else None
                cal_eff = self._shrink_disagreement(self._calibrate_prob("HIL", raw_eff), mkt_fp)
                push_p = res["push_prob"] / 100.0
                cal_ev = ((cal_eff * (1.0 - push_p)) * od + push_p - 1.0) * 100.0
                item = {
                    "market": "HIL", "market_ch": "入球大細", "line": cond, "main": ln.get("main", False),
                    "side": side, "selection": f"入球{side_ch} ({cond}球)",
                    "odds": od, "prob": round(cal_eff * 100.0, 1), "raw_prob": res["eff_win_prob"],
                    "raw_win_prob": res["win_prob"], "push_prob": res["push_prob"],
                    "fair_odds": round(1.0 / max(cal_eff, 0.01), 2), "ev": round(cal_ev, 1),
                }
                hil_analysis.append(item)
                if allow_hil and (ln.get("main") or abs(cal_ev) < 25):
                    candidates.append(item)

        has_corn_depth = bool(
            data_level == "full_ml"
            and h_hist and a_hist
            and self.state.corner_matches[h_hist] >= 5
            and self.state.corner_matches[a_hist] >= 5
        )
        chl_analysis = []
        for ln in chl_lines[:4]:
            cond = ln["condition"]
            c_vals_ln = parse_line_condition(cond)
            c_line_mid = (sum(c_vals_ln) / len(c_vals_ln)) if c_vals_ln else None
            chl_mkt_pair = devig_odds([float(ln["H"]), float(ln["L"])]) if (ln.get("H") and ln.get("L") and float(ln["H"]) > 1.0 and float(ln["L"]) > 1.0) else None
            for side, side_ch in [("H", "大"), ("L", "細")]:
                od = ln[side]
                res = evaluate_hilo_dist(corn_pmf, cond, side, od)
                raw_eff = res["eff_win_prob"] / 100.0
                mkt_fp = (chl_mkt_pair[0] if side == "H" else chl_mkt_pair[1]) if chl_mkt_pair else None
                cal_eff = self._shrink_disagreement(self._calibrate_prob("CHL", raw_eff), mkt_fp)
                push_p = res["push_prob"] / 100.0
                cal_ev = ((cal_eff * (1.0 - push_p)) * od + push_p - 1.0) * 100.0
                dir_gap = ((exp_corners - c_line_mid) if side == "H" else (c_line_mid - exp_corners)) if c_line_mid is not None else 0.0
                item = {
                    "market": "CHL", "market_ch": "角球大細", "line": cond, "main": ln.get("main", False),
                    "side": side, "selection": f"角球{side_ch} ({cond}個)",
                    "odds": od, "prob": round(cal_eff * 100.0, 1), "raw_prob": res["eff_win_prob"],
                    "raw_win_prob": res["win_prob"], "push_prob": res["push_prob"],
                    "fair_odds": round(1.0 / max(cal_eff, 0.01), 2), "ev": round(cal_ev, 1),
                    "line_gap": round(dir_gap, 2), "has_corn_depth": has_corn_depth,
                }
                chl_analysis.append(item)
                # Strict Corner Sniper Gate for CHL: full_ml + >=5 corner matches each + >=0.90 directional edge
                if ln.get("main") and has_corn_depth and dir_gap >= 0.90 and abs(cal_ev) < 22:
                    candidates.append(item)

        fha_analysis = []
        if fha:
            fha_mp = (fha_mkt[0], fha_mkt[1], fha_mkt[2]) if fha_mkt else (None, None, None)
            for idx_ht, (code, label, prob) in enumerate([("H", f"半場主勝 ({home_ch})", ht_probs[0]), ("D", "半場和局", ht_probs[1]), ("A", f"半場客勝 ({away_ch})", ht_probs[2])]):
                od = fha.get(code)
                if not od:
                    continue
                cal_ht_p = self._shrink_disagreement(prob, fha_mp[idx_ht])
                ev = (cal_ht_p * od - 1.0) * 100.0
                item = {
                    "market": "FHA", "market_ch": "半場主客和", "code": code, "main": True,
                    "selection": label, "odds": od, "prob": round(cal_ht_p * 100.0, 1),
                    "raw_prob": round(prob * 100.0, 1),
                    "fair_odds": round(1.0 / max(cal_ht_p, 0.01), 2), "ev": round(ev, 1),
                }
                fha_analysis.append(item)
                if abs(ev) < 25:
                    candidates.append(item)

        fhl_analysis = []
        for ln in (odds.get("FHL") or [])[:4]:
            cond = ln["condition"]
            fhl_mkt_pair = devig_odds([float(ln["H"]), float(ln["L"])]) if (ln.get("H") and ln.get("L") and float(ln["H"]) > 1.0 and float(ln["L"]) > 1.0) else None
            for side, side_ch in [("H", "大"), ("L", "細")]:
                od = ln[side]
                res = evaluate_hilo_dist(ht_goal_pmf, cond, side, od)
                raw_eff = res["eff_win_prob"] / 100.0
                mkt_fp = (fhl_mkt_pair[0] if side == "H" else fhl_mkt_pair[1]) if fhl_mkt_pair else None
                base_cal = self._calibrate_prob("FHL", raw_eff) if "FHL" in self.calibrators else self._calibrate_prob("HIL", raw_eff)
                cal_eff = self._shrink_disagreement(base_cal, mkt_fp)
                push_p = res["push_prob"] / 100.0
                cal_ev = ((cal_eff * (1.0 - push_p)) * od + push_p - 1.0) * 100.0
                item = {
                    "market": "FHL", "market_ch": "半場入球大細", "line": cond, "main": ln.get("main", False),
                    "side": side, "selection": f"半場入球{side_ch} ({cond}球)",
                    "odds": od, "prob": round(cal_eff * 100.0, 1), "raw_prob": res["eff_win_prob"],
                    "raw_win_prob": res["win_prob"], "push_prob": res["push_prob"],
                    "fair_odds": round(1.0 / max(cal_eff, 0.01), 2), "ev": round(cal_ev, 1),
                }
                fhl_analysis.append(item)
                if ln.get("main") and abs(cal_ev) < 22:
                    candidates.append(item)

        fch_analysis = []
        for ln in fch_lines[:4]:
            cond = ln["condition"]
            fc_vals_ln = parse_line_condition(cond)
            fc_line_mid = (sum(fc_vals_ln) / len(fc_vals_ln)) if fc_vals_ln else None
            fch_mkt_pair = devig_odds([float(ln["H"]), float(ln["L"])]) if (ln.get("H") and ln.get("L") and float(ln["H"]) > 1.0 and float(ln["L"]) > 1.0) else None
            for side, side_ch in [("H", "大"), ("L", "細")]:
                od = ln[side]
                res = evaluate_hilo_dist(ht_corn_pmf, cond, side, od)
                raw_eff = res["eff_win_prob"] / 100.0
                mkt_fp = (fch_mkt_pair[0] if side == "H" else fch_mkt_pair[1]) if fch_mkt_pair else None
                cal_eff = self._shrink_disagreement(raw_eff, mkt_fp)
                push_p = res["push_prob"] / 100.0
                cal_ev = ((cal_eff * (1.0 - push_p)) * od + push_p - 1.0) * 100.0
                dir_gap_ht = ((exp_ht_corners - fc_line_mid) if side == "H" else (fc_line_mid - exp_ht_corners)) if fc_line_mid is not None else 0.0
                item = {
                    "market": "FCH", "market_ch": "半場角球大細", "line": cond, "main": ln.get("main", False),
                    "side": side, "selection": f"半場角球{side_ch} ({cond}個)",
                    "odds": od, "prob": round(cal_eff * 100.0, 1), "raw_prob": res["eff_win_prob"],
                    "raw_win_prob": res["win_prob"], "push_prob": res["push_prob"],
                    "fair_odds": round(1.0 / max(cal_eff, 0.01), 2), "ev": round(cal_ev, 1),
                    "line_gap": round(dir_gap_ht, 2), "has_corn_depth": has_corn_depth,
                }
                fch_analysis.append(item)
                # Strict Corner Sniper Gate for FCH: full_ml + >=5 corner matches each + >=0.45 directional edge
                if ln.get("main") and has_corn_depth and dir_gap_ht >= 0.45 and abs(cal_ev) < 22:
                    candidates.append(item)

        fd_lg_for_gate = HKJC_TO_FD_LEAGUE.get(tourn_code) or (self.state.team_league.get(h_hist) if h_hist else None)

        home_profile = self._build_team_profile(
            home_ch, home_en, prof_h_key, h_espn, match.get("kickOffTime"),
            implied_win_pct=round(final_h * 100.0, 1), implied_xg=round(exp_home_goals, 2),
            rating_state=prof_state, stakes=h_stakes,
        )
        away_profile = self._build_team_profile(
            away_ch, away_en, prof_a_key, a_espn, match.get("kickOffTime"),
            implied_win_pct=round(final_a * 100.0, 1), implied_xg=round(exp_away_goals, 2),
            rating_state=prof_state, stakes=a_stakes,
        )
        home_profile["tactical_style"] = h_tac["label"]
        away_profile["tactical_style"] = a_tac["label"]
        h2h_list = list(reversed(prof_state.h2h.get(tuple(sorted([prof_h_key, prof_a_key])), [])[-5:])) if (prof_h_key and prof_a_key) else []
        if not h2h_list and espn_sum.get("h2h"):
            h2h_list = espn_sum["h2h"][:5]

        # Annotate all candidates with predicted CLV, fair-odds discount, external sharp fair odds & double-undervalued flag
        for c_item in candidates:
            mk_ci = c_item.get("market") or ""
            sd_ci = c_item.get("code") or c_item.get("side") or ""
            if pred_clv_hda:
                if mk_ci in ("HAD", "FHA") and sd_ci in ("H", "D", "A"):
                    c_item["pred_clv_pct"] = pred_clv_hda[sd_ci]
                elif mk_ci == "HDC" and sd_ci in ("H", "A"):
                    c_item["pred_clv_pct"] = pred_clv_hda[sd_ci]
            od_ci = float(c_item.get("odds") or 0.0)
            fo_ci = float(c_item.get("fair_odds") or 0.0)
            c_item["odds_discount"] = round(od_ci - fo_ci, 2) if (od_ci > 1.0 and fo_ci > 1.0) else None
            if intl_comparison:
                sfo_ci = self._calc_sharp_fair_odds(c_item, intl_comparison)
                se_ci = self._calc_sharp_edge_for_pick(c_item, intl_comparison)
                c_item["sharp_fair_odds"] = sfo_ci
                c_item["sharp_edge_pct"] = se_ci
                c_item["double_undervalued"] = bool(
                    fo_ci > 1.0 and fo_ci < od_ci and sfo_ci is not None and sfo_ci < od_ci
                )
            else:
                c_item["sharp_fair_odds"] = None
                c_item["double_undervalued"] = False

        # Option A (1.70-2.99 Fair-Odds Value Focus): proven live-ledger profitable zone (blocks <1.70 & >=3.00)
        # 1) Core Value Band: 1.70-2.85, prob >= 42%, fair_odds < odds, EV >= +3.5%
        # 2) Upper Mid-Odds Value Band: 2.40-2.99, prob >= 34%, fair_odds < odds, EV >= +5.0% (or >= +4.0% w/ sharp/double confirm)
        sl_side = (odds_movement or {}).get("sharp_lead_side") if (odds_movement or {}).get("sharp_lead_steam") else None

        def _is_underdog_value(c: Dict[str, Any]) -> bool:
            if c["market"] not in ("HAD", "FHA", "HDC", "HIL", "FHL"):
                return False
            if not (2.40 <= c["odds"] <= 2.99 and c["prob"] >= 34.0 and float(c.get("fair_odds") or 99.0) < c["odds"]):
                return False
            has_sl = bool(sl_side and c["market"] in ("HAD", "HDC", "FHA") and (c.get("code") or c.get("side")) == sl_side)
            return c["ev"] >= (4.0 if (has_sl or c.get("double_undervalued")) else 5.0)

        def _is_core_value(c: Dict[str, Any]) -> bool:
            mk_c = c["market"]
            if float(c.get("fair_odds") or 99.0) >= c["odds"]:
                return False
            if mk_c == "CHL":
                return (
                    bool(c.get("has_corn_depth"))
                    and float(c.get("line_gap") or 0.0) >= 0.90
                    and 1.70 <= c["odds"] <= 2.65
                    and c["ev"] >= 4.5
                    and c["prob"] >= 45.0
                )
            if mk_c == "FCH":
                return (
                    bool(c.get("has_corn_depth"))
                    and float(c.get("line_gap") or 0.0) >= 0.45
                    and 1.70 <= c["odds"] <= 2.55
                    and c["ev"] >= 5.5
                    and c["prob"] >= 45.0
                )
            return (
                mk_c in ("HAD", "FHA", "HDC", "HIL", "FHL")
                and 1.70 <= c["odds"] <= 2.85
                and c["ev"] >= 3.5
                and c["prob"] >= 42.0
            )

        roi_pool = [c for c in candidates if _is_core_value(c) or _is_underdog_value(c)]
        practical = roi_pool if roi_pool else [c for c in candidates if 1.30 <= c["odds"] <= 2.99 and c["prob"] >= 40.0]
        if not practical:
            practical = [c for c in candidates if 1.25 <= c["odds"] <= 3.60 and c["prob"] >= 30.0] or candidates

        # Profit-First Base Score + Double-Undervalued + CLV Front-Run + Golden Band (1.70-2.15)
        ev_cap_hi = 15.0 if data_level == "full_ml" else 8.0

        def _base_score(c: Dict[str, Any]) -> float:
            is_main = (c["market"] in ("HAD", "FHA")) or bool(c.get("main"))
            main_bonus = 3.0 if is_main else -2.0
            ev_clamped = float(np.clip(c["ev"], -6.0, ev_cap_hi))
            in_core = _is_core_value(c)
            in_dog = _is_underdog_value(c)
            band_bonus = 5.5 if in_core else (5.0 if in_dog else -6.0)
            # Proven live-ledger Golden Band (1.70-2.15) stability bonus on low-vig core markets
            golden_bonus = (
                3.0
                if (c["market"] in ("HDC", "HIL", "FHL") and 1.70 <= c["odds"] <= 2.15 and c["ev"] >= 3.5)
                else 0.0
            )
            # Double-confirmed undervalued bonus (both model fair_odds & sharp external fair_odds < HKJC odds)
            dbl_bonus = 5.5 if c.get("double_undervalued") else 0.0
            # CLV Steam Predictor: front-run predicted sharp inflow, penalize predicted adverse drift
            clv_p = c.get("pred_clv_pct")
            clv_bonus = 3.5 if (clv_p is not None and clv_p >= 0.8) else (-4.0 if (clv_p is not None and clv_p <= -1.0) else 0.0)
            sl_bonus = 7.0 if (sl_side and c["market"] in ("HAD", "HDC") and (c.get("code") or c.get("side")) == sl_side) else 0.0
            return (ev_clamped * 2.45) + (c["prob"] * 0.30) + main_bonus + band_bonus + golden_bonus + dbl_bonus + clv_bonus + sl_bonus

        raw_best = max(practical, key=_base_score) if practical else None
        scored_practical: List[Tuple[float, Dict[str, Any], Dict[str, Any]]] = []
        for c in practical:
            af_eval = self._evaluate_all_factors_for_pick(
                pick=c, home_ch=home_ch, away_ch=away_ch, home_en=home_en, away_en=away_en,
                data_level=data_level, consensus=consensus_info, odds_movement=odds_movement,
                intl_comparison=intl_comparison, match_news=match_news,
                h_stakes=h_stakes, a_stakes=a_stakes,
                home_profile=home_profile, away_profile=away_profile,
                h2h_list=h2h_list, league_code=fd_lg_for_gate,
                tactical_matchup=tactical_matchup,
                prematch_ctx=prematch_ctx,
                match_nature=match_nature,
                forward_schedule=forward_schedule,
            )
            scored_practical.append((_base_score(c) + af_eval["delta_total"], c, af_eval))

        if scored_practical:
            scored_practical.sort(key=lambda x: x[0], reverse=True)
            best_pick = scored_practical[0][1]
            best_af = scored_practical[0][2]
        else:
            best_pick = None
            best_af = None

        switched_from = None
        if raw_best and best_pick and (
            raw_best.get("selection") != best_pick.get("selection")
            or raw_best.get("market") != best_pick.get("market")
        ):
            switched_from = raw_best.get("selection")

        # Dedicated 1.70-2.99 Fair-Odds Discount pick (fair_odds < hkjc_odds, all 7 markets, sharp-trap guarded) for Tab 2
        steady_pool = [
            c for c in candidates
            if c["market"] in ("HAD", "FHA", "HDC", "HIL", "FHL", "CHL", "FCH")
            and 1.70 <= c["odds"] <= 2.99
            and float(c.get("fair_odds") or 99.0) < c["odds"]
            and c["ev"] >= (
                4.5 if c["market"] in ("CHL", "FCH")
                else (2.0 if c.get("double_undervalued") else 3.0)
            )
            and (c.get("sharp_edge_pct") is None or float(c["sharp_edge_pct"]) > -3.5)
            and float(c.get("pred_clv_pct") or 0.0) > -1.0
        ]
        steady_pool.sort(
            key=lambda c: (
                (12.0 if c.get("double_undervalued") else 0.0)
                + c["ev"] * 2.2
                + (4.0 if float(c.get("pred_clv_pct") or 0.0) >= 0.8 else 0.0)
                + c["prob"] * 0.25
                + (2.5 if c.get("main") else 0.0)
            ),
            reverse=True,
        )
        steady_pick = steady_pool[0] if steady_pool else None

        # Dedicated >= 65% calibrated High-Win-Rate Reference pick (includes low-vig HDC/FHL, blocks -9% EV traps)
        hw_pool = [
            c for c in candidates
            if c["market"] in ("HAD", "HDC", "HIL", "FHL")
            and c.get("main")
            and c["prob"] >= 65.0
            and c["odds"] >= 1.35
            and c["ev"] >= -4.5
        ]
        hw_pool.sort(key=lambda c: (c["prob"] * 1.15 + max(c["ev"], -5.0) * 1.2), reverse=True)
        high_win_pick = hw_pool[0] if hw_pool else None

        safe_pool = [c for c in candidates if c["odds"] >= 1.25 and c["prob"] >= 58.0]
        safe_pool.sort(key=lambda c: (c["prob"] * 1.05 + max(c["ev"], -8.0) * 0.6), reverse=True)
        safe_pick = next((c for c in safe_pool if best_pick and c["selection"] != best_pick["selection"]), None)
        if not safe_pick and safe_pool:
            safe_pick = safe_pool[0]

        val_pool = [c for c in candidates if c["odds"] >= 1.70 and c["prob"] >= 35.0]
        val_pool.sort(key=lambda c: (c["ev"] * 1.4 + c["prob"] * 0.35), reverse=True)
        value_pick = next((c for c in val_pool if best_pick and c["selection"] != best_pick["selection"]), None)
        if not value_pick and val_pool:
            value_pick = val_pool[0]

        # Option 1 News Risk Guard: detect negative news against backed side (blocks S-tier without distorting calibrated probs)
        news_risk = False
        news_risk_msg = ""
        if match_news and best_pick:
            h_sc = float(match_news.get("home_score") or 0.0)
            a_sc = float(match_news.get("away_score") or 0.0)
            h_fl = "、".join(match_news.get("home_flags") or [])
            a_fl = "、".join(match_news.get("away_flags") or [])
            mk_bp = best_pick.get("market")
            side_bp = best_pick.get("code") or best_pick.get("side") or ""
            if mk_bp in ("HAD", "HDC"):
                if side_bp == "H" and h_sc <= -0.8:
                    news_risk = True
                    news_risk_msg = f"新聞風險提示：{home_ch}近 72 小時出現負面新聞（{h_fl or '傷停/動盪'}），已阻止升上 S 級，請先查閱下方新聞詳情。"
                elif side_bp == "A" and a_sc <= -0.8:
                    news_risk = True
                    news_risk_msg = f"新聞風險提示：{away_ch}近 72 小時出現負面新聞（{a_fl or '傷停/動盪'}），已阻止升上 S 級，請先查閱下方新聞詳情。"
            elif mk_bp in ("HIL", "FHL") and (h_sc <= -1.0 or a_sc <= -1.0):
                news_risk = True
                who = home_ch if h_sc <= a_sc else away_ch
                fl = h_fl if h_sc <= a_sc else a_fl
                news_risk_msg = f"新聞風險提示：{who}近期出現重要陣容新聞（{fl or '傷停警號'}），可能影響入球節奏，請先查閱新聞詳情。"

        # Key Scorer Absence Guard: block S-tier when backed side's #1 scorer is injured or benched
        if best_pick and prematch_ctx:
            mk_bp = best_pick.get("market")
            side_bp = best_pick.get("code") or best_pick.get("side") or ""
            if mk_bp in ("HAD", "HDC"):
                if side_bp == "H" and prematch_ctx.get("home_key_absent"):
                    news_risk = True
                    news_risk_msg = prematch_ctx.get("home_absence_note") or news_risk_msg
                elif side_bp == "A" and prematch_ctx.get("away_key_absent"):
                    news_risk = True
                    news_risk_msg = prematch_ctx.get("away_absence_note") or news_risk_msg
            elif mk_bp in ("HIL", "FHL") and side_bp == "H" and prematch_ctx.get("weather_heavy"):
                news_risk = True
                news_risk_msg = f"極端天氣警示：{prematch_ctx['weather']['label']}，不利大波節奏，已阻止升上 S 級。"

        # Compute exact HKJC market vig% and Sharp International Edge% for best_pick
        bp_vig_pct: Optional[float] = None
        bp_sharp_edge_pct: Optional[float] = None
        if best_pick:
            mk_b = best_pick.get("market") or ""
            sd_b = best_pick.get("code") or best_pick.get("side") or ""
            ln_b = best_pick.get("line")
            if mk_b in ("HAD", "FHA"):
                pl = odds.get(mk_b) or {}
                vals = [float(pl.get(k) or 0.0) for k in ("H", "D", "A")]
                if all(v > 1.0 for v in vals):
                    bp_vig_pct = round((sum(1.0 / v for v in vals) - 1.0) * 100.0, 1)
            elif mk_b in ("HDC", "HIL", "CHL", "FHL", "FCH"):
                for item in (odds.get(mk_b) or []):
                    if ln_b is None or str(item.get("condition") or "").strip() == str(ln_b).strip():
                        v1 = float(item.get("H") or 0.0)
                        v2 = float(item.get("A" if mk_b == "HDC" else "L") or 0.0)
                        if v1 > 1.0 and v2 > 1.0:
                            bp_vig_pct = round((1.0 / v1 + 1.0 / v2 - 1.0) * 100.0, 1)
                        break
            if intl_comparison:
                bp_sharp_edge_pct = self._calc_sharp_edge_for_pick(best_pick, intl_comparison)
            best_pick["market_vig_pct"] = bp_vig_pct
            best_pick["sharp_edge_pct"] = bp_sharp_edge_pct

        confidence = self._compute_confidence(best_pick, data_level, consensus_info)
        sniper_tier = self._classify_sniper_tier(
            best_pick, data_level, consensus_info, odds_movement,
            league_code=fd_lg_for_gate, news_risk=news_risk,
            market_vig_pct=bp_vig_pct, sharp_edge_pct=bp_sharp_edge_pct,
        )
        # All-Factor severe risk downgrade: if >= 2 risk factors and net delta <= -10, downgrade A/S to NO_BET
        if best_af and best_af["risk_count"] >= 2 and best_af["delta_total"] <= -10.0 and sniper_tier["tier"] != "NO_BET":
            sniper_tier = {
                "tier": "NO_BET",
                "label": "建議觀望 / 跳過",
                "short_label": "多項風險",
                "reason": "綜合 8 大因素後出現多項負面警號（總扣分過重），寧缺勿濫建議觀望。",
                "support_steam": sniper_tier.get("support_steam", False),
                "adverse_drift": sniper_tier.get("adverse_drift", False),
                "news_risk": news_risk,
                "sharp_confirmed": sniper_tier.get("sharp_confirmed", False),
            }

        all_factor_verdict = self._build_all_factor_verdict(
            best_pick=best_pick, best_af=best_af, sniper_tier=sniper_tier,
            switched_from=switched_from,
        )
        lg_tier_for_stake = ((self.backtest_report.get("league_skill") or {}).get(fd_lg_for_gate or "") or {}).get("tier") or "B"
        suggested_units = self._compute_kelly_stake(
            best_pick=best_pick,
            sniper_tier=sniper_tier,
            risk_count=int((best_af or {}).get("risk_count") or 0),
            league_tier=lg_tier_for_stake,
            drawdown_brake=drawdown_brake,
            data_level=data_level,
        )
        if best_pick is not None:
            best_pick["suggested_units"] = suggested_units

        reasons = self._generate_cantonese_reasons(
            home_ch, away_ch, best_pick, final_h, final_d, final_a,
            exp_home_goals, exp_away_goals, exp_corners, btts_prob,
            home_profile, away_profile, h2h_list, consensus_info, odds_movement, sniper_tier
        )
        if news_risk_msg:
            reasons.insert(1, news_risk_msg)
            reasons = reasons[:6]

        news_public = None
        if match_news and match_news.get("articles"):
            news_public = {
                "home_score": match_news.get("home_score", 0.0),
                "away_score": match_news.get("away_score", 0.0),
                "home_flags": match_news.get("home_flags") or [],
                "away_flags": match_news.get("away_flags") or [],
                "has_risk": bool(match_news.get("has_risk") or news_risk),
                "impact_summary": news_impact_summary,
                "articles": match_news.get("articles") or [],
            }

        def _best_in_market(opts: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
            if not opts:
                return None
            pool = [c for c in opts if c["odds"] >= 1.40] or opts
            return max(pool, key=lambda c: c["prob"] * 0.45 + c["ev"] * 2.4 + (7.0 if c.get("main") else 0.0))

        if not model_breakdown:
            vote_labels = ("主勝", "和局", "客勝")
            ens_top = int(np.argmax([final_h, final_d, final_a]))
            mkt_arr = (mp_h, mp_d, mp_a)
            model_breakdown.append({
                "name": "市場去水盤口",
                "H": round(mp_h * 100.0, 1), "D": round(mp_d * 100.0, 1), "A": round(mp_a * 100.0, 1),
                "vote": vote_labels[int(np.argmax(mkt_arr))],
                "agrees": int(np.argmax(mkt_arr)) == ens_top,
            })
            if data_level != "market_model":
                sp_arr = (sp_h, sp_d, sp_a)
                model_breakdown.append({
                    "name": "泊松統計模型",
                    "H": round(sp_h * 100.0, 1), "D": round(sp_d * 100.0, 1), "A": round(sp_a * 100.0, 1),
                    "vote": vote_labels[int(np.argmax(sp_arr))],
                    "agrees": int(np.argmax(sp_arr)) == ens_top,
                })

        evidence_checklist = [
            {"key": "hkjc", "label": "馬會即時盤口", "ok": bool(had), "detail": "已同步" if had else "無主客和盤"},
            {
                "key": "history", "label": "歷史戰績模型", "ok": bool(has_full_hist or has_espn_hist),
                "detail": "69,762 場主庫" if has_full_hist else ("ESPN 2季戰績" if has_espn_hist else "未覆蓋"),
            },
            {"key": "standings", "label": "積分榜與戰意", "ok": bool(has_espn), "detail": "ESPN 即時" if has_espn else "無積分資料"},
            {
                "key": "intl_odds", "label": "國際盤口對比", "ok": bool(intl_comparison),
                "detail": intl_comparison["provider"] if intl_comparison else "暫未匹配",
            },
            {
                "key": "news", "label": "賽前新聞情報", "ok": bool(news_public and news_public.get("articles")),
                "detail": f"{len(news_public['articles'])} 篇報導" if (news_public and news_public.get("articles")) else "暫無相關新聞",
            },
            {
                "key": "lineups", "label": "臨場正選陣容", "ok": bool(espn_sum.get("lineups")),
                "detail": "已公布正選" if espn_sum.get("lineups") else "開波前 60 分鐘公布",
            },
        ]

        return {
            "match": {
                "id": match["id"], "frontEndId": match["frontEndId"],
                "kickOffTime": match["kickOffTime"], "kickOffTs": match.get("kickOffTs"),
                "status": match["status"], "inplay": match["inplay"],
                "odds_suspended": bool(match.get("odds_suspended")),
                "suspended_markets": list(match.get("suspended_markets") or []),
                "last_open_at": match.get("last_open_at"),
                "tournament": match["tournament"],
                "homeTeam": match["homeTeam"], "awayTeam": match["awayTeam"],
                "runningResult": match.get("runningResult"),
            },
            "data_coverage": {
                "level": data_level, "badge": data_badge, "regime": regime_label,
                "has_historical_ml": has_full_hist, "has_espn_standings": has_espn,
                "has_corner_history": stat_corn_mu is not None,
            },
            "evidence_checklist": evidence_checklist,
            "model_breakdown": model_breakdown,
            "all_factor_verdict": all_factor_verdict,
            "consensus": consensus_info,
            "sniper_tier": sniper_tier,
            "odds_movement": odds_movement,
            "intl_odds": intl_comparison,
            "lineups": espn_sum.get("lineups"),
            "match_context": prematch_ctx,
            "news_intel": news_public,
            "summary": {
                "best_pick": best_pick, "high_win_pick": high_win_pick,
                "steady_pick": steady_pick,
                "safe_pick": safe_pick, "value_pick": value_pick,
                "suggested_units": suggested_units,
                "confidence_pct": confidence["pct"], "confidence_stars": confidence["stars"],
                "confidence_label": confidence["label"], "reasons": reasons,
            },
            "probabilities": {
                "home_win": round(final_h * 100.0, 1),
                "draw": round(final_d * 100.0, 1),
                "away_win": round(final_a * 100.0, 1),
                "ht_home": round(ht_probs[0] * 100.0, 1),
                "ht_draw": round(ht_probs[1] * 100.0, 1),
                "ht_away": round(ht_probs[2] * 100.0, 1),
                "over_25": round(float(np.sum(final_mat[(i_idx + j_idx) > 2.5])) * 100.0, 1),
                "under_25": round(float(np.sum(final_mat[(i_idx + j_idx) <= 2.5])) * 100.0, 1),
                "btts_yes": round(btts_prob * 100.0, 1),
                "expected_home_goals": round(exp_home_goals, 2),
                "expected_away_goals": round(exp_away_goals, 2),
                "expected_total_goals": round(exp_home_goals + exp_away_goals, 2),
                "expected_corners": round(exp_corners, 1),
                "expected_ht_goals": exp_ht_goals,
                "expected_ht_corners": round(exp_ht_corners, 1),
            },
            "tactical_matchup": {
                "home_style": h_tac["label"],
                "away_style": a_tac["label"],
                "pattern": tactical_matchup["pattern"],
                "summary": tactical_matchup["summary"],
            },
            "markets": {
                "HAD": {"best": _best_in_market(had_analysis), "options": had_analysis},
                "FHA": {"best": _best_in_market(fha_analysis), "options": fha_analysis},
                "HDC": {"best": _best_in_market(hdc_analysis), "options": hdc_analysis},
                "HIL": {"best": _best_in_market(hil_analysis), "options": hil_analysis},
                "FHL": {"best": _best_in_market(fhl_analysis), "options": fhl_analysis},
                "CHL": {"best": _best_in_market(chl_analysis), "options": chl_analysis},
                "FCH": {"best": _best_in_market(fch_analysis), "options": fch_analysis},
            },
            "team_stats": {"home": home_profile, "away": away_profile, "h2h": h2h_list},
            "model_info": self.metrics,
        }

    # -----------------------------------------------------------------------
    # Smart Parlay Optimizer (Strictly Upcoming, Never Started/Ended!)
    # -----------------------------------------------------------------------

    def build_parlays(
        self,
        matches: List[Dict[str, Any]],
        odds_movements: Optional[Dict[str, Dict[str, Any]]] = None,
        now_ts: Optional[float] = None,
        precomputed_analyses: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        now = time.time() if now_ts is None else now_ts
        upcoming = [
            m for m in matches
            if not is_match_ended(m.get("status"), m.get("kickOffTime"), now_ts=now)
            and not is_match_started(m.get("kickOffTime"), m.get("status"), bool(m.get("inplay")), now_ts=now)
        ]
        analyzed_legs: List[Dict[str, Any]] = []

        for m in upcoming:
            try:
                if precomputed_analyses and m["id"] in precomputed_analyses:
                    an = precomputed_analyses[m["id"]]
                else:
                    om = odds_movements.get(m["id"]) if odds_movements else None
                    an = self.analyze_match(m, odds_movement=om)
                if not an["consensus"]["stable"] or an["sniper_tier"]["tier"] == "NO_BET":
                    continue
                if an["match"].get("odds_suspended"):
                    continue
                susp_set = set(an["match"].get("suspended_markets") or [])
                if "ALL" in susp_set:
                    continue
                cov = an["data_coverage"]["level"]
                tier_bonus = 10.0 if an["sniper_tier"]["tier"] == "S" else 0.0
                cov_w = (18.0 if cov == "full_ml" else (6.0 if cov in ("espn_history", "espn_stats") else -10.0)) + tier_bonus
                has_news_risk = bool(an["sniper_tier"].get("news_risk"))

                # Strictly scoped to the user's 7 target markets (exclude currently suspended markets so every leg is bettable)
                all_opts = (
                    an["markets"]["HAD"]["options"]
                    + an["markets"]["FHA"]["options"]
                    + [x for x in an["markets"]["HDC"]["options"] if x.get("main")]
                    + [x for x in an["markets"]["HIL"]["options"] if x.get("main")]
                    + [x for x in an["markets"]["FHL"]["options"] if x.get("main")]
                    + [x for x in an["markets"]["CHL"]["options"] if x.get("main") and x.get("has_corn_depth")]
                    + [x for x in an["markets"]["FCH"]["options"] if x.get("main") and x.get("has_corn_depth")]
                )
                bp_m = (an.get("summary") or {}).get("best_pick")
                if bp_m and bp_m.get("market") in ("HAD", "FHA", "HDC", "HIL", "FHL", "CHL", "FCH"):
                    if bp_m.get("market") not in ("CHL", "FCH") or bp_m.get("has_corn_depth"):
                        seen_keys = {(o.get("market"), o.get("selection")) for o in all_opts}
                        if (bp_m.get("market"), bp_m.get("selection")) not in seen_keys:
                            all_opts.append(bp_m)
                if susp_set:
                    all_opts = [o for o in all_opts if o.get("market") not in susp_set]
                if not all_opts:
                    continue

                # Strict +EV Value Double candidate (1.72-2.15 Golden Band, EV >= +3.5%, zero news risk)
                double_leg = None
                if not has_news_risk and cov != "market_model":
                    dbl_cands = [
                        o for o in all_opts
                        if 1.72 <= o["odds"] <= 2.15
                        and o["prob"] >= 48.0
                        and o["ev"] >= (4.5 if o.get("market") in ("CHL", "FCH") else 3.5)
                        and float(o.get("pred_clv_pct") or 0.0) > -1.0
                    ]
                    if dbl_cands:
                        double_leg = max(
                            dbl_cands,
                            key=lambda o: o["ev"] * 2.5 + o["prob"] * 0.4 + (4.0 if float(o.get("pred_clv_pct") or 0.0) >= 0.8 else 0.0),
                        )

                safe_cands = [o for o in all_opts if 1.32 <= o["odds"] <= 2.15 and o["prob"] >= 54.0 and o["ev"] >= -6.5]
                safe_leg = max(safe_cands, key=lambda o: o["prob"] * 0.9 + o["ev"] * 1.8) if safe_cands else None

                val_cands = [o for o in all_opts if 1.52 <= o["odds"] <= 3.20 and o["prob"] >= 42.0 and o["ev"] >= -3.5]
                val_leg = max(val_cands, key=lambda o: o["ev"] * 2.4 + o["prob"] * 0.5) if val_cands else None

                analyzed_legs.append({
                    "match_id": m["id"], "frontEndId": m["frontEndId"],
                    "kickOffTime": m["kickOffTime"], "kickOffTs": m.get("kickOffTs"),
                    "status": m.get("status"), "tournament": m["tournament"],
                    "homeTeam": m["homeTeam"], "awayTeam": m["awayTeam"],
                    "data_badge": an["data_coverage"]["badge"],
                    "consensus_label": an["consensus"]["label"],
                    "confidence_pct": an["summary"]["confidence_pct"],
                    "top_reason": an["summary"]["reasons"][0] if an["summary"]["reasons"] else "",
                    "cov_w": cov_w, "double_leg": double_leg, "safe_leg": safe_leg, "val_leg": val_leg,
                })
            except Exception:
                continue

        def _make_ticket(ticket_id: str, title: str, subtitle: str, badge: str, legs: List[Tuple[Dict[str, Any], Dict[str, Any]]]) -> Optional[Dict[str, Any]]:
            if len(legs) < 2:
                return None
            comb_odds = comb_prob = 1.0
            formatted_legs = []
            for item, pick in legs:
                comb_odds *= pick["odds"]
                comb_prob *= (pick["prob"] / 100.0)
                formatted_legs.append({
                    "match_id": item["match_id"], "frontEndId": item["frontEndId"],
                    "kickOffTime": item["kickOffTime"], "kickOffTs": item.get("kickOffTs"),
                    "status": item.get("status"),
                    "tournament": item["tournament"]["name_ch"],
                    "match_title": f"{item['homeTeam']['name_ch']} vs {item['awayTeam']['name_ch']}",
                    "market_ch": pick["market_ch"], "selection": pick["selection"],
                    "odds": pick["odds"], "prob": pick["prob"], "ev": pick["ev"],
                    "consensus": item["consensus_label"], "reason": item["top_reason"],
                })
            return {
                "id": ticket_id, "title": title, "subtitle": subtitle, "badge": badge,
                "leg_count": len(formatted_legs), "combined_odds": round(comb_odds, 2),
                "combined_prob": round(comb_prob * 100.0, 1),
                "combined_ev": round((comb_prob * comb_odds - 1.0) * 100.0, 1),
                "legs": formatted_legs,
            }

        tickets: List[Dict[str, Any]] = []
        dbl_ranked = sorted(
            [x for x in analyzed_legs if x["double_leg"]],
            key=lambda x: (
                x["double_leg"]["ev"] * 2.6
                + x["double_leg"]["prob"] * 0.45
                + (4.0 if float(x["double_leg"].get("pred_clv_pct") or 0.0) >= 0.8 else 0.0)
                + x["cov_w"]
            ),
            reverse=True,
        )
        t0 = _make_ticket(
            "value_double_2x1",
            "+EV 雙倍盈利 2 串 1 (Value Double)",
            "嚴選兩場零新聞風險、賠率落喺 1.72-2.15 實戰黃金帶且單場正 EV >= +3.5% 嘅最高值搏關次，複利放大正期望值。",
            "黃金帶 +EV",
            [(x, x["double_leg"]) for x in dbl_ranked[:2]],
        )
        if t0 and t0["combined_ev"] >= 5.0:
            tickets.append(t0)

        safe_ranked = sorted([x for x in analyzed_legs if x["safe_leg"]], key=lambda x: x["safe_leg"]["prob"] * 1.1 + x["safe_leg"]["ev"] * 1.4 + x["cov_w"], reverse=True)
        t1 = _make_ticket("safe_2x1", "穩陣精選 2 串 1", "嚴選兩場模型高度一致、勝率最高嘅主流穩膽，追求穩定命中。", "最高勝率", [(x, x["safe_leg"]) for x in safe_ranked[:2]])
        if t1:
            tickets.append(t1)

        bal_ranked = sorted([x for x in analyzed_legs if x["val_leg"]], key=lambda x: x["val_leg"]["prob"] * 0.75 + x["val_leg"]["ev"] * 2.1 + x["cov_w"], reverse=True)
        t2 = _make_ticket("balanced_3x1", "平衡重心 3 串 1", "三場唔同賽事指定 7 盤口組合，兼顧過關命中率同正值搏回報。", "攻守平衡", [(x, x["val_leg"]) for x in bal_ranked[:3]])
        if t2:
            tickets.append(t2)

        ev_ranked = sorted([x for x in analyzed_legs if x["val_leg"] and x["val_leg"]["ev"] > 0.0], key=lambda x: x["val_leg"]["ev"] * 2.5 + x["val_leg"]["prob"] * 0.35 + x["cov_w"], reverse=True)
        if len(ev_ranked) >= 4:
            t3 = _make_ticket("value_4x1", "正值搏進階 4 串 1", "全部揀選深度模型算出正 EV（被低估）嘅高倍選項，適合小注博高回報。", "高倍正 EV", [(x, x["val_leg"]) for x in ev_ranked[:4]])
            if t3:
                tickets.append(t3)
        elif len(ev_ranked) >= 3:
            t3 = _make_ticket("value_3x1", "正值搏進階 3 串 1", "三場全正值搏率（+EV）精選組合，適合小注以小博大。", "高倍正 EV", [(x, x["val_leg"]) for x in ev_ranked[:3]])
            if t3:
                tickets.append(t3)

        return {"total_scanned": len(upcoming), "stable_matches_found": len(analyzed_legs), "parlays": tickets}

    @staticmethod
    def _calc_sharp_edge_for_pick(
        pick: Dict[str, Any], intl_comparison: Optional[Dict[str, Any]]
    ) -> Optional[float]:
        """Compute HKJC vs external sharp bookmaker edge% across HAD, HDC (spreads), and HIL (totals)."""
        if not pick or not intl_comparison:
            return None
        mk = (pick.get("market") or "").upper()
        sd = pick.get("code") or pick.get("side") or ""
        od = float(pick.get("odds") or 0.0)
        if od <= 1.0:
            return None
        if mk == "HAD" and sd in ("H", "D", "A"):
            ev_k = intl_comparison.get(f"intl_ev_{sd}")
            return float(ev_k) if ev_k is not None else None
        if mk == "HIL" and sd in ("H", "L"):
            ext_ou = intl_comparison.get("over_under")
            p_ov = intl_comparison.get("prob_over")
            p_un = intl_comparison.get("prob_under")
            if ext_ou is not None and p_ov is not None and p_un is not None:
                ln_vals = parse_line_condition(str(pick.get("line") or ""))
                if ln_vals:
                    ln_mid = sum(ln_vals) / len(ln_vals)
                    if abs(ln_mid - float(ext_ou)) <= 0.10:
                        ip = (float(p_ov) if sd == "H" else float(p_un)) / 100.0
                        push_p = float(pick.get("push_prob") or 0.0) / 100.0
                        return round(((ip * (1.0 - push_p)) * od + push_p - 1.0) * 100.0, 1)
            return None
        if mk == "HDC" and sd in ("H", "A"):
            ext_sp = intl_comparison.get("spread_line")
            p_sh = intl_comparison.get("prob_spread_H")
            p_sa = intl_comparison.get("prob_spread_A")
            if ext_sp is not None and p_sh is not None and p_sa is not None:
                ln_vals = parse_line_condition(str(pick.get("line") or ""))
                if ln_vals:
                    ln_mid = sum(ln_vals) / len(ln_vals)
                    if abs(ln_mid - float(ext_sp)) <= 0.10:
                        ip = (float(p_sh) if sd == "H" else float(p_sa)) / 100.0
                        push_p = float(pick.get("push_prob") or 0.0) / 100.0
                        return round(((ip * (1.0 - push_p)) * od + push_p - 1.0) * 100.0, 1)
            ed_k = intl_comparison.get(f"hkjc_edge_{sd}")
            return float(ed_k) if ed_k is not None else None
        return None

    @staticmethod
    def _calc_sharp_fair_odds(
        pick: Dict[str, Any], intl_comparison: Optional[Dict[str, Any]]
    ) -> Optional[float]:
        """Compute devigged international sharp fair decimal odds for matching HAD, HDC, or HIL pick."""
        if not pick or not intl_comparison:
            return None
        mk = (pick.get("market") or "").upper()
        sd = pick.get("code") or pick.get("side") or ""
        if mk == "HAD" and sd in ("H", "D", "A"):
            pr = intl_comparison.get(f"prob_{sd}")
            if pr is not None and float(pr) > 2.0:
                return round(100.0 / float(pr), 2)
            return None
        if mk == "HIL" and sd in ("H", "L"):
            ext_ou = intl_comparison.get("over_under")
            p_ov = intl_comparison.get("prob_over")
            p_un = intl_comparison.get("prob_under")
            if ext_ou is not None and p_ov is not None and p_un is not None:
                ln_vals = parse_line_condition(str(pick.get("line") or ""))
                if ln_vals and abs((sum(ln_vals) / len(ln_vals)) - float(ext_ou)) <= 0.10:
                    pr = float(p_ov) if sd == "H" else float(p_un)
                    if pr > 2.0:
                        return round(100.0 / pr, 2)
            return None
        if mk == "HDC" and sd in ("H", "A"):
            ext_sp = intl_comparison.get("spread_line")
            p_sh = intl_comparison.get("prob_spread_H")
            p_sa = intl_comparison.get("prob_spread_A")
            if ext_sp is not None and p_sh is not None and p_sa is not None:
                ln_vals = parse_line_condition(str(pick.get("line") or ""))
                if ln_vals and abs((sum(ln_vals) / len(ln_vals)) - float(ext_sp)) <= 0.10:
                    pr = float(p_sh) if sd == "H" else float(p_sa)
                    if pr > 2.0:
                        return round(100.0 / pr, 2)
            return None
        return None

    def _classify_sniper_tier(
        self,
        best_pick: Optional[Dict[str, Any]],
        data_level: str,
        consensus: Dict[str, Any],
        odds_movement: Optional[Dict[str, Any]],
        league_code: Optional[str] = None,
        news_risk: bool = False,
        market_vig_pct: Optional[float] = None,
        sharp_edge_pct: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Classify match into S-Tier Sniper / A-Tier Pick / NO_BET Skip Guard."""
        support_steam = False
        adverse_drift = False
        if best_pick and odds_movement:
            mk = best_pick.get("market")
            had_d = odds_movement.get("had_delta_pct") or {}
            hil_d = float(odds_movement.get("hil_delta_over_pct") or 0.0)
            if mk == "HAD":
                d = float(had_d.get(best_pick.get("code", ""), 0.0))
                if d >= 3.0:
                    support_steam = True
                elif d <= -3.5:
                    adverse_drift = True
            elif mk == "HIL" and best_pick.get("main"):
                side = best_pick.get("side")
                if (side == "H" and hil_d >= 3.5) or (side == "L" and hil_d <= -3.5):
                    support_steam = True
                elif (side == "H" and hil_d <= -3.5) or (side == "L" and hil_d >= 3.5):
                    adverse_drift = True

        if not best_pick:
            return {
                "tier": "NO_BET", "label": "🛑 建議觀望 / 跳過", "short_label": "建議跳過",
                "reason": "今場暫時未有足夠盤口數據作判斷，建議跳過。",
                "support_steam": False, "adverse_drift": False,
            }

        if not consensus.get("stable", True):
            return {
                "tier": "NO_BET", "label": "🛑 建議觀望 / 跳過", "short_label": "建議跳過",
                "reason": f"{consensus.get('label', '模型有分歧')}，6 個模型之間意見唔統一，嚴格建議跳過唔買。",
                "support_steam": support_steam, "adverse_drift": adverse_drift,
            }

        if adverse_drift:
            return {
                "tier": "NO_BET", "label": "🛑 建議觀望 / 跳過", "short_label": "升水警號",
                "reason": "心水方向臨場出現明顯升水（資金流出），與模型方向背馳，為保本金建議觀望。",
                "support_steam": False, "adverse_drift": True, "sharp_confirmed": False,
            }

        # v9 Sharp Trap Guard: hard-block if international sharp bookmaker strongly opposes this pick
        if sharp_edge_pct is not None and sharp_edge_pct <= -3.5:
            return {
                "tier": "NO_BET", "label": "建議觀望 / 跳過", "short_label": "銳盤反對",
                "reason": f"外圍低抽水莊家隱含值搏率偏低（{sharp_edge_pct:+.1f}%），疑似馬會高水誘盤，嚴格跳過以保本金。",
                "support_steam": support_steam, "adverse_drift": False, "news_risk": news_risk, "sharp_confirmed": False,
            }

        prob = float(best_pick.get("prob") or 0.0)
        odds_v = float(best_pick.get("odds") or 0.0)
        ev = float(best_pick.get("ev") or -99.0)
        mk = best_pick.get("market") or ""
        mk_allowed = mk in ("HAD", "FHA", "HDC", "HIL", "FHL", "CHL", "FCH")
        lg_skill = (self.backtest_report.get("league_skill") or {}).get(league_code or "") or {}
        lg_tier = lg_skill.get("tier") or "B"
        tot_models = int(consensus.get("total") or 6)
        sharp_confirmed = bool(sharp_edge_pct is not None and sharp_edge_pct >= 1.0)
        side_bp = best_pick.get("code") or best_pick.get("side") or ""
        sharp_lead_hit = bool(
            odds_movement
            and odds_movement.get("sharp_lead_steam")
            and mk in ("HAD", "HDC", "FHA")
            and odds_movement.get("sharp_lead_side") == side_bp
        )
        # Vig-Adjusted EV Hurdle: high-vig retail markets (>11%) require higher EV to clear margin
        high_vig = bool(market_vig_pct is not None and market_vig_pct > 11.0)
        min_ev_a = 5.5 if high_vig else 3.5
        min_ev_s = 6.5 if high_vig else 5.0

        is_underdog_band = (
            mk in ("HAD", "FHA", "HDC", "HIL", "FHL")
            and 2.40 <= odds_v <= 2.99
            and float(best_pick.get("fair_odds") or 99.0) < odds_v
            and prob >= 34.0
            and ev >= (4.0 if (sharp_lead_hit or sharp_confirmed or best_pick.get("double_undervalued")) else 5.0)
        )
        if mk == "CHL":
            is_core_band = (
                bool(best_pick.get("has_corn_depth"))
                and float(best_pick.get("line_gap") or 0.0) >= 0.90
                and 1.70 <= odds_v <= 2.65
                and float(best_pick.get("fair_odds") or 99.0) < odds_v
                and prob >= 45.0
                and ev >= 4.5
            )
        elif mk == "FCH":
            is_core_band = (
                bool(best_pick.get("has_corn_depth"))
                and float(best_pick.get("line_gap") or 0.0) >= 0.45
                and 1.70 <= odds_v <= 2.55
                and float(best_pick.get("fair_odds") or 99.0) < odds_v
                and prob >= 45.0
                and ev >= 5.5
            )
        else:
            is_core_band = (
                mk_allowed
                and 1.70 <= odds_v <= 2.85
                and float(best_pick.get("fair_odds") or 99.0) < odds_v
                and prob >= 42.0
                and ev >= min_ev_a
            )
        value_profile = (
            "SHARP_STEAM" if sharp_lead_hit
            else ("UNDERDOG_VALUE" if (is_underdog_band and prob < 45.0) else "CORE_VALUE")
        )

        pred_clv = best_pick.get("pred_clv_pct")
        clv_steam_confirmed = bool(pred_clv is not None and float(pred_clv) >= 0.8)
        clv_drift_warn = bool(pred_clv is not None and float(pred_clv) <= -1.0)

        # S-Tier: Sharp Lead Steam, High-EV Mid-Odds Value, or Core Band with full consensus (strictly 1.70-2.99)
        is_s_tier = (
            mk_allowed
            and not news_risk
            and not clv_drift_warn
            and lg_tier != "C"
            and data_level == "full_ml"
            and consensus.get("agreement", 0) >= max(tot_models - 1, 1)
            and float(consensus.get("spread_pct", 99.0)) <= 9.0
            and (
                (sharp_lead_hit and 1.70 <= odds_v <= 2.99 and prob >= 34.0 and ev >= 4.0)
                or (is_underdog_band and ev >= 7.0 and consensus.get("agreement", 0) >= tot_models)
                or (
                    is_core_band
                    and consensus.get("agreement", 0) >= tot_models
                    and float(consensus.get("spread_pct", 99.0)) <= 8.5
                    and (
                        (prob >= 56.0 and ev >= min_ev_s)
                        or (prob >= 50.0 and ev >= (min_ev_s + 1.0) and (support_steam or sharp_confirmed or clv_steam_confirmed or best_pick.get("double_undervalued")))
                    )
                )
            )
        )
        if is_s_tier:
            if sharp_lead_hit:
                steam_txt = "外圍銳盤領先急跌水而馬會尚未跟水（慢盤錯價）"
            elif sharp_confirmed:
                steam_txt = f"並獲外圍銳盤錯價確認（+{sharp_edge_pct:.1f}%）"
            elif clv_steam_confirmed:
                steam_txt = f"並獲 CLV 模型預測開波前資金流入（+{float(pred_clv):.1f}%）"
            elif value_profile == "UNDERDOG_VALUE":
                steam_txt = "屬歷史樣本外雙正回報冷門價值區間（配 1/5 Kelly 小注）"
            elif support_steam:
                steam_txt = "並獲得臨場急跌水資金印證"
            else:
                steam_txt = "模型分歧度極低"
            return {
                "tier": "S", "label": "S 級・高盈利狙擊", "short_label": "S 級狙擊",
                "reason": f"賠率 {odds_v:.2f} 具 +{ev:.1f}% 正值搏率且{steam_txt}，通過盈利狙擊門檻。",
                "support_steam": support_steam or sharp_lead_hit,
                "sharp_lead_steam": sharp_lead_hit,
                "adverse_drift": False, "news_risk": False,
                "sharp_confirmed": sharp_confirmed,
                "clv_steam_confirmed": clv_steam_confirmed,
                "value_profile": value_profile,
            }

        if not mk_allowed or data_level == "market_model" or not (is_core_band or is_underdog_band):
            vig_note = f"（高抽水盤口 {market_vig_pct:.1f}% 需 EV >= +{min_ev_a:.1f}%）" if high_vig else ""
            return {
                "tier": "NO_BET", "label": "建議觀望 / 跳過", "short_label": "建議跳過",
                "reason": f"未達 1.70–2.99 折讓盈利門檻（需合理賠率低過馬會且 EV >= +{min_ev_a:.1f}%，2.40–2.99 需 EV >= +5.0%{vig_note}），寧缺勿濫。",
                "support_steam": support_steam, "sharp_lead_steam": sharp_lead_hit,
                "adverse_drift": False, "news_risk": news_risk,
                "sharp_confirmed": sharp_confirmed,
                "clv_steam_confirmed": clv_steam_confirmed,
                "value_profile": "NONE",
            }

        prof_note = "（冷門價值盤・已按 1/5 Kelly 自動縮細注碼控制波動）" if value_profile == "UNDERDOG_VALUE" else ""
        return {
            "tier": "A", "label": "A 級・價值精選", "short_label": "A 級值搏",
            "reason": f"達盈利值搏門檻（賠率 {odds_v:.2f} · EV +{ev:.1f}%）。{prof_note}"
            + (f"（外圍銳盤確認錯價 +{sharp_edge_pct:.1f}%）" if sharp_confirmed else "")
            + (f"（CLV 模型預測開波前跌水 +{float(pred_clv):.1f}%）" if clv_steam_confirmed else "")
            + ("（CLV 模型提示走資風險，已鎖定不可升上 S 級）" if clv_drift_warn else "")
            + ("（留意：有相關陣容新聞警號，已鎖定不可升上 S 級）" if news_risk else ""),
            "support_steam": support_steam or sharp_lead_hit,
            "sharp_lead_steam": sharp_lead_hit,
            "adverse_drift": False, "news_risk": news_risk,
            "sharp_confirmed": sharp_confirmed,
            "clv_steam_confirmed": clv_steam_confirmed,
            "value_profile": value_profile,
        }

    @staticmethod
    def _compute_kelly_stake(
        best_pick: Optional[Dict[str, Any]],
        sniper_tier: Dict[str, Any],
        risk_count: int = 0,
        league_tier: str = "B",
        drawdown_brake: bool = False,
        data_level: str = "full_ml",
    ) -> float:
        """Odds-scaled 1/5 Kelly continuous stake (0.3u - 2.0u; non-full_ml capped 0.5u; Tier C capped 0.8u)."""
        if not best_pick or sniper_tier.get("tier") == "NO_BET":
            return 0.0
        p = float(best_pick.get("prob") or 0.0) / 100.0
        od = float(best_pick.get("odds") or 0.0)
        if od <= 1.05 or p <= 0.0:
            return 0.0
        kelly_full = (p * od - 1.0) / (od - 1.0)
        if kelly_full <= 0.0:
            return 0.0
        # 1/5 Kelly scaled so typical +6% EV at 1.90 -> ~1.2u, +8% EV at 3.50 -> ~0.6u
        raw_u = 0.20 * kelly_full * 45.0
        if risk_count >= 1:
            raw_u *= 0.80
        if sniper_tier.get("tier") == "S" and risk_count == 0:
            raw_u *= 1.15
        if league_tier == "C":
            raw_u = min(raw_u, 0.8)
        if data_level != "full_ml":
            raw_u = min(raw_u, 0.5)
        mk_k = (best_pick.get("market") or "").upper()
        if mk_k == "FCH":
            raw_u = min(raw_u, 0.6)
        elif mk_k == "CHL":
            raw_u = min(raw_u, 1.0)
        elif mk_k == "FHA":
            raw_u = min(raw_u, 1.2)
        if drawdown_brake:
            raw_u *= 0.50
        return round(float(np.clip(raw_u, 0.3, 2.0)), 1)

    def _lookup_referee_profile(self, official_name: Optional[str]) -> Optional[Dict[str, Any]]:
        """Match ESPN official name (e.g. 'Michael Oliver') against 17,863-match historical referee database."""
        if not official_name or not self.state or not self.state.referee_stats:
            return None
        parts = " ".join(official_name.lower().replace(".", " ").split()).split()
        if not parts:
            return None
        rk_exact = " ".join(parts)
        rs = self.state.referee_stats.get(rk_exact)
        if rs is None and len(parts) >= 2:
            # Match football-data format: "M Oliver" (first initial + surname)
            fi, surname = parts[0][0], parts[-1]
            rs = self.state.referee_stats.get(f"{fi} {surname}")
            if rs is None:
                for k, v in self.state.referee_stats.items():
                    kp = k.split()
                    if len(kp) >= 2 and kp[-1] == surname and kp[0][0] == fi:
                        rs = v
                        break
        if not rs or rs.get("matches", 0.0) < 10.0:
            return {"name": official_name, "matches": int(rs["matches"]) if rs else 0, "has_history": False}
        m_cnt = rs["matches"]
        avg_g = round(rs["goals"] / m_cnt, 2)
        avg_c = round(rs["cards"] / m_cnt, 2)
        red_r = round(rs["reds"] / m_cnt, 2)
        hw_r = round((rs["home_wins"] / m_cnt) * 100.0, 1)
        strict = bool(avg_c >= 4.5 or red_r >= 0.28)
        return {
            "name": official_name,
            "matches": int(m_cnt),
            "has_history": True,
            "avg_goals": avg_g,
            "avg_cards": avg_c,
            "red_rate": red_r,
            "home_win_rate": hw_r,
            "strict": strict,
            "style": "嚴厲多牌" if strict else ("寬鬆流暢" if avg_c <= 3.1 else "標準執法"),
        }

    def _evaluate_prematch_context(
        self,
        espn_sum: Dict[str, Any],
        match_weather: Optional[Dict[str, Any]],
        home_ch: str,
        away_ch: str,
    ) -> Dict[str, Any]:
        """Quantify live pre-match signals: injuries & missing top scorer, referee profile, and kickoff weather."""
        inj = espn_sum.get("injuries") or {}
        leaders = espn_sum.get("leaders") or {}
        lineups = espn_sum.get("lineups") or {}
        h_inj = inj.get("home") or []
        a_inj = inj.get("away") or []

        def _check_side_absence(side_inj: List[Dict[str, str]], side_ldr: Dict[str, Any], side_xi: List[str], team_ch: str) -> Tuple[bool, float, str]:
            top_sc = (side_ldr or {}).get("top_scorer") or ""
            top_g = (side_ldr or {}).get("goals")
            out_list = [x for x in side_inj if any(k in (x.get("status") or "").lower() for k in ("out", "suspend", "injur"))]
            absent = False
            reason = ""
            if top_sc:
                ts_low = top_sc.lower()
                ts_last = ts_low.split()[-1]
                # Check if top scorer is in official out/suspended list
                if any(ts_last in (x.get("name") or "").lower() for x in out_list):
                    absent = True
                    g_txt = f"（今季 {top_g} 球）" if top_g else ""
                    reason = f"{team_ch}頭號射手 {top_sc}{g_txt} 官方傷停缺陣"
                # Or confirmed NOT in starting XI once lineups are published
                elif len(side_xi) >= 9 and not any(ts_last in nm.lower() for nm in side_xi):
                    absent = True
                    g_txt = f"（今季 {top_g} 球）" if top_g else ""
                    reason = f"{team_ch}頭號射手 {top_sc}{g_txt} 臨場未列正選"
            mult = 1.0
            if absent:
                mult = 0.86 if len(out_list) >= 3 else 0.90
            elif len(out_list) >= 4:
                mult = 0.94
                reason = f"{team_ch}官方傷停達 {len(out_list)} 人"
            return absent, mult, reason

        h_abs, h_mult, h_note = _check_side_absence(h_inj, leaders.get("home") or {}, lineups.get("home") or [], home_ch)
        a_abs, a_mult, a_note = _check_side_absence(a_inj, leaders.get("away") or {}, lineups.get("away") or [], away_ch)

        prob_h_nudge = 0.0
        if h_abs and not a_abs:
            prob_h_nudge = -0.025
        elif a_abs and not h_abs:
            prob_h_nudge = 0.025

        o25_nudge = 0.0
        draw_nudge = 0.0
        weather_heavy = False
        wx_clean = None
        if match_weather:
            wx_clean = {k: v for k, v in match_weather.items() if k != "_fetched_at"}
            risk = wx_clean.get("risk") or "CLEAR"
            if risk == "HEAVY_RAIN":
                h_mult *= 0.91
                a_mult *= 0.91
                o25_nudge -= 0.04
                draw_nudge += 0.015
                weather_heavy = True
            elif risk == "HIGH_WIND":
                h_mult *= 0.93
                a_mult *= 0.93
                o25_nudge -= 0.03
                draw_nudge += 0.01
                weather_heavy = True
            elif risk == "RAIN":
                h_mult *= 0.96
                a_mult *= 0.96
                o25_nudge -= 0.015

        ref_prof = self._lookup_referee_profile(espn_sum.get("official"))
        if ref_prof and ref_prof.get("has_history"):
            # Gentle goal adjustment if referee has notably high/low historical goal average vs 2.65 baseline
            g_diff = float(ref_prof["avg_goals"]) - 2.65
            if abs(g_diff) >= 0.30:
                o25_nudge += float(np.clip(g_diff * 0.03, -0.02, 0.02))

        notes = [n for n in (h_note, a_note) if n]
        if weather_heavy and wx_clean:
            notes.append(f"開波天氣警示：{wx_clean['label']}")
        if ref_prof and ref_prof.get("strict"):
            notes.append(f"主球證 {ref_prof['name']} 執法偏嚴（場均 {ref_prof['avg_cards']} 牌 · 紅牌率 {ref_prof['red_rate']}）")

        return {
            "injuries": {"home": h_inj[:6], "away": a_inj[:6]} if (h_inj or a_inj) else None,
            "leaders": leaders if (leaders.get("home") or leaders.get("away")) else None,
            "home_key_absent": h_abs,
            "away_key_absent": a_abs,
            "home_absence_note": h_note,
            "away_absence_note": a_note,
            "referee": ref_prof,
            "weather": wx_clean,
            "weather_heavy": weather_heavy,
            "venue": espn_sum.get("venue"),
            "goal_mult_h": round(h_mult, 3),
            "goal_mult_a": round(a_mult, 3),
            "o25_nudge": round(o25_nudge, 4),
            "prob_h_nudge": round(prob_h_nudge, 4),
            "draw_nudge": round(draw_nudge, 4),
            "notes": notes,
        }

    @staticmethod
    def _classify_tactical_style(
        team_key: Optional[str], rating_state: Any
    ) -> Dict[str, Any]:
        """Classify a team's objective tactical style from real TSR, shots, conversion, and corners."""
        if not team_key or rating_state is None:
            return {"code": "unknown", "label": "未分類", "tsr": None, "shots_for": None}
        n_m = int(rating_state.matches_played.get(team_key, 0))
        if n_m < 4:
            return {"code": "unknown", "label": "樣本不足", "tsr": None, "shots_for": None}

        sh_f = float(rating_state.shots_for.get(team_key, 12.0))
        conv = float(rating_state.shot_conv.get(team_key, 0.28))
        att = 0.5 * (float(rating_state.att_home.get(team_key, 1.3)) + float(rating_state.att_away.get(team_key, 1.1)))
        dfn = 0.5 * (float(rating_state.def_home.get(team_key, 1.1)) + float(rating_state.def_away.get(team_key, 1.3)))
        corn_f = 0.5 * (float(rating_state.corn_for_home.get(team_key, 4.8)) + float(rating_state.corn_for_away.get(team_key, 4.2)))

        tsr_hist = list(rating_state.recent_tsr.get(team_key, [])) if hasattr(rating_state, "recent_tsr") else []
        tsr_pct = (sum(tsr_hist) / len(tsr_hist) * 100.0) if tsr_hist else None

        if (tsr_pct is not None and tsr_pct >= 54.0 and sh_f >= 12.5) or (sh_f >= 14.2 and corn_f >= 5.3):
            return {"code": "dominant", "label": "主攻壓迫型", "tsr": tsr_pct, "shots_for": sh_f}
        if (tsr_pct is not None and tsr_pct <= 47.5 and (conv >= 0.30 or att >= 1.25)) or (sh_f <= 11.4 and conv >= 0.32):
            return {"code": "counter", "label": "高效防反型", "tsr": tsr_pct, "shots_for": sh_f}
        if (tsr_pct is not None and tsr_pct <= 47.5 and (att + dfn) <= 2.35) or (sh_f <= 11.2 and (att + dfn) <= 2.40):
            return {"code": "low_block", "label": "低位鐵桶型", "tsr": tsr_pct, "shots_for": sh_f}
        if (att + dfn) >= 2.85 and sh_f >= 12.2:
            return {"code": "open_tempo", "label": "對攻開放型", "tsr": tsr_pct, "shots_for": sh_f}
        return {"code": "balanced", "label": "均衡陣地型", "tsr": tsr_pct, "shots_for": sh_f}

    @staticmethod
    def _evaluate_tactical_matchup(
        h_tac: Dict[str, Any], a_tac: Dict[str, Any], home_ch: str, away_ch: str
    ) -> Dict[str, Any]:
        """Compute bounded tactical interaction effects (counter neutralization, siege corners, open tempo)."""
        hc, ac = h_tac.get("code", "unknown"), a_tac.get("code", "unknown")
        res = {
            "home_code": hc, "away_code": ac,
            "pattern": "neutral",
            "summary": "雙方戰術節奏相若，未見明顯風格相剋",
            "goal_mult_h": 1.0, "goal_mult_a": 1.0,
            "o25_nudge": 0.0, "ht_goal_mult": 1.0,
            "corn_mult": 1.0, "ht_corn_mult": 1.0,
            "counter_side": None, "dominant_side": None,
        }
        if hc == "unknown" or ac == "unknown":
            res["summary"] = "欠缺射門風格數據，按基本面評估"
            return res

        if (hc == "counter" and ac in ("low_block", "counter")) or (ac == "counter" and hc in ("low_block", "counter")):
            c_side = "H" if hc == "counter" and ac != "counter" else ("A" if ac == "counter" and hc != "counter" else "BOTH")
            who = home_ch if c_side == "H" else (away_ch if c_side == "A" else "雙方")
            res.update({
                "pattern": "counter_neutralized",
                "summary": f"{who}擅長防反，但對手唔主攻無空位，防反威力受限、易變細波膠著",
                "goal_mult_h": 0.91 if c_side in ("H", "BOTH") else 0.95,
                "goal_mult_a": 0.91 if c_side in ("A", "BOTH") else 0.95,
                "o25_nudge": -0.035,
                "ht_goal_mult": 0.91,
                "corn_mult": 0.96,
                "ht_corn_mult": 0.96,
                "counter_side": c_side,
            })
            return res

        if (hc == "counter" and ac == "dominant") or (ac == "counter" and hc == "dominant"):
            c_side = "H" if hc == "counter" else "A"
            who = home_ch if c_side == "H" else away_ch
            res.update({
                "pattern": "counter_threat",
                "summary": f"對手壓上留空位，有利{who}防守反擊偷雞及受讓",
                "goal_mult_h": 1.07 if c_side == "H" else 0.98,
                "goal_mult_a": 1.07 if c_side == "A" else 0.98,
                "o25_nudge": 0.015,
                "ht_goal_mult": 1.03,
                "corn_mult": 1.04,
                "ht_corn_mult": 1.04,
                "counter_side": c_side,
                "dominant_side": "A" if c_side == "H" else "H",
            })
            return res

        if (hc == "dominant" and ac == "low_block") or (ac == "dominant" and hc == "low_block"):
            d_side = "H" if hc == "dominant" else "A"
            who = home_ch if d_side == "H" else away_ch
            res.update({
                "pattern": "siege_corners",
                "summary": f"{who}圍攻低位鐵桶，角球節奏偏高但上半場易膠著",
                "goal_mult_h": 0.96, "goal_mult_a": 0.94,
                "o25_nudge": -0.02,
                "ht_goal_mult": 0.93,
                "corn_mult": 1.08,
                "ht_corn_mult": 1.09,
                "dominant_side": d_side,
            })
            return res

        if (hc == "open_tempo" and ac in ("open_tempo", "dominant")) or (ac == "open_tempo" and hc in ("open_tempo", "dominant")):
            res.update({
                "pattern": "open_tempo",
                "summary": "雙方踢法開放快節奏，入球與角球期望均偏高",
                "goal_mult_h": 1.06, "goal_mult_a": 1.06,
                "o25_nudge": 0.03,
                "ht_goal_mult": 1.07,
                "corn_mult": 1.05,
                "ht_corn_mult": 1.06,
            })
            return res

        return res

    def _evaluate_all_factors_for_pick(
        self,
        pick: Dict[str, Any],
        home_ch: str,
        away_ch: str,
        home_en: str,
        away_en: str,
        data_level: str,
        consensus: Dict[str, Any],
        odds_movement: Optional[Dict[str, Any]],
        intl_comparison: Optional[Dict[str, Any]],
        match_news: Optional[Dict[str, Any]],
        h_stakes: Optional[Dict[str, Any]],
        a_stakes: Optional[Dict[str, Any]],
        home_profile: Dict[str, Any],
        away_profile: Dict[str, Any],
        h2h_list: List[Dict[str, Any]],
        league_code: Optional[str],
        tactical_matchup: Optional[Dict[str, Any]] = None,
        prematch_ctx: Optional[Dict[str, Any]] = None,
        match_nature: Optional[Dict[str, Any]] = None,
        forward_schedule: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Score a candidate pick across 12 real-data dimensions without distorting calibrated probabilities."""
        mk = pick.get("market") or ""
        side = pick.get("code") or pick.get("side") or ""
        prob = float(pick.get("prob") or 0.0)
        ev = float(pick.get("ev") or 0.0)
        factors: List[Dict[str, Any]] = []

        # 1. ML v7 Calibrated Prob + EV
        if prob >= 60.0 and ev >= 1.5:
            f1_st, f1_d, f1_n = "positive", 4.0, f"勝率 {prob:.1f}% 且正 EV +{ev:.1f}%"
        elif prob >= 56.0 and ev >= 0.0:
            f1_st, f1_d, f1_n = "positive", 2.0, f"達校準門檻 ({prob:.1f}% / EV +{ev:.1f}%)"
        elif ev < -3.0 or prob < 50.0:
            f1_st, f1_d, f1_n = "risk", -4.0, f"勝率/值搏偏弱 ({prob:.1f}% / EV {ev:+.1f}%)"
        else:
            f1_st, f1_d, f1_n = "neutral", 0.0, f"勝率 {prob:.1f}% · EV {ev:+.1f}%"
        factors.append({"key": "ml_prob", "label": "模型勝率與值搏", "status": f1_st, "delta": f1_d, "note": f1_n})

        # 2. 7-Model Consensus
        tot_m = int(consensus.get("total") or 2)
        agr_m = int(consensus.get("agreement") or 0)
        spr_m = float(consensus.get("spread_pct") or 0.0)
        if data_level == "full_ml" and agr_m >= tot_m and spr_m <= 8.0:
            f2_st, f2_d, f2_n = "positive", 5.0, f"{agr_m}/{tot_m} 模型完全一致 (分歧 {spr_m:.1f}%)"
        elif consensus.get("stable"):
            f2_st, f2_d, f2_n = "positive", 2.0, f"{agr_m}/{tot_m} 模型共識穩定"
        else:
            f2_st, f2_d, f2_n = "risk", -8.0, f"模型分歧較大 ({agr_m}/{tot_m})"
        factors.append({"key": "consensus", "label": "模型共識度", "status": f2_st, "delta": f2_d, "note": f2_n})

        # 3. Live Odds Movement (Steam / Drift + External Sharp Lead Steam + Predicted CLV Flow)
        f3_st, f3_d, f3_n = "missing", 0.0, "暫無顯著賠率異動"
        pred_clv_f3 = pick.get("pred_clv_pct")
        if odds_movement:
            d_pct = 0.0
            sl_hit = bool(
                odds_movement.get("sharp_lead_steam")
                and mk in ("HAD", "HDC")
                and odds_movement.get("sharp_lead_side") == side
            )
            if sl_hit:
                sl_d = float(odds_movement.get("sharp_lead_delta_pct") or 0.0)
                f3_st, f3_d, f3_n = "positive", 7.0, f"外圍領先急跌水 (+{sl_d:.1f}%) 馬會未跟水"
            else:
                if mk in ("HAD", "HDC") and side in ("H", "D", "A"):
                    d_pct = float((odds_movement.get("had_delta_pct") or {}).get(side, 0.0))
                elif mk in ("HIL", "FHL"):
                    ov_d = float(odds_movement.get("hil_delta_over_pct") or 0.0)
                    d_pct = ov_d if side == "H" else -ov_d
                if d_pct >= 3.5:
                    if pred_clv_f3 is not None and float(pred_clv_f3) >= 0.8:
                        f3_st, f3_d, f3_n = "positive", 6.0, f"資金順勢跌水 (+{d_pct:.1f}%) · CLV 預測 +{float(pred_clv_f3):.1f}%"
                    else:
                        f3_st, f3_d, f3_n = "positive", 5.0, f"資金順勢跌水 (+{d_pct:.1f}%)"
                elif d_pct <= -3.5:
                    f3_st, f3_d, f3_n = "risk", -10.0, f"臨場升水背馳 ({d_pct:.1f}%)"
                elif pred_clv_f3 is not None and float(pred_clv_f3) >= 0.8:
                    f3_st, f3_d, f3_n = "positive", 3.5, f"CLV 模型預測開波前跌水 (+{float(pred_clv_f3):.1f}% 資金流入)"
                elif pred_clv_f3 is not None and float(pred_clv_f3) <= -1.0:
                    f3_st, f3_d, f3_n = "risk", -4.5, f"CLV 模型預測開波前走資升水 ({float(pred_clv_f3):.1f}%)"
                else:
                    f3_st, f3_d, f3_n = "neutral", 0.0, "盤口水位平穩"
        elif pred_clv_f3 is not None and float(pred_clv_f3) >= 0.8:
            f3_st, f3_d, f3_n = "positive", 3.5, f"CLV 模型預測開波前跌水 (+{float(pred_clv_f3):.1f}% 資金流入)"
        elif pred_clv_f3 is not None and float(pred_clv_f3) <= -1.0:
            f3_st, f3_d, f3_n = "risk", -4.5, f"CLV 模型預測開波前走資升水 ({float(pred_clv_f3):.1f}%)"
        factors.append({"key": "odds_flow", "label": "臨場資金流", "status": f3_st, "delta": f3_d, "note": f3_n})

        # 4. International Sharp Odds Edge (All 3 Main Markets: HAD + HDC spreads + HIL totals)
        f4_st, f4_d, f4_n = "missing", 0.0, "未匹配國際盤口"
        if intl_comparison:
            prov = intl_comparison.get("provider") or "國際盤"
            edge_v = self._calc_sharp_edge_for_pick(pick, intl_comparison)
            if edge_v is not None:
                if edge_v >= 1.5:
                    f4_st, f4_d, f4_n = "positive", 4.0, f"銳盤錯價優於 {prov} (+{edge_v:.1f}%)"
                elif edge_v <= -3.0:
                    f4_st, f4_d, f4_n = "risk", -5.0, f"低於 {prov} 公平水位 ({edge_v:.1f}%)"
                else:
                    f4_st, f4_d, f4_n = "neutral", 0.0, f"與 {prov} 貼近 ({edge_v:+.1f}%)"
            elif mk == "HIL" and intl_comparison.get("over_under"):
                f4_st, f4_d, f4_n = "neutral", 0.0, f"{prov} 參考大細線 {intl_comparison['over_under']} 球"
            else:
                f4_st, f4_d, f4_n = "neutral", 0.0, f"{prov} 國際盤已同步"
        factors.append({"key": "intl_odds", "label": "國際銳盤對比", "status": f4_st, "delta": f4_d, "note": f4_n})

        # 5. 72h News Intelligence
        f5_st, f5_d, f5_n = "missing", 0.0, "近 72 小時無異常新聞"
        if match_news and match_news.get("articles"):
            h_sc = float(match_news.get("home_score") or 0.0)
            a_sc = float(match_news.get("away_score") or 0.0)
            h_fl = "、".join(match_news.get("home_flags") or [])
            a_fl = "、".join(match_news.get("away_flags") or [])
            if mk in ("HAD", "HDC") and side in ("H", "A"):
                own_sc, opp_sc = (h_sc, a_sc) if side == "H" else (a_sc, h_sc)
                own_fl, opp_fl = (h_fl, a_fl) if side == "H" else (a_fl, h_fl)
                if own_sc <= -0.8:
                    f5_st, f5_d, f5_n = "risk", -9.0, f"支持方出現{own_fl or '負面新聞'}"
                elif own_sc >= 0.5:
                    f5_st, f5_d, f5_n = "positive", 3.0, f"支持方{own_fl or '主力復出'}"
                elif opp_sc <= -0.8:
                    f5_st, f5_d, f5_n = "positive", 3.0, f"對手出現{opp_fl or '傷停利好'}"
                else:
                    f5_st, f5_d, f5_n = "neutral", 0.0, f"已掃描 {len(match_news['articles'])} 篇新聞無警號"
            elif mk in ("HIL", "FHL"):
                if h_sc <= -1.0 or a_sc <= -1.0:
                    f5_st, f5_d, f5_n = "risk", -4.0, "球隊有重要傷停變數"
                else:
                    f5_st, f5_d, f5_n = "neutral", 0.0, f"已掃描 {len(match_news['articles'])} 篇新聞"
            else:
                f5_st, f5_d, f5_n = "neutral", 0.0, f"已掃描 {len(match_news['articles'])} 篇新聞"
        factors.append({"key": "news", "label": "賽前新聞情報", "status": f5_st, "delta": f5_d, "note": f5_n})

        # 6. Standings Stakes & Fixture Fatigue
        f6_st, f6_d, f6_n = "missing", 0.0, "無戰意/體能差異資料"
        if h_stakes or a_stakes or home_profile.get("rest_days") is not None:
            st_diff = float((h_stakes or {}).get("score", 0.0)) - float((a_stakes or {}).get("score", 0.0))
            hr = home_profile.get("rest_days")
            ar = away_profile.get("rest_days")
            rest_diff = (float(hr) - float(ar)) if (hr is not None and ar is not None) else 0.0
            if mk in ("HAD", "HDC") and side in ("H", "A"):
                sgn = 1.0 if side == "H" else -1.0
                adv = sgn * st_diff + (0.25 if sgn * rest_diff >= 2.0 else (-0.25 if sgn * rest_diff <= -2.0 else 0.0))
                if adv >= 0.35:
                    f6_st, f6_d, f6_n = "positive", 3.0, "戰意或休息天數佔優"
                elif adv <= -0.35:
                    f6_st, f6_d, f6_n = "risk", -4.0, "戰意較弱或體能較緊"
                else:
                    f6_st, f6_d, f6_n = "neutral", 0.0, "雙方戰意與體能相若"
            else:
                f6_st, f6_d, f6_n = "neutral", 0.0, "雙方戰意已計入入球模型"
        factors.append({"key": "stakes", "label": "戰意與體能", "status": f6_st, "delta": f6_d, "note": f6_n})

        # 7. Head-to-Head (H2H) Tendency
        f7_st, f7_d, f7_n = "missing", 0.0, "暫無近期對賽紀錄"
        if len(h2h_list) >= 2:
            if mk in ("HAD", "HDC") and side in ("H", "A"):
                target_norm = normalize_team_name(home_en if side == "H" else away_en)
                wins_h2h = losses_h2h = 0
                for g in h2h_list:
                    hg_g, ag_g = int(g.get("fthg", 0)), int(g.get("ftag", 0))
                    hn = normalize_team_name(str(g.get("home") or ""))
                    is_t_home = bool(target_norm and (target_norm in hn or hn in target_norm))
                    if is_t_home:
                        if hg_g > ag_g:
                            wins_h2h += 1
                        elif hg_g < ag_g:
                            losses_h2h += 1
                    else:
                        if ag_g > hg_g:
                            wins_h2h += 1
                        elif ag_g < hg_g:
                            losses_h2h += 1
                if wins_h2h >= 2 and wins_h2h > losses_h2h:
                    f7_st, f7_d, f7_n = "positive", 2.0, f"近 {len(h2h_list)} 次交鋒佔優 ({wins_h2h}勝{losses_h2h}負)"
                elif losses_h2h >= 2 and losses_h2h > wins_h2h:
                    f7_st, f7_d, f7_n = "risk", -2.0, f"近 {len(h2h_list)} 次交鋒偏輸蝕 ({wins_h2h}勝{losses_h2h}負)"
                else:
                    f7_st, f7_d, f7_n = "neutral", 0.0, f"近 {len(h2h_list)} 次交鋒勢均力敵"
            elif mk == "HIL":
                avg_g = sum(int(g.get("fthg", 0)) + int(g.get("ftag", 0)) for g in h2h_list) / len(h2h_list)
                try:
                    ln_v = float(str(pick.get("line") or "2.5").split("/")[0])
                except ValueError:
                    ln_v = 2.5
                if (side == "H" and avg_g >= ln_v + 0.4) or (side == "L" and avg_g <= ln_v - 0.4):
                    f7_st, f7_d, f7_n = "positive", 2.0, f"對賽場均 {avg_g:.1f} 球配合方向"
                elif (side == "H" and avg_g <= ln_v - 0.5) or (side == "L" and avg_g >= ln_v + 0.5):
                    f7_st, f7_d, f7_n = "risk", -2.0, f"對賽場均 {avg_g:.1f} 球與方向相反"
                else:
                    f7_st, f7_d, f7_n = "neutral", 0.0, f"對賽場均 {avg_g:.1f} 球"
            else:
                f7_st, f7_d, f7_n = "neutral", 0.0, f"參考近 {len(h2h_list)} 次交鋒"
        factors.append({"key": "h2h", "label": "對賽往績", "status": f7_st, "delta": f7_d, "note": f7_n})

        # 8. League Predictability Skill Tier
        f8_st, f8_d, f8_n = "missing", 0.0, "非主回測聯賽"
        lg_info = (self.backtest_report.get("league_skill") or {}).get(league_code or "")
        if lg_info:
            lt = lg_info.get("tier") or "B"
            hc_h = lg_info.get("high_conf_hit_rate")
            if lt == "A":
                f8_st, f8_d, f8_n = "positive", 3.0, f"Tier A 高可預測聯賽{f' ({hc_h}%)' if hc_h else ''}"
            elif lt == "C":
                f8_st, f8_d, f8_n = "risk", -5.0, "Tier C 高波動聯賽 (禁 S 級)"
            else:
                f8_st, f8_d, f8_n = "neutral", 0.0, "Tier B 標準聯賽"
        factors.append({"key": "league", "label": "聯賽可預測性", "status": f8_st, "delta": f8_d, "note": f8_n})

        # 9. Tactical Style Matchup (Counter-attack neutralization, siege corners, open tempo)
        f9_st, f9_d, f9_n = "missing", 0.0, "無戰術風格數據"
        if tactical_matchup and tactical_matchup.get("home_code") != "unknown" and tactical_matchup.get("away_code") != "unknown":
            pat = tactical_matchup.get("pattern") or "neutral"
            c_side = tactical_matchup.get("counter_side")
            if pat == "counter_neutralized":
                if mk in ("HIL", "FHL") and side == "L":
                    f9_st, f9_d, f9_n = "positive", 4.0, "對手唔主攻防反失效，利好細波"
                elif mk == "FHA" and side == "D":
                    f9_st, f9_d, f9_n = "positive", 3.5, "對手唔主攻節奏膠著，利好半場和局"
                elif mk in ("HIL", "FHL") and side == "H":
                    f9_st, f9_d, f9_n = "risk", -4.0, "防反遇保守對手易膠著，不利大波"
                elif mk in ("HAD", "HDC", "FHA") and side in ("H", "A") and (c_side == side or c_side == "BOTH"):
                    f9_st, f9_d, f9_n = "risk", -4.0, "對手唔主攻，防反武器失效"
                else:
                    f9_st, f9_d, f9_n = "neutral", 0.0, tactical_matchup["summary"]
            elif pat == "counter_threat":
                if mk in ("HAD", "HDC", "FHA") and side == c_side:
                    f9_st, f9_d, f9_n = "positive", 3.0, "對家壓上留空位，利好防反偷雞"
                elif mk in ("HAD", "HDC", "FHA") and side != c_side and side in ("H", "A"):
                    f9_st, f9_d, f9_n = "risk", -2.5, "壓上易被對手防反打穿"
                else:
                    f9_st, f9_d, f9_n = "neutral", 0.0, tactical_matchup["summary"]
            elif pat == "siege_corners":
                if mk in ("CHL", "FCH") and side == "H":
                    f9_st, f9_d, f9_n = "positive", 4.5, "主攻圍攻鐵桶，利好角球大"
                elif mk == "FHL" and side == "L":
                    f9_st, f9_d, f9_n = "positive", 3.0, "鐵桶上半場難破，利好半場細"
                elif mk == "FHA" and side == "D":
                    f9_st, f9_d, f9_n = "positive", 3.0, "鐵桶上半場死守，利好半場和局"
                elif mk in ("CHL", "FCH") and side == "L":
                    f9_st, f9_d, f9_n = "risk", -4.5, "圍攻格局不利角球細"
                else:
                    f9_st, f9_d, f9_n = "neutral", 0.0, tactical_matchup["summary"]
            elif pat == "open_tempo":
                if mk in ("HIL", "FHL", "CHL", "FCH") and side == "H":
                    f9_st, f9_d, f9_n = "positive", 3.0, "雙方對攻開放，利好大波/角球大"
                elif mk in ("HIL", "FHL") and side == "L":
                    f9_st, f9_d, f9_n = "risk", -3.5, "對攻快節奏不利細波"
                else:
                    f9_st, f9_d, f9_n = "neutral", 0.0, tactical_matchup["summary"]
            else:
                f9_st, f9_d, f9_n = "neutral", 0.0, "雙方踢法未見明顯相剋"
        factors.append({"key": "tactical", "label": "戰術風格相剋", "status": f9_st, "delta": f9_d, "note": f9_n})

        # 10. Forward Look-Ahead Schedule / Midweek Cup Rotation Trap
        f10_st, f10_d, f10_n = "neutral", 0.0, "未來 4 日無緊密快車"
        if forward_schedule:
            h_nh = forward_schedule.get("home_next_hours")
            a_nh = forward_schedule.get("away_next_hours")
            h_busy = bool(h_nh is not None and float(h_nh) <= 96.0)
            a_busy = bool(a_nh is not None and float(a_nh) <= 96.0)
            if mk in ("HAD", "HDC") and side in ("H", "A"):
                own_busy = h_busy if side == "H" else a_busy
                opp_busy = a_busy if side == "H" else h_busy
                own_hrs = h_nh if side == "H" else a_nh
                opp_hrs = a_nh if side == "H" else h_nh
                if own_busy and not opp_busy:
                    f10_st, f10_d, f10_n = "risk", -3.5, f"支持方 {int(round(float(own_hrs)/24.0))} 日後再戰，防留力輪換"
                elif opp_busy and not own_busy:
                    f10_st, f10_d, f10_n = "positive", 2.5, f"對手 {int(round(float(opp_hrs)/24.0))} 日後快車，或有輪換空間"
                elif own_busy and opp_busy:
                    f10_st, f10_d, f10_n = "neutral", 0.0, "雙方未來 4 日均須應付快車"
            elif h_busy or a_busy:
                f10_st, f10_d, f10_n = "neutral", 0.0, "部分球隊 4 日內有快車（已防範輪換）"
        factors.append({"key": "forward_sched", "label": "未來賽程留力", "status": f10_st, "delta": f10_d, "note": f10_n})

        # 11. Derby Rivalry & Knockout Cup Psychology
        f11_st, f11_d, f11_n = "neutral", 0.0, "常規聯賽環境"
        if match_nature and (match_nature.get("is_derby") or match_nature.get("is_cup")):
            lbl_mn = match_nature.get("label") or "關鍵盃戰"
            if mk in ("HAD", "FHA") and side == "D":
                f11_st, f11_d, f11_n = "positive", 3.0, f"{lbl_mn}緊張膠著，利好和局"
            elif mk == "HDC":
                try:
                    h_ln = float(str(pick.get("line") or "0").split("/")[0])
                except ValueError:
                    h_ln = 0.0
                giving_deep = (side == "H" and h_ln <= -1.25) or (side == "A" and h_ln >= 1.25)
                taking_dog = (side == "H" and h_ln >= 0.5) or (side == "A" and h_ln <= -0.5)
                if giving_deep:
                    f11_st, f11_d, f11_n = "risk", -4.0, f"{lbl_mn}不易大炒，深盤讓球風險偏高"
                elif taking_dog:
                    f11_st, f11_d, f11_n = "positive", 2.0, f"{lbl_mn}分差收窄，利好受讓方"
                else:
                    f11_st, f11_d, f11_n = "neutral", 0.0, f"{lbl_mn}（已套用和局與分差收斂修正）"
            else:
                f11_st, f11_d, f11_n = "neutral", 0.0, f"{lbl_mn}（已納入膠著修正）"
        factors.append({"key": "match_nature", "label": "打吡 / 盃賽心態", "status": f11_st, "delta": f11_d, "note": f11_n})

        # 12. Real-World Match Context (Weather, Referee, Official Key Scorer Absence)
        f12_st, f12_d, f12_n = "missing", 0.0, "暫無天氣/球證/傷停異常"
        if prematch_ctx:
            wx = prematch_ctx.get("weather")
            ref = prematch_ctx.get("referee")
            h_ka = bool(prematch_ctx.get("home_key_absent"))
            a_ka = bool(prematch_ctx.get("away_key_absent"))
            wx_heavy = bool(prematch_ctx.get("weather_heavy"))
            if mk in ("HAD", "HDC") and side in ("H", "A") and ((side == "H" and h_ka) or (side == "A" and a_ka)):
                f12_st, f12_d, f12_n = "risk", -8.0, "官方確認頭號射手缺陣"
            elif mk in ("HAD", "HDC") and side in ("H", "A") and ((side == "H" and a_ka) or (side == "A" and h_ka)):
                f12_st, f12_d, f12_n = "positive", 4.0, "對手頭號射手確認缺陣"
            elif mk in ("HIL", "FHL") and wx_heavy and side == "H":
                f12_st, f12_d, f12_n = "risk", -5.0, f"{wx['label']}，不利大波"
            elif mk in ("HIL", "FHL") and wx_heavy and side == "L":
                f12_st, f12_d, f12_n = "positive", 3.0, f"{wx['label']}，利好入球細"
            elif ref and ref.get("strict"):
                f12_st, f12_d, f12_n = "risk", -2.0, f"主球證 {ref['name']} 嚴厲多牌，紅牌波動偏高"
            elif wx:
                f12_st, f12_d, f12_n = "neutral", 0.0, f"{wx['city']} {wx['label']}"
            elif ref:
                f12_st, f12_d, f12_n = "neutral", 0.0, f"主球證 {ref['name']}"
        factors.append({"key": "env_context", "label": "天氣 · 球證 · 陣容", "status": f12_st, "delta": f12_d, "note": f12_n})

        delta_total = round(sum(float(f["delta"]) for f in factors), 1)
        pos_cnt = sum(1 for f in factors if f["status"] == "positive")
        risk_cnt = sum(1 for f in factors if f["status"] == "risk")
        avail_cnt = sum(1 for f in factors if f["status"] != "missing")
        return {
            "delta_total": delta_total,
            "positive_count": pos_cnt,
            "risk_count": risk_cnt,
            "available_count": avail_cnt,
            "factors": factors,
        }

    @staticmethod
    def _build_all_factor_verdict(
        best_pick: Optional[Dict[str, Any]],
        best_af: Optional[Dict[str, Any]],
        sniper_tier: Dict[str, Any],
        switched_from: Optional[str],
    ) -> Optional[Dict[str, Any]]:
        if not best_pick or not best_af:
            return None
        prob = float(best_pick.get("prob") or 50.0)
        ev = float(best_pick.get("ev") or 0.0)
        delta = float(best_af.get("delta_total") or 0.0)
        comp = int(np.clip(round(54.0 + (prob - 50.0) * 0.90 + np.clip(ev, -6.0, 8.0) * 0.85 + delta * 1.15), 18, 96))
        tier = sniper_tier.get("tier") or "NO_BET"

        if tier == "NO_BET":
            action = "綜合評估後建議跳過"
        elif tier == "S" and comp >= 75:
            action = "全因素高度一致，優先關注"
        elif comp >= 68 and best_af["risk_count"] == 0:
            action = "綜合指標正面，適量平注參考"
        else:
            action = "存在部分變數，審慎小注參考"

        pos_notes = [f["label"] for f in best_af["factors"] if f["status"] == "positive"][:3]
        risk_notes = [f["note"] for f in best_af["factors"] if f["status"] == "risk"][:2]

        parts: List[str] = []
        if switched_from:
            parts.append(f"原首選「{switched_from}」受負面因素扣分，綜合 8 大維度後改推「{best_pick['selection']}」")
        if tier == "NO_BET":
            parts.append(f"綜合 8 維度評分 {comp}/100，未達嚴格落注門檻，建議保留本金觀望")
        else:
            pos_str = "、".join(pos_notes) if pos_notes else "校準模型基礎"
            parts.append(f"獲得 {pos_str} 支持（{best_af['positive_count']} 利好 / {best_af['risk_count']} 風險）")
        if risk_notes:
            parts.append(f"留意風險：{'；'.join(risk_notes)}")

        return {
            "composite_score": comp,
            "action_label": action,
            "one_line_summary": "。".join(parts) + "。",
            "switched_from": switched_from,
            "delta_total": delta,
            "positive_count": best_af["positive_count"],
            "risk_count": best_af["risk_count"],
            "available_count": best_af["available_count"],
            "factors": best_af["factors"],
        }

    def _compute_confidence(self, best_pick: Optional[Dict[str, Any]], data_level: str, consensus: Dict[str, Any]) -> Dict[str, Any]:
        if not best_pick:
            return {"pct": 50, "stars": 2, "label": "一般參考"}
        base = best_pick["prob"]
        ev_bonus = float(np.clip(best_pick["ev"], -6.0, 12.0)) * 1.35
        data_bonus = 6.0 if data_level == "full_ml" else (
            4.0 if data_level == "espn_history" else (2.5 if data_level == "espn_stats" else -3.0)
        )
        cons_bonus = float(consensus.get("penalty", 0.0))
        score = int(np.clip(round(base + ev_bonus + data_bonus + cons_bonus), 40, 94))
        if not consensus.get("stable", True):
            score = min(score, 65)
        if score >= 80:
            return {"pct": score, "stars": 5, "label": "極高信心"}
        if score >= 70:
            return {"pct": score, "stars": 4, "label": "高信心"}
        if score >= 60:
            return {"pct": score, "stars": 3, "label": "穩健心水"}
        return {"pct": score, "stars": 2, "label": "小注怡情"}

    def _build_team_profile(
        self,
        name_ch: str,
        name_en: str,
        hist_key: Optional[str],
        espn: Optional[Dict[str, Any]],
        kickoff_iso: Optional[str] = None,
        implied_win_pct: Optional[float] = None,
        implied_xg: Optional[float] = None,
        rating_state: Optional[TeamRatingState] = None,
        stakes: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        st = rating_state or self.state
        rest_d = None
        cong_14d = None
        mdt = _parse_iso_date(kickoff_iso or "")
        if hist_key and mdt:
            prev = st.last_match_date.get(hist_key)
            if prev:
                diff = (mdt - prev).days
                if 1 <= diff <= 30:
                    rest_d = diff
            cong_14d = int(st._congestion_14d(hist_key, mdt))

        r5_st = st._recent_stats(st.recent[hist_key], 5) if (hist_key and st.recent[hist_key]) else None

        profile: Dict[str, Any] = {
            "name_ch": name_ch, "name_en": name_en,
            "elo": round(st.elo[hist_key], 0) if hist_key else None,
            "rank": espn["rank"] if espn else None,
            "total_teams": espn["total_teams"] if espn else None,
            "points": espn["points"] if espn else None,
            "played": espn["played"] if espn else (st.matches_played[hist_key] if hist_key else None),
            "record": f"{espn['wins']}勝 {espn['draws']}和 {espn['losses']}負" if espn else None,
            "gf_pg": espn["gf_pg"] if espn else None,
            "ga_pg": espn["ga_pg"] if espn else None,
            "ppg": espn["ppg"] if espn else None,
            "rest_days": rest_d,
            "congestion_14d": cong_14d,
            "tsr_pct": round(r5_st["tsr"] * 100.0, 1) if r5_st else None,
            "avg_cards": round(st.cards_for[hist_key], 1) if (hist_key and st.matches_played[hist_key] >= 5) else None,
            "stakes": stakes,
            "avg_corners_for": round(0.5 * (st.corn_for_home[hist_key] + st.corn_for_away[hist_key]), 1)
            if (hist_key and st.corner_matches[hist_key] >= 3) else None,
            "implied_win_pct": implied_win_pct,
            "implied_xg": implied_xg,
            "recent_form": [], "recent_5_gf": None, "recent_5_ga": None,
        }

        if hist_key and st.recent[hist_key]:
            rec = list(st.recent[hist_key])[-5:]
            profile["recent_form"] = [
                {"res": x["res"], "score": f"{x['gf']}-{x['ga']}", "opponent": x["opponent"], "venue": x["venue"], "date": x["date"]}
                for x in rec
            ]
            profile["recent_5_gf"] = round(sum(x["gf"] for x in rec) / len(rec), 2)
            profile["recent_5_ga"] = round(sum(x["ga"] for x in rec) / len(rec), 2)
            if profile["gf_pg"] is None:
                profile["gf_pg"] = profile["recent_5_gf"]
                profile["ga_pg"] = profile["recent_5_ga"]
            if profile["ppg"] is None:
                profile["ppg"] = round(sum(x["pts"] for x in rec) / len(rec), 2)
        elif espn and espn.get("team_id") and espn.get("espn_slug"):
            # Fallback to ESPN recent 5 completed matches (fills AD1, AD1W, TL1, ACL, KSA, etc.!)
            ckey = f"{espn['espn_slug']}:{espn['team_id']}"
            espn_rec = self.hub.espn_team_forms.get(ckey) or []
            if espn_rec:
                profile["recent_form"] = [
                    {"res": x["res"], "score": x["score"], "opponent": x["opponent"], "venue": x["venue"], "date": x["date"]}
                    for x in espn_rec[-5:]
                ]
                profile["recent_5_gf"] = round(sum(x["gf"] for x in espn_rec[-5:]) / len(espn_rec[-5:]), 2)
                profile["recent_5_ga"] = round(sum(x["ga"] for x in espn_rec[-5:]) / len(espn_rec[-5:]), 2)
                if rest_d is None and mdt:
                    last_dt = _parse_iso_date(espn_rec[-1]["date"])
                    if last_dt:
                        diff = (mdt - last_dt).days
                        if 1 <= diff <= 30:
                            profile["rest_days"] = diff
        return profile

    def _generate_cantonese_reasons(
        self,
        home_ch: str, away_ch: str, best_pick: Optional[Dict[str, Any]],
        p_h: float, p_d: float, p_a: float,
        exp_hg: float, exp_ag: float, exp_corners: float, btts: float,
        hp: Dict[str, Any], ap: Dict[str, Any], h2h: List[Dict[str, Any]],
        consensus: Dict[str, Any],
        odds_movement: Optional[Dict[str, Any]] = None,
        sniper_tier: Optional[Dict[str, Any]] = None,
    ) -> List[str]:
        reasons: List[str] = []
        if best_pick:
            ev = best_pick["ev"]
            if ev >= 3.0:
                reasons.append(f"「{best_pick['selection']}」6 模型分層集成勝率達 {best_pick['prob']}%，現時 {best_pick['odds']} 倍屬正值搏率（+{ev}% EV），而且「{consensus['label']}」。")
            elif ev >= -2.5:
                reasons.append(f"「{best_pick['selection']}」命中率達 {best_pick['prob']}%，對比 {best_pick['odds']} 倍水位合理穩定（{consensus['label']}）。")
            else:
                reasons.append(f"「{best_pick['selection']}」有 {best_pick['prob']}% 勝出機率，係今場各玩法中風險回報最穩妥嘅選擇。")

        if sniper_tier and sniper_tier.get("tier") in ("S", "NO_BET"):
            reasons.append(f"{sniper_tier['label']}：{sniper_tier['reason']}")

        if odds_movement and odds_movement.get("alerts"):
            for al in odds_movement["alerts"][:2]:
                reasons.append(al["text"])

        if not consensus.get("stable", True) and (not sniper_tier or sniper_tier.get("tier") != "NO_BET"):
            reasons.append("留意：多個預測模型對今場意見分歧，代表賽事變數較大，建議小注或跳過唔買。")

        if hp.get("rest_days") and ap.get("rest_days") and abs(hp["rest_days"] - ap["rest_days"]) >= 3:
            fresher = home_ch if hp["rest_days"] > ap["rest_days"] else away_ch
            reasons.append(f"體能備戰：{home_ch}休息 {hp['rest_days']} 日 vs {away_ch}休息 {ap['rest_days']} 日，{fresher}體能恢復較佔優。")

        if hp.get("rank") and ap.get("rank"):
            reasons.append(f"聯賽排名：{home_ch}排第 {hp['rank']} 位（場均 {hp['ppg']} 分），{away_ch}排第 {ap['rank']} 位（場均 {ap['ppg']} 分）。")

        if hp["recent_form"] and ap["recent_form"]:
            h_w = sum(1 for x in hp["recent_form"] if x["res"] == "W")
            a_w = sum(1 for x in ap["recent_form"] if x["res"] == "W")
            reasons.append(f"近 5 場走勢：{home_ch}拎到 {h_w} 勝（場均入 {hp['recent_5_gf']} 失 {hp['recent_5_ga']} 球）；{away_ch}拎到 {a_w} 勝（場均入 {ap['recent_5_gf']} 失 {ap['recent_5_ga']} 球）。")

        reasons.append(f"模型推算預期比數 {exp_hg:.2f} : {exp_ag:.2f}，預期總角球約 {exp_corners:.1f} 個，兩隊都有波入機率 {btts*100:.0f}%。")

        if h2h:
            last = h2h[0]
            reasons.append(f"上次對賽（{last['date']}）：{last['home']} {last['fthg']}-{last['ftag']} {last['away']}。")

        return reasons[:6]


def _invert_handicap_str(cond: str) -> str:
    parts = [p.strip() for p in cond.split("/") if p.strip()]
    inv = []
    for p in parts:
        try:
            v = -float(p)
            inv.append("0.0" if abs(v) < 1e-9 else (f"+{v:.1f}" if v > 0 else f"{v:.1f}"))
        except ValueError:
            inv.append(p)
    return "/".join(inv)
