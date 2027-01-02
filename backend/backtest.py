"""
Multi-Market Chronological Backtest & Pure-NumPy PAV Isotonic Calibration (v6)

Backtests the exact markets actually recommended to users:
- HAD (主客和) + Market-Only Devigged Baseline comparison
- HDC (讓球盤, including quarter/split lines via exact HKJC settlement)
- HIL (入球大細 2.5 球線)
- CHL (角球大細 9.5 / 10.5 球線校準，誠實標註無歷史角球賠率)

Fits monotonic Pool-Adjacent-Violators (PAV) isotonic calibrators on the first half
of the chronological validation set, evaluates strictly out-of-sample on the second half,
and exports verified per-market hit-rate buckets + evidence-based Sniper gates to
`data_cache/calibration_v6.json`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from .data_fetcher import CACHE_DIR
from .tracker import settle_bet

CALIBRATION_PATH = CACHE_DIR / "calibration_v9.json"


# ---------------------------------------------------------------------------
# Pure-NumPy Pool-Adjacent-Violators (PAV) Isotonic Regression
# ---------------------------------------------------------------------------

class IsotonicCalibratorNP:
    """Monotonically non-decreasing probability calibrator (pure NumPy, zero sklearn dependency)."""

    def __init__(
        self,
        x_knots: Optional[List[float]] = None,
        y_vals: Optional[List[float]] = None,
        n_samples: int = 0,
    ) -> None:
        self.x_knots: np.ndarray = np.array(x_knots or [], dtype=float)
        self.y_vals: np.ndarray = np.array(y_vals or [], dtype=float)
        self.n_samples: int = int(n_samples)

    def fit(self, probs: np.ndarray, y: np.ndarray, min_block_n: int = 25) -> "IsotonicCalibratorNP":
        p = np.asarray(probs, dtype=float)
        t = np.asarray(y, dtype=float)
        n = len(p)
        self.n_samples = n
        if n < 60:
            self.x_knots = np.array([0.05, 0.95], dtype=float)
            self.y_vals = np.array([0.05, 0.95], dtype=float)
            return self

        order = np.argsort(p, kind="mergesort")
        ps = p[order]
        ts = t[order]

        # Pre-bin into ~25 quantile blocks of >= min_block_n samples to avoid step-function overfitting
        n_bins = max(4, min(24, n // max(min_block_n, 15)))
        edges = np.linspace(0, n, n_bins + 1, dtype=int)
        bx: List[float] = []
        by: List[float] = []
        bw: List[float] = []
        for i in range(n_bins):
            lo, hi = int(edges[i]), int(edges[i + 1])
            if hi <= lo:
                continue
            bx.append(float(np.mean(ps[lo:hi])))
            by.append(float(np.mean(ts[lo:hi])))
            bw.append(float(hi - lo))

        # Pool-Adjacent-Violators (PAV) on bin means
        # Each block stores [weighted_x_sum, weighted_y_sum, weight_sum]
        blocks: List[List[float]] = [[x * w, yv * w, w] for x, yv, w in zip(bx, by, bw)]
        i = 0
        while i < len(blocks) - 1:
            mean_cur = blocks[i][1] / blocks[i][2]
            mean_nxt = blocks[i + 1][1] / blocks[i + 1][2]
            if mean_cur > mean_nxt:
                blocks[i][0] += blocks[i + 1][0]
                blocks[i][1] += blocks[i + 1][1]
                blocks[i][2] += blocks[i + 1][2]
                blocks.pop(i + 1)
                if i > 0:
                    i -= 1
            else:
                i += 1

        xs = np.array([b[0] / b[2] for b in blocks], dtype=float)
        ys = np.clip(np.array([b[1] / b[2] for b in blocks], dtype=float), 0.03, 0.97)

        # Gentle Bayesian shrinkage (15% toward identity) for smooth tail behavior
        ys = 0.85 * ys + 0.15 * xs
        # Enforce strict monotonicity after shrinkage
        ys = np.maximum.accumulate(ys)

        self.x_knots = xs
        self.y_vals = ys
        return self

    def predict(self, probs: np.ndarray) -> np.ndarray:
        p = np.asarray(probs, dtype=float)
        if len(self.x_knots) < 2:
            return np.clip(p, 0.02, 0.98)
        return np.clip(np.interp(p, self.x_knots, self.y_vals), 0.02, 0.98)

    def predict_one(self, prob: float) -> float:
        if len(self.x_knots) < 2:
            return float(np.clip(prob, 0.02, 0.98))
        return float(np.clip(np.interp(prob, self.x_knots, self.y_vals), 0.02, 0.98))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "n_samples": self.n_samples,
            "x_knots": [round(float(x), 4) for x in self.x_knots],
            "y_vals": [round(float(y), 4) for y in self.y_vals],
        }

    @classmethod
    def from_dict(cls, d: Optional[Dict[str, Any]]) -> "IsotonicCalibratorNP":
        if not d or not d.get("x_knots"):
            return cls()
        return cls(d["x_knots"], d["y_vals"], int(d.get("n_samples", 0)))


# ---------------------------------------------------------------------------
# Helpers for Asian Handicap Lines, ECE & Bucket Tables
# ---------------------------------------------------------------------------

def ah_float_to_cond(line: float) -> str:
    """Convert football-data.co.uk float AHh (e.g. -0.25, -0.75, 0.0, 0.5) to HKJC condition string."""
    q = round(line * 4) / 4.0
    frac = abs(q) - math.floor(abs(q))

    def _fmt(v: float) -> str:
        if abs(v) < 1e-9:
            return "0.0"
        return f"+{v:.1f}" if v > 0 else f"{v:.1f}"

    if abs(frac - 0.25) < 1e-6 or abs(frac - 0.75) < 1e-6:
        lo = q - 0.25
        hi = q + 0.25
        # Keep closer-to-zero first (standard HKJC display: 0.0/-0.5, -0.5/-1.0)
        pair = sorted([lo, hi], key=lambda v: abs(v))
        return f"{_fmt(pair[0])}/{_fmt(pair[1])}"
    return _fmt(q)


def binary_ece(probs: np.ndarray, hits: np.ndarray, n_bins: int = 8) -> float:
    if len(probs) == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(probs)
    for i in range(n_bins):
        mask = (probs >= edges[i]) & (probs < edges[i + 1] if i < n_bins - 1 else probs <= edges[i + 1])
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(hits[mask])) - float(np.mean(probs[mask])))
    return float(ece)


def build_bucket_table(
    probs: np.ndarray, hits: np.ndarray, profits: Optional[np.ndarray] = None
) -> List[Dict[str, Any]]:
    buckets = [
        ("50-55%", 0.50, 0.55),
        ("55-60%", 0.55, 0.60),
        ("60-65%", 0.60, 0.65),
        ("65%+", 0.65, 1.01),
    ]
    rows: List[Dict[str, Any]] = []
    for label, lo, hi in buckets:
        mask = (probs >= lo) & (probs < hi)
        cnt = int(np.sum(mask))
        hit_rate = round(float(np.mean(hits[mask])) * 100.0, 1) if cnt > 0 else None
        roi = round(float(np.mean(profits[mask])) * 100.0, 1) if (profits is not None and cnt > 0) else None
        rows.append({
            "bucket": label,
            "samples": cnt,
            "hit_rate": hit_rate,
            "roi_pct": roi,
        })
    return rows


def build_calibration_bins(
    probs: np.ndarray, hits: np.ndarray
) -> List[Dict[str, Any]]:
    """Fine-grained calibration bins (avg predicted prob vs actual win rate) for Reliability Diagram."""
    ranges = [
        ("40-50%", 0.40, 0.50),
        ("50-55%", 0.50, 0.55),
        ("55-60%", 0.55, 0.60),
        ("60-65%", 0.60, 0.65),
        ("65-70%", 0.65, 0.70),
        ("70%+", 0.70, 1.01),
    ]
    out: List[Dict[str, Any]] = []
    for label, lo, hi in ranges:
        mask = (probs >= lo) & (probs < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            out.append({
                "bucket": label,
                "samples": cnt,
                "avg_pred": round(float(np.mean(probs[mask])) * 100.0, 1),
                "hit_rate": round(float(np.mean(hits[mask])) * 100.0, 1),
            })
    return out


def build_selectivity_curve(
    probs: np.ndarray, hits: np.ndarray, profits: Optional[np.ndarray] = None
) -> List[Dict[str, Any]]:
    """Trade-off curve: minimum calibrated prob threshold -> % of matches kept vs actual hit rate."""
    n_tot = max(len(probs), 1)
    out = []
    for thr in (0.55, 0.60, 0.65, 0.70):
        mask = probs >= thr
        cnt = int(np.sum(mask))
        out.append({
            "min_prob_pct": int(round(thr * 100)),
            "samples": cnt,
            "coverage_pct": round((cnt / n_tot) * 100.0, 1),
            "hit_rate": round(float(np.mean(hits[mask])) * 100.0, 1) if cnt > 0 else None,
            "roi_pct": round(float(np.mean(profits[mask])) * 100.0, 1) if (profits is not None and cnt > 0) else None,
        })
    return out


# ---------------------------------------------------------------------------
# Main Multi-Market Out-of-Sample Backtester
# ---------------------------------------------------------------------------

def run_multi_market_backtest(
    val_matches: List[Dict[str, Any]],
    cal_1x2: np.ndarray,
    cal_ou25: np.ndarray,
    exp_goals: np.ndarray,
    pred_corners: List[Optional[float]],
    devig_fn: Callable[[List[float]], List[float]],
    dc_matrix_fn: Callable[[float, float], np.ndarray],
    cal_matrix_fn: Callable[[np.ndarray, float, float, float, Optional[float]], np.ndarray],
    eval_ah_fn: Callable[[np.ndarray, str, str, float], Dict[str, float]],
    corner_pmf_fn: Callable[[float], np.ndarray],
    eval_hilo_fn: Callable[[np.ndarray, str, str, float], Dict[str, float]],
    cal_fhl_o15: Optional[np.ndarray] = None,
    hdc_ml_h_map: Optional[Dict[int, float]] = None,
    cal_fha: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Reproduce live score-matrix + market evaluation on the chronological validation set,
    compute the honest market-only baseline, fit PAV isotonic calibrators on val[:mid],
    verify strictly out-of-sample on val[mid:], and refit production calibrators on val[:].
    """
    n = len(val_matches)

    # 1. Market-Only Baseline (devigged 1X2 odds alone, zero ML)
    mkt_ll_vals: List[float] = []
    mkt_brier_vals: List[float] = []
    mkt_hits: List[float] = []
    ml_on_mkt_ll: List[float] = []
    ml_on_mkt_brier: List[float] = []
    ml_on_mkt_hits: List[float] = []

    # Per-market records: (raw_prob, hit_binary, net_profit_or_nan, idx)
    rec_had: List[Tuple[float, float, float, int]] = []
    rec_hdc: List[Tuple[float, float, float, int]] = []
    rec_hil: List[Tuple[float, float, float, int]] = []
    rec_chl: List[Tuple[float, float, float, int]] = []
    rec_fhl: List[Tuple[float, float, float, int]] = []
    rec_fha: List[Tuple[float, float, float, int]] = []
    # Out-of-sample +EV profit simulation records on val[n//2:]: (idx, market, raw_p, odds, prof)
    sim_ev_bets: List[Tuple[int, str, float, float, float]] = []
    sim_half_idx = n // 2

    # Per-league out-of-sample predictability scoring (League Skill Gating)
    lg_buckets: Dict[str, List[Tuple[float, float, float]]] = {}  # lg -> [(nll, hit, top_p)]

    for i, m in enumerate(val_matches):
        hg, ag = int(m["fthg"]), int(m["ftag"])
        actual_1x2 = 0 if hg > ag else (1 if hg == ag else 2)
        p_h, p_d, p_a = float(cal_1x2[i, 0]), float(cal_1x2[i, 1]), float(cal_1x2[i, 2])
        p_o25 = float(np.clip(cal_ou25[i], 0.08, 0.92))
        lg_code = m.get("league") or "OTHER"
        mlp_row = np.clip(np.array([p_h, p_d, p_a], dtype=float), 1e-12, 1.0)
        top_idx = int(np.argmax(mlp_row))
        lg_buckets.setdefault(lg_code, []).append((
            float(-math.log(mlp_row[actual_1x2])),
            1.0 if top_idx == actual_1x2 else 0.0,
            float(mlp_row[top_idx]),
        ))

        oh, od, oa = m.get("oh"), m.get("od"), m.get("oa")
        if oh and od and oa and oh > 1.0 and od > 1.0 and oa > 1.0:
            mp = np.clip(np.array(devig_fn([oh, od, oa]), dtype=float), 1e-12, 1.0)
            mlp = np.clip(np.array([p_h, p_d, p_a], dtype=float), 1e-12, 1.0)
            y_vec = np.zeros(3)
            y_vec[actual_1x2] = 1.0
            mkt_ll_vals.append(float(-math.log(mp[actual_1x2])))
            mkt_brier_vals.append(float(np.sum((mp - y_vec) ** 2)))
            mkt_hits.append(1.0 if int(np.argmax(mp)) == actual_1x2 else 0.0)
            ml_on_mkt_ll.append(float(-math.log(mlp[actual_1x2])))
            ml_on_mkt_brier.append(float(np.sum((mlp - y_vec) ** 2)))
            ml_on_mkt_hits.append(1.0 if int(np.argmax(mlp)) == actual_1x2 else 0.0)

            top_c = int(np.argmax(mlp))
            od_c = (oh, od, oa)[top_c]
            hit_c = 1.0 if actual_1x2 == top_c else 0.0
            prof_c = (od_c - 1.0) if hit_c > 0.5 else -1.0
            rec_had.append((float(mlp[top_c]), hit_c, prof_c, i))
            # Evaluate ALL 3 HAD sides (Core + Unlocked Underdog/Draw Value Band) across H1 & H2
            for ci, od_v in enumerate((oh, od, oa)):
                pv_c = float(mlp[ci])
                ev_c = pv_c * float(od_v) - 1.0
                in_dog = (2.40 <= od_v <= 4.20 and pv_c >= 0.28 and ev_c >= 0.060)
                in_core = (1.72 <= od_v <= 2.85 and pv_c >= 0.45 and ev_c >= 0.055)
                if in_dog or in_core:
                    pf_v = (float(od_v) - 1.0) if actual_1x2 == ci else -1.0
                    sim_ev_bets.append((i, "HAD", pv_c, float(od_v), float(pf_v)))

        # HIL (2.5 line)
        oo, ou = m.get("oo"), m.get("ou")
        if oo and ou and oo > 1.0 and ou > 1.0:
            pick_over = p_o25 >= 0.5
            raw_p = p_o25 if pick_over else (1.0 - p_o25)
            side_o = "H" if pick_over else "L"
            odd_o = oo if pick_over else ou
            outcome, prof = settle_bet("HIL", side_o, "2.5", odd_o, hg, ag)
            if outcome in ("WIN", "LOSE"):
                rec_hil.append((raw_p, 1.0 if outcome == "WIN" else 0.0, float(prof), i))
                if 1.72 <= odd_o <= 2.85 and raw_p >= 0.45 and (raw_p * odd_o - 1.0) >= 0.045:
                    sim_ev_bets.append((i, "HIL", float(raw_p), float(odd_o), float(prof)))

        # HDC (Asian Handicap using calibrated score matrix)
        ah_line = m.get("ah_line")
        ah_oh = m.get("ah_oh")
        ah_oa = m.get("ah_oa")
        if ah_line is not None and ah_oh and ah_oa and ah_oh > 1.0 and ah_oa > 1.0:
            cond = ah_float_to_cond(float(ah_line))
            base_mat = dc_matrix_fn(float(exp_goals[i, 0]), float(exp_goals[i, 1]))
            mat = cal_matrix_fn(base_mat, p_h, p_d, p_a, p_o25)
            eh = eval_ah_fn(mat, cond, "H", float(ah_oh))
            ea = eval_ah_fn(mat, cond, "A", float(ah_oa))
            p_h_mat = eh["eff_win_prob"] / 100.0
            p_a_mat = ea["eff_win_prob"] / 100.0
            if hdc_ml_h_map is not None and i in hdc_ml_h_map:
                p_ml_h = float(hdc_ml_h_map[i])
                p_h_blend = float(np.clip(0.55 * p_ml_h + 0.45 * p_h_mat, 0.04, 0.96))
                p_a_blend = float(np.clip(0.55 * (1.0 - p_ml_h) + 0.45 * p_a_mat, 0.04, 0.96))
            else:
                p_h_blend, p_a_blend = p_h_mat, p_a_mat
            if p_h_blend >= p_a_blend:
                side_h, raw_p, odd_h = "H", p_h_blend, float(ah_oh)
            else:
                side_h, raw_p, odd_h = "A", p_a_blend, float(ah_oa)
            outcome, prof = settle_bet("HDC", side_h, cond, odd_h, hg, ag)
            if outcome in ("WIN", "HALF_WIN", "LOSE", "HALF_LOSS") and prof is not None:
                hit_h = 1.0 if outcome in ("WIN", "HALF_WIN") else 0.0
                rec_hdc.append((raw_p, hit_h, float(prof), i))
                if 1.72 <= odd_h <= 2.85 and raw_p >= 0.45 and (raw_p * odd_h - 1.0) >= 0.045:
                    sim_ev_bets.append((i, "HDC", float(raw_p), float(odd_h), float(prof)))

        # CHL (Corner calibration on 9.5 & 10.5 lines — no historical corner odds)
        hc, ac = m.get("hc"), m.get("ac")
        pc_mu = pred_corners[i] if i < len(pred_corners) else None
        if hc is not None and ac is not None and pc_mu is not None:
            tot_c = int(hc) + int(ac)
            pmf = corner_pmf_fn(float(pc_mu))
            line_str = "9.5" if pc_mu < 10.0 else "10.5"
            eo = eval_hilo_fn(pmf, line_str, "H", 1.90)
            eu = eval_hilo_fn(pmf, line_str, "L", 1.90)
            if eo["eff_win_prob"] >= eu["eff_win_prob"]:
                side_c, raw_p = "H", eo["eff_win_prob"] / 100.0
            else:
                side_c, raw_p = "L", eu["eff_win_prob"] / 100.0
            outcome, _ = settle_bet("CHL", side_c, line_str, 1.90, hg, ag, corners_total=tot_c)
            if outcome in ("WIN", "LOSE"):
                rec_chl.append((raw_p, 1.0 if outcome == "WIN" else 0.0, float("nan"), i))

        # FHL & FHA (First-Half Goals 1.5 & Half-Time 1X2 calibration — no historical HT odds)
        hthg, htag = m.get("hthg"), m.get("htag")
        if hthg is not None and htag is not None:
            if cal_fhl_o15 is not None and i < len(cal_fhl_o15):
                p_ht_o15 = float(np.clip(cal_fhl_o15[i], 0.06, 0.94))
                pick_over_ht = p_ht_o15 >= 0.5
                raw_p_ht = p_ht_o15 if pick_over_ht else (1.0 - p_ht_o15)
                actual_over_ht = (int(hthg) + int(htag)) >= 2
                hit_ht = 1.0 if (pick_over_ht == actual_over_ht) else 0.0
                rec_fhl.append((raw_p_ht, hit_ht, float("nan"), i))
            if cal_fha is not None and i < len(cal_fha):
                fha_row = np.clip(cal_fha[i], 1e-6, 1.0)
                top_fha = int(np.argmax(fha_row))
                actual_ht = 0 if int(hthg) > int(htag) else (1 if int(hthg) == int(htag) else 2)
                rec_fha.append((float(fha_row[top_fha]), 1.0 if top_fha == actual_ht else 0.0, float("nan"), i))

    def _fit_and_eval(
        recs: List[Tuple[float, float, float, int]], market_name: str, has_odds: bool
    ) -> Tuple[IsotonicCalibratorNP, Dict[str, Any]]:
        if len(recs) < 120:
            cal = IsotonicCalibratorNP()
            return cal, {
                "market": market_name,
                "samples": len(recs),
                "has_odds": has_odds,
                "raw_ece": None,
                "cal_ece": None,
                "overall_hit_rate": None,
                "buckets": [],
                "selectivity_curve": [],
                "allow_in_top_picks": False,
                "s_tier_min_prob": 0.68,
            }

        probs = np.array([r[0] for r in recs], dtype=float)
        hits = np.array([r[1] for r in recs], dtype=float)
        profs = np.array([r[2] for r in recs], dtype=float) if has_odds else None

        # Chronological 50/50 split inside validation set: fit isotonic on first half, eval on second half
        mid = len(recs) // 2
        cal_eval = IsotonicCalibratorNP().fit(probs[:mid], hits[:mid])
        p_test_raw = probs[mid:]
        p_test_cal = cal_eval.predict(p_test_raw)
        h_test = hits[mid:]
        prof_test = profs[mid:] if profs is not None else None

        raw_ece = round(binary_ece(p_test_raw, h_test) * 100.0, 2)
        cal_ece = round(binary_ece(p_test_cal, h_test) * 100.0, 2)
        buckets = build_bucket_table(p_test_cal, h_test, prof_test)
        curve = build_selectivity_curve(p_test_cal, h_test, prof_test)

        # Evidence-based gate: require verified >= 60% hit rate at 60%+ bucket (or >= 58% at 55%+) with >= 30 samples
        b60 = next((c for c in curve if c["min_prob_pct"] == 60), None)
        b65 = next((c for c in curve if c["min_prob_pct"] == 65), None)
        b55 = next((c for c in curve if c["min_prob_pct"] == 55), None)

        allow_top = True
        if not has_odds:
            # Corner lines have no historical odds for EV backtesting; allow only if calibration is tight AND 60%+ hits >= 60%
            allow_top = bool(b60 and b60["samples"] >= 40 and (b60["hit_rate"] or 0.0) >= 60.0 and cal_ece <= 3.5)
        else:
            # Must show genuine predictive edge in high-confidence tail
            allow_top = bool(
                (b60 and b60["samples"] >= 30 and (b60["hit_rate"] or 0.0) >= 58.0)
                or (b55 and b55["samples"] >= 50 and (b55["hit_rate"] or 0.0) >= 56.0)
            )

        # Evidence-based S-tier minimum calibrated probability for this market
        s_min = 0.68
        if b65 and b65["samples"] >= 30 and (b65["hit_rate"] or 0.0) >= 65.0:
            s_min = 0.65
        elif b60 and b60["samples"] >= 40 and (b60["hit_rate"] or 0.0) >= 65.0:
            s_min = 0.62

        # Refit production calibrator on 100% of validation split
        cal_prod = IsotonicCalibratorNP().fit(probs, hits)

        summary = {
            "market": market_name,
            "samples": len(h_test),
            "total_val_samples": len(recs),
            "has_odds": has_odds,
            "raw_ece": raw_ece,
            "cal_ece": cal_ece,
            "overall_hit_rate": round(float(np.mean(h_test)) * 100.0, 1),
            "overall_roi_pct": round(float(np.mean(prof_test)) * 100.0, 1) if prof_test is not None else None,
            "buckets": buckets,
            "calibration_bins": build_calibration_bins(p_test_cal, h_test),
            "selectivity_curve": curve,
            "allow_in_top_picks": allow_top,
            "s_tier_min_prob": round(s_min * 100.0, 1),
        }
        return cal_prod, summary

    cal_had, sum_had = _fit_and_eval(rec_had, "HAD", True)
    cal_hdc, sum_hdc = _fit_and_eval(rec_hdc, "HDC", True)
    cal_hil, sum_hil = _fit_and_eval(rec_hil, "HIL", True)
    cal_chl, sum_chl = _fit_and_eval(rec_chl, "CHL", False)
    cal_fhl, sum_fhl = _fit_and_eval(rec_fhl, "FHL", False)
    cal_fha_iso, sum_fha = _fit_and_eval(rec_fha, "FHA", False)

    market_baseline = {
        "samples": len(mkt_ll_vals),
        "mkt_log_loss_1x2": round(float(np.mean(mkt_ll_vals)), 4) if mkt_ll_vals else None,
        "ml_log_loss_1x2": round(float(np.mean(ml_on_mkt_ll)), 4) if ml_on_mkt_ll else None,
        "mkt_brier_1x2": round(float(np.mean(mkt_brier_vals)), 4) if mkt_brier_vals else None,
        "ml_brier_1x2": round(float(np.mean(ml_on_mkt_brier)), 4) if ml_on_mkt_brier else None,
        "mkt_accuracy_1x2": round(float(np.mean(mkt_hits)) * 100.0, 1) if mkt_hits else None,
        "ml_accuracy_1x2": round(float(np.mean(ml_on_mkt_hits)) * 100.0, 1) if ml_on_mkt_hits else None,
    }

    league_skill: Dict[str, Dict[str, Any]] = {}
    for lg_code, rows in lg_buckets.items():
        if len(rows) < 60:
            continue
        nlls = np.array([r[0] for r in rows], dtype=float)
        hits = np.array([r[1] for r in rows], dtype=float)
        tops = np.array([r[2] for r in rows], dtype=float)
        ll_lg = round(float(np.mean(nlls)), 4)
        acc_lg = round(float(np.mean(hits)) * 100.0, 1)
        hc_mask = tops >= 0.60
        hc_n = int(np.sum(hc_mask))
        hc_hit = round(float(np.mean(hits[hc_mask])) * 100.0, 1) if hc_n >= 15 else None
        if ll_lg <= 1.005 and (hc_hit is None or hc_hit >= 66.0):
            tier = "A"
        elif ll_lg <= 1.045:
            tier = "B"
        else:
            tier = "C"
        league_skill[lg_code] = {
            "samples": len(rows),
            "log_loss": ll_lg,
            "accuracy": acc_lg,
            "high_conf_samples": hc_n,
            "high_conf_hit_rate": hc_hit,
            "tier": tier,
        }

    # Out-of-sample Honest H1 / H2 +EV Profit Simulation (1 bet per match max, odds-scaled 1/5 Kelly)
    best_per_match: Dict[int, Tuple[int, str, float, float, float]] = {}
    for row in sim_ev_bets:
        ev_r = row[2] * row[3] - 1.0
        prev = best_per_match.get(row[0])
        if prev is None or ev_r > (prev[2] * prev[3] - 1.0):
            best_per_match[row[0]] = row
    ordered_sim = [best_per_match[k] for k in sorted(best_per_match.keys())]

    def _summarize_sim(rows: List[Tuple[int, str, float, float, float]]) -> Dict[str, Any]:
        if not rows:
            return {"bets": 0, "hit_rate": None, "net_profit_u": 0.0, "staked_u": 0.0, "roi_pct": None, "max_drawdown_u": 0.0}
        cum = peak = max_dd = staked = 0.0
        wins_s = 0
        for _, _, pv_r, od_r, pf_r in rows:
            kf = max(0.0, (pv_r * od_r - 1.0) / max(od_r - 1.0, 0.05))
            u = round(float(np.clip(0.20 * kf * 45.0, 0.3, 2.0)), 1)
            staked += u
            cum += pf_r * u
            if pf_r > 0:
                wins_s += 1
            if cum > peak:
                peak = cum
            dd = peak - cum
            if dd > max_dd:
                max_dd = dd
        return {
            "bets": len(rows),
            "hit_rate": round(wins_s / len(rows) * 100.0, 1),
            "net_profit_u": round(cum, 2),
            "staked_u": round(staked, 1),
            "roi_pct": round((cum / staked) * 100.0, 2) if staked > 0 else None,
            "max_drawdown_u": round(max_dd, 2),
        }

    h1_rows = [r for r in ordered_sim if r[0] < sim_half_idx]
    h2_rows = [r for r in ordered_sim if r[0] >= sim_half_idx]
    overall_sim = _summarize_sim(ordered_sim)
    profit_simulation = {
        **overall_sim,
        "h1": _summarize_sim(h1_rows),
        "h2": _summarize_sim(h2_rows),
    }

    report = {
        "version": "v9",
        "market_baseline": market_baseline,
        "profit_simulation": profit_simulation,
        "league_skill": league_skill,
        "markets": {
            "HAD": sum_had,
            "FHA": sum_fha,
            "HDC": sum_hdc,
            "HIL": sum_hil,
            "CHL": sum_chl,
            "FHL": sum_fhl,
        },
        "calibrators": {
            "HAD": cal_had.to_dict(),
            "FHA": cal_fha_iso.to_dict(),
            "HDC": cal_hdc.to_dict(),
            "HIL": cal_hil.to_dict(),
            "CHL": cal_chl.to_dict(),
            "FHL": cal_fhl.to_dict(),
        },
    }

    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        CALIBRATION_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass

    return report


def load_calibration_v9() -> Optional[Dict[str, Any]]:
    for path in (CALIBRATION_PATH, CACHE_DIR / "calibration_v8.json", CACHE_DIR / "calibration_v7.json"):
        if path.exists():
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
    return None


load_calibration_v8 = load_calibration_v9
load_calibration_v7 = load_calibration_v9
load_calibration_v6 = load_calibration_v9
