"""
Live Odds Movement Tracker (Steam Detection) & Automated Prediction Result Tracker

Persists lightweight JSON ledgers inside `docs/data/` so GitHub Actions commits them
automatically every 15 minutes — zero external database required!
- `docs/data/odds_history.json`: Opening vs Latest odds per match (auto-pruned after 24h past kickoff)
- `docs/data/predictions_ledger.json`: Immutable log of locked pre-match Top Picks + Sniper Picks,
  automatically settled against official HKJC full-time scores & corner counts.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .data_fetcher import is_match_ended, is_match_started, parse_kickoff_ts

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "docs" / "data"
ODDS_HISTORY_PATH = DATA_DIR / "odds_history.json"
LEDGER_PATH = DATA_DIR / "predictions_ledger.json"


def _devig_simple(odds: List[float]) -> List[float]:
    inv = [1.0 / o for o in odds if o and o > 1.0]
    if len(inv) != len(odds) or not inv:
        return []
    s = sum(inv)
    return [x / s for x in inv]


def _parse_line_vals(cond: str) -> List[float]:
    if not cond:
        return []
    out = []
    for p in str(cond).split("/"):
        p = p.strip()
        if p:
            try:
                out.append(float(p))
            except ValueError:
                pass
    return out


# ---------------------------------------------------------------------------
# A. Live Odds Movement & Steam Detection Tracker
# ---------------------------------------------------------------------------

class OddsMovementTracker:
    """Tracks opening vs current odds per match and flags significant steam / drift moves."""

    def __init__(self, path: Path = ODDS_HISTORY_PATH) -> None:
        self.path = path
        self.records: Dict[str, Dict[str, Any]] = {}
        self.load()

    def load(self) -> None:
        if self.path.exists():
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    self.records = data
            except Exception:
                self.records = {}

    def save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(
                json.dumps(self.records, ensure_ascii=False, separators=(",", ":")),
                encoding="utf-8",
            )
        except Exception:
            pass

    @staticmethod
    def _extract_snapshot(match: Dict[str, Any]) -> Dict[str, Any]:
        odds = match.get("odds") or {}
        had = odds.get("HAD")
        hdc = (odds.get("HDC") or [None])[0]
        hil = (odds.get("HIL") or [None])[0]
        snap: Dict[str, Any] = {}
        if had and had.get("H") and had.get("D") and had.get("A"):
            snap["HAD"] = {"H": had["H"], "D": had["D"], "A": had["A"]}
        if hdc and hdc.get("H") and hdc.get("A"):
            snap["HDC"] = {"line": hdc["condition"], "H": hdc["H"], "A": hdc["A"]}
        if hil and hil.get("H") and hil.get("L"):
            snap["HIL"] = {"line": hil["condition"], "H": hil["H"], "L": hil["L"]}
        return snap

    @staticmethod
    def _extract_intl_probs(intl_summary: Optional[Dict[str, Any]]) -> Optional[Dict[str, float]]:
        if not intl_summary:
            return None
        items = [
            it for it in (intl_summary.get("intl_odds") or [])
            if it.get("prob_H") and it.get("prob_D") and it.get("prob_A")
        ]
        if not items:
            return None
        hs = sorted(float(it["prob_H"]) for it in items)
        ds = sorted(float(it["prob_D"]) for it in items)
        as_ = sorted(float(it["prob_A"]) for it in items)
        mid = len(items) // 2
        ph, pd, pa = hs[mid], ds[mid], as_[mid]
        tot = max(ph + pd + pa, 1e-6)
        return {
            "H": round(ph / tot * 100.0, 2),
            "D": round(pd / tot * 100.0, 2),
            "A": round(pa / tot * 100.0, 2),
        }

    def update_and_analyze(
        self,
        matches: List[Dict[str, Any]],
        now_ts: Optional[float] = None,
        intl_summaries: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> Dict[str, Dict[str, Any]]:
        """Update opening/current HKJC & external sharp odds, detect Sharp Lead Steam, return movement per match_id."""
        now = time.time() if now_ts is None else now_ts
        movements: Dict[str, Dict[str, Any]] = {}

        for m in matches:
            mid = str(m.get("id") or "")
            if not mid:
                continue
            snap = self._extract_snapshot(m)
            if not snap:
                continue
            intl_p = self._extract_intl_probs((intl_summaries or {}).get(mid))
            ko_ts = m.get("kickOffTs") or parse_kickoff_ts(m.get("kickOffTime"))
            rec = self.records.get(mid)
            if rec is None:
                rec = {
                    "frontEndId": m.get("frontEndId") or "",
                    "kickOffTs": ko_ts,
                    "first_seen": round(now, 1),
                    "last_seen": round(now, 1),
                    "opening": snap,
                    "current": snap,
                    "intl_opening": intl_p,
                    "intl_current": intl_p,
                    "updates": 1,
                }
                self.records[mid] = rec
            else:
                rec["last_seen"] = round(now, 1)
                if ko_ts:
                    rec["kickOffTs"] = ko_ts
                # Keep opening odds immutable; update current odds
                if rec.get("current") != snap:
                    rec["current"] = snap
                    rec["updates"] = int(rec.get("updates", 1)) + 1
                if intl_p:
                    if not rec.get("intl_opening"):
                        rec["intl_opening"] = intl_p
                    rec["intl_current"] = intl_p

            movements[mid] = self._compute_movement(rec, m)

        # Prune entries whose kickoff was > 24 hours ago (keeps file ultra-small)
        prune_keys = []
        for mid, rec in self.records.items():
            ko = rec.get("kickOffTs") or rec.get("last_seen") or 0
            if ko and (now - ko) > 24 * 3600:
                prune_keys.append(mid)
        for k in prune_keys:
            self.records.pop(k, None)

        self.save()
        return movements

    @staticmethod
    def _compute_movement(rec: Dict[str, Any], match: Dict[str, Any]) -> Dict[str, Any]:
        op = rec.get("opening") or {}
        cu = rec.get("current") or {}
        home_ch = (match.get("homeTeam") or {}).get("name_ch") or "主隊"
        away_ch = (match.get("awayTeam") or {}).get("name_ch") or "客隊"

        had_delta = {"H": 0.0, "D": 0.0, "A": 0.0}
        had_changes: Dict[str, Dict[str, Any]] = {}
        alerts: List[Dict[str, Any]] = []
        steam_side: Optional[str] = None
        steam_delta_pct: float = 0.0

        op_had = op.get("HAD")
        cu_had = cu.get("HAD")
        if op_had and cu_had:
            p0 = _devig_simple([op_had["H"], op_had["D"], op_had["A"]])
            p1 = _devig_simple([cu_had["H"], cu_had["D"], cu_had["A"]])
            if len(p0) == 3 and len(p1) == 3:
                for idx, (code, label) in enumerate([("H", f"主勝({home_ch})"), ("D", "和局"), ("A", f"客勝({away_ch})")]):
                    d_pct = round((p1[idx] - p0[idx]) * 100.0, 2)
                    had_delta[code] = d_pct
                    had_changes[code] = {
                        "open": op_had[code],
                        "now": cu_had[code],
                        "delta_prob_pct": d_pct,
                    }
                    if d_pct >= 3.0 and d_pct > steam_delta_pct:
                        steam_delta_pct = d_pct
                        steam_side = code
                    if d_pct >= 3.0:
                        alerts.append({
                            "type": "steam",
                            "market": "HAD",
                            "side": code,
                            "text": f"🔥 急跌水：{label} {op_had[code]} → {cu_had[code]}（隱含勝率 +{d_pct:.1f}%）",
                            "delta_prob_pct": d_pct,
                        })
                    elif d_pct <= -3.5:
                        alerts.append({
                            "type": "drift",
                            "market": "HAD",
                            "side": code,
                            "text": f"⚠️ 明顯升水：{label} {op_had[code]} → {cu_had[code]}（隱含勝率 {d_pct:.1f}%）",
                            "delta_prob_pct": d_pct,
                        })

        # Check HIL (Over/Under) main line odds shift if same line
        op_hil = op.get("HIL")
        cu_hil = cu.get("HIL")
        hil_delta_over = 0.0
        if op_hil and cu_hil and op_hil.get("line") == cu_hil.get("line"):
            p0 = _devig_simple([op_hil["H"], op_hil["L"]])
            p1 = _devig_simple([cu_hil["H"], cu_hil["L"]])
            if len(p0) == 2 and len(p1) == 2:
                hil_delta_over = round((p1[0] - p0[0]) * 100.0, 2)
                if hil_delta_over >= 3.5:
                    alerts.append({
                        "type": "steam",
                        "market": "HIL",
                        "side": "H",
                        "text": f"🔥 大波跌水：入球大({cu_hil['line']}) {op_hil['H']} → {cu_hil['H']}（+{hil_delta_over:.1f}%）",
                        "delta_prob_pct": hil_delta_over,
                    })
                elif hil_delta_over <= -3.5:
                    alerts.append({
                        "type": "steam",
                        "market": "HIL",
                        "side": "L",
                        "text": f"🔥 細波跌水：入球細({cu_hil['line']}) {op_hil['L']} → {cu_hil['L']}（+{abs(hil_delta_over):.1f}%）",
                        "delta_prob_pct": abs(hil_delta_over),
                    })

        # Detect External Sharp Lead Steam (international bookmaker steamed >= +3% while HKJC hasn't moved)
        intl_delta = {"H": 0.0, "D": 0.0, "A": 0.0}
        sharp_lead_steam = False
        sharp_lead_side: Optional[str] = None
        sharp_lead_delta_pct = 0.0
        iop = rec.get("intl_opening")
        icu = rec.get("intl_current")
        if iop and icu:
            for code, label in (("H", f"主勝({home_ch})"), ("D", "和局"), ("A", f"客勝({away_ch})")):
                id_pct = round(float(icu.get(code, 0.0)) - float(iop.get(code, 0.0)), 2)
                intl_delta[code] = id_pct
                if id_pct >= 3.0 and had_delta.get(code, 0.0) < 1.0 and id_pct > sharp_lead_delta_pct:
                    sharp_lead_steam = True
                    sharp_lead_side = code
                    sharp_lead_delta_pct = id_pct
                    alerts.insert(0, {
                        "type": "sharp_lead_steam",
                        "market": "HAD",
                        "side": code,
                        "text": f"外圍領先急跌水（馬會慢盤）：{label} 外圍勝率 +{id_pct:.1f}%，馬會尚未跟水",
                        "delta_prob_pct": id_pct,
                    })

        return {
            "tracked_since": rec.get("first_seen"),
            "updates": rec.get("updates", 1),
            "had_delta_pct": had_delta,
            "had_changes": had_changes,
            "intl_delta_pct": intl_delta,
            "hil_delta_over_pct": hil_delta_over,
            "steam_side": steam_side,
            "steam_delta_pct": round(steam_delta_pct, 2),
            "sharp_lead_steam": sharp_lead_steam,
            "sharp_lead_side": sharp_lead_side,
            "sharp_lead_delta_pct": round(sharp_lead_delta_pct, 2),
            "has_steam": any(a["type"] in ("steam", "sharp_lead_steam") for a in alerts),
            "has_drift": any(a["type"] == "drift" for a in alerts),
            "alerts": alerts,
        }


# ---------------------------------------------------------------------------
# C. Automated Live Prediction Result Tracker & Exact HKJC Settlement
# ---------------------------------------------------------------------------

def settle_bet(
    market: str,
    side: str,
    line: Optional[str],
    odds: float,
    ft_h: int,
    ft_a: int,
    ht_h: Optional[int] = None,
    ht_a: Optional[int] = None,
    corners_total: Optional[int] = None,
    ht_corners_total: Optional[int] = None,
) -> Tuple[Optional[str], Optional[float]]:
    """
    Settle a single bet against official FT/HT/Corner results.
    Returns (outcome, net_profit_units) where stake = 1.0 unit:
      outcome in {"WIN", "HALF_WIN", "PUSH", "HALF_LOSS", "LOSE"} or (None, None) if missing data.
    """
    m = (market or "").upper()
    s = (side or "").upper()

    if m == "HAD":
        actual = "H" if ft_h > ft_a else ("D" if ft_h == ft_a else "A")
        return ("WIN", round(odds - 1.0, 3)) if s == actual else ("LOSE", -1.0)

    if m == "FHA":
        if ht_h is None or ht_a is None:
            return None, None
        actual = "H" if ht_h > ht_a else ("D" if ht_h == ht_a else "A")
        return ("WIN", round(odds - 1.0, 3)) if s == actual else ("LOSE", -1.0)

    if m == "HDC":
        vals = _parse_line_vals(line or "")
        if not vals:
            return None, None
        diff = (ft_h - ft_a) if s == "H" else (ft_a - ft_h)
        total_ret = 0.0
        w = 1.0 / len(vals)
        for h in vals:
            eff_h = h if s == "H" else -h
            adj = diff + eff_h
            if adj > 1e-9:
                total_ret += w * odds
            elif abs(adj) <= 1e-9:
                total_ret += w * 1.0
        net = round(total_ret - 1.0, 3)
        return _classify_net(net, odds), net

    if m in ("HIL", "CHL", "FHL", "FCH"):
        vals = _parse_line_vals(line or "")
        if not vals:
            return None, None
        if m == "HIL":
            tot = ft_h + ft_a
        elif m == "FHL":
            if ht_h is None or ht_a is None:
                return None, None
            tot = ht_h + ht_a
        elif m == "FCH":
            if ht_corners_total is None or ht_corners_total < 0:
                return None, None
            tot = ht_corners_total
        else:
            if corners_total is None or corners_total < 0:
                return None, None
            tot = corners_total
        total_ret = 0.0
        w = 1.0 / len(vals)
        for t in vals:
            adj = (tot - t) if s == "H" else (t - tot)
            if adj > 1e-9:
                total_ret += w * odds
            elif abs(adj) <= 1e-9:
                total_ret += w * 1.0
        net = round(total_ret - 1.0, 3)
        return _classify_net(net, odds), net

    return None, None


def _classify_net(net: float, odds: float) -> str:
    if net >= (odds - 1.0) - 0.01:
        return "WIN"
    if net > 0.01:
        return "HALF_WIN"
    if abs(net) <= 0.01:
        return "PUSH"
    if net > -0.99:
        return "HALF_LOSS"
    return "LOSE"


class PredictionTracker:
    """Locks pre-match Top Picks & Sniper Picks and settles them automatically after full time."""

    def __init__(self, path: Path = LEDGER_PATH) -> None:
        self.path = path
        self.entries: List[Dict[str, Any]] = []
        self.load()

    def load(self) -> None:
        if self.path.exists():
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(data, list):
                    self.entries = data
            except Exception:
                self.entries = []

    def save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            # Keep most recent 300 entries
            trimmed = self.entries[-300:]
            self.path.write_text(
                json.dumps(trimmed, ensure_ascii=False, separators=(",", ":")),
                encoding="utf-8",
            )
        except Exception:
            pass

    def record_picks(self, picks: List[Dict[str, Any]], now_ts: Optional[float] = None) -> int:
        """Lock upcoming S/A picks within the pre-kickoff window (<= 2h or confirmed lineups), capped at 6.0u/day."""
        now = time.time() if now_ts is None else now_ts
        existing_ids = {str(e.get("match_id")) for e in self.entries}
        daily_units: Dict[str, float] = {}
        for e in self.entries:
            dk = str(e.get("kickOffTime") or "")[:10]
            if dk:
                daily_units[dk] = daily_units.get(dk, 0.0) + float(e.get("stake_units") or 1.0)
        added = 0

        for p in picks[:10]:
            mid = str(p.get("match_id") or "")
            if not mid or mid in existing_ids:
                continue
            tier = (p.get("sniper_tier") or {}).get("tier") or "A"
            if tier == "NO_BET":
                continue
            if is_match_ended(p.get("status"), p.get("kickOffTime"), now_ts=now):
                continue
            if is_match_started(p.get("kickOffTime"), p.get("status"), False, now_ts=now):
                continue
            bp = p.get("best_pick") or {}
            if not bp.get("market") or not bp.get("odds"):
                continue

            ko_ts_val = p.get("kickOffTs") or parse_kickoff_ts(p.get("kickOffTime"))
            lead_h = round(max(0.0, (float(ko_ts_val) - now) / 3600.0), 1) if ko_ts_val else None
            lineup_ok = bool(p.get("lineup_confirmed"))
            # v9 Pre-Kickoff Lock Window: only lock within <= 2.0h of kickoff or once starting XI is confirmed
            if not lineup_ok and (lead_h is None or lead_h > 2.0):
                continue

            stake_u = float(bp.get("suggested_units") or 1.0)
            day_key = str(p.get("kickOffTime") or "")[:10]
            if day_key and (daily_units.get(day_key, 0.0) + stake_u) > 5.0:
                continue

            self.entries.append({
                "match_id": mid,
                "frontEndId": p.get("frontEndId") or "",
                "kickOffTime": p.get("kickOffTime") or "",
                "kickOffTs": ko_ts_val,
                "recorded_at": round(now, 1),
                "lead_hours": lead_h,
                "lineup_confirmed": lineup_ok,
                "sharp_edge_pct": bp.get("sharp_edge_pct"),
                "market_vig_pct": bp.get("market_vig_pct"),
                "tournament": (p.get("tournament") or {}).get("name_ch") or "",
                "home_ch": (p.get("homeTeam") or {}).get("name_ch") or "",
                "away_ch": (p.get("awayTeam") or {}).get("name_ch") or "",
                "tier": tier,
                "tier_label": (p.get("sniper_tier") or {}).get("label") or "精選重心",
                "market": bp["market"],
                "market_ch": bp.get("market_ch") or bp["market"],
                "side": bp.get("code") or bp.get("side") or "",
                "line": bp.get("line"),
                "selection": bp.get("selection") or "",
                "odds": float(bp["odds"]),
                "closing_odds": float(bp["odds"]),
                "clv_pct": 0.0,
                "stake_units": stake_u,
                "prob": float(bp.get("prob") or 0.0),
                "ev": float(bp.get("ev") or 0.0),
                "confidence_pct": int(p.get("confidence_pct") or 0),
                "status": "pending",
                "outcome": None,
                "profit": None,
                "ft_score": None,
                "corners": None,
                "settled_at": None,
            })
            existing_ids.add(mid)
            if day_key:
                daily_units[day_key] = daily_units.get(day_key, 0.0) + stake_u
            added += 1
            if added >= 6:
                break

        if added:
            self.save()
        return added

    @staticmethod
    def _lookup_live_odds(match: Dict[str, Any], market: str, side: str, line: Optional[str]) -> Optional[float]:
        odds = match.get("odds") or {}
        mk = (market or "").upper()
        sd = (side or "").upper()
        if mk in ("HAD", "FHA"):
            pool = odds.get(mk) or {}
            v = pool.get(sd)
            return float(v) if v and float(v) > 1.0 else None
        if mk in ("HDC", "HIL", "CHL", "FHL", "FCH"):
            lines = odds.get(mk) or []
            for ln in lines:
                if line is None or str(ln.get("condition") or "").strip() == str(line).strip():
                    v = ln.get(sd)
                    if v and float(v) > 1.0:
                        return float(v)
        return None

    def update_closing_odds(self, matches: List[Dict[str, Any]], now_ts: Optional[float] = None) -> int:
        """Update pre-kickoff closing odds and CLV% for pending entries; freezes automatically once match starts."""
        now = time.time() if now_ts is None else now_ts
        by_id = {str(m.get("id") or ""): m for m in matches if m.get("id")}
        updated = 0
        for e in self.entries:
            if e.get("status") != "pending":
                continue
            if is_match_started(e.get("kickOffTime"), None, False, now_ts=now):
                continue
            m = by_id.get(str(e.get("match_id") or ""))
            if not m:
                continue
            cur = self._lookup_live_odds(m, e.get("market") or "", e.get("side") or "", e.get("line"))
            if cur and cur > 1.0:
                locked = float(e.get("odds") or 0.0)
                if locked > 1.0:
                    clv = round(((locked / cur) - 1.0) * 100.0, 2)
                    if e.get("closing_odds") != cur or e.get("clv_pct") != clv:
                        e["closing_odds"] = round(cur, 3)
                        e["clv_pct"] = clv
                        updated += 1
        if updated:
            self.save()
        return updated

    def settle_pending(
        self, official_results: Dict[str, Dict[str, Any]], now_ts: Optional[float] = None
    ) -> int:
        """Settle all pending entries whose match_id or frontEndId appears in official_results."""
        now = time.time() if now_ts is None else now_ts
        by_fe = {str(v.get("frontEndId")): v for v in official_results.values() if v.get("frontEndId")}
        settled_cnt = 0

        for e in self.entries:
            if e.get("status") != "pending":
                continue
            res = official_results.get(str(e["match_id"])) or by_fe.get(str(e.get("frontEndId")))
            if not res or res.get("ft_h") is None or res.get("ft_a") is None:
                continue
            outcome, profit = settle_bet(
                e["market"], e["side"], e.get("line"), float(e["odds"]),
                int(res["ft_h"]), int(res["ft_a"]),
                res.get("ht_h"), res.get("ht_a"),
                res.get("corners_total"), res.get("ht_corners_total"),
            )
            if outcome is None:
                continue
            e["status"] = "settled"
            e["outcome"] = outcome
            e["profit"] = profit
            e["ft_score"] = f"{res['ft_h']}-{res['ft_a']}"
            e["corners"] = res.get("corners_total")
            e["settled_at"] = round(now, 1)
            settled_cnt += 1

        if settled_cnt:
            self.save()
        return settled_cnt

    def build_summary(self) -> Dict[str, Any]:
        settled = [e for e in self.entries if e.get("status") == "settled"]
        pending = [e for e in self.entries if e.get("status") == "pending"]

        wins = sum(1 for e in settled if e.get("outcome") in ("WIN", "HALF_WIN"))
        pushes = sum(1 for e in settled if e.get("outcome") == "PUSH")
        losses = sum(1 for e in settled if e.get("outcome") in ("LOSE", "HALF_LOSS"))
        decided = wins + losses
        hit_rate = round((wins / decided) * 100.0, 1) if decided > 0 else None
        total_profit = round(sum(float(e.get("profit") or 0.0) for e in settled), 2)
        roi = round((total_profit / len(settled)) * 100.0, 1) if settled else None

        # Tier S specific hit rate
        s_settled = [e for e in settled if e.get("tier") == "S"]
        s_wins = sum(1 for e in s_settled if e.get("outcome") in ("WIN", "HALF_WIN"))
        s_decided = sum(1 for e in s_settled if e.get("outcome") != "PUSH")
        s_hit = round((s_wins / s_decided) * 100.0, 1) if s_decided > 0 else None

        # By market breakdown
        by_market: Dict[str, Dict[str, Any]] = {}
        for e in settled:
            mk = e.get("market_ch") or e.get("market") or "其他"
            if mk not in by_market:
                by_market[mk] = {"market": mk, "wins": 0, "pushes": 0, "losses": 0, "profit": 0.0}
            if e.get("outcome") in ("WIN", "HALF_WIN"):
                by_market[mk]["wins"] += 1
            elif e.get("outcome") == "PUSH":
                by_market[mk]["pushes"] += 1
            else:
                by_market[mk]["losses"] += 1
            by_market[mk]["profit"] = round(by_market[mk]["profit"] + float(e.get("profit") or 0.0), 2)

        market_stats = []
        for mk, st in by_market.items():
            dec = st["wins"] + st["losses"]
            st["hit_rate"] = round((st["wins"] / dec) * 100.0, 1) if dec > 0 else None
            market_stats.append(st)

        recent_form = [e.get("outcome") for e in settled[-10:]]
        recent_10_profit_u = round(sum(float(e.get("profit") or 0.0) for e in settled[-10:]), 2)
        drawdown_brake_active = bool(len(settled) >= 5 and recent_10_profit_u <= -4.0)

        # CLV (Closing Line Value) summary across tracked entries with observed closing odds
        clv_vals = [float(e["clv_pct"]) for e in self.entries if e.get("clv_pct") is not None]
        avg_clv = round(sum(clv_vals) / len(clv_vals), 2) if clv_vals else None
        pos_clv_rate = round((sum(1 for v in clv_vals if v > 0.0) / len(clv_vals)) * 100.0, 1) if clv_vals else None

        # Equity curve (cumulative flat-stake profit in units across settled matches)
        equity_curve: List[Dict[str, Any]] = []
        cum = 0.0
        for idx, e in enumerate(settled, start=1):
            prof = float(e.get("profit") or 0.0)
            cum = round(cum + prof, 2)
            equity_curve.append({
                "n": idx,
                "frontEndId": e.get("frontEndId") or "",
                "match": f"{e.get('home_ch') or ''} vs {e.get('away_ch') or ''}",
                "outcome": e.get("outcome"),
                "profit": round(prof, 2),
                "cum_profit": cum,
            })

        # Ensure lead_hours is populated for display on all recent records
        recent_records = []
        for e in reversed(self.entries[-35:]):
            rec = dict(e)
            if rec.get("lead_hours") is None and rec.get("kickOffTs") and rec.get("recorded_at"):
                rec["lead_hours"] = round(max(0.0, (float(rec["kickOffTs"]) - float(rec["recorded_at"])) / 3600.0), 1)
            recent_records.append(rec)

        # Weighted (1/4 Kelly tiered stake) ROI vs flat ROI + Golden Odds Band (>= 1.70, EV >= 2.5%) live stats
        w_staked = sum(float(e.get("stake_units") or 1.0) for e in settled)
        w_profit = round(sum(float(e.get("profit") or 0.0) * float(e.get("stake_units") or 1.0) for e in settled), 2)
        w_roi = round((w_profit / w_staked) * 100.0, 1) if w_staked > 0 else None

        gold_settled = [
            e for e in settled
            if float(e.get("odds") or 0.0) >= 1.70 and float(e.get("ev") or 0.0) >= 2.5
        ]
        g_wins = sum(1 for e in gold_settled if e.get("outcome") in ("WIN", "HALF_WIN"))
        g_decided = sum(1 for e in gold_settled if e.get("outcome") != "PUSH")
        g_profit = round(sum(float(e.get("profit") or 0.0) for e in gold_settled), 2)
        high_roi_band = {
            "samples": len(gold_settled),
            "wins": g_wins,
            "losses": max(0, g_decided - g_wins),
            "hit_rate": round((g_wins / g_decided) * 100.0, 1) if g_decided > 0 else None,
            "profit": g_profit,
            "roi_pct": round((g_profit / len(gold_settled)) * 100.0, 1) if gold_settled else None,
        }

        return {
            "total_tracked": len(self.entries),
            "settled_count": len(settled),
            "pending_count": len(pending),
            "wins": wins,
            "pushes": pushes,
            "losses": losses,
            "hit_rate": hit_rate,
            "s_tier_hit_rate": s_hit,
            "s_tier_settled": len(s_settled),
            "total_profit": total_profit,
            "roi_pct": roi,
            "weighted_profit": w_profit,
            "weighted_roi_pct": w_roi,
            "high_roi_band": high_roi_band,
            "avg_clv_pct": avg_clv,
            "positive_clv_rate": pos_clv_rate,
            "clv_samples": len(clv_vals),
            "equity_curve": equity_curve,
            "recent_10_outcomes": recent_form,
            "recent_10_profit_u": recent_10_profit_u,
            "drawdown_brake_active": drawdown_brake_active,
            "by_market": market_stats,
            "records": recent_records,
        }
