"""
Static Snapshot Exporter for GitHub Pages (24/7 Free Cloud Hosting)
Fetches live HKJC 7-market odds (ended matches filtered out), rolling 6-season historical data,
ESPN standings & recent 5-match form, tracks live odds movement (steam/drift), runs the 6-model
v5 Regime-Specialized ML + Sniper Tier engine across all active matches, locks & settles live
prediction results against official HKJC results, and exports a self-contained static site into `docs/`.
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .data_fetcher import data_hub, is_match_ended, is_match_started, normalize_team_name, parse_kickoff_ts
from .news_intel import news_engine
from .predictor import FootballPredictorEngine
from .tracker import OddsMovementTracker, PredictionTracker

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"
DOCS_DIR = BASE_DIR / "docs"
DATA_OUT_DIR = DOCS_DIR / "data"
LAST_ODDS_CACHE_PATH = DATA_OUT_DIR / "last_odds_cache.json"
TARGET_7_MARKETS = ("HAD", "FHA", "HDC", "HIL", "FHL", "CHL", "FCH")
MAX_CARRYOVER_AGE_SEC = 6 * 3600.0


def _has_market_odds(odds_dict: Dict[str, Any], mk: str) -> bool:
    val = (odds_dict or {}).get(mk)
    if mk in ("HAD", "FHA"):
        return bool(isinstance(val, dict) and (val.get("H") or val.get("D") or val.get("A")))
    return bool(isinstance(val, list) and len(val) > 0)


def merge_suspended_odds_with_cache(
    live_matches: List[Dict[str, Any]],
    prev_cache: Dict[str, Dict[str, Any]],
    official_results: Any = None,
    now_ts: Optional[float] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """
    Preserve last-known open odds across temporary HKJC suspensions (封盤):
    1) Per-market carry-over: if 1..6 markets temporarily vanish/suspend while the match is active,
       restore last-known open odds and mark them in `suspended_markets`.
    2) Full-match carry-over: if an active match temporarily disappears from HKJC GraphQL during
       a brief full suspension (and is NOT ended / NOT settled in official_results), carry it over
       with `odds_suspended=True` and `suspended_markets=["ALL"]`.
    """
    now = time.time() if now_ts is None else now_ts
    settled_keys: set = set()
    if isinstance(official_results, dict):
        for k, v in official_results.items():
            settled_keys.add(str(k))
            if isinstance(v, dict):
                if v.get("id"):
                    settled_keys.add(str(v["id"]))
                if v.get("frontEndId"):
                    settled_keys.add(str(v["frontEndId"]))
    elif isinstance(official_results, list):
        for v in official_results:
            if isinstance(v, dict):
                if v.get("id"):
                    settled_keys.add(str(v["id"]))
                if v.get("frontEndId"):
                    settled_keys.add(str(v["frontEndId"]))

    merged: List[Dict[str, Any]] = []
    next_cache: Dict[str, Dict[str, Any]] = {}
    seen_ids: set = set()

    for raw_m in live_matches:
        mid = str(raw_m.get("id") or "")
        if not mid:
            continue
        seen_ids.add(mid)
        m = copy.deepcopy(raw_m)
        prev = prev_cache.get(mid) if isinstance(prev_cache, dict) else None
        prev_odds = (prev.get("odds") or {}) if isinstance(prev, dict) else {}
        cur_odds = m.get("odds") or {}
        susp_mkts = set(x for x in (m.get("suspended_markets") or []) if x != "ALL")

        any_live_open = False
        restored_any = False
        updated_cache_odds: Dict[str, Any] = {}

        for mk in TARGET_7_MARKETS:
            if _has_market_odds(cur_odds, mk):
                updated_cache_odds[mk] = copy.deepcopy(cur_odds[mk])
                if mk not in susp_mkts:
                    any_live_open = True
            elif _has_market_odds(prev_odds, mk):
                cur_odds[mk] = copy.deepcopy(prev_odds[mk])
                updated_cache_odds[mk] = copy.deepcopy(prev_odds[mk])
                susp_mkts.add(mk)
                restored_any = True
            else:
                updated_cache_odds[mk] = None if mk in ("HAD", "FHA") else []

        m["odds"] = cur_odds
        has_any_after = any(_has_market_odds(cur_odds, mk) for mk in TARGET_7_MARKETS)
        if not has_any_after:
            # Brand-new fixture HKJC has never opened odds for yet: do not render an empty shell
            continue

        match_all_susp = bool(m.get("odds_suspended") and not any_live_open)
        if match_all_susp:
            m["odds_suspended"] = True
            m["suspended_markets"] = ["ALL"] if not susp_mkts else sorted(susp_mkts)
            m["last_open_at"] = (prev.get("updated_at") if isinstance(prev, dict) else None) or now
        else:
            m["odds_suspended"] = False
            m["suspended_markets"] = sorted(susp_mkts)
            m["last_open_at"] = (prev.get("updated_at") if (restored_any and isinstance(prev, dict)) else now)

        merged.append(m)
        next_cache[mid] = {
            "id": mid,
            "frontEndId": m.get("frontEndId") or "",
            "matchDate": m.get("matchDate") or "",
            "kickOffTime": m.get("kickOffTime") or "",
            "kickOffTs": m.get("kickOffTs") or parse_kickoff_ts(m.get("kickOffTime")),
            "status": m.get("status") or "",
            "inplay": bool(m.get("inplay")),
            "homeTeam": copy.deepcopy(m.get("homeTeam") or {}),
            "awayTeam": copy.deepcopy(m.get("awayTeam") or {}),
            "tournament": copy.deepcopy(m.get("tournament") or {}),
            "runningResult": copy.deepcopy(m.get("runningResult")),
            "odds": updated_cache_odds,
            "updated_at": round(now, 1) if any_live_open else float((prev.get("updated_at") if isinstance(prev, dict) else now) or now),
        }

    # Carry over active matches that temporarily vanished from HKJC GraphQL during full suspension
    for mid, prev in (prev_cache or {}).items():
        if mid in seen_ids or not isinstance(prev, dict):
            continue
        fid = str(prev.get("frontEndId") or "")
        if mid in settled_keys or (fid and fid in settled_keys):
            continue
        if is_match_ended(prev.get("status"), prev.get("kickOffTime"), now_ts=now):
            continue
        prev_upd = float(prev.get("updated_at") or 0.0)
        if prev_upd > 0 and (now - prev_upd) > MAX_CARRYOVER_AGE_SEC:
            continue
        prev_odds = prev.get("odds") or {}
        if not any(_has_market_odds(prev_odds, mk) for mk in TARGET_7_MARKETS):
            continue

        carried = copy.deepcopy(prev)
        carried["inplay"] = is_match_started(
            carried.get("kickOffTime"), carried.get("status"), bool(carried.get("inplay")), now_ts=now
        )
        carried["odds_suspended"] = True
        carried["suspended_markets"] = ["ALL"]
        carried["last_open_at"] = prev_upd or now
        merged.append(carried)
        next_cache[mid] = prev

    merged.sort(key=lambda x: x.get("kickOffTime") or "")
    return merged, next_cache


async def export_all() -> Dict[str, Any]:
    await data_hub.ensure_initialized()
    predictor = FootballPredictorEngine(data_hub)
    metrics = await asyncio.to_thread(predictor.train_or_load)

    now = time.time()
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    DATA_OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Fetch live HKJC matches + recent official results in parallel so suspension carry-over never resurrects finished matches
    res, official_results = await asyncio.gather(
        data_hub.get_hkjc_matches(force=True),
        data_hub.fetch_hkjc_historic_results(days_back=4),
        return_exceptions=True,
    )
    if isinstance(res, Exception):
        res = {"matches": [], "source": "Error", "error": str(res)}
    if isinstance(official_results, Exception):
        print(f"WARNING: Historic results fetch skipped: {official_results}")
        official_results = {}

    prev_odds_cache: Dict[str, Dict[str, Any]] = {}
    if LAST_ODDS_CACHE_PATH.exists():
        try:
            loaded_oc = json.loads(LAST_ODDS_CACHE_PATH.read_text(encoding="utf-8"))
            if isinstance(loaded_oc, dict):
                prev_odds_cache = loaded_oc
        except Exception:
            pass

    raw_active = data_hub.filter_active_matches(res["matches"], now_ts=now)
    all_matches, next_odds_cache = merge_suspended_odds_with_cache(
        raw_active, prev_odds_cache, official_results=official_results, now_ts=now
    )
    try:
        LAST_ODDS_CACHE_PATH.write_text(
            json.dumps(next_odds_cache, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )
    except Exception:
        pass

    news_map: Dict[str, Dict[str, Any]] = {}
    if all_matches:
        await asyncio.gather(
            data_hub.hydrate_espn_forms_for_matches(all_matches),
            data_hub.hydrate_espn_summaries_for_matches(all_matches),
        )
        _, news_map = await asyncio.gather(
            data_hub.hydrate_weather_for_matches(all_matches),
            news_engine.hydrate_for_matches(all_matches, espn_summaries=data_hub.espn_match_summaries),
        )

    # Always sync frontend files to docs/ with content-hash cache-busting for GitHub Pages
    css_bytes = (FRONTEND_DIR / "styles.css").read_bytes().replace(b"\r\n", b"\n")
    js_bytes = (FRONTEND_DIR / "app.js").read_bytes().replace(b"\r\n", b"\n")
    app_hash = hashlib.sha256(css_bytes + js_bytes).hexdigest()[:8]

    index_html = (FRONTEND_DIR / "index.html").read_text(encoding="utf-8")
    index_html = index_html.replace(
        '<meta name="theme-color"',
        f'<meta name="app-build" content="{app_hash}" />\n  <meta name="theme-color"',
        1,
    )
    index_html = index_html.replace('href="/static/styles.css"', f'href="./styles.css?v={app_hash}"')
    index_html = index_html.replace('src="/static/app.js"', f'src="./app.js?v={app_hash}"')
    (DOCS_DIR / "index.html").write_text(index_html, encoding="utf-8")
    shutil.copy2(FRONTEND_DIR / "styles.css", DOCS_DIR / "styles.css")
    shutil.copy2(FRONTEND_DIR / "app.js", DOCS_DIR / "app.js")
    (DOCS_DIR / ".nojekyll").write_text("", encoding="utf-8")

    # Initialize trackers and settle any finished predictions against official HKJC results
    odds_tracker = OddsMovementTracker()
    pred_tracker = PredictionTracker()
    try:
        if official_results:
            settled_now = pred_tracker.settle_pending(official_results, now_ts=now)
            if settled_now:
                print(f"Settled {settled_now} pending predictions against official HKJC results.")
    except Exception as exc:
        print(f"WARNING: Historic results settlement skipped: {exc}")

    snapshot_path = DATA_OUT_DIR / "snapshot.json"
    if not all_matches:
        print("WARNING: 0 active live HKJC matches fetched; preserving existing snapshot if present.")
        return {"exported": False, "matches": 0, "error": res.get("error")}

    odds_movements = odds_tracker.update_and_analyze(
        all_matches, now_ts=now, intl_summaries=data_hub.espn_match_summaries
    )
    pre_tracker_summary = pred_tracker.build_summary()
    drawdown_brake = bool(pre_tracker_summary.get("drawdown_brake_active"))

    league_counts: Dict[str, Dict[str, Any]] = {}
    for m in all_matches:
        t = m["tournament"]
        code = t["code"] or t["name_ch"]
        if code not in league_counts:
            league_counts[code] = {
                "code": code,
                "name_ch": t["name_ch"],
                "name_en": t["name_en"],
                "count": 0,
            }
        league_counts[code]["count"] += 1
    leagues_sorted = sorted(league_counts.values(), key=lambda x: (-x["count"], x["name_ch"]))

    # Strictly upcoming (not started, not ended) matches for Top Picks & Parlays
    upcoming = [
        m for m in all_matches
        if not is_match_ended(m.get("status"), m.get("kickOffTime"), now_ts=now)
        and not is_match_started(m.get("kickOffTime"), m.get("status"), bool(m.get("inplay")), now_ts=now)
    ]
    upcoming_ids = {m["id"] for m in upcoming}

    # Build Forward Look-Ahead Schedule map across all active HKJC fixtures (detects <= 4-day midweek rotation trap)
    team_ko_list: Dict[str, List[float]] = {}
    for m in all_matches:
        ko_t = m.get("kickOffTs")
        if not ko_t:
            continue
        hn = normalize_team_name((m.get("homeTeam") or {}).get("name_en") or "")
        an = normalize_team_name((m.get("awayTeam") or {}).get("name_en") or "")
        if hn:
            team_ko_list.setdefault(hn, []).append(float(ko_t))
        if an:
            team_ko_list.setdefault(an, []).append(float(ko_t))
    for k_t in team_ko_list:
        team_ko_list[k_t].sort()

    def _next_match_hours(team_en: str, cur_ko: Optional[float]) -> Optional[float]:
        if not cur_ko:
            return None
        tn = normalize_team_name(team_en or "")
        for ts_v in team_ko_list.get(tn, []):
            diff_h = (ts_v - float(cur_ko)) / 3600.0
            if 18.0 <= diff_h <= 168.0:
                return round(diff_h, 1)
        return None

    analyses: Dict[str, Dict[str, Any]] = {}
    top_pick_candidates: List[Dict[str, Any]] = []
    steady_candidates: List[Dict[str, Any]] = []
    high_win_candidates: List[Dict[str, Any]] = []
    match_tiers: Dict[str, str] = {}

    for m in all_matches:
        try:
            om = odds_movements.get(m["id"])
            mn = news_map.get(str(m["id"]))
            fwd_sched = {
                "home_next_hours": _next_match_hours((m.get("homeTeam") or {}).get("name_en") or "", m.get("kickOffTs")),
                "away_next_hours": _next_match_hours((m.get("awayTeam") or {}).get("name_en") or "", m.get("kickOffTs")),
            }
            an = predictor.analyze_match(
                m, odds_movement=om, match_news=mn, drawdown_brake=drawdown_brake,
                forward_schedule=fwd_sched,
            )
            an_compact = dict(an)
            an_compact.pop("model_info", None)
            analyses[m["id"]] = an_compact
            st = an["sniper_tier"]
            match_tiers[m["id"]] = st["tier"]

            if m["id"] in upcoming_ids:
                bp = an["summary"]["best_pick"]
                hwp = an["summary"].get("high_win_pick")
                stp = an["summary"].get("steady_pick")
                if stp and an["data_coverage"]["level"] != "market_model" and an["consensus"]["stable"] and not st.get("adverse_drift"):
                    steady_rank = (
                        (14.0 if stp.get("double_undervalued") else 0.0)
                        + float(stp.get("ev") or 0.0) * 2.2
                        + (4.0 if float(stp.get("pred_clv_pct") or 0.0) >= 0.8 else 0.0)
                        + (8.0 if an["data_coverage"]["level"] == "full_ml" else 0.0)
                        + float(stp.get("prob") or 0.0) * 0.25
                    )
                    steady_candidates.append({
                        "rank_score": round(steady_rank, 2),
                        "match_id": m["id"],
                        "frontEndId": m["frontEndId"],
                        "kickOffTime": m["kickOffTime"],
                        "kickOffTs": m.get("kickOffTs"),
                        "status": m.get("status"),
                        "tournament": m["tournament"],
                        "homeTeam": m["homeTeam"],
                        "awayTeam": m["awayTeam"],
                        "data_badge": an["data_coverage"]["badge"],
                        "consensus": an["consensus"],
                        "sniper_tier": st,
                        "odds_movement": {
                            "has_steam": bool(om and om["has_steam"]),
                            "has_drift": bool(om and om["has_drift"]),
                            "alerts": (om or {}).get("alerts", [])[:1],
                        },
                        "confidence_pct": an["summary"]["confidence_pct"],
                        "confidence_stars": an["summary"]["confidence_stars"],
                        "confidence_label": an["summary"]["confidence_label"],
                        "all_factor": {
                            "score": (an.get("all_factor_verdict") or {}).get("composite_score"),
                            "pos": (an.get("all_factor_verdict") or {}).get("positive_count", 0),
                            "risk": (an.get("all_factor_verdict") or {}).get("risk_count", 0),
                            "action": (an.get("all_factor_verdict") or {}).get("action_label") or "",
                        },
                        "pred_clv_pct": stp.get("pred_clv_pct"),
                        "sharp_edge_pct": stp.get("sharp_edge_pct"),
                        "sharp_fair_odds": stp.get("sharp_fair_odds"),
                        "odds_discount": stp.get("odds_discount"),
                        "double_undervalued": bool(stp.get("double_undervalued")),
                        "best_pick": stp,
                        "top_reason": an["summary"]["reasons"][0] if an["summary"]["reasons"] else "",
                    })
                if hwp and an["data_coverage"]["level"] != "market_model" and an["consensus"]["stable"]:
                    high_win_candidates.append({
                        "match_id": m["id"],
                        "frontEndId": m["frontEndId"],
                        "kickOffTime": m["kickOffTime"],
                        "kickOffTs": m.get("kickOffTs"),
                        "status": m.get("status"),
                        "tournament": m["tournament"],
                        "homeTeam": m["homeTeam"],
                        "awayTeam": m["awayTeam"],
                        "data_badge": an["data_coverage"]["badge"],
                        "consensus": an["consensus"],
                        "sniper_tier": st,
                        "odds_movement": {
                            "has_steam": bool(om and om["has_steam"]),
                            "has_drift": bool(om and om["has_drift"]),
                            "alerts": (om or {}).get("alerts", [])[:1],
                        },
                        "confidence_pct": an["summary"]["confidence_pct"],
                        "confidence_stars": an["summary"]["confidence_stars"],
                        "confidence_label": an["summary"]["confidence_label"],
                        "all_factor": {
                            "score": (an.get("all_factor_verdict") or {}).get("composite_score"),
                            "pos": (an.get("all_factor_verdict") or {}).get("positive_count", 0),
                            "risk": (an.get("all_factor_verdict") or {}).get("risk_count", 0),
                            "action": (an.get("all_factor_verdict") or {}).get("action_label") or "",
                        },
                        "best_pick": hwp,
                        "top_reason": an["summary"]["reasons"][0] if an["summary"]["reasons"] else "",
                    })
                if bp:
                    tier_bonus = 24.0 if st["tier"] == "S" else (-32.0 if st["tier"] == "NO_BET" else 0.0)
                    cov_bonus = 12.0 if an["data_coverage"]["level"] == "full_ml" else (
                        1.0 if an["data_coverage"]["level"] in ("espn_history", "espn_stats") else 0.0
                    )
                    cons_bonus = 6.0 if an["consensus"]["stable"] else -12.0
                    steam_bonus = 4.0 if st.get("support_steam") else 0.0
                    sharp_bonus = 5.0 if st.get("sharp_confirmed") else 0.0
                    sharp_lead_bonus = 9.0 if st.get("sharp_lead_steam") else 0.0
                    clv_v = bp.get("pred_clv_pct")
                    clv_rank_bonus = 4.0 if (clv_v is not None and float(clv_v) >= 0.8) else (-4.0 if (clv_v is not None and float(clv_v) <= -1.0) else 0.0)
                    golden_rank_bonus = 2.5 if (bp.get("market") in ("HDC", "HIL", "FHL") and 1.70 <= float(bp.get("odds") or 0.0) <= 2.15) else 0.0
                    dbl_rank_bonus = 6.0 if bp.get("double_undervalued") else 0.0
                    af_delta = float((an.get("all_factor_verdict") or {}).get("delta_total") or 0.0)
                    lu_data = an.get("lineups") or {}
                    lineup_confirmed = bool(lu_data.get("home") and lu_data.get("away"))
                    ko_ts_m = m.get("kickOffTs")
                    lead_mins = ((float(ko_ts_m) - now) / 60.0) if ko_ts_m else None
                    lock_status = (
                        "LOCKED_FINAL"
                        if (lineup_confirmed or (lead_mins is not None and lead_mins <= 120.0))
                        else "EARLY_WATCH"
                    )
                    # Profit-First ROI + Double-Undervalued + CLV Front-Run + Golden Band + Sharp Lead Steam + All-Factor ranking
                    rank_score = (
                        max(min(bp["ev"], 15.0), -6.0) * 2.35
                        + bp["prob"] * 0.35
                        + cov_bonus
                        + cons_bonus
                        + tier_bonus
                        + steam_bonus
                        + sharp_bonus
                        + sharp_lead_bonus
                        + clv_rank_bonus
                        + golden_rank_bonus
                        + dbl_rank_bonus
                        + af_delta * 0.65
                    )
                    top_pick_candidates.append({
                        "rank_score": round(rank_score, 2),
                        "match_id": m["id"],
                        "frontEndId": m["frontEndId"],
                        "kickOffTime": m["kickOffTime"],
                        "kickOffTs": m.get("kickOffTs"),
                        "status": m.get("status"),
                        "tournament": m["tournament"],
                        "homeTeam": m["homeTeam"],
                        "awayTeam": m["awayTeam"],
                        "data_badge": an["data_coverage"]["badge"],
                        "consensus": an["consensus"],
                        "sniper_tier": st,
                        "value_profile": st.get("value_profile") or "CORE_VALUE",
                        "sharp_lead_steam": bool(st.get("sharp_lead_steam")),
                        "suggested_units": an["summary"].get("suggested_units", 0.0),
                        "lineup_confirmed": lineup_confirmed,
                        "lock_status": lock_status,
                        "sharp_edge_pct": bp.get("sharp_edge_pct"),
                        "sharp_fair_odds": bp.get("sharp_fair_odds"),
                        "odds_discount": bp.get("odds_discount"),
                        "double_undervalued": bool(bp.get("double_undervalued")),
                        "pick_suspended": bool(
                            m.get("odds_suspended")
                            or "ALL" in (m.get("suspended_markets") or [])
                            or bp.get("market") in (m.get("suspended_markets") or [])
                        ),
                        "pred_clv_pct": clv_v,
                        "market_vig_pct": bp.get("market_vig_pct"),
                        "key_absence_risk": bool((an.get("match_context") or {}).get("home_key_absent") or (an.get("match_context") or {}).get("away_key_absent")),
                        "weather_alert": ((an.get("match_context") or {}).get("weather") or {}).get("label") if (an.get("match_context") or {}).get("weather_heavy") else None,
                        "odds_movement": {
                            "has_steam": bool(om and om["has_steam"]),
                            "has_drift": bool(om and om["has_drift"]),
                            "alerts": (om or {}).get("alerts", [])[:1],
                        },
                        "confidence_pct": an["summary"]["confidence_pct"],
                        "confidence_stars": an["summary"]["confidence_stars"],
                        "confidence_label": an["summary"]["confidence_label"],
                        "all_factor": {
                            "score": (an.get("all_factor_verdict") or {}).get("composite_score"),
                            "pos": (an.get("all_factor_verdict") or {}).get("positive_count", 0),
                            "risk": (an.get("all_factor_verdict") or {}).get("risk_count", 0),
                            "action": (an.get("all_factor_verdict") or {}).get("action_label") or "",
                        },
                        "best_pick": bp,
                        "top_reason": (an.get("all_factor_verdict") or {}).get("one_line_summary") or (an["summary"]["reasons"][0] if an["summary"]["reasons"] else ""),
                    })
        except Exception:
            continue

    top_pick_candidates.sort(key=lambda x: x["rank_score"], reverse=True)
    steady_candidates.sort(key=lambda x: x["rank_score"], reverse=True)
    high_win_candidates.sort(key=lambda x: (x["best_pick"]["prob"], x["best_pick"]["ev"]), reverse=True)
    # Strict Mode C (寧缺勿濫): only export qualified S/A picks; 0 picks if none meet calibrated bar
    qualified_picks = [x for x in top_pick_candidates if x["sniper_tier"]["tier"] != "NO_BET"]
    export_picks = qualified_picks[:20]

    # Lock only open (non-suspended) pre-match S/A tier picks into the immutable live verification ledger
    lockable_picks = [x for x in qualified_picks if not x.get("pick_suspended")]
    recorded_now = pred_tracker.record_picks(lockable_picks, now_ts=now)
    if recorded_now:
        print(f"Locked {recorded_now} new pre-match picks into predictions_ledger.json.")

    # Update pre-kickoff closing odds & CLV% for pending locked picks (freezes at kickoff)
    pred_tracker.update_closing_odds(all_matches, now_ts=now)

    parlays_data = predictor.build_parlays(
        all_matches, odds_movements=odds_movements, now_ts=now, precomputed_analyses=analyses
    )
    tracker_summary = pred_tracker.build_summary()

    compact_matches = []
    for m in all_matches:
        om = odds_movements.get(m["id"])
        es_sum = data_hub.espn_match_summaries.get(str(m["id"])) or {}
        compact_matches.append({
            "id": m["id"],
            "frontEndId": m["frontEndId"],
            "espn_event_id": es_sum.get("espn_event_id"),
            "matchDate": m["matchDate"],
            "kickOffTime": m["kickOffTime"],
            "kickOffTs": m.get("kickOffTs"),
            "status": m["status"],
            "inplay": m["inplay"],
            "odds_suspended": bool(m.get("odds_suspended")),
            "suspended_markets": list(m.get("suspended_markets") or []),
            "last_open_at": m.get("last_open_at"),
            "homeTeam": m["homeTeam"],
            "awayTeam": m["awayTeam"],
            "tournament": m["tournament"],
            "runningResult": m.get("runningResult"),
            "tier": match_tiers.get(m["id"], "A"),
            "has_news_risk": bool((analyses.get(m["id"]) or {}).get("news_intel", {}).get("has_risk") if (analyses.get(m["id"]) or {}).get("news_intel") else False),
            "odds_movement": {
                "has_steam": bool(om and om["has_steam"]),
                "has_drift": bool(om and om["has_drift"]),
                "steam_side": om.get("steam_side") if om else None,
                "steam_delta_pct": om.get("steam_delta_pct", 0.0) if om else 0.0,
            },
            "odds": {"HAD": m["odds"].get("HAD")},
        })

    bt_public = {
        "market_baseline": (predictor.backtest_report or {}).get("market_baseline"),
        "profit_simulation": (predictor.backtest_report or {}).get("profit_simulation"),
        "league_skill": (predictor.backtest_report or {}).get("league_skill"),
        "markets": (predictor.backtest_report or {}).get("markets"),
    }

    # Export top 20 qualified upcoming picks (Mode C) + >=65% high-win reference picks
    snapshot = {
        "mode": "cloud_static",
        "source": res["source"],
        "fetched_at": time.time(),
        "total": len(compact_matches),
        "leagues": leagues_sorted,
        "matches": compact_matches,
        "model": metrics,
        "backtest": bt_public,
        "top_picks": {
            "count": len(export_picks),
            "total_scanned": len(upcoming),
            "drawdown_brake_active": drawdown_brake,
            "picks": export_picks,
            "steady_count": min(16, len(steady_candidates)),
            "steady_picks": steady_candidates[:16],
            "high_win_count": min(12, len(high_win_candidates)),
            "high_win_picks": high_win_candidates[:12],
        },
        "parlays": parlays_data,
        "tracker": tracker_summary,
        "analyses": analyses,
    }

    with open(snapshot_path, "w", encoding="utf-8") as f:
        json.dump(snapshot, f, ensure_ascii=False, separators=(",", ":"))

    # Write lightweight (~90 byte) version manifest AFTER snapshot.json for fast adaptive frontend polling
    has_live_or_soon = any(
        bool(m.get("inplay"))
        or bool(m.get("odds_suspended"))
        or (m.get("kickOffTs") is not None and (now - 115 * 60) <= float(m["kickOffTs"]) <= (now + 15 * 60))
        for m in compact_matches
    )
    version_path = DATA_OUT_DIR / "version.json"
    version_payload = {
        "fetched_at": snapshot["fetched_at"],
        "app_hash": app_hash,
        "total": len(compact_matches),
        "has_live_or_soon": has_live_or_soon,
    }
    with open(version_path, "w", encoding="utf-8") as f:
        json.dump(version_payload, f, ensure_ascii=False, separators=(",", ":"))

    size_kb = snapshot_path.stat().st_size / 1024.0
    print(f"Exported {len(compact_matches)} active matches ({len(upcoming)} upcoming) & {len(parlays_data['parlays'])} parlays -> {snapshot_path} ({size_kb:.1f} KB, app={app_hash})")
    return {"exported": True, "matches": len(compact_matches), "upcoming": len(upcoming), "size_kb": round(size_kb, 1), "app_hash": app_hash}


if __name__ == "__main__":
    asyncio.run(export_all())
