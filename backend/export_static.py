"""
Static Snapshot Exporter for GitHub Pages (24/7 Free Cloud Hosting)
Fetches live HKJC 7-market odds (ended matches filtered out), 6-season historical data,
ESPN standings & recent 5-match form, runs the 6-model v4 ML ensemble across all active matches,
builds strictly upcoming top picks & parlays, and exports a self-contained static site into `docs/`.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List

from .data_fetcher import data_hub, is_match_ended, is_match_started
from .predictor import FootballPredictorEngine

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"
DOCS_DIR = BASE_DIR / "docs"
DATA_OUT_DIR = DOCS_DIR / "data"


async def export_all() -> Dict[str, Any]:
    await data_hub.ensure_initialized()
    predictor = FootballPredictorEngine(data_hub)
    metrics = await asyncio.to_thread(predictor.train_or_load)

    now = time.time()
    res = await data_hub.get_hkjc_matches(force=True)
    all_matches = data_hub.filter_active_matches(res["matches"], now_ts=now)
    if all_matches:
        await data_hub.hydrate_espn_forms_for_matches(all_matches)

    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    DATA_OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Always sync frontend files to docs/ with relative paths for GitHub Pages subpaths
    index_html = (FRONTEND_DIR / "index.html").read_text(encoding="utf-8")
    index_html = index_html.replace('href="/static/styles.css"', 'href="./styles.css"')
    index_html = index_html.replace('src="/static/app.js"', 'src="./app.js"')
    (DOCS_DIR / "index.html").write_text(index_html, encoding="utf-8")
    shutil.copy2(FRONTEND_DIR / "styles.css", DOCS_DIR / "styles.css")
    shutil.copy2(FRONTEND_DIR / "app.js", DOCS_DIR / "app.js")
    (DOCS_DIR / ".nojekyll").write_text("", encoding="utf-8")

    snapshot_path = DATA_OUT_DIR / "snapshot.json"
    if not all_matches:
        print("WARNING: 0 active live HKJC matches fetched; preserving existing snapshot if present.")
        return {"exported": False, "matches": 0, "error": res.get("error")}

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

    analyses: Dict[str, Dict[str, Any]] = {}
    top_pick_candidates: List[Dict[str, Any]] = []

    for m in all_matches:
        try:
            an = predictor.analyze_match(m)
            an_compact = dict(an)
            an_compact.pop("model_info", None)
            analyses[m["id"]] = an_compact

            if m["id"] in upcoming_ids:
                bp = an["summary"]["best_pick"]
                if bp:
                    cov_bonus = 10.0 if an["data_coverage"]["level"] == "full_ml" else (
                        4.0 if an["data_coverage"]["level"] == "espn_stats" else 0.0
                    )
                    cons_bonus = 6.0 if an["consensus"]["stable"] else -12.0
                    rank_score = (
                        an["summary"]["confidence_pct"] * 1.15
                        + max(min(bp["ev"], 15.0), -8.0) * 1.8
                        + cov_bonus
                        + cons_bonus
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
                        "confidence_pct": an["summary"]["confidence_pct"],
                        "confidence_stars": an["summary"]["confidence_stars"],
                        "confidence_label": an["summary"]["confidence_label"],
                        "best_pick": bp,
                        "top_reason": an["summary"]["reasons"][0] if an["summary"]["reasons"] else "",
                    })
        except Exception:
            continue

    top_pick_candidates.sort(key=lambda x: x["rank_score"], reverse=True)
    parlays_data = predictor.build_parlays(all_matches, now_ts=now)

    compact_matches = []
    for m in all_matches:
        compact_matches.append({
            "id": m["id"],
            "frontEndId": m["frontEndId"],
            "matchDate": m["matchDate"],
            "kickOffTime": m["kickOffTime"],
            "kickOffTs": m.get("kickOffTs"),
            "status": m["status"],
            "inplay": m["inplay"],
            "homeTeam": m["homeTeam"],
            "awayTeam": m["awayTeam"],
            "tournament": m["tournament"],
            "runningResult": m.get("runningResult"),
            "odds": {"HAD": m["odds"].get("HAD")},
        })

    # Export top 20 upcoming picks so client-side real-time filter still has 8 fresh picks between cloud syncs
    snapshot = {
        "mode": "cloud_static",
        "source": res["source"],
        "fetched_at": time.time(),
        "total": len(compact_matches),
        "leagues": leagues_sorted,
        "matches": compact_matches,
        "model": metrics,
        "top_picks": {
            "count": min(20, len(top_pick_candidates)),
            "total_scanned": len(upcoming),
            "picks": top_pick_candidates[:20],
        },
        "parlays": parlays_data,
        "analyses": analyses,
    }

    with open(snapshot_path, "w", encoding="utf-8") as f:
        json.dump(snapshot, f, ensure_ascii=False, separators=(",", ":"))

    size_kb = snapshot_path.stat().st_size / 1024.0
    print(f"Exported {len(compact_matches)} active matches ({len(upcoming)} upcoming) & {len(parlays_data['parlays'])} parlays -> {snapshot_path} ({size_kb:.1f} KB)")
    return {"exported": True, "matches": len(compact_matches), "upcoming": len(upcoming), "size_kb": round(size_kb, 1)}


if __name__ == "__main__":
    asyncio.run(export_all())
