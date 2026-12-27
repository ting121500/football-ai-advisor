"""
FastAPI Backend for 適可而止，時刻自律 (Football AI Advisor v4)
Serves live HKJC fixtures (7 markets, ended matches filtered out), 6-Model v4 ML analysis,
top picks, smart parlays, and static web frontend.
"""

from __future__ import annotations

import asyncio
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .data_fetcher import data_hub, is_match_ended, is_match_started
from .predictor import FootballPredictorEngine

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"

predictor = FootballPredictorEngine(data_hub)


@asynccontextmanager
async def lifespan(app: FastAPI):
    await data_hub.ensure_initialized()
    await asyncio.to_thread(predictor.train_or_load)
    yield


app = FastAPI(
    title="適可而止，時刻自律",
    version="4.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/")
async def index():
    return FileResponse(str(FRONTEND_DIR / "index.html"))


@app.get("/api/health")
async def health() -> Dict[str, Any]:
    await data_hub.ensure_initialized()
    res = await data_hub.get_hkjc_matches(force=False)
    return {
        "status": "ok",
        "version": "4.0.0",
        "hkjc_source": res["source"],
        "hkjc_matches": len(res["matches"]),
        "hkjc_error": res["error"],
        "model": predictor.metrics,
    }


@app.get("/api/matches")
async def list_matches(
    refresh: bool = Query(False),
    league: Optional[str] = Query(None),
    q: Optional[str] = Query(None),
) -> Dict[str, Any]:
    await data_hub.ensure_initialized()
    res = await data_hub.get_hkjc_matches(force=refresh)
    all_matches = data_hub.filter_active_matches(res["matches"])
    if refresh and all_matches:
        await data_hub.hydrate_espn_forms_for_matches(all_matches)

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

    filtered = all_matches
    if league and league != "ALL":
        filtered = [
            m for m in filtered
            if (m["tournament"]["code"] == league or m["tournament"]["name_ch"] == league)
        ]

    if q and q.strip():
        needle = q.strip().lower()
        filtered = [
            m for m in filtered
            if (
                needle in m["frontEndId"].lower()
                or needle in m["homeTeam"]["name_ch"].lower()
                or needle in m["homeTeam"]["name_en"].lower()
                or needle in m["awayTeam"]["name_ch"].lower()
                or needle in m["awayTeam"]["name_en"].lower()
                or needle in m["tournament"]["name_ch"].lower()
                or needle in m["tournament"]["name_en"].lower()
            )
        ]

    return {
        "source": res["source"],
        "fetched_at": res["fetched_at"],
        "error": res["error"],
        "total": len(all_matches),
        "count": len(filtered),
        "leagues": leagues_sorted,
        "matches": filtered,
        "model": predictor.metrics,
    }


@app.get("/api/matches/{match_id}/analyze")
async def analyze_match(match_id: str) -> Dict[str, Any]:
    await data_hub.ensure_initialized()
    res = await data_hub.get_hkjc_matches(force=False)
    active = data_hub.filter_active_matches(res["matches"])
    target = next(
        (m for m in active if m["id"] == match_id or m["frontEndId"] == match_id),
        None,
    )
    if not target:
        raise HTTPException(status_code=404, detail="呢場賽事已經完場或搵唔到，請先更新賽事清單。")

    return await asyncio.to_thread(predictor.analyze_match, target)


@app.get("/api/top-picks")
async def top_picks(limit: int = Query(8, ge=1, le=20)) -> Dict[str, Any]:
    """Scan strictly upcoming (not started, not ended) matches for highest-confidence picks."""
    await data_hub.ensure_initialized()
    res = await data_hub.get_hkjc_matches(force=False)
    now = time.time()
    matches = [
        m for m in data_hub.filter_active_matches(res["matches"], now_ts=now)
        if not is_match_ended(m.get("status"), m.get("kickOffTime"), now_ts=now)
        and not is_match_started(m.get("kickOffTime"), m.get("status"), bool(m.get("inplay")), now_ts=now)
    ]

    def _compute_all() -> List[Dict[str, Any]]:
        scored = []
        for m in matches:
            try:
                an = predictor.analyze_match(m)
                bp = an["summary"]["best_pick"]
                if not bp:
                    continue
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
                scored.append({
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
        scored.sort(key=lambda x: x["rank_score"], reverse=True)
        return scored[:limit]

    picks = await asyncio.to_thread(_compute_all)
    return {
        "count": len(picks),
        "total_scanned": len(matches),
        "picks": picks,
    }


@app.get("/api/parlays")
async def get_parlays() -> Dict[str, Any]:
    """Generate smart multi-leg parlay suggestions across independent upcoming matches."""
    await data_hub.ensure_initialized()
    res = await data_hub.get_hkjc_matches(force=False)
    active = data_hub.filter_active_matches(res["matches"])
    return await asyncio.to_thread(predictor.build_parlays, active)


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run("backend.main:app", host="0.0.0.0", port=port)
