"""
Multi-Source Live Football News Intelligence Engine (Zero API Key)

Aggregates real-time match news from 3 verified free sources:
1. ESPN League News JSON (`site.api.espn.com/apis/site/v2/sports/soccer/{slug}/news`)
2. BBC Sport Football RSS (`feeds.bbci.co.uk/sport/football/rss.xml`)
3. Google News RSS (`news.google.com/rss/search`) for upcoming major-league fixtures within 36h

Classifies concrete football events (injuries/suspensions, managerial turmoil, rotation,
key player returns) with strict home/away attribution, cached for 2 hours in
`data_cache/match_news_v7.json`.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
import urllib.parse
import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime
from typing import Any, Dict, List, Optional, Tuple

import httpx

from .data_fetcher import (
    CACHE_DIR,
    ESPN_LEAGUES,
    ESPN_WOMENS_LEAGUES,
    normalize_team_name,
    parse_kickoff_ts,
)

NEWS_CACHE_PATH = CACHE_DIR / "match_news_v7.json"

# Concrete event patterns (English + Traditional Chinese)
INJURY_PATTERNS = re.compile(
    r"\b(injur\w*|ruled out|sidelined|miss(?:es|ing)?|hamstring|knee|ankle|calf|groin|surgery|"
    r"suspend\w*|ban(?:ned)?|red card|doubt(?:ful)?|fitness blow|out for|set to miss)\b|"
    r"(傷缺|受傷|停賽|缺陣|拉傷|養傷|休戰)",
    re.IGNORECASE,
)
TURMOIL_PATTERNS = re.compile(
    r"\b(sack(?:ed|ing)?|fired|dismissed|interim|caretaker|resign(?:s|ed)?|parts? ways|crisis|turmoil)\b|"
    r"(解僱|炒魷|易帥|換帥|看守領隊|辭職)",
    re.IGNORECASE,
)
ROTATION_PATTERNS = re.compile(
    r"\b(rotat\w*|rest(?:s|ing)? key|second[- ]string|heavy changes|fringe players)\b|"
    r"(輪換|收起主力|副選)",
    re.IGNORECASE,
)
RETURN_PATTERNS = re.compile(
    r"\b(return(?:s|ing)?|back in training|fit to (?:face|play)|cleared to play|boost as|available again|recovers?)\b|"
    r"(復出|傷癒|回歸正選|趕及復出)",
    re.IGNORECASE,
)


def classify_article_event(title: str, desc: str = "") -> Tuple[str, float]:
    """Return (event_tag_ch, score_delta) for a single football news item."""
    text = f"{title} {desc}".strip()
    if INJURY_PATTERNS.search(text):
        # If title explicitly says "returns from injury", classify as return boost
        if RETURN_PATTERNS.search(title):
            return "主力復出", 0.6
        return "傷停警號", -1.0
    if TURMOIL_PATTERNS.search(text):
        return "易帥動盪", -0.8
    if ROTATION_PATTERNS.search(text):
        return "輪換風險", -0.5
    if RETURN_PATTERNS.search(text):
        return "主力復出", 0.6
    return "賽前資訊", 0.0


def _team_tokens(name_en: str, name_ch: str = "") -> List[str]:
    """Generate strict matching tokens for a team name to prevent false matches."""
    tokens: List[str] = []
    norm = normalize_team_name(name_en)
    if norm and len(norm) >= 4:
        tokens.append(norm)
    raw_low = (name_en or "").strip().lower()
    if raw_low and len(raw_low) >= 4 and raw_low != norm:
        tokens.append(raw_low)
    # Also add distinctive single-word club names (e.g. "arsenal", "chelsea", "liverpool")
    parts = [p for p in norm.split() if len(p) >= 5 and p not in {"united", "city", "athletic", "sporting", "wanderers", "rovers", "albion", "county", "national", "central", "royal", "olympic"}]
    if len(parts) == 1 and parts[0] not in tokens:
        tokens.append(parts[0])
    if name_ch and len(name_ch.strip()) >= 2:
        tokens.append(name_ch.strip())
    return tokens


def _text_mentions_team(text_low: str, text_raw: str, tokens: List[str]) -> bool:
    for tok in tokens:
        if not tok:
            continue
        if tok.isascii():
            # Word-boundary match to avoid e.g. "inter" matching "international"
            if re.search(rf"\b{re.escape(tok)}\b", text_low):
                return True
        else:
            if tok in text_raw:
                return True
    return False


def _parse_rss_date(date_str: str) -> str:
    if not date_str:
        return ""
    try:
        dt = parsedate_to_datetime(date_str)
        return dt.strftime("%m/%d %H:%M")
    except Exception:
        return date_str[:16]


def _parse_iso_pub(iso_str: str) -> str:
    if not iso_str or len(iso_str) < 16:
        return ""
    return f"{iso_str[5:7]}/{iso_str[8:10]} {iso_str[11:16]}"


class NewsIntelEngine:
    """Fetches, caches, matches, and scores live football news for active HKJC fixtures."""

    def __init__(self) -> None:
        self.match_news: Dict[str, Dict[str, Any]] = {}

    def _load_cache(self, max_age_hours: float = 2.0) -> None:
        if not NEWS_CACHE_PATH.exists():
            return
        now = time.time()
        try:
            data = json.loads(NEWS_CACHE_PATH.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                self.match_news = {
                    k: v for k, v in data.items()
                    if isinstance(v, dict) and (now - float(v.get("_fetched_at", 0))) < max_age_hours * 3600
                }
        except Exception:
            self.match_news = {}

    def _save_cache(self) -> None:
        try:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            NEWS_CACHE_PATH.write_text(
                json.dumps(self.match_news, ensure_ascii=False, separators=(",", ":")),
                encoding="utf-8",
            )
        except Exception:
            pass

    async def hydrate_for_matches(
        self, matches: List[Dict[str, Any]], max_age_hours: float = 2.0
    ) -> Dict[str, Dict[str, Any]]:
        self._load_cache(max_age_hours=max_age_hours)
        now = time.time()

        pending = [m for m in matches if str(m.get("id") or "") not in self.match_news]
        if not pending:
            return self.match_news

        # Determine active ESPN slugs represented in pending matches
        active_slugs = set()
        for m in pending:
            code = ((m.get("tournament") or {}).get("code") or "").upper()
            slug = ESPN_LEAGUES.get(code) or ESPN_WOMENS_LEAGUES.get(code)
            if slug:
                active_slugs.add(slug)

        global_pool: List[Dict[str, Any]] = []
        sem = asyncio.Semaphore(8)

        async with httpx.AsyncClient(timeout=12.0, follow_redirects=True) as client:
            # 1. Fetch ESPN League News JSON for active slugs
            async def _fetch_espn_news(slug: str) -> List[Dict[str, Any]]:
                url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/news?limit=15"
                async with sem:
                    try:
                        r = await client.get(url)
                        if r.status_code != 200:
                            return []
                        out = []
                        for art in (r.json().get("articles") or []):
                            hl = (art.get("headline") or "").strip()
                            desc = (art.get("description") or "").strip()
                            link = ((art.get("links") or {}).get("web") or {}).get("href") or ""
                            pub = _parse_iso_pub(art.get("published") or "")
                            cats = " ".join(str(c.get("description") or "") for c in (art.get("categories") or []))
                            if hl:
                                out.append({
                                    "title": hl,
                                    "desc": f"{desc} {cats}".strip(),
                                    "source": "ESPN",
                                    "published": pub,
                                    "url": link,
                                    "slug": slug,
                                })
                        return out
                    except Exception:
                        return []

            # 2. Fetch BBC Sport Football RSS once globally
            async def _fetch_bbc_rss() -> List[Dict[str, Any]]:
                url = "https://feeds.bbci.co.uk/sport/football/rss.xml"
                async with sem:
                    try:
                        r = await client.get(url)
                        if r.status_code != 200:
                            return []
                        root = ET.fromstring(r.text)
                        out = []
                        for item in root.findall(".//item")[:50]:
                            hl = (item.findtext("title") or "").strip()
                            desc = (item.findtext("description") or "").strip()
                            link = (item.findtext("link") or "").strip()
                            pub = _parse_rss_date(item.findtext("pubDate") or "")
                            if hl:
                                out.append({
                                    "title": hl,
                                    "desc": desc,
                                    "source": "BBC Sport",
                                    "published": pub,
                                    "url": link,
                                    "slug": None,
                                })
                        return out
                    except Exception:
                        return []

            # 3. Google News RSS targeted query for up to 12 upcoming major-league matches within 36h
            gnews_targets: List[Dict[str, Any]] = []
            for m in pending:
                code = ((m.get("tournament") or {}).get("code") or "").upper()
                if code not in ESPN_LEAGUES:
                    continue
                ko_ts = m.get("kickOffTs") or parse_kickoff_ts(m.get("kickOffTime"))
                if ko_ts and -3600 <= (ko_ts - now) <= 36 * 3600:
                    gnews_targets.append(m)
            gnews_targets = gnews_targets[:12]

            async def _fetch_gnews_match(m: Dict[str, Any]) -> Tuple[str, List[Dict[str, Any]]]:
                mid = str(m["id"])
                he = (m.get("homeTeam") or {}).get("name_en") or ""
                ae = (m.get("awayTeam") or {}).get("name_en") or ""
                if not he or not ae:
                    return mid, []
                q = urllib.parse.quote(f'"{he}" "{ae}" (injury OR lineup OR suspended OR preview) when:3d')
                url = f"https://news.google.com/rss/search?q={q}&hl=en-US&gl=US&ceid=US:en"
                async with sem:
                    try:
                        r = await client.get(url)
                        if r.status_code != 200:
                            return mid, []
                        root = ET.fromstring(r.text)
                        out = []
                        for item in root.findall(".//item")[:5]:
                            hl = (item.findtext("title") or "").strip()
                            link = (item.findtext("link") or "").strip()
                            pub = _parse_rss_date(item.findtext("pubDate") or "")
                            src_el = item.find("source")
                            src = (src_el.text or "Google News").strip() if src_el is not None else "Google News"
                            # Clean trailing " - Source" from Google News title
                            if " - " in hl:
                                hl = hl.rsplit(" - ", 1)[0].strip()
                            if hl:
                                out.append({
                                    "title": hl,
                                    "desc": "",
                                    "source": src,
                                    "published": pub,
                                    "url": link,
                                    "slug": None,
                                })
                        return mid, out
                    except Exception:
                        return mid, []

            tasks = [_fetch_espn_news(s) for s in active_slugs] + [_fetch_bbc_rss()]
            gnews_tasks = [_fetch_gnews_match(m) for m in gnews_targets]

            pool_res, gnews_res = await asyncio.gather(
                asyncio.gather(*tasks, return_exceptions=True),
                asyncio.gather(*gnews_tasks, return_exceptions=True),
            )

        for res in pool_res:
            if isinstance(res, list):
                global_pool.extend(res)

        gnews_by_mid: Dict[str, List[Dict[str, Any]]] = {}
        for res in gnews_res:
            if isinstance(res, tuple):
                gnews_by_mid[res[0]] = res[1]

        # Match global_pool + gnews articles to each pending match
        for m in pending:
            mid = str(m.get("id") or "")
            if not mid:
                continue
            he = (m.get("homeTeam") or {}).get("name_en") or ""
            hc = (m.get("homeTeam") or {}).get("name_ch") or ""
            ae = (m.get("awayTeam") or {}).get("name_en") or ""
            ac = (m.get("awayTeam") or {}).get("name_ch") or ""
            h_toks = _team_tokens(he, hc)
            a_toks = _team_tokens(ae, ac)

            matched_articles: List[Dict[str, Any]] = []
            seen_titles = set()

            candidates = list(gnews_by_mid.get(mid, [])) + global_pool
            for art in candidates:
                t_raw = f"{art['title']} {art.get('desc', '')}"
                t_low = t_raw.lower()
                hit_h = _text_mentions_team(t_low, t_raw, h_toks)
                hit_a = _text_mentions_team(t_low, t_raw, a_toks)
                if not hit_h and not hit_a:
                    continue
                t_key = art["title"].lower()[:60]
                if t_key in seen_titles:
                    continue
                seen_titles.add(t_key)

                tag, delta = classify_article_event(art["title"], art.get("desc", ""))
                # Determine side attribution: if title specifically mentions only one team, attribute to that team
                title_low = art["title"].lower()
                th = _text_mentions_team(title_low, art["title"], h_toks)
                ta = _text_mentions_team(title_low, art["title"], a_toks)
                if th and not ta:
                    side = "H"
                elif ta and not th:
                    side = "A"
                elif hit_h and not hit_a:
                    side = "H"
                elif hit_a and not hit_h:
                    side = "A"
                else:
                    side = "BOTH"

                matched_articles.append({
                    "title": art["title"][:140],
                    "source": art["source"],
                    "published": art["published"],
                    "url": art["url"],
                    "team_side": side,
                    "tag": tag,
                    "score": delta,
                })

            # Prioritize event-tagged articles first, then cap to 5
            matched_articles.sort(key=lambda x: (x["score"] == 0.0, -abs(x["score"])))
            top_arts = matched_articles[:5]

            home_score = round(sum(a["score"] for a in top_arts if a["team_side"] == "H"), 2)
            away_score = round(sum(a["score"] for a in top_arts if a["team_side"] == "A"), 2)
            home_flags = sorted({a["tag"] for a in top_arts if a["team_side"] in ("H", "BOTH") and a["tag"] != "賽前資訊"})
            away_flags = sorted({a["tag"] for a in top_arts if a["team_side"] in ("A", "BOTH") and a["tag"] != "賽前資訊"})

            self.match_news[mid] = {
                "_fetched_at": round(now, 1),
                "home_score": home_score,
                "away_score": away_score,
                "home_flags": home_flags,
                "away_flags": away_flags,
                "has_risk": bool(home_score <= -0.8 or away_score <= -0.8),
                "articles": top_arts,
            }

        self._save_cache()
        return self.match_news


news_engine = NewsIntelEngine()
