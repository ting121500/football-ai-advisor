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

NEWS_CACHE_PATH = CACHE_DIR / "match_news_v9.json"

PREVIEW_NOISE_RE = re.compile(
    r"\b(predicted xi|predicted lineups?|how to watch|match preview|preview:|"
    r"prediction|betting tips|live stream|where to watch|odds,? picks)\b",
    re.IGNORECASE,
)
HARD_EVENT_RE = re.compile(
    r"\b(ruled out|sidelined|hamstring|knee|ankle|calf|groin|acl|surgery|"
    r"suspend\w*|ban(?:ned)?|red card|sacked|fired|dismissed|set to miss|misses|"
    r"fitness blow|injury blow|injury doubt|will .{1,25} play)\b|"
    r"(傷缺|受傷|停賽|缺陣|拉傷|養傷|休戰|解僱|炒魷|易帥)",
    re.IGNORECASE,
)
GENERIC_TEAM_NEWS_RE = re.compile(
    r"\b(team news|lineups?|big injury updates?|injuries)\b",
    re.IGNORECASE,
)
VS_SPLIT_RE = re.compile(r"\b(?:vs\.?|v\.?|against)\b", re.IGNORECASE)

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
    t_title = (title or "").strip()
    text = f"{t_title} {desc}".strip()

    # Filter generic preview / predicted-XI / generic 'Team News: A vs B' articles unless hard event present
    if PREVIEW_NOISE_RE.search(t_title) and not HARD_EVENT_RE.search(t_title):
        return "賽前前瞻", 0.0
    if (
        GENERIC_TEAM_NEWS_RE.search(t_title)
        and VS_SPLIT_RE.search(t_title)
        and not HARD_EVENT_RE.search(t_title)
        and not RETURN_PATTERNS.search(t_title)
    ):
        return "賽前前瞻", 0.0

    if INJURY_PATTERNS.search(text):
        # If title explicitly says "returns from injury", classify as return boost
        if RETURN_PATTERNS.search(t_title):
            return "主力復出", 0.6
        return "傷停警號", -1.0
    if TURMOIL_PATTERNS.search(text):
        return "易帥動盪", -0.8
    if ROTATION_PATTERNS.search(text):
        return "輪換風險", -0.5
    if RETURN_PATTERNS.search(text):
        return "主力復出", 0.6
    return "賽前資訊", 0.0


def _first_token_pos(text_low: str, text_raw: str, tokens: List[str]) -> Optional[int]:
    best = None
    for tok in tokens:
        if not tok:
            continue
        if tok.isascii():
            m = re.search(rf"\b{re.escape(tok)}\b", text_low)
            pos = m.start() if m else None
        else:
            idx = text_raw.find(tok)
            pos = idx if idx >= 0 else None
        if pos is not None and (best is None or pos < best):
            best = pos
    return best


def _scorer_surname(full_name: str) -> str:
    parts = [p for p in re.sub(r"[^a-zA-Z\s-]", "", full_name or "").strip().lower().split() if len(p) >= 4]
    return parts[-1] if parts else ""


def attribute_article_side(
    title: str,
    desc: str,
    h_toks: List[str],
    a_toks: List[str],
    h_scorer: str = "",
    a_scorer: str = "",
) -> Tuple[str, bool]:
    """Attribute an article to 'H', 'A', or 'BOTH', plus whether a team's top scorer is explicitly named."""
    title_low = (title or "").lower()
    t_raw = f"{title} {desc}"
    t_low = t_raw.lower()

    # 1. Explicit top-scorer surname match in title (highest precision)
    hs_key = _scorer_surname(h_scorer)
    as_key = _scorer_surname(a_scorer)
    hit_hs = bool(hs_key and re.search(rf"\b{re.escape(hs_key)}\b", title_low))
    hit_as = bool(as_key and re.search(rf"\b{re.escape(as_key)}\b", title_low))
    if hit_hs and not hit_as:
        return "H", True
    if hit_as and not hit_hs:
        return "A", True

    th = _text_mentions_team(title_low, title, h_toks)
    ta = _text_mentions_team(title_low, title, a_toks)
    if th and not ta:
        return "H", False
    if ta and not th:
        return "A", False

    # 2. Both teams in title: only attribute to pre-'vs' team if an event keyword also sits before 'vs'
    # (prevents fixture titles like "Team News: Crystal Palace vs. Bournemouth" from falsely picking Home)
    if th and ta:
        ev_m = (
            INJURY_PATTERNS.search(title)
            or TURMOIL_PATTERNS.search(title)
            or ROTATION_PATTERNS.search(title)
            or RETURN_PATTERNS.search(title)
        )
        vs_m = VS_SPLIT_RE.search(title)
        if vs_m and ev_m and ev_m.start() < vs_m.start():
            before_raw = title[: vs_m.start()]
            before_low = before_raw.lower()
            bh = _text_mentions_team(before_low, before_raw, h_toks)
            ba = _text_mentions_team(before_low, before_raw, a_toks)
            if bh and not ba:
                return "H", False
            if ba and not bh:
                return "A", False

        # 3. Proximity to event keyword inside title (only if clearly separated, not bare "A vs B")
        if ev_m and not (vs_m and abs(vs_m.start() - (_first_token_pos(title_low, title, h_toks) or 0)) < 25 and abs(vs_m.end() - (_first_token_pos(title_low, title, a_toks) or 0)) < 8):
            ev_pos = ev_m.start()
            hp = _first_token_pos(title_low, title, h_toks)
            ap = _first_token_pos(title_low, title, a_toks)
            if hp is not None and ap is not None:
                dh, da = abs(hp - ev_pos), abs(ap - ev_pos)
                if dh + 8 < da:
                    return "H", False
                if da + 8 < dh:
                    return "A", False
        return "BOTH", False

    # 4. Fallback to combined title + description
    hit_h = _text_mentions_team(t_low, t_raw, h_toks)
    hit_a = _text_mentions_team(t_low, t_raw, a_toks)
    if hit_h and not hit_a:
        return "H", False
    if hit_a and not hit_h:
        return "A", False
    return "BOTH", False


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
        self,
        matches: List[Dict[str, Any]],
        max_age_hours: float = 2.0,
        espn_summaries: Optional[Dict[str, Dict[str, Any]]] = None,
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
            es_sum = (espn_summaries or {}).get(mid) or {}
            es_ldr = es_sum.get("leaders") or {}
            h_scorer = (es_ldr.get("home") or {}).get("top_scorer") or ""
            a_scorer = (es_ldr.get("away") or {}).get("top_scorer") or ""

            matched_articles: List[Dict[str, Any]] = []
            seen_titles = set()

            es_match_news = list(es_sum.get("match_news") or [])
            candidates = es_match_news + list(gnews_by_mid.get(mid, [])) + global_pool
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
                side, is_key_scorer = attribute_article_side(
                    art["title"], art.get("desc", ""), h_toks, a_toks, h_scorer, a_scorer
                )
                if is_key_scorer and delta < 0.0:
                    tag = "核心傷停"
                    delta = -1.5

                matched_articles.append({
                    "title": art["title"][:140],
                    "source": art["source"],
                    "published": art["published"],
                    "url": art["url"],
                    "team_side": side,
                    "tag": tag,
                    "score": delta,
                    "key_scorer": is_key_scorer,
                })

            # Prioritize event-tagged articles first, then cap to 5
            matched_articles.sort(key=lambda x: (x["score"] == 0.0, -abs(x["score"])))
            top_arts = matched_articles[:5]

            both_sum = sum(a["score"] for a in top_arts if a["team_side"] == "BOTH")
            home_raw = sum(a["score"] for a in top_arts if a["team_side"] == "H") + 0.35 * both_sum
            away_raw = sum(a["score"] for a in top_arts if a["team_side"] == "A") + 0.35 * both_sum
            home_score = round(max(-3.0, min(1.5, home_raw)), 2)
            away_score = round(max(-3.0, min(1.5, away_raw)), 2)
            home_flags = sorted({a["tag"] for a in top_arts if a["team_side"] in ("H", "BOTH") and a["tag"] not in ("賽前資訊", "賽前前瞻")})
            away_flags = sorted({a["tag"] for a in top_arts if a["team_side"] in ("A", "BOTH") and a["tag"] not in ("賽前資訊", "賽前前瞻")})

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
