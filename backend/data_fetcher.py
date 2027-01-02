"""
Data Fetcher v4 for Football AI Advisor (適可而止，時刻自律)
- Live HKJC Football Matches & Odds via HKJC GraphQL API (2 parallel batches, 7 markets)
  with strict ended/cancelled/postponed/overdue match filtering
- Deep Historical Dataset from football-data.co.uk (~51,900+ completed matches across 6 seasons & 28 leagues)
- Live league standings from ESPN Public Soccer API (24 domestic/cup/women's leagues)
- ESPN team recent 5-match form fallback for leagues outside football-data.co.uk (AD1, AD1W, TL1, ACL, KSA, etc.)
- League-scoped team name resolution to prevent cross-league false matches (e.g. Port FC vs FC Porto)
"""

from __future__ import annotations

import asyncio
import csv
import gzip
import io
import json
import os
import re
import time
from datetime import datetime, timedelta, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx

BASE_DIR = Path(__file__).resolve().parent.parent
CACHE_DIR = BASE_DIR / "data_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

HKJC_GRAPHQL_URL = "https://info.cld.hkjc.com/graphql/base/"
HKJC_HEADERS = {
    "Content-Type": "application/json",
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/126.0.0.0 Safari/537.36"
    ),
    "Origin": "https://bet.hkjc.com",
    "Referer": "https://bet.hkjc.com/",
}

# Match statuses that indicate a match has permanently finished or been cancelled/postponed.
# Note: "CLOSED" is intentionally NOT unconditional here because HKJC also uses CLOSED/SUSPENDED
# during temporary pre-kickoff or mid-match betting suspensions (封盤).
ENDED_MATCH_STATUSES = {
    "COMPLETED", "COMPLETE", "RESULT", "RESULTS",
    "FINAL", "FINALIZED", "ENDED", "END", "FT", "AET", "PEN",
    "SETTLED", "PAYOUT", "ABANDONED", "CANCELLED", "CANCELED",
    "POSTPONED", "VOID", "SUSPENDED_FINAL", "MATCH_ENDED",
}

LIVE_MATCH_STATUSES = {"INPLAY", "RUNNING", "LIVE", "HALFTIME", "FIRSTHALF", "SECONDHALF"}

# Max duration after kickoff before a match is automatically considered finished (120 mins)
MAX_LIVE_MINUTES = 120

HKJC_MATCH_LIST_QUERY = """
query matchList($startIndex: Int, $endIndex: Int,$startDate: String, $endDate: String, $matchIds: [String], $tournIds: [String], $fbOddsTypes: [FBOddsType]!, $fbOddsTypesM: [FBOddsType]!, $inplayOnly: Boolean, $featuredMatchesOnly: Boolean, $frontEndIds: [String], $earlySettlementOnly: Boolean, $showAllMatch: Boolean) {
    matches(startIndex: $startIndex,endIndex: $endIndex, startDate: $startDate, endDate: $endDate, matchIds: $matchIds, tournIds: $tournIds, fbOddsTypes: $fbOddsTypesM, inplayOnly: $inplayOnly, featuredMatchesOnly: $featuredMatchesOnly, frontEndIds: $frontEndIds, earlySettlementOnly: $earlySettlementOnly, showAllMatch: $showAllMatch) {
      id
      frontEndId
      matchDate
      kickOffTime
      status
      updateAt
      sequence
      esIndicatorEnabled
      homeTeam {
        id
        name_en
        name_ch
      }
      awayTeam {
        id
        name_en
        name_ch
      }
      tournament {
        id
        frontEndId
        nameProfileId
        isInteractiveServiceAvailable
        code
        name_en
        name_ch
      }
      isInteractiveServiceAvailable
      inplayDelay
      venue {
        code
        name_en
        name_ch
      }
      tvChannels {
        code
        name_en
        name_ch
      }
      liveEvents {
        id
        code
      }
      featureStartTime
      featureMatchSequence
      poolInfo {
        normalPools
        inplayPools
        sellingPools
        ntsInfo
        entInfo
        definedPools
      }
      runningResult {
        homeScore
        awayScore
        corner
        homeCorner
        awayCorner
      }
      runningResultExtra {
        homeScore
        awayScore
        corner
        homeCorner
        awayCorner
      }
      adminOperation {
        remark {
          typ
        }
      }
      foPools(fbOddsTypes: $fbOddsTypes) {
        id
        status
        oddsType
        instNo
        inplay
        name_ch
        name_en
        updateAt
        expectedSuspendDateTime
        lines {
          lineId
          status
          condition
          main
          combinations {
            combId
            str
            status
            offerEarlySettlement
            currentOdds
            selections {
              selId
              str
              name_ch
              name_en
            }
          }
        }
      }
    }
  }
"""

HKJC_HISTORIC_RESULTS_QUERY = """
query matchResults($startDate: String, $endDate: String, $startIndex: Int,$endIndex: Int,$teamId: String) {
    timeOffset {
    fb
    }
    matchNumByDate(startDate: $startDate, endDate: $endDate, teamId: $teamId) {
    total
    }
    matches: matchResult(startDate: $startDate, endDate: $endDate, startIndex: $startIndex,endIndex: $endIndex, teamId: $teamId) {
    id
    status
    frontEndId
    matchDayOfWeek
    matchNumber
    matchDate
    kickOffTime
    sequence
    homeTeam {
        id
        name_en
        name_ch
    }
    awayTeam {
        id
        name_en
        name_ch
    }
    tournament {
        code
        name_en
        name_ch
    }
    results {
        homeResult
        awayResult
        ttlCornerResult
        resultConfirmType
        payoutConfirmed
        stageId
        resultType
        sequence
    }
    poolInfo {
        payoutRefundPools
        refundPools
        ntsInfo
        entInfo
        definedPools
        ngsInfo {
        str
        name_en
        name_ch
        instNo
        }
        agsInfo {
        str
        name_en
        name_ch
        }
    }
    }
}
"""

FD_LEAGUES = [
    "E0", "E1", "E2", "E3",
    "SC0", "SC1",
    "D1", "D2",
    "I1", "I2",
    "SP1", "SP2",
    "F1", "F2",
    "B1", "N1", "P1", "T1", "G1",
]


def get_dynamic_fd_seasons(num_seasons: int = 6) -> List[str]:
    """Automatically compute rolling football season codes (e.g. ['2122', ..., '2627']) from current date."""
    now_dt = datetime.now(timezone.utc)
    # European season starts in July/August
    cur_start_yr = now_dt.year if now_dt.month >= 7 else (now_dt.year - 1)
    seasons = []
    for y in range(cur_start_yr - num_seasons + 1, cur_start_yr + 1):
        seasons.append(f"{y % 100:02d}{(y + 1) % 100:02d}")
    return seasons


FD_SEASONS = get_dynamic_fd_seasons(8)
FD_EXTRA_LEAGUES = ["JPN", "USA", "BRA", "DNK", "AUT", "SWZ", "SWE", "NOR", "POL"]

# Phase C: ESPN 2-season historical results for leagues uncovered by football-data.co.uk
ESPN_HISTORY_LEAGUES = {
    "KSA": "ksa.1",
    "TL1": "tha.1",
    "AD1": "aus.1",
    "CSL": "chn.1",
    "ACL": "afc.champions",
    "AFCC": "afc.cup",
    "AD1W": "aus.w.1",
}

# HKJC tournament code -> football-data.co.uk league code (for league-scoped historical matching)
HKJC_TO_FD_LEAGUE = {
    "EPL": "E0", "ED1": "E1", "ED2": "E2", "ED3": "E3",
    "SPL": "SC0", "SC1": "SC1",
    "GSL": "D1", "GD2": "D2",
    "ISA": "I1", "IS2": "I2",
    "SFL": "SP1", "SD2": "SP2",
    "FFL": "F1", "FD2": "F2",
    "BFL": "B1", "DFL": "N1", "PFL": "P1", "TSL": "T1", "GSL1": "G1",
    "J1": "JPN", "MLS": "USA", "BPL": "BRA",
}

# Expanded ESPN public standings leagues (men's / domestic & continental)
ESPN_LEAGUES = {
    "EPL": "eng.1",
    "ED1": "eng.2",
    "ED2": "eng.3",
    "ED3": "eng.4",
    "SPL": "sco.1",
    "BFL": "bel.1",
    "PFL": "por.1",
    "AD1": "aus.1",
    "TL1": "tha.1",
    "KSA": "ksa.1",
    "CSL": "chn.1",
    "SFL": "esp.1",
    "ISA": "ita.1",
    "GSL": "ger.1",
    "FFL": "fra.1",
    "DFL": "ned.1",
    "TSL": "tur.1",
    "J1": "jpn.1",
    "MLS": "usa.1",
    "UCL": "uefa.champions",
    "UEL": "uefa.europa",
    "ACL": "afc.champions",
    "AFCC": "afc.cup",
}

# Dedicated women's leagues on ESPN (kept isolated from men's standings!)
ESPN_WOMENS_LEAGUES = {
    "AD1W": "aus.w.1",
}

TEAM_ALIASES: Dict[str, str] = {
    "man utd": "manchester united",
    "man united": "manchester united",
    "man city": "manchester city",
    "sheff utd": "sheffield united",
    "sheff wed": "sheffield wednesday",
    "sheff wednesday": "sheffield wednesday",
    "nottm forest": "nottingham forest",
    "nott'm forest": "nottingham forest",
    "nottingham": "nottingham forest",
    "wolves": "wolverhampton wanderers",
    "wolverhampton": "wolverhampton wanderers",
    "spurs": "tottenham hotspur",
    "tottenham": "tottenham hotspur",
    "west ham": "west ham united",
    "newcastle": "newcastle united",
    "leeds": "leeds united",
    "leicester": "leicester city",
    "brighton": "brighton and hove albion",
    "west brom": "west bromwich albion",
    "qpr": "queens park rangers",
    "peterboro": "peterborough united",
    "peterborough": "peterborough united",
    "bruges": "club brugge",
    "club bruges": "club brugge",
    "cercle bruges": "cercle brugge",
    "st truiden": "sint truidense",
    "st. truiden": "sint truidense",
    "standard": "standard liege",
    "union st gilloise": "union saint gilloise",
    "union sg": "union saint gilloise",
    "st gilloise": "union saint gilloise",
    "oud heverlee leuven": "oh leuven",
    "ohl": "oh leuven",
    "charleroi": "sporting charleroi",
    "sporting lisbon": "sporting cp",
    "sp lisbon": "sporting cp",
    "porto": "fc porto",
    "benfica": "sl benfica",
    "braga": "sporting braga",
    "sp braga": "sporting braga",
    "guimaraes": "vitoria guimaraes",
    "vitoria sc": "vitoria guimaraes",
    "estrela": "estrela amadora",
    "hearts": "heart of midlothian",
    "hibs": "hibernian",
    "st mirren": "saint mirren",
    "st johnstone": "saint johnstone",
    "dundee utd": "dundee united",
    "ath bilbao": "athletic bilbao",
    "ath madrid": "atletico madrid",
    "betis": "real betis",
    "sociedad": "real sociedad",
    "celta": "celta vigo",
    "espanol": "espanyol",
    "vallecano": "rayo vallecano",
    "inter": "inter milan",
    "ac milan": "milan",
    "verona": "hellas verona",
    "ein frankfurt": "eintracht frankfurt",
    "m'gladbach": "borussia monchengladbach",
    "gladbach": "borussia monchengladbach",
    "dortmund": "borussia dortmund",
    "bayern": "bayern munich",
    "leverkusen": "bayer leverkusen",
    "rb leipzig": "leipzig",
    "st pauli": "fc st pauli",
    "paris sg": "paris saint germain",
    "psg": "paris saint germain",
    "st etienne": "saint etienne",
    "az alkmaar": "az",
    "psv eindhoven": "psv",
    "western sydney wanderers": "western sydney wanderers",
    "central coast mariners": "central coast mariners",
    "melbourne victory": "melbourne victory",
    "melbourne city": "melbourne city",
    "adelaide utd": "adelaide united",
    "brisbane roar": "brisbane roar",
    "sydney fc": "sydney",
    "perth glory": "perth glory",
    "macarthur fc": "macarthur",
    "wellington phoenix": "wellington phoenix",
    "auckland fc": "auckland",
    "melbourne city women": "melbourne city",
    "sydney fc women": "sydney",
    "adelaide utd women": "adelaide united",
    "central coast mariners women": "central coast mariners",
    "western sydney wanderers women": "western sydney wanderers",
    "canberra utd women": "canberra united",
    "perth glory women": "perth glory",
    "brisbane roar women": "brisbane roar",
    "melbourne victory women": "melbourne victory",
    "newcastle jets women": "newcastle jets",
    "wellington phoenix women": "wellington phoenix",
    "buriram utd": "buriram united",
    "bangkok utd": "bangkok united",
    "chiangrai utd": "chiangrai united",
    "bg pathum utd": "bg pathum united",
    "ayutthaya utd": "ayutthaya united",
    "sisaket utd": "sisaket united",
    "prachuap": "pt prachuap",
    "port fc": "port",
    "uthai thani": "uthai thani",
    "ratchaburi": "ratchaburi",
    "chonburi": "chonburi",
    "sukhothai": "sukhothai",
    "lamphun warriors": "lamphun warriors",
    "rayong": "rayong",
    "al nassr": "al nassr",
    "al hilal": "al hilal",
    "al wasl": "al wasl",
    "al wahda": "al wahda",
    "oxford utd": "oxford united",
    "cambridge utd": "cambridge united",
    "rotherham": "rotherham united",
    "bolton": "bolton wanderers",
    "wigan": "wigan athletic",
    "charlton": "charlton athletic",
    "wycombe": "wycombe wanderers",
    "huddersfield": "huddersfield town",
    "lincoln": "lincoln city",
    "blackpool": "blackpool",
    "barnsley": "barnsley",
    "reading": "reading",
    "exeter": "exeter city",
    "stockport": "stockport county",
    "mansfield": "mansfield town",
    "crawley": "crawley town",
    "leyton orient": "leyton orient",
    "bristol rovers": "bristol rovers",
    "bristol city": "bristol city",
    "northampton": "northampton town",
    "shrewsbury": "shrewsbury town",
    "burton": "burton albion",
    "burton albion": "burton albion",
    "stevenage": "stevenage",
    "wrexham": "wrexham",
    "birmingham": "birmingham city",
    "coventry": "coventry city",
    "norwich": "norwich city",
    "swansea": "swansea city",
    "cardiff": "cardiff city",
    "hull": "hull city",
    "stoke": "stoke city",
    "derby": "derby county",
    "preston": "preston north end",
    "plymouth": "plymouth argyle",
    "portsmouth": "portsmouth",
    "luton": "luton town",
    "ipswich": "ipswich town",
    "blackburn": "blackburn rovers",
    "middlesbrough": "middlesbrough",
    "sunderland": "sunderland",
    "burnley": "burnley",
    "watford": "watford",
    "millwall": "millwall",
    "southampton": "southampton",
    "crystal palace": "crystal palace",
    "aston villa": "aston villa",
    "bournemouth": "afc bournemouth",
    "brentford": "brentford",
    "fulham": "fulham",
    "everton": "everton",
    "chelsea": "chelsea",
    "arsenal": "arsenal",
    "liverpool": "liverpool",
}


# ---------------------------------------------------------------------------
# Match Time & Lifecycle Status Helpers (Shared Across Fetcher/API/Predictor)
# ---------------------------------------------------------------------------

def parse_kickoff_ts(iso_str: Optional[str]) -> Optional[float]:
    """Parse HKJC ISO timestamp (e.g. '2026-12-27T20:30:00.000+08:00') to Unix epoch seconds."""
    if not iso_str:
        return None
    try:
        s = iso_str.strip()
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except Exception:
        return None


def is_match_ended(
    status: Optional[str],
    kickoff_iso: Optional[str],
    now_ts: Optional[float] = None,
    max_live_minutes: int = MAX_LIVE_MINUTES,
) -> bool:
    """Return True if a match has finished, been cancelled/postponed, or exceeded max live duration."""
    st = (status or "").strip().upper()
    if st in ENDED_MATCH_STATUSES:
        return True
    if any(tok in st for tok in ("COMPLET", "RESULT", "FINAL", "CANCEL", "POSTPON", "ABANDON", "SETTL", "VOID")):
        return True
    ko_ts = parse_kickoff_ts(kickoff_iso)
    now = time.time() if now_ts is None else now_ts
    # "CLOSED" before kickoff or during the first 85 minutes of play is a temporary HKJC suspension (封盤), not FT
    if "CLOSE" in st:
        if ko_ts is None or (now - ko_ts) >= 85.0 * 60.0:
            return True
    if ko_ts is not None:
        if (now - ko_ts) > (max_live_minutes * 60.0):
            return True
    return False


def is_match_started(
    kickoff_iso: Optional[str],
    status: Optional[str] = None,
    inplay: bool = False,
    now_ts: Optional[float] = None,
) -> bool:
    """Return True if a match has already kicked off (live or ended)."""
    if inplay:
        return True
    st = (status or "").strip().upper()
    if st in LIVE_MATCH_STATUSES or st in ENDED_MATCH_STATUSES:
        return True
    ko_ts = parse_kickoff_ts(kickoff_iso)
    if ko_ts is not None:
        now = time.time() if now_ts is None else now_ts
        if now >= ko_ts:
            return True
    return False


def normalize_team_name(name: str) -> str:
    if not name:
        return ""
    s = name.lower().strip()
    repl = {
        "é": "e", "è": "e", "ê": "e", "ë": "e",
        "á": "a", "à": "a", "â": "a", "ä": "a", "ã": "a",
        "í": "i", "ì": "i", "î": "i", "ï": "i",
        "ó": "o", "ò": "o", "ô": "o", "ö": "o", "õ": "o", "ø": "o",
        "ú": "u", "ù": "u", "û": "u", "ü": "u",
        "ñ": "n", "ç": "c", "ş": "s", "ğ": "g", "ı": "i", "ß": "ss",
    }
    for k, v in repl.items():
        s = s.replace(k, v)
    s = re.sub(r"['’`.,\-/()&]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    if s in TEAM_ALIASES:
        return TEAM_ALIASES[s]
    s_clean = re.sub(
        r"\b(fc|afc|sc|cf|ac|fk|sk|sv|vfl|vfb|tsv|rc|cd|ud|sd|ca|as|ss|us|kv|krc|rsc|kaa|kvc|rkc|vvv|pec|nac|nec|women|ladies)\b",
        "",
        s,
    )
    s_clean = re.sub(r"\s+", " ", s_clean).strip()
    if s_clean in TEAM_ALIASES:
        return TEAM_ALIASES[s_clean]
    s_exp = re.sub(r"\butd\b", "united", s_clean)
    s_exp = re.sub(r"\bst\b", "saint", s_exp)
    if s_exp in TEAM_ALIASES:
        return TEAM_ALIASES[s_exp]
    return s_exp or s


def best_team_match(
    query_name: str,
    candidate_keys: List[str],
    min_score: float = 0.82,
) -> Optional[str]:
    """Find best matching canonical team key with stricter short-name guard (prevents Port -> Porto)."""
    norm = normalize_team_name(query_name)
    if not norm:
        return None
    if norm in candidate_keys:
        return norm

    q_tokens = set(norm.split())
    best_key = None
    best_score = 0.0
    for key in candidate_keys:
        if key == norm:
            return key
        k_tokens = set(key.split())
        # Prevent single very-short token (like 'port') from falsely matching 'fc porto' / 'portsmouth'
        if q_tokens and k_tokens and (q_tokens.issubset(k_tokens) or k_tokens.issubset(q_tokens)):
            shorter = min(len(norm), len(key))
            if shorter < 5 and len(q_tokens) == 1 and len(k_tokens) == 1:
                score = SequenceMatcher(None, norm, key).ratio()
            else:
                score = 0.88 + 0.1 * (shorter / max(len(norm), len(key)))
        else:
            score = SequenceMatcher(None, norm, key).ratio()
        if score > best_score:
            best_score = score
            best_key = key

    return best_key if best_score >= min_score else None


def _parse_float(val: Any) -> Optional[float]:
    if val is None or val == "":
        return None
    try:
        return float(val)
    except (ValueError, TypeError):
        return None


def _parse_hkjc_pools(fo_pools: List[Dict[str, Any]]) -> Dict[str, Any]:
    parsed: Dict[str, Any] = {
        "HAD": None,
        "HDC": [],
        "HIL": [],
        "FHL": [],
        "CRS": [],
        "CHL": [],
        "FCH": [],
        "HFT": [],
        "FHA": None,
    }
    suspended_markets: set = set()
    for pool in fo_pools or []:
        otype = pool.get("oddsType")
        status = pool.get("status")
        status_u = str(status or "").strip().upper()
        pool_is_susp = any(tok in status_u for tok in ("SUSPEND", "CLOSE", "STOP"))
        inplay = bool(pool.get("inplay"))
        lines = pool.get("lines") or []

        if otype in ("HAD", "FHA"):
            if lines:
                main_line = next((ln for ln in lines if ln.get("main")), lines[0])
                odds_map: Dict[str, float] = {}
                for c in main_line.get("combinations") or []:
                    od = _parse_float(c.get("currentOdds"))
                    if od and od > 1.0:
                        odds_map[c.get("str", "")] = od
                if odds_map:
                    parsed[otype] = {
                        "status": status,
                        "inplay": inplay,
                        "H": odds_map.get("H"),
                        "D": odds_map.get("D"),
                        "A": odds_map.get("A"),
                    }
            if pool_is_susp or not parsed[otype]:
                if pool_is_susp:
                    suspended_markets.add(otype)

        elif otype == "HDC":
            for ln in lines:
                cond = ln.get("condition")
                if not cond:
                    continue
                odds_map = {}
                for c in ln.get("combinations") or []:
                    od = _parse_float(c.get("currentOdds"))
                    if od and od > 1.0:
                        odds_map[c.get("str", "")] = od
                if "H" in odds_map and "A" in odds_map:
                    parsed["HDC"].append({
                        "lineId": ln.get("lineId"),
                        "condition": cond,
                        "main": bool(ln.get("main")),
                        "status": ln.get("status") or status,
                        "H": odds_map["H"],
                        "A": odds_map["A"],
                    })
            parsed["HDC"].sort(key=lambda x: (not x["main"], x["condition"]))
            if pool_is_susp:
                suspended_markets.add("HDC")

        elif otype in ("HIL", "CHL", "FHL", "FCH"):
            for ln in lines:
                cond = ln.get("condition")
                if not cond:
                    continue
                odds_map = {}
                for c in ln.get("combinations") or []:
                    od = _parse_float(c.get("currentOdds"))
                    if od and od > 1.0:
                        odds_map[c.get("str", "")] = od
                if "H" in odds_map and "L" in odds_map:
                    parsed[otype].append({
                        "lineId": ln.get("lineId"),
                        "condition": cond,
                        "main": bool(ln.get("main")),
                        "status": ln.get("status") or status,
                        "H": odds_map["H"],
                        "L": odds_map["L"],
                    })
            parsed[otype].sort(key=lambda x: (not x["main"], x["condition"]))
            if pool_is_susp:
                suspended_markets.add(otype)

        elif otype == "CRS" and lines:
            main_line = next((ln for ln in lines if ln.get("main")), lines[0])
            scores = []
            for c in main_line.get("combinations") or []:
                od = _parse_float(c.get("currentOdds"))
                s = c.get("str", "")
                if od and od > 1.0 and ":" in s:
                    scores.append({"score": s, "odds": od})
            parsed["CRS"] = scores

        elif otype == "HFT" and lines:
            main_line = next((ln for ln in lines if ln.get("main")), lines[0])
            combos = []
            for c in main_line.get("combinations") or []:
                od = _parse_float(c.get("currentOdds"))
                s = c.get("str", "")
                if od and od > 1.0 and ":" in s:
                    combos.append({"code": s, "odds": od})
            parsed["HFT"] = combos

    parsed["_suspended_markets"] = sorted(suspended_markets)
    return parsed


class FootballDataHub:
    """Centralized cache and fetcher for HKJC live odds, 6-season historical CSVs, and ESPN standings/form."""

    def __init__(self) -> None:
        self._hkjc_cache: List[Dict[str, Any]] = []
        self._hkjc_fetched_at: float = 0.0
        self._hkjc_ttl: float = 60.0
        self._hkjc_error: Optional[str] = None

        self.historical_matches: List[Dict[str, Any]] = []
        self.espn_historical_matches: List[Dict[str, Any]] = []
        self.espn_standings: Dict[str, Dict[str, Any]] = {}
        self.espn_standings_by_league: Dict[str, Dict[str, Dict[str, Any]]] = {}
        self.espn_womens_standings: Dict[str, Dict[str, Any]] = {}
        self.espn_team_forms: Dict[str, List[Dict[str, Any]]] = {}  # key: f"{espn_slug}:{team_id}"
        self.espn_match_summaries: Dict[str, Dict[str, Any]] = {}  # key: hkjc match_id
        self.match_weather: Dict[str, Dict[str, Any]] = {}  # key: hkjc match_id
        self._initialized: bool = False
        self._lock = asyncio.Lock()

    async def ensure_initialized(self) -> None:
        if self._initialized:
            return
        async with self._lock:
            if self._initialized:
                return
            await asyncio.gather(
                self.load_historical_data(),
                self.load_espn_standings(),
                self.load_espn_history(),
                self.get_hkjc_matches(force=True),
            )
            # Hydrate ESPN recent 5-match form for active matches in leagues without football-data history
            await self.hydrate_espn_forms_for_matches(self._hkjc_cache)
            self._initialized = True

    async def _query_hkjc_batch(
        self, client: httpx.AsyncClient, odds_types: List[str]
    ) -> List[Dict[str, Any]]:
        payload = {
            "operationName": "matchList",
            "variables": {
                "fbOddsTypes": odds_types,
                "fbOddsTypesM": odds_types,
                "startDate": None, "endDate": None, "tournIds": None, "matchIds": None,
                "featuredMatchesOnly": False, "frontEndIds": None,
                "earlySettlementOnly": False, "showAllMatch": False,
                "startIndex": None, "endIndex": None,
            },
            "query": HKJC_MATCH_LIST_QUERY,
        }
        resp = await client.post(HKJC_GRAPHQL_URL, json=payload, headers=HKJC_HEADERS)
        resp.raise_for_status()
        body = resp.json()
        return (body.get("data") or {}).get("matches") or []

    def filter_active_matches(self, matches: List[Dict[str, Any]], now_ts: Optional[float] = None) -> List[Dict[str, Any]]:
        """Drop ended/overdue matches and refresh dynamic `inplay` status against current wall-clock time."""
        now = time.time() if now_ts is None else now_ts
        active: List[Dict[str, Any]] = []
        for m in matches:
            if is_match_ended(m.get("status"), m.get("kickOffTime"), now_ts=now):
                continue
            ko_ts = m.get("kickOffTs") or parse_kickoff_ts(m.get("kickOffTime"))
            is_live = is_match_started(m.get("kickOffTime"), m.get("status"), bool(m.get("inplay")), now_ts=now)
            if is_live != m.get("inplay") or m.get("kickOffTs") != ko_ts:
                m = dict(m)
                m["inplay"] = is_live
                m["kickOffTs"] = ko_ts
            active.append(m)
        return active

    async def get_hkjc_matches(self, force: bool = False) -> Dict[str, Any]:
        now = time.time()
        if not force and self._hkjc_cache and (now - self._hkjc_fetched_at) < self._hkjc_ttl:
            active_cached = self.filter_active_matches(self._hkjc_cache, now_ts=now)
            return {
                "matches": active_cached,
                "fetched_at": self._hkjc_fetched_at,
                "source": "HKJC Live GraphQL",
                "error": self._hkjc_error,
            }

        try:
            async with httpx.AsyncClient(timeout=22.0) as client:
                batch_a, batch_b = await asyncio.gather(
                    self._query_hkjc_batch(client, ["HAD", "HDC", "HIL", "FHA"]),
                    self._query_hkjc_batch(client, ["FHL", "CHL", "FCH"]),
                    return_exceptions=True,
                )

            if isinstance(batch_a, Exception):
                raise batch_a

            extra_pools_by_id: Dict[str, List[Dict[str, Any]]] = {}
            for extra_batch in (batch_b,):
                if isinstance(extra_batch, list):
                    for m in extra_batch:
                        mid = str(m.get("id", ""))
                        if mid:
                            extra_pools_by_id.setdefault(mid, []).extend(m.get("foPools") or [])

            formatted = []
            for m in batch_a:
                mid = str(m.get("id", ""))
                home = m.get("homeTeam") or {}
                away = m.get("awayTeam") or {}
                tourn = m.get("tournament") or {}
                kickoff_iso = m.get("kickOffTime") or ""
                status_raw = m.get("status") or ""

                # Layer 1 filter: skip ended / cancelled / postponed / overdue matches immediately
                if is_match_ended(status_raw, kickoff_iso, now_ts=now):
                    continue

                merged_pools = list(m.get("foPools") or []) + extra_pools_by_id.get(mid, [])
                pools = _parse_hkjc_pools(merged_pools)
                susp_mkts = list(pools.pop("_suspended_markets", []))
                running = m.get("runningResult")
                ko_ts = parse_kickoff_ts(kickoff_iso)
                status_str = status_raw.upper()
                is_live_now = (
                    status_str in LIVE_MATCH_STATUSES
                    or (running is not None and running.get("homeScore") is not None)
                    or (ko_ts is not None and now >= ko_ts)
                )

                has_any_odds = bool(
                    pools["HAD"] or pools["FHA"] or pools["HDC"]
                    or pools["HIL"] or pools["FHL"] or pools["CHL"] or pools["FCH"]
                )
                match_is_closed = "CLOSE" in status_str or "SUSPEND" in status_str
                odds_suspended = bool((not has_any_odds) or match_is_closed)
                if not has_any_odds:
                    susp_mkts = ["ALL"]

                formatted.append({
                    "id": mid,
                    "frontEndId": m.get("frontEndId") or "",
                    "matchDate": m.get("matchDate") or "",
                    "kickOffTime": kickoff_iso,
                    "kickOffTs": ko_ts,
                    "status": status_raw,
                    "inplay": is_live_now,
                    "odds_suspended": odds_suspended,
                    "suspended_markets": susp_mkts,
                    "homeTeam": {
                        "id": str(home.get("id", "")),
                        "name_en": home.get("name_en") or "",
                        "name_ch": home.get("name_ch") or home.get("name_en") or "",
                    },
                    "awayTeam": {
                        "id": str(away.get("id", "")),
                        "name_en": away.get("name_en") or "",
                        "name_ch": away.get("name_ch") or away.get("name_en") or "",
                    },
                    "tournament": {
                        "code": tourn.get("code") or "",
                        "name_en": tourn.get("name_en") or "",
                        "name_ch": tourn.get("name_ch") or tourn.get("name_en") or "",
                    },
                    "runningResult": running,
                    "odds": pools,
                })

            formatted.sort(key=lambda x: x["kickOffTime"])
            self._hkjc_cache = formatted
            self._hkjc_fetched_at = now
            self._hkjc_error = None
            return {
                "matches": formatted,
                "fetched_at": now,
                "source": "HKJC Live GraphQL",
                "error": None,
            }
        except Exception as exc:
            self._hkjc_error = str(exc)
            active_cached = self.filter_active_matches(self._hkjc_cache, now_ts=now)
            return {
                "matches": active_cached,
                "fetched_at": self._hkjc_fetched_at,
                "source": "HKJC Cache (Fallback)" if active_cached else "Error",
                "error": str(exc),
            }

    async def load_historical_data(self, max_age_hours: float = 24.0) -> int:
        eff_max_age = float(os.environ.get("HISTORICAL_CACHE_MAX_AGE_HOURS") or max_age_hours)
        cache_file = CACHE_DIR / "fd_historical_v5.json.gz"
        if cache_file.exists():
            age_hours = (time.time() - cache_file.stat().st_mtime) / 3600.0
            if age_hours < eff_max_age:
                try:
                    with gzip.open(cache_file, "rt", encoding="utf-8") as f:
                        self.historical_matches = json.load(f)
                    if len(self.historical_matches) > 5000:
                        return len(self.historical_matches)
                except Exception:
                    pass

        sem = asyncio.Semaphore(16)
        tasks = []
        active_seasons = get_dynamic_fd_seasons(8)
        async with httpx.AsyncClient(timeout=22.0, follow_redirects=True) as client:
            for season in active_seasons:
                for league in FD_LEAGUES:
                    url = f"https://www.football-data.co.uk/mmz4281/{season}/{league}.csv"
                    tasks.append(self._fetch_fd_csv(client, sem, url, season, league, extra=False))
            for league in FD_EXTRA_LEAGUES:
                url = f"https://www.football-data.co.uk/new/{league}.csv"
                tasks.append(self._fetch_fd_csv(client, sem, url, "extra", league, extra=True))
            results = await asyncio.gather(*tasks, return_exceptions=True)

        all_rows: List[Dict[str, Any]] = []
        for res in results:
            if isinstance(res, list):
                all_rows.extend(res)

        all_rows.sort(key=lambda r: r["iso_date"])
        self.historical_matches = all_rows

        if all_rows:
            try:
                with gzip.open(cache_file, "wt", encoding="utf-8") as f:
                    json.dump(all_rows, f, separators=(",", ":"))
            except Exception:
                pass
        return len(all_rows)

    @staticmethod
    def _first_valid(*vals: Optional[float]) -> Optional[float]:
        for v in vals:
            if v is not None:
                return v
        return None

    async def _fetch_fd_csv(
        self,
        client: httpx.AsyncClient,
        sem: asyncio.Semaphore,
        url: str,
        season: str,
        league: str,
        extra: bool = False,
    ) -> List[Dict[str, Any]]:
        async with sem:
            try:
                r = await client.get(url)
                if r.status_code != 200 or len(r.text) < 100:
                    return []
                text = r.text.lstrip("\ufeff")
                reader = csv.DictReader(io.StringIO(text))
                rows: List[Dict[str, Any]] = []
                for row in reader:
                    home = (row.get("HomeTeam") or row.get("Home") or "").strip()
                    away = (row.get("AwayTeam") or row.get("Away") or "").strip()
                    fthg = _parse_float(row.get("FTHG") if "FTHG" in row else row.get("HG"))
                    ftag = _parse_float(row.get("FTAG") if "FTAG" in row else row.get("AG"))
                    date_str = (row.get("Date") or "").strip()
                    if not home or not away or fthg is None or ftag is None or not date_str:
                        continue

                    parts = date_str.split("/")
                    if len(parts) == 3:
                        d, m, y = parts
                        if len(y) == 2:
                            y = "20" + y
                        iso_date = f"{y}-{m.zfill(2)}-{d.zfill(2)}"
                    else:
                        iso_date = date_str

                    if extra and iso_date < "2019-07-01":
                        continue

                    # Phase A: include closing odds fallbacks (PSCH/AvgCH/B365CH) for extra leagues
                    oh = self._first_valid(
                        _parse_float(row.get("PSH")),
                        _parse_float(row.get("B365H")),
                        _parse_float(row.get("AvgH")),
                        _parse_float(row.get("PH")),
                        _parse_float(row.get("PSCH")),
                        _parse_float(row.get("AvgCH")),
                        _parse_float(row.get("B365CH")),
                        _parse_float(row.get("MaxCH")),
                        _parse_float(row.get("MaxH")),
                    )
                    od = self._first_valid(
                        _parse_float(row.get("PSD")),
                        _parse_float(row.get("B365D")),
                        _parse_float(row.get("AvgD")),
                        _parse_float(row.get("PD")),
                        _parse_float(row.get("PSCD")),
                        _parse_float(row.get("AvgCD")),
                        _parse_float(row.get("B365CD")),
                        _parse_float(row.get("MaxCD")),
                        _parse_float(row.get("MaxD")),
                    )
                    oa = self._first_valid(
                        _parse_float(row.get("PSA")),
                        _parse_float(row.get("B365A")),
                        _parse_float(row.get("AvgA")),
                        _parse_float(row.get("PA")),
                        _parse_float(row.get("PSCA")),
                        _parse_float(row.get("AvgCA")),
                        _parse_float(row.get("B365CA")),
                        _parse_float(row.get("MaxCA")),
                        _parse_float(row.get("MaxA")),
                    )
                    o_over = self._first_valid(
                        _parse_float(row.get("P>2.5")),
                        _parse_float(row.get("B365>2.5")),
                        _parse_float(row.get("Avg>2.5")),
                        _parse_float(row.get("PC>2.5")),
                        _parse_float(row.get("AvgC>2.5")),
                        _parse_float(row.get("B365C>2.5")),
                    )
                    o_under = self._first_valid(
                        _parse_float(row.get("P<2.5")),
                        _parse_float(row.get("B365<2.5")),
                        _parse_float(row.get("Avg<2.5")),
                        _parse_float(row.get("PC<2.5")),
                        _parse_float(row.get("AvgC<2.5")),
                        _parse_float(row.get("B365C<2.5")),
                    )

                    # Phase A: parse Asian Handicap line & odds (0.0 is valid, so use _first_valid!)
                    ah_line = self._first_valid(
                        _parse_float(row.get("AHh")),
                        _parse_float(row.get("AHCh")),
                    )
                    ah_oh = self._first_valid(
                        _parse_float(row.get("PAHH")),
                        _parse_float(row.get("AvgAHH")),
                        _parse_float(row.get("B365AHH")),
                        _parse_float(row.get("PCAHH")),
                        _parse_float(row.get("AvgCAHH")),
                        _parse_float(row.get("B365CAHH")),
                    )
                    ah_oa = self._first_valid(
                        _parse_float(row.get("PAHA")),
                        _parse_float(row.get("AvgAHA")),
                        _parse_float(row.get("B365AHA")),
                        _parse_float(row.get("PCAHA")),
                        _parse_float(row.get("AvgCAHA")),
                        _parse_float(row.get("B365CAHA")),
                    )

                    hthg = _parse_float(row.get("HTHG"))
                    htag = _parse_float(row.get("HTAG"))
                    hc = _parse_float(row.get("HC"))
                    ac = _parse_float(row.get("AC"))
                    hxg = _parse_float(row.get("HxG"))
                    axg = _parse_float(row.get("AxG"))
                    hst = _parse_float(row.get("HST"))
                    ast = _parse_float(row.get("AST"))
                    hs = _parse_float(row.get("HS"))
                    as_ = _parse_float(row.get("AS"))
                    hf = _parse_float(row.get("HF"))
                    af = _parse_float(row.get("AF"))
                    hy = _parse_float(row.get("HY"))
                    ay = _parse_float(row.get("AY"))
                    hr = _parse_float(row.get("HR"))
                    ar = _parse_float(row.get("AR"))
                    referee = (row.get("Referee") or "").strip() or None

                    # v7: Opening vs Closing odds + Pinnacle sharp vs Market Avg odds
                    p_oh = self._first_valid(_parse_float(row.get("PSH")), _parse_float(row.get("PH")))
                    p_od = self._first_valid(_parse_float(row.get("PSD")), _parse_float(row.get("PD")))
                    p_oa = self._first_valid(_parse_float(row.get("PSA")), _parse_float(row.get("PA")))
                    avg_oh = self._first_valid(_parse_float(row.get("AvgH")), _parse_float(row.get("B365H")))
                    avg_od = self._first_valid(_parse_float(row.get("AvgD")), _parse_float(row.get("B365D")))
                    avg_oa = self._first_valid(_parse_float(row.get("AvgA")), _parse_float(row.get("B365A")))
                    cl_oh = self._first_valid(_parse_float(row.get("PSCH")), _parse_float(row.get("AvgCH")), _parse_float(row.get("B365CH")))
                    cl_od = self._first_valid(_parse_float(row.get("PSCD")), _parse_float(row.get("AvgCD")), _parse_float(row.get("B365CD")))
                    cl_oa = self._first_valid(_parse_float(row.get("PSCA")), _parse_float(row.get("AvgCA")), _parse_float(row.get("B365CA")))

                    rows.append({
                        "season": season,
                        "league": league,
                        "iso_date": iso_date,
                        "home": home,
                        "away": away,
                        "home_norm": normalize_team_name(home),
                        "away_norm": normalize_team_name(away),
                        "fthg": int(fthg),
                        "ftag": int(ftag),
                        "hthg": int(hthg) if hthg is not None else None,
                        "htag": int(htag) if htag is not None else None,
                        "hc": int(hc) if hc is not None else None,
                        "ac": int(ac) if ac is not None else None,
                        "hxg": hxg,
                        "axg": axg,
                        "hst": hst,
                        "ast": ast,
                        "hs": hs,
                        "as": as_,
                        "hf": int(hf) if hf is not None else None,
                        "af": int(af) if af is not None else None,
                        "hy": int(hy) if hy is not None else None,
                        "ay": int(ay) if ay is not None else None,
                        "hr": int(hr) if hr is not None else None,
                        "ar": int(ar) if ar is not None else None,
                        "referee": referee,
                        "oh": oh,
                        "od": od,
                        "oa": oa,
                        "oo": o_over,
                        "ou": o_under,
                        "ah_line": ah_line,
                        "ah_oh": ah_oh,
                        "ah_oa": ah_oa,
                        "p_oh": p_oh, "p_od": p_od, "p_oa": p_oa,
                        "avg_oh": avg_oh, "avg_od": avg_od, "avg_oa": avg_oa,
                        "cl_oh": cl_oh, "cl_od": cl_od, "cl_oa": cl_oa,
                    })
                return rows
            except Exception:
                return []

    async def load_espn_history(self, max_age_hours: float = 24.0, days_back: int = 720) -> int:
        """Phase C: Fetch last 2 seasons of completed results for Asian/Middle East leagues via ESPN scoreboard."""
        eff_max_age = float(os.environ.get("HISTORICAL_CACHE_MAX_AGE_HOURS") or max_age_hours)
        cache_file = CACHE_DIR / "espn_history_v6.json.gz"
        if cache_file.exists():
            age_hours = (time.time() - cache_file.stat().st_mtime) / 3600.0
            if age_hours < eff_max_age:
                try:
                    with gzip.open(cache_file, "rt", encoding="utf-8") as f:
                        self.espn_historical_matches = json.load(f)
                    if len(self.espn_historical_matches) > 200:
                        return len(self.espn_historical_matches)
                except Exception:
                    pass

        now_dt = datetime.now(timezone.utc)
        years = [now_dt.year - 1, now_dt.year]
        sem = asyncio.Semaphore(12)

        async def _fetch_year(client: httpx.AsyncClient, lg_code: str, slug: str, yr: int) -> List[Dict[str, Any]]:
            url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/scoreboard?dates={yr}&limit=500"
            is_w = lg_code.endswith("W")
            async with sem:
                try:
                    r = await client.get(url)
                    if r.status_code != 200:
                        return []
                    out = []
                    for ev in (r.json().get("events") or []):
                        comp = (ev.get("competitions") or [{}])[0]
                        st = ((comp.get("status") or {}).get("type") or {})
                        if not st.get("completed"):
                            continue
                        comps = comp.get("competitors") or []
                        h_c = next((c for c in comps if c.get("homeAway") == "home"), None)
                        a_c = next((c for c in comps if c.get("homeAway") == "away"), None)
                        if not h_c or not a_c:
                            continue
                        hg = _parse_float(h_c.get("score"))
                        ag = _parse_float(a_c.get("score"))
                        if hg is None or ag is None:
                            continue
                        h_name = (h_c.get("team") or {}).get("displayName") or ""
                        a_name = (a_c.get("team") or {}).get("displayName") or ""
                        iso_d = (ev.get("date") or "")[:10]
                        if not h_name or not a_name or len(iso_d) != 10:
                            continue
                        out.append({
                            "id": str(ev.get("id") or f"{lg_code}:{iso_d}:{h_name}:{a_name}"),
                            "league": lg_code,
                            "iso_date": iso_d,
                            "home": h_name,
                            "away": a_name,
                            "home_norm": normalize_team_name(h_name),
                            "away_norm": normalize_team_name(a_name),
                            "fthg": int(hg),
                            "ftag": int(ag),
                            "is_womens": is_w,
                        })
                    return out
                except Exception:
                    return []

        tasks = []
        async with httpx.AsyncClient(timeout=18.0, follow_redirects=True) as client:
            for lg_code, slug in ESPN_HISTORY_LEAGUES.items():
                for yr in years:
                    tasks.append(_fetch_year(client, lg_code, slug, yr))
            res_list = await asyncio.gather(*tasks, return_exceptions=True)

        seen_ids = set()
        merged: List[Dict[str, Any]] = []
        for res in res_list:
            if isinstance(res, list):
                for row in res:
                    if row["id"] not in seen_ids:
                        seen_ids.add(row["id"])
                        merged.append(row)

        merged.sort(key=lambda r: r["iso_date"])
        self.espn_historical_matches = merged
        if merged:
            try:
                with gzip.open(cache_file, "wt", encoding="utf-8") as f:
                    json.dump(merged, f, separators=(",", ":"))
            except Exception:
                pass
        return len(merged)

    async def load_espn_standings(self, max_age_hours: float = 6.0) -> int:
        cache_file = CACHE_DIR / "espn_standings_v4.json"
        if cache_file.exists():
            age_hours = (time.time() - cache_file.stat().st_mtime) / 3600.0
            if age_hours < max_age_hours:
                try:
                    with open(cache_file, "r", encoding="utf-8") as f:
                        saved = json.load(f)
                    if isinstance(saved, dict) and "global" in saved and len(saved["global"]) > 50:
                        self.espn_standings = saved["global"]
                        self.espn_standings_by_league = saved.get("by_league") or {}
                        self.espn_womens_standings = saved.get("womens") or {}
                        return len(self.espn_standings) + len(self.espn_womens_standings)
                except Exception:
                    pass

        standings_map: Dict[str, Dict[str, Any]] = {}
        by_league: Dict[str, Dict[str, Dict[str, Any]]] = {}
        womens_map: Dict[str, Dict[str, Any]] = {}

        async with httpx.AsyncClient(timeout=15.0, follow_redirects=True) as client:
            mens_tasks = [
                self._fetch_espn_league(client, hkjc_code, espn_slug)
                for hkjc_code, espn_slug in ESPN_LEAGUES.items()
            ]
            womens_tasks = [
                self._fetch_espn_league(client, hkjc_code, espn_slug)
                for hkjc_code, espn_slug in ESPN_WOMENS_LEAGUES.items()
            ]
            mens_res = await asyncio.gather(*mens_tasks, return_exceptions=True)
            womens_res = await asyncio.gather(*womens_tasks, return_exceptions=True)

        cup_codes = {"UCL", "UEL", "ACL", "AFCC"}
        for hkjc_code, res in zip(ESPN_LEAGUES.keys(), mens_res):
            if isinstance(res, dict) and res:
                by_league[hkjc_code] = res
                for k, rec in res.items():
                    if k not in standings_map or (
                        standings_map[k].get("league_code") in cup_codes
                        and rec.get("league_code") not in cup_codes
                    ):
                        standings_map[k] = rec

        for hkjc_code, res in zip(ESPN_WOMENS_LEAGUES.keys(), womens_res):
            if isinstance(res, dict) and res:
                by_league[hkjc_code] = res
                womens_map.update(res)

        self.espn_standings = standings_map
        self.espn_standings_by_league = by_league
        self.espn_womens_standings = womens_map

        if standings_map or womens_map:
            try:
                with open(cache_file, "w", encoding="utf-8") as f:
                    json.dump(
                        {"global": standings_map, "by_league": by_league, "womens": womens_map},
                        f,
                        separators=(",", ":"),
                    )
            except Exception:
                pass
        return len(standings_map) + len(womens_map)

    async def _fetch_espn_league(
        self, client: httpx.AsyncClient, hkjc_code: str, espn_slug: str
    ) -> Dict[str, Dict[str, Any]]:
        url = f"https://site.api.espn.com/apis/v2/sports/soccer/{espn_slug}/standings"
        out: Dict[str, Dict[str, Any]] = {}
        try:
            r = await client.get(url)
            if r.status_code != 200:
                return out
            data = r.json()
            children = data.get("children") or []
            for child in children:
                entries = (child.get("standings") or {}).get("entries") or []
                total_teams = len(entries)
                for idx, entry in enumerate(entries, start=1):
                    team = entry.get("team") or {}
                    team_id = str(team.get("id") or "")
                    dname = team.get("displayName") or team.get("name") or ""
                    sname = team.get("shortDisplayName") or dname
                    stats = {s.get("name"): s.get("value") for s in (entry.get("stats") or [])}
                    gp = int(stats.get("gamesPlayed") or 0)
                    wins = int(stats.get("wins") or 0)
                    ties = int(stats.get("ties") or 0)
                    losses = int(stats.get("losses") or 0)
                    pts = int(stats.get("points") or 0)
                    gf = int(stats.get("pointsFor") or 0)
                    ga = int(stats.get("pointsAgainst") or 0)
                    rank = int(stats.get("rank") or idx)
                    if gp == 0:
                        continue
                    record = {
                        "team_id": team_id,
                        "league_code": hkjc_code,
                        "espn_slug": espn_slug,
                        "display_name": dname,
                        "short_name": sname,
                        "rank": rank,
                        "total_teams": total_teams,
                        "played": gp,
                        "wins": wins,
                        "draws": ties,
                        "losses": losses,
                        "points": pts,
                        "gf": gf,
                        "ga": ga,
                        "gd": gf - ga,
                        "ppg": round(pts / gp, 2),
                        "gf_pg": round(gf / gp, 2),
                        "ga_pg": round(ga / gp, 2),
                    }
                    norm_d = normalize_team_name(dname)
                    norm_s = normalize_team_name(sname)
                    if norm_d:
                        out[norm_d] = record
                    if norm_s and norm_s != norm_d:
                        out[norm_s] = record
            return out
        except Exception:
            return out

    def lookup_espn_standing(
        self, team_en: str, tourn_code: str, is_womens: bool = False
    ) -> Optional[Dict[str, Any]]:
        """League-scoped ESPN standings lookup first, then safe fallback."""
        code = (tourn_code or "").upper()
        if is_womens:
            league_tbl = self.espn_standings_by_league.get(code) or self.espn_womens_standings
            k = best_team_match(team_en, list(league_tbl.keys()), min_score=0.76)
            return league_tbl.get(k) if k else None

        # 1. Exact league match first (prevents Port FC -> FC Porto!)
        league_tbl = self.espn_standings_by_league.get(code)
        if league_tbl:
            k = best_team_match(team_en, list(league_tbl.keys()), min_score=0.74)
            if k:
                return league_tbl[k]

        # 2. For continental cups (UCL/UEL/ACL) or unknown codes, search global men's standings with strict threshold
        if code in {"UCL", "UEL", "ACL", "AFCC", ""} or code not in self.espn_standings_by_league:
            k = best_team_match(team_en, list(self.espn_standings.keys()), min_score=0.86)
            if k:
                return self.espn_standings[k]
        return None

    async def hydrate_espn_forms_for_matches(
        self, matches: List[Dict[str, Any]], max_age_hours: float = 6.0
    ) -> int:
        """Fetch recent 5 completed matches from ESPN /teams/{id}/schedule for active matches."""
        cache_file = CACHE_DIR / "espn_team_forms_v4.json"
        if cache_file.exists() and not self.espn_team_forms:
            age_hours = (time.time() - cache_file.stat().st_mtime) / 3600.0
            if age_hours < max_age_hours:
                try:
                    with open(cache_file, "r", encoding="utf-8") as f:
                        self.espn_team_forms = json.load(f)
                except Exception:
                    self.espn_team_forms = {}

        # Identify ESPN teams appearing in active matches that we don't have cached yet
        to_fetch: Dict[str, Tuple[str, str]] = {}  # cache_key -> (espn_slug, team_id)
        for m in matches:
            tcode = (m.get("tournament", {}).get("code") or "").upper()
            ten = (m.get("tournament", {}).get("name_en") or "").lower()
            tch = m.get("tournament", {}).get("name_ch") or ""
            is_w = (
                tcode.endswith("W")
                or "women" in ten
                or "女" in tch
                or "女" in (m.get("homeTeam", {}).get("name_ch") or "")
                or "女" in (m.get("awayTeam", {}).get("name_ch") or "")
            )
            # Only fetch ESPN schedule for leagues not covered by football-data.co.uk (or cup/women's)
            if tcode in HKJC_TO_FD_LEAGUE and not is_w:
                continue
            for side in ("homeTeam", "awayTeam"):
                t_en = (m.get(side) or {}).get("name_en") or ""
                rec = self.lookup_espn_standing(t_en, tcode, is_womens=is_w)
                if rec and rec.get("team_id") and rec.get("espn_slug"):
                    ckey = f"{rec['espn_slug']}:{rec['team_id']}"
                    if ckey not in self.espn_team_forms:
                        to_fetch[ckey] = (rec["espn_slug"], rec["team_id"])

        if not to_fetch:
            return len(self.espn_team_forms)

        sem = asyncio.Semaphore(10)
        async with httpx.AsyncClient(timeout=12.0, follow_redirects=True) as client:
            async def _fetch_one(ckey: str, slug: str, tid: str) -> Tuple[str, List[Dict[str, Any]]]:
                async with sem:
                    url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/teams/{tid}/schedule"
                    try:
                        r = await client.get(url)
                        if r.status_code != 200:
                            return ckey, []
                        evs = r.json().get("events") or []
                        completed = []
                        for ev in evs:
                            comps = ev.get("competitions") or []
                            if not comps:
                                continue
                            comp = comps[0]
                            st = (comp.get("status") or {}).get("type") or {}
                            if not st.get("completed"):
                                continue
                            competitors = comp.get("competitors") or []
                            if len(competitors) != 2:
                                continue
                            me = next((c for c in competitors if str((c.get("team") or {}).get("id")) == tid), None)
                            opp = next((c for c in competitors if c is not me), None)
                            if not me or not opp:
                                continue
                            gf_raw = me.get("score")
                            ga_raw = opp.get("score")
                            gf = int(gf_raw.get("value")) if isinstance(gf_raw, dict) and gf_raw.get("value") is not None else int(float(gf_raw or 0))
                            ga = int(ga_raw.get("value")) if isinstance(ga_raw, dict) and ga_raw.get("value") is not None else int(float(ga_raw or 0))
                            iso_d = (ev.get("date") or "")[:10]
                            venue = "H" if me.get("homeAway") == "home" else "A"
                            res_ch = "W" if gf > ga else ("D" if gf == ga else "L")
                            completed.append({
                                "date": iso_d,
                                "opponent": (opp.get("team") or {}).get("displayName") or "",
                                "venue": venue,
                                "gf": gf,
                                "ga": ga,
                                "score": f"{gf}-{ga}",
                                "res": res_ch,
                            })
                        completed.sort(key=lambda x: x["date"])
                        return ckey, completed[-5:]
                    except Exception:
                        return ckey, []

            results = await asyncio.gather(*[_fetch_one(k, s, t) for k, (s, t) in to_fetch.items()])

        for ckey, form_list in results:
            if form_list:
                self.espn_team_forms[ckey] = form_list

        try:
            with open(cache_file, "w", encoding="utf-8") as f:
                json.dump(self.espn_team_forms, f, separators=(",", ":"))
        except Exception:
            pass
        return len(self.espn_team_forms)

    async def fetch_hkjc_historic_results(self, days_back: int = 4) -> Dict[str, Dict[str, Any]]:
        """Fetch official HKJC settled FT/HT scores & total corners for the past `days_back` days."""
        hkt = timezone(timedelta(hours=8))
        now_hkt = datetime.now(hkt)
        end_str = now_hkt.strftime("%Y-%m-%d")
        start_str = (now_hkt - timedelta(days=days_back)).strftime("%Y-%m-%d")

        out: Dict[str, Dict[str, Any]] = {}
        try:
            async with httpx.AsyncClient(timeout=20.0) as client:
                for start_idx in (1, 21, 41, 61, 81, 101):
                    payload = {
                        "operationName": "matchResults",
                        "variables": {
                            "startDate": start_str,
                            "endDate": end_str,
                            "startIndex": start_idx,
                            "endIndex": start_idx + 19,
                            "teamId": None,
                        },
                        "query": HKJC_HISTORIC_RESULTS_QUERY,
                    }
                    r = await client.post(HKJC_GRAPHQL_URL, json=payload, headers=HKJC_HEADERS)
                    if r.status_code != 200:
                        break
                    data = (r.json().get("data") or {})
                    matches = data.get("matches") or []
                    if not matches:
                        break
                    for m in matches:
                        mid = str(m.get("id") or "")
                        res_list = m.get("results") or []
                        ft_h = ft_a = ht_h = ht_a = corners_tot = ht_corners_tot = None
                        for row in res_list:
                            rt = row.get("resultType")
                            st_id = row.get("stageId")
                            hr = row.get("homeResult")
                            ar = row.get("awayResult")
                            if rt == 1 and hr is not None and ar is not None and hr >= 0 and ar >= 0:
                                if st_id == 3:
                                    ht_h, ht_a = int(hr), int(ar)
                                elif st_id == 5:
                                    ft_h, ft_a = int(hr), int(ar)
                            elif rt == 2 and hr is not None and ar is not None and hr >= 0 and ar >= 0:
                                if st_id == 3:
                                    ht_corners_tot = int(hr) + int(ar)
                                elif st_id == 5:
                                    corners_tot = int(hr) + int(ar)
                        if mid and ft_h is not None and ft_a is not None:
                            out[mid] = {
                                "id": mid,
                                "frontEndId": m.get("frontEndId") or "",
                                "ft_h": ft_h,
                                "ft_a": ft_a,
                                "ht_h": ht_h,
                                "ht_a": ht_a,
                                "corners_total": corners_tot,
                                "ht_corners_total": ht_corners_tot,
                            }
                    total_avail = int(((data.get("matchNumByDate") or {}).get("total")) or 0)
                    if start_idx + 19 >= total_avail:
                        break
        except Exception:
            pass
        return out

    def compute_stakes_proxy(
        self, espn_rec: Optional[Dict[str, Any]], tourn_code: str
    ) -> Optional[Dict[str, Any]]:
        """Compute title/Europe/relegation stakes motivation proxy from live ESPN league standings."""
        if not espn_rec or not espn_rec.get("total_teams") or not espn_rec.get("played"):
            return None
        code = (tourn_code or espn_rec.get("league_code") or "").upper()
        tbl = self.espn_standings_by_league.get(code)
        if not tbl:
            return None
        # Deduplicate teams by team_id
        unique = {}
        for rec in tbl.values():
            tid = rec.get("team_id") or rec.get("display_name")
            if tid and tid not in unique:
                unique[tid] = rec
        ordered = sorted(unique.values(), key=lambda x: x["rank"])
        n_teams = len(ordered)
        if n_teams < 8:
            return None

        total_rounds = max((n_teams - 1) * 2, 20)
        progress = min(1.0, espn_rec["played"] / total_rounds)
        pts = espn_rec["points"]
        rank = espn_rec["rank"]

        top1_pts = ordered[0]["points"]
        top4_pts = ordered[min(3, n_teams - 1)]["points"]
        rel_idx = max(n_teams - 3, 1)
        rel_pts = ordered[rel_idx]["points"]

        gap_top1 = top1_pts - pts
        gap_top4 = top4_pts - pts
        gap_rel = pts - rel_pts

        # Late-season urgency multiplier (stronger after 40% of season played)
        urgency = 0.4 + 0.6 * progress
        if rank <= 2 or gap_top1 <= 5:
            score = round(0.85 * urgency, 2)
            label = "爭冠關鍵"
        elif rank <= 6 and gap_top4 <= 5:
            score = round(0.65 * urgency, 2)
            label = "搶歐戰席位"
        elif rank >= n_teams - 4 or gap_rel <= 5:
            score = round(0.75 * urgency, 2)
            label = "護級搶分"
        else:
            score = round(0.15 * urgency, 2)
            label = "中游平穩"

        return {
            "score": score,
            "label": label,
            "season_progress_pct": round(progress * 100.0, 0),
            "gap_top1": gap_top1,
            "gap_rel": gap_rel,
        }

    async def hydrate_espn_summaries_for_matches(
        self, matches: List[Dict[str, Any]], max_age_hours: float = 2.0
    ) -> int:
        """
        Fetch live ESPN match summaries (Bet 365 / DraftKings odds, starting lineups when published,
        and season-series H2H) for active HKJC matches whose league is tracked on ESPN.
        """
        cache_file = CACHE_DIR / "espn_summaries_v10.json"
        now = time.time()
        if cache_file.exists():
            try:
                cached = json.loads(cache_file.read_text(encoding="utf-8"))
                if isinstance(cached, dict):
                    # Keep entries fetched within max_age_hours
                    self.espn_match_summaries = {
                        k: v for k, v in cached.items()
                        if isinstance(v, dict) and (now - float(v.get("_fetched_at", 0))) < max_age_hours * 3600
                    }
            except Exception:
                pass

        # Group active matches by ESPN slug (only fetch those not freshly cached)
        by_slug: Dict[str, List[Dict[str, Any]]] = {}
        for m in matches:
            mid = str(m.get("id") or "")
            if not mid or mid in self.espn_match_summaries:
                continue
            code = ((m.get("tournament") or {}).get("code") or "").upper()
            slug = ESPN_LEAGUES.get(code) or ESPN_WOMENS_LEAGUES.get(code)
            if not slug:
                continue
            by_slug.setdefault(slug, []).append(m)

        odds_api_key = os.environ.get("ODDS_API_KEY", "").strip()
        if not by_slug and not odds_api_key:
            return len(self.espn_match_summaries)

        hkt = timezone(timedelta(hours=8))
        today_hkt = datetime.now(hkt)
        day_strs = [
            (today_hkt + timedelta(days=d)).strftime("%Y%m%d")
            for d in (0, 1)
        ]
        sem = asyncio.Semaphore(10)
        matched_events: List[Tuple[str, str, str]] = []  # (hkjc_mid, slug, espn_event_id)

        async with httpx.AsyncClient(timeout=14.0, follow_redirects=True) as client:
            if by_slug:
                async def _fetch_sb(slug: str, day_s: str) -> Tuple[str, List[Dict[str, Any]]]:
                    url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/scoreboard?dates={day_s}&limit=100"
                    async with sem:
                        try:
                            r = await client.get(url)
                            return slug, ((r.json().get("events") or []) if r.status_code == 200 else [])
                        except Exception:
                            return slug, []

                sb_results = await asyncio.gather(
                    *[_fetch_sb(s, ds) for s in by_slug.keys() for ds in day_strs],
                    return_exceptions=True,
                )
                for item in sb_results:
                    if not isinstance(item, tuple):
                        continue
                    slug, evs = item
                    if not evs:
                        continue
                    ev_pairs = []
                    for ev in evs:
                        comp = (ev.get("competitions") or [{}])[0]
                        comps = comp.get("competitors") or []
                        hc = next((c for c in comps if c.get("homeAway") == "home"), None)
                        ac = next((c for c in comps if c.get("homeAway") == "away"), None)
                        if not hc or not ac:
                            continue
                        hn = normalize_team_name((hc.get("team") or {}).get("displayName") or "")
                        an = normalize_team_name((ac.get("team") or {}).get("displayName") or "")
                        ev_pairs.append((str(ev.get("id") or ""), hn, an))

                    for m in by_slug.get(slug, []):
                        mh = (m.get("homeTeam") or {}).get("name_en") or ""
                        ma = (m.get("awayTeam") or {}).get("name_en") or ""
                        h_names = [p[1] for p in ev_pairs]
                        a_names = [p[2] for p in ev_pairs]
                        best_h = best_team_match(mh, h_names, min_score=0.72)
                        best_a = best_team_match(ma, a_names, min_score=0.72)
                        if best_h and best_a:
                            for eid, hn, an in ev_pairs:
                                if hn == best_h and an == best_a and eid:
                                    matched_events.append((str(m["id"]), slug, eid))
                                    break

                async def _fetch_summary(mid: str, slug: str, eid: str) -> None:
                    url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/summary?event={eid}"
                    async with sem:
                        try:
                            r = await client.get(url)
                            if r.status_code != 200:
                                return
                            sd = r.json()
                            parsed = _parse_espn_summary(sd)
                            parsed["_fetched_at"] = round(now, 1)
                            parsed["espn_event_id"] = eid
                            self.espn_match_summaries[mid] = parsed
                        except Exception:
                            pass

                if matched_events:
                    await asyncio.gather(*[_fetch_summary(mid, slug, eid) for mid, slug, eid in matched_events], return_exceptions=True)

            # Optional: if ODDS_API_KEY is configured, pull Pinnacle/Betfair/EU sharp odds for all 3 main markets
            # Self-throttled via odds_api_cache_v1.json so the free 500 credits/month tier lasts all month.
            if odds_api_key:
                oa_cache_file = CACHE_DIR / "odds_api_cache_v1.json"
                oa_events: List[Dict[str, Any]] = []
                use_oa_cache = False
                if oa_cache_file.exists():
                    try:
                        oa_cached = json.loads(oa_cache_file.read_text(encoding="utf-8"))
                        if isinstance(oa_cached, dict):
                            oa_ttl_sec = float(oa_cached.get("ttl_hours") or 2.0) * 3600.0
                            if (now - float(oa_cached.get("fetched_at") or 0.0)) < oa_ttl_sec:
                                oa_events = oa_cached.get("events") or []
                                use_oa_cache = True
                    except Exception:
                        pass

                if not use_oa_cache:
                    try:
                        r_oa = await client.get(
                            "https://api.the-odds-api.com/v4/sports/soccer/odds/",
                            params={
                                "apiKey": odds_api_key,
                                "regions": "eu",
                                "markets": "h2h,spreads,totals",
                                "oddsFormat": "decimal",
                            },
                            timeout=14.0,
                        )
                        if r_oa.status_code == 200 and isinstance(r_oa.json(), list):
                            oa_events = r_oa.json()
                            last_cost = int(_parse_float(r_oa.headers.get("x-requests-last")) or 3)
                            rem_cred = _parse_float(r_oa.headers.get("x-requests-remaining"))
                            # Keep monthly usage comfortably below 500 free credits (min 2h, auto-scale by credit cost)
                            ttl_hrs = max(2.0, round(last_cost * 1.65, 2))
                            if rem_cred is not None and rem_cred < 45:
                                ttl_hrs = max(ttl_hrs, 12.0)
                            try:
                                CACHE_DIR.mkdir(parents=True, exist_ok=True)
                                oa_cache_file.write_text(
                                    json.dumps(
                                        {"fetched_at": round(now, 1), "ttl_hours": ttl_hrs, "events": oa_events},
                                        ensure_ascii=False,
                                        separators=(",", ":"),
                                    ),
                                    encoding="utf-8",
                                )
                            except Exception:
                                pass
                    except Exception:
                        pass

                if oa_events:
                    oa_pairs = [
                        (ev, normalize_team_name(ev.get("home_team") or ""), normalize_team_name(ev.get("away_team") or ""))
                        for ev in oa_events
                    ]
                    oa_h_names = [p[1] for p in oa_pairs if p[1]]
                    oa_a_names = [p[2] for p in oa_pairs if p[2]]
                    sharp_priority = {"pinnacle": 0, "betfair_ex_eu": 1, "betfair": 1, "matchbook": 2, "marathonbet": 3}
                    for m in matches:
                        mid_s = str(m.get("id") or "")
                        mh = (m.get("homeTeam") or {}).get("name_en") or ""
                        ma = (m.get("awayTeam") or {}).get("name_en") or ""
                        bh = best_team_match(mh, oa_h_names, min_score=0.74)
                        ba = best_team_match(ma, oa_a_names, min_score=0.74)
                        if not (bh and ba):
                            continue
                        ev_hit = next((p[0] for p in oa_pairs if p[1] == bh and p[2] == ba), None)
                        if not ev_hit:
                            continue
                        sharp_rows: List[Tuple[int, Dict[str, Any]]] = []
                        for bk in (ev_hit.get("bookmakers") or []):
                            b_key = (bk.get("key") or "").lower()
                            b_title = bk.get("title") or bk.get("key") or "Sharp"
                            mk_by_key = {mk.get("key"): mk for mk in (bk.get("markets") or []) if mk.get("key")}
                            row: Dict[str, Any] = {"provider": b_title, "_src": "odds_api"}
                            has_any = False

                            h2h_m = mk_by_key.get("h2h")
                            if h2h_m:
                                h_o = d_o = a_o = None
                                for oc in (h2h_m.get("outcomes") or []):
                                    nm = (oc.get("name") or "").strip()
                                    pr = _parse_float(oc.get("price"))
                                    if not pr or pr <= 1.0:
                                        continue
                                    if nm.lower() == "draw":
                                        d_o = pr
                                    elif normalize_team_name(nm) == bh:
                                        h_o = pr
                                    elif normalize_team_name(nm) == ba:
                                        a_o = pr
                                if h_o and d_o and a_o:
                                    inv = [1.0 / h_o, 1.0 / d_o, 1.0 / a_o]
                                    s_inv = sum(inv)
                                    row.update({
                                        "H": round(h_o, 2), "D": round(d_o, 2), "A": round(a_o, 2),
                                        "prob_H": round((inv[0] / s_inv) * 100.0, 1),
                                        "prob_D": round((inv[1] / s_inv) * 100.0, 1),
                                        "prob_A": round((inv[2] / s_inv) * 100.0, 1),
                                    })
                                    has_any = True

                            sp_m = mk_by_key.get("spreads")
                            if sp_m:
                                sp_h_o = sp_a_o = sp_line_h = None
                                for oc in (sp_m.get("outcomes") or []):
                                    nm = (oc.get("name") or "").strip()
                                    pr = _parse_float(oc.get("price"))
                                    pt = _parse_float(oc.get("point"))
                                    if not pr or pr <= 1.0 or pt is None:
                                        continue
                                    if normalize_team_name(nm) == bh:
                                        sp_h_o = pr
                                        sp_line_h = pt
                                    elif normalize_team_name(nm) == ba:
                                        sp_a_o = pr
                                if sp_line_h is not None and sp_h_o and sp_a_o:
                                    inv_sp = [1.0 / sp_h_o, 1.0 / sp_a_o]
                                    s_sp = sum(inv_sp)
                                    row.update({
                                        "spread_line": round(sp_line_h, 2),
                                        "spread_H": round(sp_h_o, 2),
                                        "spread_A": round(sp_a_o, 2),
                                        "prob_spread_H": round((inv_sp[0] / s_sp) * 100.0, 1),
                                        "prob_spread_A": round((inv_sp[1] / s_sp) * 100.0, 1),
                                    })
                                    has_any = True

                            tot_m = mk_by_key.get("totals")
                            if tot_m:
                                ov_o = un_o = ou_pt = None
                                for oc in (tot_m.get("outcomes") or []):
                                    nm = (oc.get("name") or "").strip().lower()
                                    pr = _parse_float(oc.get("price"))
                                    pt = _parse_float(oc.get("point"))
                                    if not pr or pr <= 1.0 or pt is None:
                                        continue
                                    if nm == "over":
                                        ov_o = pr
                                        ou_pt = pt
                                    elif nm == "under":
                                        un_o = pr
                                        if ou_pt is None:
                                            ou_pt = pt
                                if ou_pt is not None and ov_o and un_o:
                                    inv_ou = [1.0 / ov_o, 1.0 / un_o]
                                    s_ou = sum(inv_ou)
                                    row.update({
                                        "over_under": round(ou_pt, 2),
                                        "over_odds": round(ov_o, 2),
                                        "under_odds": round(un_o, 2),
                                        "prob_over": round((inv_ou[0] / s_ou) * 100.0, 1),
                                        "prob_under": round((inv_ou[1] / s_ou) * 100.0, 1),
                                    })
                                    has_any = True

                            if has_any:
                                sharp_rows.append((sharp_priority.get(b_key, 10), row))

                        if sharp_rows:
                            sharp_rows.sort(key=lambda x: x[0])
                            oa_clean = [r for _, r in sharp_rows]
                            cur_sum = self.espn_match_summaries.get(mid_s) or {
                                "intl_odds": [], "lineups": None, "h2h": [], "_fetched_at": round(now, 1),
                            }
                            existing_non_oa = [
                                x for x in (cur_sum.get("intl_odds") or [])
                                if x.get("_src") != "odds_api"
                            ]
                            cur_sum["intl_odds"] = oa_clean + existing_non_oa
                            self.espn_match_summaries[mid_s] = cur_sum

        try:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(json.dumps(self.espn_match_summaries, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        except Exception:
            pass
        return len(self.espn_match_summaries)

    async def hydrate_weather_for_matches(
        self, matches: List[Dict[str, Any]], max_age_hours: float = 2.0
    ) -> int:
        """Fetch free Open-Meteo kickoff rainfall/wind/temp for matches with ESPN venue city."""
        geo_file = CACHE_DIR / "city_geo_cache.json"
        wx_file = CACHE_DIR / "weather_cache_v1.json"
        now = time.time()
        geo_cache: Dict[str, Optional[Dict[str, float]]] = {}
        if geo_file.exists():
            try:
                g = json.loads(geo_file.read_text(encoding="utf-8"))
                if isinstance(g, dict):
                    geo_cache = g
            except Exception:
                pass
        if wx_file.exists():
            try:
                w = json.loads(wx_file.read_text(encoding="utf-8"))
                if isinstance(w, dict):
                    self.match_weather = {
                        k: v for k, v in w.items()
                        if isinstance(v, dict) and (now - float(v.get("_fetched_at", 0))) < max_age_hours * 3600
                    }
            except Exception:
                pass

        targets: List[Tuple[str, str, str, float]] = []
        for m in matches:
            mid = str(m.get("id") or "")
            if not mid or mid in self.match_weather:
                continue
            es = self.espn_match_summaries.get(mid) or {}
            ven = es.get("venue") or {}
            city = (ven.get("city") or "").strip()
            country = (ven.get("country") or "").strip()
            ko_ts = m.get("kickOffTs") or parse_kickoff_ts(m.get("kickOffTime"))
            if not city or not ko_ts:
                continue
            # Only fetch forecast for upcoming matches within 7 days
            if ko_ts < now - 7200 or ko_ts > now + 7 * 86400:
                continue
            targets.append((mid, city, country, float(ko_ts)))

        if not targets:
            return len(self.match_weather)

        sem = asyncio.Semaphore(6)
        geo_dirty = False

        async with httpx.AsyncClient(timeout=10.0, follow_redirects=True) as client:
            # Step 1: Geocode uncached cities via free Open-Meteo Geocoding API
            unique_cities = {(c, co) for _, c, co, _ in targets}
            for city, country in unique_cities:
                gkey = f"{city.lower()}|{country.lower()}"
                if gkey in geo_cache:
                    continue
                try:
                    r = await client.get(
                        "https://geocoding-api.open-meteo.com/v1/search",
                        params={"name": city, "count": 3, "language": "en", "format": "json"},
                    )
                    if r.status_code == 200:
                        results = r.json().get("results") or []
                        chosen = None
                        if country:
                            cl = country.lower()
                            chosen = next((x for x in results if cl in (x.get("country") or "").lower()), None)
                        if not chosen and results:
                            chosen = results[0]
                        if chosen and chosen.get("latitude") is not None and chosen.get("longitude") is not None:
                            geo_cache[gkey] = {"lat": float(chosen["latitude"]), "lon": float(chosen["longitude"])}
                        else:
                            geo_cache[gkey] = None
                        geo_dirty = True
                except Exception:
                    pass

            # Step 2: Fetch kickoff hourly weather via free Open-Meteo Forecast API
            async def _fetch_wx(mid: str, city: str, country: str, ko_ts: float) -> None:
                gkey = f"{city.lower()}|{country.lower()}"
                coords = geo_cache.get(gkey)
                if not coords:
                    return
                dt_utc = datetime.fromtimestamp(ko_ts, tz=timezone.utc)
                date_str = dt_utc.strftime("%Y-%m-%d")
                target_hr = dt_utc.strftime("%Y-%m-%dT%H:00")
                async with sem:
                    try:
                        r = await client.get(
                            "https://api.open-meteo.com/v1/forecast",
                            params={
                                "latitude": coords["lat"],
                                "longitude": coords["lon"],
                                "hourly": "temperature_2m,precipitation,wind_speed_10m",
                                "start_date": date_str,
                                "end_date": date_str,
                                "timezone": "UTC",
                            },
                        )
                        if r.status_code != 200:
                            return
                        hr = r.json().get("hourly") or {}
                        times = hr.get("time") or []
                        if target_hr in times:
                            idx = times.index(target_hr)
                        elif times:
                            idx = min(dt_utc.hour, len(times) - 1)
                        else:
                            return
                        temp_c = _parse_float((hr.get("temperature_2m") or [None])[idx])
                        precip_mm = _parse_float((hr.get("precipitation") or [None])[idx])
                        wind_kmh = _parse_float((hr.get("wind_speed_10m") or [None])[idx])
                        risk = "CLEAR"
                        label = "天氣良好"
                        if precip_mm is not None and precip_mm >= 4.0:
                            risk = "HEAVY_RAIN"
                            label = f"開波大雨 ({precip_mm:.1f}mm/h)"
                        elif wind_kmh is not None and wind_kmh >= 30.0:
                            risk = "HIGH_WIND"
                            label = f"開波強風 ({wind_kmh:.0f}km/h)"
                        elif precip_mm is not None and precip_mm >= 1.5:
                            risk = "RAIN"
                            label = f"有雨 ({precip_mm:.1f}mm/h)"
                        elif temp_c is not None and temp_c >= 33.0:
                            risk = "EXTREME_HEAT"
                            label = f"酷熱 ({temp_c:.0f}°C)"
                        self.match_weather[mid] = {
                            "city": city,
                            "temp_c": round(temp_c, 1) if temp_c is not None else None,
                            "precip_mm": round(precip_mm, 1) if precip_mm is not None else 0.0,
                            "wind_kmh": round(wind_kmh, 1) if wind_kmh is not None else None,
                            "risk": risk,
                            "label": label,
                            "_fetched_at": round(now, 1),
                        }
                    except Exception:
                        pass

            await asyncio.gather(*[_fetch_wx(m, c, co, kt) for m, c, co, kt in targets], return_exceptions=True)

        try:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            if geo_dirty:
                geo_file.write_text(json.dumps(geo_cache, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
            wx_file.write_text(json.dumps(self.match_weather, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        except Exception:
            pass
        return len(self.match_weather)


def american_to_decimal(ml: Any) -> Optional[float]:
    """Convert American moneyline odds (e.g. -155 -> 1.65, +400 -> 5.00) to decimal odds."""
    val = _parse_float(ml)
    if val is None or val == 0:
        return None
    if val > 0:
        return round(1.0 + val / 100.0, 2)
    return round(1.0 + 100.0 / abs(val), 2)


def _parse_espn_summary(sd: Dict[str, Any]) -> Dict[str, Any]:
    """Extract multi-provider sharp odds, starting lineups (when available), and H2H from ESPN summary."""
    intl_odds: List[Dict[str, Any]] = []
    seen_prov = set()
    raw_odds_items = list(sd.get("odds") or []) + list(sd.get("pickcenter") or [])
    for o in raw_odds_items:
        prov = (o.get("provider") or {}).get("name") or "International"
        if prov in seen_prov:
            continue
        hto = o.get("homeTeamOdds") or {}
        ato = o.get("awayTeamOdds") or {}
        h_ml = hto.get("moneyLine")
        a_ml = ato.get("moneyLine")
        d_ml = (o.get("drawOdds") or {}).get("moneyLine")
        h_dec = american_to_decimal(h_ml)
        a_dec = american_to_decimal(a_ml)
        d_dec = american_to_decimal(d_ml)

        # Totals (Over/Under) line & devigged sharp probabilities
        ou_line = _parse_float(o.get("overUnder"))
        over_dec = american_to_decimal(o.get("overOdds"))
        under_dec = american_to_decimal(o.get("underOdds"))
        tot_obj = o.get("total") if isinstance(o.get("total"), dict) else {}
        if over_dec is None and isinstance(tot_obj.get("over"), dict):
            ov_c = tot_obj["over"].get("close") or tot_obj["over"].get("open") or {}
            over_dec = american_to_decimal(ov_c.get("odds"))
            if ou_line is None:
                ou_line = _parse_float(str(ov_c.get("line") or "").lstrip("oOuU"))
        if under_dec is None and isinstance(tot_obj.get("under"), dict):
            un_c = tot_obj["under"].get("close") or tot_obj["under"].get("open") or {}
            under_dec = american_to_decimal(un_c.get("odds"))

        # Spread (Asian Handicap) line from home perspective & devigged probabilities
        sp_line: Optional[float] = None
        sp_h_dec: Optional[float] = None
        sp_a_dec: Optional[float] = None
        ps_obj = o.get("pointSpread") if isinstance(o.get("pointSpread"), dict) else {}
        if isinstance(ps_obj.get("home"), dict) and isinstance(ps_obj.get("away"), dict):
            psh = ps_obj["home"].get("close") or ps_obj["home"].get("open") or {}
            psa = ps_obj["away"].get("close") or ps_obj["away"].get("open") or {}
            sp_line = _parse_float(psh.get("line"))
            sp_h_dec = american_to_decimal(psh.get("odds"))
            sp_a_dec = american_to_decimal(psa.get("odds"))
        if sp_line is None:
            sp_raw = _parse_float(o.get("spread"))
            if sp_raw is not None:
                sp_line = sp_raw
                if hto.get("favorite") is True and sp_line > 0:
                    sp_line = -sp_line
                elif ato.get("favorite") is True and sp_line < 0:
                    sp_line = abs(sp_line)
        if sp_h_dec is None:
            sp_h_dec = american_to_decimal(hto.get("spreadOdds"))
        if sp_a_dec is None:
            sp_a_dec = american_to_decimal(ato.get("spreadOdds"))

        if h_dec or a_dec or ou_line is not None or sp_line is not None:
            entry: Dict[str, Any] = {
                "provider": prov,
                "H": h_dec,
                "D": d_dec,
                "A": a_dec,
                "over_under": ou_line,
            }
            if h_dec and d_dec and a_dec and h_dec > 1.0 and d_dec > 1.0 and a_dec > 1.0:
                inv = [1.0 / h_dec, 1.0 / d_dec, 1.0 / a_dec]
                s = sum(inv)
                entry["prob_H"] = round((inv[0] / s) * 100.0, 1)
                entry["prob_D"] = round((inv[1] / s) * 100.0, 1)
                entry["prob_A"] = round((inv[2] / s) * 100.0, 1)
            if ou_line is not None and over_dec and under_dec and over_dec > 1.0 and under_dec > 1.0:
                inv_ou = [1.0 / over_dec, 1.0 / under_dec]
                s_ou = sum(inv_ou)
                entry["over_odds"] = over_dec
                entry["under_odds"] = under_dec
                entry["prob_over"] = round((inv_ou[0] / s_ou) * 100.0, 1)
                entry["prob_under"] = round((inv_ou[1] / s_ou) * 100.0, 1)
            if sp_line is not None and sp_h_dec and sp_a_dec and sp_h_dec > 1.0 and sp_a_dec > 1.0:
                inv_sp = [1.0 / sp_h_dec, 1.0 / sp_a_dec]
                s_sp = sum(inv_sp)
                entry["spread_line"] = round(sp_line, 2)
                entry["spread_H"] = sp_h_dec
                entry["spread_A"] = sp_a_dec
                entry["prob_spread_H"] = round((inv_sp[0] / s_sp) * 100.0, 1)
                entry["prob_spread_A"] = round((inv_sp[1] / s_sp) * 100.0, 1)
            intl_odds.append(entry)
            seen_prov.add(prov)

    # Starting lineups (populated ~60 min before kickoff)
    lineups: Dict[str, List[str]] = {"home": [], "away": []}
    for r_obj in (sd.get("rosters") or []):
        ha = (r_obj.get("homeAway") or "").lower()
        if ha not in ("home", "away"):
            continue
        starters = []
        for pl in (r_obj.get("roster") or []):
            if pl.get("starter"):
                nm = (pl.get("athlete") or {}).get("displayName") or ""
                if nm:
                    starters.append(nm)
        if starters:
            lineups[ha] = starters[:11]

    # Season-series / H2H games if present
    h2h: List[Dict[str, Any]] = []
    for ss in (sd.get("seasonseries") or []):
        for ev in (ss.get("events") or [])[:5]:
            comps = ev.get("competitors") or []
            hc = next((c for c in comps if c.get("homeAway") == "home"), None)
            ac = next((c for c in comps if c.get("homeAway") == "away"), None)
            if not hc or not ac:
                continue
            hg = _parse_float(hc.get("score"))
            ag = _parse_float(ac.get("score"))
            if hg is None or ag is None:
                continue
            h2h.append({
                "date": (ev.get("date") or "")[:10],
                "home": (hc.get("team") or {}).get("displayName") or "",
                "away": (ac.get("team") or {}).get("displayName") or "",
                "fthg": int(hg),
                "ftag": int(ag),
            })

    # Map ESPN team id -> home/away for injuries & leaders matching
    team_side_by_id: Dict[str, str] = {}
    team_side_by_name: Dict[str, str] = {}
    for comp in ((sd.get("header") or {}).get("competitions") or [])[:1]:
        for c in (comp.get("competitors") or []):
            ha = (c.get("homeAway") or "").lower()
            t = c.get("team") or {}
            tid = str(t.get("id") or "")
            tname = (t.get("displayName") or "").lower()
            if ha in ("home", "away"):
                if tid:
                    team_side_by_id[tid] = ha
                if tname:
                    team_side_by_name[tname] = ha

    # Official injury & suspension list per side
    injuries: Dict[str, List[Dict[str, str]]] = {"home": [], "away": []}
    for inj_grp in (sd.get("injuries") or []):
        t = inj_grp.get("team") or {}
        ha = team_side_by_id.get(str(t.get("id") or "")) or team_side_by_name.get((t.get("displayName") or "").lower())
        if ha not in ("home", "away"):
            continue
        for item in (inj_grp.get("injuries") or []):
            nm = ((item.get("athlete") or {}).get("displayName") or "").strip()
            st = (item.get("status") or (item.get("type") or {}).get("description") or "").strip()
            if nm:
                injuries[ha].append({"name": nm, "status": st or "Out"})

    # Season team top scorers (leaders) to cross-check against injuries & confirmed starting XI
    leaders: Dict[str, Dict[str, Any]] = {"home": {}, "away": {}}
    for lg in (sd.get("leaders") or []):
        t = lg.get("team") or {}
        ha = team_side_by_id.get(str(t.get("id") or "")) or team_side_by_name.get((t.get("displayName") or "").lower())
        if ha not in ("home", "away"):
            continue
        for cat in (lg.get("leaders") or []):
            cname = (cat.get("name") or cat.get("displayName") or "").lower()
            if "goal" in cname and "assist" not in cname:
                top_l = (cat.get("leaders") or [None])[0]
                if top_l:
                    nm = ((top_l.get("athlete") or {}).get("displayName") or "").strip()
                    val = _parse_float(top_l.get("value"))
                    if nm:
                        leaders[ha] = {"top_scorer": nm, "goals": int(val) if val is not None else None}
                break

    # Assigned match official (referee) & venue city for weather lookup
    game_info = sd.get("gameInfo") or {}
    official = None
    for off in (game_info.get("officials") or []):
        fn = (off.get("fullName") or off.get("displayName") or "").strip()
        if fn:
            official = fn
            break
    ven_raw = game_info.get("venue") or {}
    addr = ven_raw.get("address") or {}
    venue = {
        "name": (ven_raw.get("fullName") or "").strip() or None,
        "city": (addr.get("city") or "").strip() or None,
        "country": (addr.get("country") or "").strip() or None,
    } if (ven_raw.get("fullName") or addr.get("city")) else None

    # Match-specific ESPN official news articles (key source for soccer team news & injuries)
    match_news: List[Dict[str, Any]] = []
    raw_news_obj = sd.get("news")
    raw_articles = (raw_news_obj.get("articles") if isinstance(raw_news_obj, dict) else raw_news_obj) or []
    for art in raw_articles[:5]:
        hl = (art.get("headline") or art.get("title") or "").strip()
        desc = (art.get("description") or "").strip()
        link = ((art.get("links") or {}).get("web") or {}).get("href") or ""
        pub_raw = str(art.get("published") or "")
        pub = f"{pub_raw[5:7]}/{pub_raw[8:10]} {pub_raw[11:16]}" if len(pub_raw) >= 16 else ""
        if hl:
            match_news.append({
                "title": hl,
                "desc": desc,
                "source": "ESPN",
                "published": pub,
                "url": link,
                "slug": None,
            })

    return {
        "intl_odds": intl_odds,
        "lineups": lineups if (lineups["home"] or lineups["away"]) else None,
        "injuries": injuries if (injuries["home"] or injuries["away"]) else None,
        "leaders": leaders if (leaders["home"] or leaders["away"]) else None,
        "official": official,
        "venue": venue,
        "match_news": match_news,
        "h2h": h2h,
    }


data_hub = FootballDataHub()
