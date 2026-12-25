"""
Data Fetcher v3 for Football AI Advisor
- Live HKJC Football Matches & Odds via HKJC GraphQL API (2 parallel batches, 7 markets):
    Batch 1: HAD (主客和), HDC (讓球), HIL (入球大細), CRS (波膽)
    Batch 2: CHL (角球大細), HFT (半全場), FHA (半場主客和)
- Deep Historical Dataset from football-data.co.uk (~30,000+ completed matches):
    - 19 European leagues across 6 full seasons (2122 -> 2627)
    - 9 global extra leagues (JPN, USA, BRA, DNK, AUT, SWZ, SWE, NOR, POL)
    - Includes FT/HT scores, corners, shots, xG, 1X2 odds & Over/Under 2.5 odds
- Live league standings from ESPN Public Soccer API (18 leagues)
"""

from __future__ import annotations

import asyncio
import csv
import gzip
import io
import json
import re
import time
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Dict, List, Optional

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

# 19 European leagues x 6 seasons (2122 to 2627)
FD_LEAGUES = [
    "E0", "E1", "E2", "E3",
    "SC0", "SC1",
    "D1", "D2",
    "I1", "I2",
    "SP1", "SP2",
    "F1", "F2",
    "B1", "N1", "P1", "T1", "G1",
]
FD_SEASONS = ["2122", "2223", "2324", "2425", "2526", "2627"]

# 9 additional global leagues from football-data.co.uk/new/
FD_EXTRA_LEAGUES = ["JPN", "USA", "BRA", "DNK", "AUT", "SWZ", "SWE", "NOR", "POL"]

ESPN_LEAGUES = {
    "EPL": "eng.1",
    "ED1": "eng.2",
    "ED2": "eng.3",
    "ED3": "eng.4",
    "SPL": "sco.1",
    "BFL": "bel.1",
    "PFL": "por.1",
    "AD1": "aus.1",
    "SFL": "esp.1",
    "ISA": "ita.1",
    "GSL": "ger.1",
    "FFL": "fra.1",
    "DFL": "ned.1",
    "TSL": "tur.1",
    "UCL": "uefa.champions",
    "UEL": "uefa.europa",
    "J1": "jpn.1",
    "MLS": "usa.1",
}

TEAM_ALIASES: Dict[str, str] = {
    "man utd": "manchester united",
    "man united": "manchester united",
    "man city": "manchester city",
    "sheff utd": "sheffield united",
    "sheff wed": "sheffield wednesday",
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
        r"\b(fc|afc|sc|cf|ac|fk|sk|sv|vfl|vfb|tsv|rc|cd|ud|sd|ca|as|ss|us|kv|krc|rsc|kaa|kvc|rkc|vvv|pec|nac|nec)\b",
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


def best_team_match(query_name: str, candidate_keys: List[str]) -> Optional[str]:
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
        if q_tokens and k_tokens and (q_tokens.issubset(k_tokens) or k_tokens.issubset(q_tokens)):
            score = 0.88 + 0.1 * (min(len(norm), len(key)) / max(len(norm), len(key)))
        else:
            score = SequenceMatcher(None, norm, key).ratio()
        if score > best_score:
            best_score = score
            best_key = key

    return best_key if best_score >= 0.76 else None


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
        "CRS": [],
        "CHL": [],
        "HFT": [],
        "FHA": None,
    }
    for pool in fo_pools or []:
        otype = pool.get("oddsType")
        status = pool.get("status")
        inplay = bool(pool.get("inplay"))
        lines = pool.get("lines") or []

        if otype in ("HAD", "FHA") and lines:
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

        elif otype in ("HIL", "CHL"):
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

    return parsed


class FootballDataHub:
    """Centralized cache and fetcher for HKJC live odds, 6-season historical CSVs, and ESPN standings."""

    def __init__(self) -> None:
        self._hkjc_cache: List[Dict[str, Any]] = []
        self._hkjc_fetched_at: float = 0.0
        self._hkjc_ttl: float = 60.0
        self._hkjc_error: Optional[str] = None

        self.historical_matches: List[Dict[str, Any]] = []
        self.espn_standings: Dict[str, Dict[str, Any]] = {}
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
                self.get_hkjc_matches(force=True),
            )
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

    async def get_hkjc_matches(self, force: bool = False) -> Dict[str, Any]:
        now = time.time()
        if not force and self._hkjc_cache and (now - self._hkjc_fetched_at) < self._hkjc_ttl:
            return {
                "matches": self._hkjc_cache,
                "fetched_at": self._hkjc_fetched_at,
                "source": "HKJC Live GraphQL",
                "error": self._hkjc_error,
            }

        try:
            async with httpx.AsyncClient(timeout=22.0) as client:
                batch_a, batch_b = await asyncio.gather(
                    self._query_hkjc_batch(client, ["HAD", "HDC", "HIL", "CRS"]),
                    self._query_hkjc_batch(client, ["CHL", "HFT", "FHA"]),
                    return_exceptions=True,
                )

            if isinstance(batch_a, Exception):
                raise batch_a

            extra_pools_by_id: Dict[str, List[Dict[str, Any]]] = {}
            if isinstance(batch_b, list):
                for m in batch_b:
                    mid = str(m.get("id", ""))
                    if mid:
                        extra_pools_by_id[mid] = m.get("foPools") or []

            formatted = []
            for m in batch_a:
                mid = str(m.get("id", ""))
                home = m.get("homeTeam") or {}
                away = m.get("awayTeam") or {}
                tourn = m.get("tournament") or {}

                merged_pools = list(m.get("foPools") or []) + extra_pools_by_id.get(mid, [])
                pools = _parse_hkjc_pools(merged_pools)
                running = m.get("runningResult")
                status_str = (m.get("status") or "").upper()
                is_live_now = (
                    status_str in {"INPLAY", "RUNNING", "LIVE"}
                    or (running is not None and running.get("homeScore") is not None)
                )

                if not pools["HAD"] and not pools["HDC"] and not pools["HIL"] and not pools["CHL"]:
                    continue

                formatted.append({
                    "id": mid,
                    "frontEndId": m.get("frontEndId") or "",
                    "matchDate": m.get("matchDate") or "",
                    "kickOffTime": m.get("kickOffTime") or "",
                    "status": m.get("status") or "",
                    "inplay": is_live_now,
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
            return {
                "matches": self._hkjc_cache,
                "fetched_at": self._hkjc_fetched_at,
                "source": "HKJC Cache (Fallback)" if self._hkjc_cache else "Error",
                "error": str(exc),
            }

    async def load_historical_data(self, max_age_hours: float = 24.0) -> int:
        """Download and cache 6 seasons across 19 European + 9 global leagues (~30,000+ matches)."""
        cache_file = CACHE_DIR / "fd_historical_v3.json.gz"
        if cache_file.exists():
            age_hours = (time.time() - cache_file.stat().st_mtime) / 3600.0
            if age_hours < max_age_hours:
                try:
                    with gzip.open(cache_file, "rt", encoding="utf-8") as f:
                        self.historical_matches = json.load(f)
                    if len(self.historical_matches) > 5000:
                        return len(self.historical_matches)
                except Exception:
                    pass

        sem = asyncio.Semaphore(16)
        tasks = []
        async with httpx.AsyncClient(timeout=22.0, follow_redirects=True) as client:
            for season in FD_SEASONS:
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

                    # For extra global leagues, keep recent 5 years (2021-07-01 onwards)
                    if extra and iso_date < "2021-07-01":
                        continue

                    oh = (
                        _parse_float(row.get("PSH"))
                        or _parse_float(row.get("B365H"))
                        or _parse_float(row.get("AvgH"))
                        or _parse_float(row.get("PH"))
                    )
                    od = (
                        _parse_float(row.get("PSD"))
                        or _parse_float(row.get("B365D"))
                        or _parse_float(row.get("AvgD"))
                        or _parse_float(row.get("PD"))
                    )
                    oa = (
                        _parse_float(row.get("PSA"))
                        or _parse_float(row.get("B365A"))
                        or _parse_float(row.get("AvgA"))
                        or _parse_float(row.get("PA"))
                    )
                    o_over = (
                        _parse_float(row.get("P>2.5"))
                        or _parse_float(row.get("B365>2.5"))
                        or _parse_float(row.get("Avg>2.5"))
                    )
                    o_under = (
                        _parse_float(row.get("P<2.5"))
                        or _parse_float(row.get("B365<2.5"))
                        or _parse_float(row.get("Avg<2.5"))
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
                        "oh": oh,
                        "od": od,
                        "oa": oa,
                        "oo": o_over,
                        "ou": o_under,
                    })
                return rows
            except Exception:
                return []

    async def load_espn_standings(self, max_age_hours: float = 6.0) -> int:
        cache_file = CACHE_DIR / "espn_standings.json"
        if cache_file.exists():
            age_hours = (time.time() - cache_file.stat().st_mtime) / 3600.0
            if age_hours < max_age_hours:
                try:
                    with open(cache_file, "r", encoding="utf-8") as f:
                        self.espn_standings = json.load(f)
                    if len(self.espn_standings) > 50:
                        return len(self.espn_standings)
                except Exception:
                    pass

        standings_map: Dict[str, Dict[str, Any]] = {}
        async with httpx.AsyncClient(timeout=15.0, follow_redirects=True) as client:
            tasks = [
                self._fetch_espn_league(client, hkjc_code, espn_slug)
                for hkjc_code, espn_slug in ESPN_LEAGUES.items()
            ]
            results = await asyncio.gather(*tasks, return_exceptions=True)

        cup_codes = {"UCL", "UEL"}
        for res in results:
            if isinstance(res, dict):
                for k, rec in res.items():
                    if k not in standings_map or (
                        standings_map[k].get("league_code") in cup_codes
                        and rec.get("league_code") not in cup_codes
                    ):
                        standings_map[k] = rec

        self.espn_standings = standings_map
        if standings_map:
            try:
                with open(cache_file, "w", encoding="utf-8") as f:
                    json.dump(standings_map, f)
            except Exception:
                pass
        return len(standings_map)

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


data_hub = FootballDataHub()
