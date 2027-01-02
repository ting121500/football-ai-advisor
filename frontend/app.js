const IS_LOCAL_API =
  window.location.hostname === "127.0.0.1" ||
  window.location.hostname === "localhost";

const MAX_LIVE_MS = 120 * 60 * 1000;
const ENDED_STATUS_TOKENS = [
  "COMPLET", "RESULT", "FINAL", "END", "SETTL",
  "CANCEL", "POSTPON", "ABANDON", "VOID", "PAYOUT",
];

const THEME_STORAGE_KEY = "advisor_theme";
const BANKROLL_STORAGE_KEY = "advisor_bankroll_hkd";
const APP_BUILD_HASH =
  document.querySelector('meta[name="app-build"]')?.getAttribute("content") || "";
const RELOAD_GUARD_KEY = "advisor_last_reload_hash";

function loadSavedBankroll() {
  try {
    const raw = Number(localStorage.getItem(BANKROLL_STORAGE_KEY));
    if (Number.isFinite(raw) && raw >= 500 && raw <= 10000000) return Math.round(raw);
  } catch {
    // ignore storage errors
  }
  return 10000;
}

function fmtStakeHkd(units) {
  const u = Number(units || 0);
  if (!(u > 0) || !(state.bankroll > 0)) return "";
  const amt = Math.max(10, Math.round((state.bankroll * 0.01 * u) / 10) * 10);
  return `HK$${amt.toLocaleString()}`;
}

function fmtLockCountdown(p, nowMs) {
  if (p.lock_status === "LOCKED_FINAL") {
    return p.lineup_confirmed ? "已確認正選" : "臨場已鎖定";
  }
  const koMs = p.kickOffTs ? Number(p.kickOffTs) * 1000 : Date.parse(p.kickOffTime || "");
  if (!Number.isFinite(koMs)) return "早盤觀察中";
  const hrsToLock = (koMs - nowMs) / 3600000 - 2;
  if (hrsToLock <= 1) return "即將臨場鎖盤";
  return `約 ${Math.round(hrsToLock)} 小時後鎖盤`;
}

const state = {
  matches: [],
  leagues: [],
  selectedLeague: "ALL",
  searchQuery: "",
  selectedMatchId: null,
  activeView: "top_picks",
  picksTab: "mode_c", // "mode_c" | "steady" | "high_win"
  picksMarketFilter: "ALL", // "ALL" | "HAD_FHA" | "HDC" | "GOALS" | "CORNERS"
  bankroll: loadSavedBankroll(),
  topPicks: [],
  staticSnapshot: null,
  lastLoadedMs: 0,
  lastCheckMs: 0,
  snapshotFetchedAt: 0,
  hasLiveOrSoon: false,
  lifecycleSig: "",
  liveFilter: "in", // "in" | "post" | "pre"
  liveFilterTouched: false,
  espnEvents: [],
  liveByMatchId: new Map(),
  liveFetchedMs: 0,
  liveError: "",
  modelInfo: {},
};

const els = {
  statusLine: document.getElementById("statusLine"),
  searchInput: document.getElementById("searchInput"),
  leaguePills: document.getElementById("leaguePills"),
  matchCountText: document.getElementById("matchCountText"),
  matchList: document.getElementById("matchList"),
  contentPane: document.getElementById("contentPane"),
  btnRefresh: document.getElementById("btnRefresh"),
  btnTheme: document.getElementById("btnTheme"),
  metaThemeColor: document.getElementById("metaThemeColor"),
  btnTopPicks: document.getElementById("btnTopPicks"),
  btnLiveScores: document.getElementById("btnLiveScores"),
  btnParlays: document.getElementById("btnParlays"),
  btnTracker: document.getElementById("btnTracker"),
  mobileNav: document.getElementById("mobileNav"),
};

// Strip decorative emoji, arrows, or em dashes from backend-supplied labels
function cleanCopy(str) {
  if (str === null || str === undefined) return "";
  return String(str)
    .replace(/[\u{1F300}-\u{1FAFF}\u{2600}-\u{27BF}\uFE0F]/gu, "")
    .replace(/\u2014/g, "，")
    .replace(/\s+/g, " ")
    .trim();
}

function esc(str) {
  if (str === null || str === undefined) return "";
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function applyTheme(theme) {
  const next = theme === "dark" ? "dark" : "light";
  document.documentElement.setAttribute("data-theme", next);
  try {
    localStorage.setItem(THEME_STORAGE_KEY, next);
  } catch {
    // Ignore storage errors in private browsing
  }
  if (els.btnTheme) {
    els.btnTheme.setAttribute("aria-pressed", String(next === "dark"));
    els.btnTheme.setAttribute("aria-label", next === "dark" ? "切換淺色模式" : "切換深色模式");
  }
  if (els.metaThemeColor) {
    els.metaThemeColor.setAttribute("content", next === "dark" ? "#161412" : "#f6f2e9");
  }
}

function initTheme() {
  let saved = "light";
  try {
    const raw = localStorage.getItem(THEME_STORAGE_KEY);
    if (raw === "light" || raw === "dark") saved = raw;
  } catch {
    saved = "light";
  }
  applyTheme(saved);
}

function getKickOffMs(obj) {
  if (!obj) return null;
  if (typeof obj.kickOffTs === "number" && Number.isFinite(obj.kickOffTs)) {
    return obj.kickOffTs * 1000;
  }
  if (obj.kickOffTime) {
    const ms = Date.parse(obj.kickOffTime);
    if (Number.isFinite(ms)) return ms;
  }
  return null;
}

function isEndedNow(obj, nowMs = Date.now()) {
  if (!obj) return true;
  const st = String(obj.status || "").toUpperCase();
  if (st && ENDED_STATUS_TOKENS.some((tok) => st.includes(tok))) return true;
  const koMs = getKickOffMs(obj);
  // Pre-kickoff / mid-match "CLOSED" is temporary HKJC suspension (封盤), only ended if >= 85m past kickoff
  if (st && st.includes("CLOSE")) {
    if (koMs === null || nowMs - koMs >= 85 * 60 * 1000) return true;
  }
  if (koMs !== null && nowMs - koMs > MAX_LIVE_MS) return true;
  return false;
}

function fmtLiveScore(m, includeCorners = false) {
  const live = m?.id ? state.liveByMatchId.get(m.id) : null;
  if (live && live.homeScore !== null && live.homeScore !== undefined && live.awayScore !== null && live.awayScore !== undefined) {
    let txt = `${live.homeScore} - ${live.awayScore}`;
    if (live.clock && live.clock !== "進行中" && (live.state === "in" || live.state === "post")) {
      txt = `${live.clock} · ${txt}`;
    }
    if (includeCorners && live.corners !== null && live.corners !== undefined) {
      txt += ` · ${live.corners} 角`;
    }
    return txt;
  }
  const rr = m?.runningResult;
  if (!rr || rr.homeScore === null || rr.homeScore === undefined || rr.awayScore === null || rr.awayScore === undefined) {
    return "";
  }
  let txt = `${rr.homeScore} - ${rr.awayScore}`;
  if (includeCorners) {
    const corn =
      rr.corner !== null && rr.corner !== undefined
        ? rr.corner
        : rr.homeCorner !== null && rr.homeCorner !== undefined && rr.awayCorner !== null && rr.awayCorner !== undefined
          ? Number(rr.homeCorner) + Number(rr.awayCorner)
          : null;
    if (corn !== null && Number.isFinite(Number(corn))) {
      txt += ` · ${corn} 角`;
    }
  }
  return txt;
}

function normTeamEn(name) {
  if (!name) return "";
  let s = String(name)
    .normalize("NFD")
    .replace(/[\u0300-\u036f]/g, "")
    .toLowerCase()
    .replace(/['’`.,\-/()&]/g, " ")
    .replace(/\b(fc|afc|sc|cf|ac|as|fk|sk|sv|vfl|vfb|tsv|rc|cd|ud|sd|ca|ss|us|kv|krc|rsc|kaa|club)\b/g, " ")
    .replace(/\butd\b/g, "united")
    .replace(/\bst\b/g, "saint")
    .replace(/\s+/g, " ")
    .trim();
  const aliases = {
    "man united": "manchester united",
    "man city": "manchester city",
    "nottm forest": "nottingham forest",
    "spurs": "tottenham hotspur",
    "tottenham": "tottenham hotspur",
    "wolves": "wolverhampton wanderers",
    "inter": "inter milan",
    "paris sg": "paris saint germain",
    "psg": "paris saint germain",
    "ath bilbao": "athletic bilbao",
    "ath madrid": "atletico madrid",
    "betis": "real betis",
    "bayern": "bayern munich",
    "dortmund": "borussia dortmund",
    "leverkusen": "bayer leverkusen",
    "ein frankfurt": "eintracht frankfurt",
  };
  return aliases[s] || s;
}

function teamsRoughlyMatch(a, b) {
  const na = normTeamEn(a);
  const nb = normTeamEn(b);
  if (!na || !nb) return false;
  if (na === nb) return true;
  if (na.length >= 5 && nb.length >= 5 && (na.includes(nb) || nb.includes(na))) return true;
  const ta = na.split(" ").filter((x) => x.length >= 3);
  const tb = new Set(nb.split(" ").filter((x) => x.length >= 3));
  if (!ta.length || !tb.size) return false;
  const overlap = ta.filter((x) => tb.has(x)).length;
  return overlap >= Math.max(1, Math.min(ta.length, tb.size));
}

function fmtEspnClock(shortDetail, stState) {
  const raw = String(shortDetail || "").trim();
  const up = raw.toUpperCase();
  if (up === "HT") return "半場";
  if (up === "FT") return "完場";
  if (up === "AET") return "加時完";
  if (up.includes("PEN")) return "十二碼完";
  if (up.includes("POSTP")) return "延期";
  if (up.includes("CANCEL")) return "取消";
  if (raw && (raw.includes("'") || /^\d+/.test(raw))) return raw;
  if (stState === "in") return "進行中";
  if (stState === "post") return "完場";
  return "";
}

function parseEspnScoreboardPayload(payload) {
  const out = [];
  for (const ev of payload?.events || []) {
    const comp = (ev.competitions || [])[0];
    if (!comp) continue;
    const comps = comp.competitors || [];
    const hc = comps.find((c) => c.homeAway === "home");
    const ac = comps.find((c) => c.homeAway === "away");
    if (!hc || !ac) continue;
    const stType = comp.status?.type || {};
    const stState = String(stType.state || "pre").toLowerCase(); // "pre" | "in" | "post"
    const clock = fmtEspnClock(stType.shortDetail || comp.status?.displayClock, stState);
    const homeId = String(hc.team?.id || "");
    const awayId = String(ac.team?.id || "");
    const hScore = stState === "pre" ? null : (hc.score !== undefined && hc.score !== "" ? Number(hc.score) : null);
    const aScore = stState === "pre" ? null : (ac.score !== undefined && ac.score !== "" ? Number(ac.score) : null);

    const keyEvents = [];
    for (const det of comp.details || []) {
      const isGoal = Boolean(det.scoringPlay);
      const isRed = Boolean(det.redCard);
      if (!isGoal && !isRed) continue;
      const tid = String(det.team?.id || "");
      const side = tid === homeId ? "H" : tid === awayId ? "A" : "";
      const ath = (det.athletesInvolved || [])[0];
      const player = ath?.shortName || ath?.displayName || "";
      const min = String(det.clock?.displayValue || "").trim();
      let tag = "";
      if (isRed) tag = "(紅牌)";
      else if (det.penaltyKick) tag = "(十二碼)";
      else if (det.ownGoal) tag = "(烏龍)";
      keyEvents.push({ minute: min, player, side, isGoal, isRed, tag });
    }

    out.push({
      espn_id: String(ev.id || ""),
      date: ev.date || "",
      league_en: ev.league?.name || comp.league?.name || "",
      home_en: hc.team?.displayName || "",
      away_en: ac.team?.displayName || "",
      state: stState,
      clock,
      homeScore: Number.isFinite(hScore) ? hScore : null,
      awayScore: Number.isFinite(aScore) ? aScore : null,
      events: keyEvents.slice(-8),
    });
  }
  return out;
}

function rebuildLiveMatchIndex() {
  const map = new Map();
  const byEspnId = new Map();
  for (const ev of state.espnEvents) {
    if (ev.espn_id) byEspnId.set(ev.espn_id, ev);
  }
  const nowMs = Date.now();
  let liveCount = 0;

  for (const m of state.matches) {
    let ev = (m.espn_event_id && byEspnId.get(String(m.espn_event_id))) || null;
    if (!ev) {
      const mh = m.homeTeam?.name_en || "";
      const ma = m.awayTeam?.name_en || "";
      ev = state.espnEvents.find((e) => teamsRoughlyMatch(mh, e.home_en) && teamsRoughlyMatch(ma, e.away_en)) || null;
    }
    const rr = m.runningResult || null;
    const hkHome = rr && rr.homeScore !== null && rr.homeScore !== undefined ? Number(rr.homeScore) : null;
    const hkAway = rr && rr.awayScore !== null && rr.awayScore !== undefined ? Number(rr.awayScore) : null;
    const hkCornH = rr && rr.homeCorner !== null && rr.homeCorner !== undefined ? Number(rr.homeCorner) : null;
    const hkCornA = rr && rr.awayCorner !== null && rr.awayCorner !== undefined ? Number(rr.awayCorner) : null;
    const hkCornTot =
      rr && rr.corner !== null && rr.corner !== undefined
        ? Number(rr.corner)
        : hkCornH !== null && hkCornA !== null
          ? hkCornH + hkCornA
          : null;

    const isStartedHk = isStartedNow(m, nowMs);
    const isEndedHk = isEndedNow(m, nowMs);
    const st = ev ? ev.state : (isEndedHk ? "post" : isStartedHk ? "in" : "pre");
    const hScore = ev && ev.homeScore !== null ? ev.homeScore : hkHome;
    const aScore = ev && ev.awayScore !== null ? ev.awayScore : hkAway;
    const clock = ev?.clock || (st === "in" ? "進行中" : st === "post" ? "完場" : "");

    if (st === "in") liveCount += 1;
    if (ev || hScore !== null || hkCornTot !== null || st === "in") {
      map.set(m.id, {
        matchId: m.id,
        state: st,
        clock,
        homeScore: hScore,
        awayScore: aScore,
        corners: hkCornTot,
        homeCorner: hkCornH,
        awayCorner: hkCornA,
        events: ev?.events || [],
        source: ev ? (hkCornTot !== null ? "ESPN + 馬會角球" : "ESPN 實時") : "馬會實時",
      });
    }
  }

  state.liveByMatchId = map;
  if (els.btnLiveScores) {
    els.btnLiveScores.textContent = liveCount > 0 ? `即時比分 (${liveCount})` : "即時比分";
  }
  return liveCount;
}

let _liveFetchBusy = false;

async function fetchLiveScoreboard(force = false) {
  if (_liveFetchBusy) return false;
  const nowMs = Date.now();
  const minGap = force ? 5 * 1000 : 19 * 1000;
  if (!force && nowMs - state.liveFetchedMs < minGap) return false;
  _liveFetchBusy = true;
  try {
    const prevSig = Array.from(state.liveByMatchId.entries())
      .map(([k, v]) => `${k}:${v.state}:${v.clock}:${v.homeScore}-${v.awayScore}`)
      .join("|");
    const res = await fetch(`https://site.api.espn.com/apis/site/v2/sports/soccer/all/scoreboard?_=${Date.now()}`, {
      cache: "no-store",
    });
    if (!res.ok) throw new Error("ESPN 即時比分暫時無回應");
    const payload = await res.json();
    state.espnEvents = parseEspnScoreboardPayload(payload);
    state.liveFetchedMs = Date.now();
    state.liveError = "";
    rebuildLiveMatchIndex();
    const nextSig = Array.from(state.liveByMatchId.entries())
      .map(([k, v]) => `${k}:${v.state}:${v.clock}:${v.homeScore}-${v.awayScore}`)
      .join("|");
    return nextSig !== prevSig;
  } catch (err) {
    state.liveError = err?.message || "暫未能連線 ESPN 實時比分，已顯示馬會最新數據";
    rebuildLiveMatchIndex();
    return false;
  } finally {
    _liveFetchBusy = false;
  }
}

function computeLifecycleSig(matches, nowMs = Date.now()) {
  return (matches || [])
    .map((m) => `${m.id}:${isEndedNow(m, nowMs) ? "E" : isStartedNow(m, nowMs) ? "L" : "U"}`)
    .join("|");
}

function hasLiveOrUpcomingSoon(matches, nowMs = Date.now()) {
  if (state.hasLiveOrSoon) return true;
  return (matches || []).some((m) => {
    if (m.odds_suspended || isStartedNow(m, nowMs)) return !isEndedNow(m, nowMs);
    const koMs = getKickOffMs(m);
    return koMs !== null && koMs - nowMs <= 10 * 60 * 1000 && koMs - nowMs >= -115 * 60 * 1000;
  });
}

function isStartedNow(obj, nowMs = Date.now()) {
  if (!obj) return true;
  if (isEndedNow(obj, nowMs)) return true;
  if (obj.inplay) return true;
  const koMs = getKickOffMs(obj);
  return koMs !== null && nowMs >= koMs;
}

function getActiveMatches() {
  const nowMs = Date.now();
  return state.matches.filter((m) => !isEndedNow(m, nowMs));
}

function syncNavState(view) {
  const desktopTabs = [els.btnTopPicks, els.btnLiveScores, els.btnParlays, els.btnTracker].filter(Boolean);
  desktopTabs.forEach((btn) => {
    const active = btn.dataset.view === view;
    btn.classList.toggle("is-active", active);
    if (active) btn.setAttribute("aria-current", "page");
    else btn.removeAttribute("aria-current");
  });

  document.body.setAttribute("data-mobile-pane", view);
  if (els.mobileNav) {
    const activeTab = view === "match" ? "matches" : view;
    els.mobileNav.querySelectorAll(".mnav-btn").forEach((b) => {
      const active = b.dataset.tab === activeTab;
      b.classList.toggle("is-active", active);
      if (active) b.setAttribute("aria-current", "page");
      else b.removeAttribute("aria-current");
    });
  }
  window.scrollTo({ top: 0, behavior: "instant" });
}

function fmtKickOff(iso) {
  if (!iso) return "";
  try {
    const d = new Date(iso);
    const mm = String(d.getMonth() + 1).padStart(2, "0");
    const dd = String(d.getDate()).padStart(2, "0");
    const hh = String(d.getHours()).padStart(2, "0");
    const mi = String(d.getMinutes()).padStart(2, "0");
    return `${mm}/${dd} ${hh}:${mi}`;
  } catch {
    return iso;
  }
}

function fmtHktTime(tsSec) {
  if (!tsSec) return "";
  try {
    return new Date(tsSec * 1000).toLocaleString("zh-HK", {
      timeZone: "Asia/Hong_Kong",
      month: "2-digit",
      day: "2-digit",
      hour: "2-digit",
      minute: "2-digit",
      hour12: false,
    });
  } catch {
    return "";
  }
}

function fmtOdds(v) {
  if (v === null || v === undefined || v === "" || Number.isNaN(Number(v))) return "-";
  return Number(v).toFixed(2);
}

function fmtPct(v) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "-";
  return `${Number(v).toFixed(1)}%`;
}

function fmtEv(ev) {
  if (ev === null || ev === undefined || Number.isNaN(Number(ev))) return "-";
  const num = Number(ev);
  const sign = num > 0 ? "+" : "";
  const cls = num >= 2.0 ? "ev-pos" : num >= -2.5 ? "ev-mid" : "ev-neg";
  return `<span class="${cls}">${sign}${num.toFixed(1)}%</span>`;
}

function tierTagHtml(st) {
  if (!st || !st.tier) return "";
  if (st.tier === "S") return `<span class="tag tag-amber">S 級・狙擊極穩</span>`;
  if (st.tier === "NO_BET") return `<span class="tag tag-danger">建議觀望</span>`;
  return `<span class="tag">A 級・精選重心</span>`;
}

function outcomeCh(o) {
  if (o === "WIN") return "全贏";
  if (o === "HALF_WIN") return "贏半";
  if (o === "PUSH") return "走盤";
  if (o === "HALF_LOSS") return "輸半";
  if (o === "LOSE") return "輸";
  return "待開獎";
}

function renderStateBox(title, desc, actionLabel = "", actionId = "") {
  const btnHtml = actionLabel
    ? `<button class="btn btn-secondary" id="${esc(actionId)}" type="button">${esc(actionLabel)}</button>`
    : "";
  return `
    <div class="state-box" role="status" aria-live="polite">
      <p class="state-title">${esc(title)}</p>
      <p class="state-desc">${esc(desc)}</p>
      ${btnHtml}
    </div>
  `;
}

function updateStatusBanner() {
  const updTime = fmtHktTime(state.snapshotFetchedAt);
  if (!updTime) {
    els.statusLine.textContent = "v9";
    return;
  }
  const ageMin = Math.max(0, Math.floor((Date.now() - Number(state.snapshotFetchedAt) * 1000) / 60000));
  const ageTxt = ageMin < 1 ? "剛剛" : `${ageMin} 分鐘前`;
  els.statusLine.textContent = `v9 · 更新：${updTime}（${ageTxt}）`;
}

async function fetchStaticSnapshot() {
  const res = await fetch(`./data/snapshot.json?t=${Date.now()}`, { cache: "no-store" });
  if (!res.ok) throw new Error("無法讀取雲端數據快照");
  state.staticSnapshot = await res.json();
  return state.staticSnapshot;
}

async function fetchMatches(refresh = false) {
  els.btnRefresh.disabled = true;
  els.btnRefresh.textContent = "更新中";
  try {
    let data;
    if (IS_LOCAL_API) {
      const res = await fetch(`/api/matches?refresh=${refresh ? "true" : "false"}`);
      if (!res.ok) throw new Error("後端暫時未回應");
      data = await res.json();
    } else {
      data = await fetchStaticSnapshot();
    }

    state.matches = data.matches || [];
    state.modelInfo = data.model || {};
    state.snapshotFetchedAt = data.fetched_at || 0;
    state.lastLoadedMs = Date.now();
    rebuildLiveMatchIndex();

    updateStatusBanner();
    renderLeaguePills();
    renderMatchList();
  } catch (err) {
    els.statusLine.textContent = "v9 · 連線失敗";
    els.matchList.innerHTML = renderStateBox(
      "無法讀取即時賽事",
      err.message || "請檢查網絡連線後再試。",
      "重新嘗試",
      "retryMatchesBtn"
    );
    document.getElementById("retryMatchesBtn")?.addEventListener("click", () => fetchMatches(true));
  } finally {
    els.btnRefresh.disabled = false;
    els.btnRefresh.textContent = IS_LOCAL_API ? "更新賠率" : "更新數據";
  }
}

function renderLeaguePills() {
  const active = getActiveMatches();
  const counts = new Map();
  for (const m of active) {
    const t = m.tournament || {};
    const code = t.code || t.name_ch || "OTHER";
    if (!counts.has(code)) {
      counts.set(code, { code, name_ch: t.name_ch || code, count: 0 });
    }
    counts.get(code).count += 1;
  }
  const leaguesSorted = Array.from(counts.values()).sort(
    (a, b) => b.count - a.count || a.name_ch.localeCompare(b.name_ch, "zh-HK")
  );
  state.leagues = leaguesSorted;

  if (state.selectedLeague !== "ALL" && !counts.has(state.selectedLeague)) {
    state.selectedLeague = "ALL";
  }

  const pills = [
    `<button class="filter-chip ${state.selectedLeague === "ALL" ? "is-active" : ""}" data-league="ALL" type="button">全部 <span class="mono">${active.length}</span></button>`,
    ...leaguesSorted.map(
      (lg) =>
        `<button class="filter-chip ${state.selectedLeague === lg.code ? "is-active" : ""}" data-league="${esc(lg.code)}" type="button">${esc(lg.name_ch)} <span class="mono">${lg.count}</span></button>`
    ),
  ];
  els.leaguePills.innerHTML = pills.join("");
  els.leaguePills.querySelectorAll(".filter-chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.selectedLeague = btn.dataset.league;
      renderLeaguePills();
      renderMatchList();
    });
  });
}

function getFilteredMatches() {
  const active = getActiveMatches();
  const q = state.searchQuery.trim().toLowerCase();
  return active.filter((m) => {
    if (state.selectedLeague !== "ALL") {
      if (m.tournament.code !== state.selectedLeague && m.tournament.name_ch !== state.selectedLeague) {
        return false;
      }
    }
    if (q) {
      const hay = `${m.frontEndId} ${m.homeTeam.name_ch} ${m.homeTeam.name_en} ${m.awayTeam.name_ch} ${m.awayTeam.name_en} ${m.tournament.name_ch}`.toLowerCase();
      return hay.includes(q);
    }
    return true;
  });
}

function renderMatchList() {
  const active = getActiveMatches();
  const list = getFilteredMatches();
  const nowMs = Date.now();
  els.matchCountText.textContent = `顯示 ${list.length} / ${active.length} 場`;

  if (!list.length) {
    const isFiltered = state.selectedLeague !== "ALL" || state.searchQuery.trim() !== "";
    els.matchList.innerHTML = renderStateBox(
      isFiltered ? "沒有符合條件嘅賽事" : "暫時未有未完場賽事",
      isFiltered ? "可以清除搜尋字詞或轉回「全部」聯賽。" : "請稍後按右上角「更新數據」拉取最新賽程。",
      isFiltered ? "清除篩選" : "更新數據",
      "emptyMatchActionBtn"
    );
    document.getElementById("emptyMatchActionBtn")?.addEventListener("click", () => {
      if (isFiltered) {
        state.selectedLeague = "ALL";
        state.searchQuery = "";
        els.searchInput.value = "";
        renderLeaguePills();
        renderMatchList();
      } else {
        fetchMatches(true);
      }
    });
    return;
  }

  els.matchList.innerHTML = list
    .map((m) => {
      const had = m.odds?.HAD;
      const isSelected = m.id === state.selectedMatchId;
      const isLive = isStartedNow(m, nowMs);
      const liveScore = isLive ? fmtLiveScore(m, false) : "";
      const flags = [];
      if (m.tier === "S") flags.push(`<span class="tag tag-amber">S 級</span>`);
      if (isLive) flags.push(`<span class="quiet-flag is-pos"><span class="status-dot" aria-hidden="true"></span>進行中${liveScore ? ` ${esc(liveScore)}` : ""}</span>`);
      if (m.odds_suspended) flags.push(`<span class="quiet-flag is-amber">暫時封盤</span>`);
      if (m.has_news_risk) flags.push(`<span class="quiet-flag is-danger"><span class="status-dot is-danger" aria-hidden="true"></span>新聞警號</span>`);
      else if (m.odds_movement?.has_steam) flags.push(`<span class="quiet-flag is-amber">跌水</span>`);

      const oddsHtml = had
        ? `
          <div class="mc-odds">
            <div class="odd-cell"><span>主</span><span>${fmtOdds(had.H)}</span></div>
            <div class="odd-cell"><span>和</span><span>${fmtOdds(had.D)}</span></div>
            <div class="odd-cell"><span>客</span><span>${fmtOdds(had.A)}</span></div>
          </div>`
        : `<div class="mc-odds"><div class="odd-cell u-span-3"><span>多玩法盤口</span><span>查看分析</span></div></div>`;

      return `
        <button class="match-card ${isSelected ? "is-selected" : ""}" data-id="${esc(m.id)}" type="button" aria-pressed="${isSelected}">
          <div class="mc-head">
            <div class="mc-head-top">
              <div class="mc-head-left">
                <span class="mc-code">${esc(m.frontEndId)}</span>
                <span class="mc-league">${esc(m.tournament.name_ch)}</span>
              </div>
              <span class="mc-time">${fmtKickOff(m.kickOffTime)}</span>
            </div>
            ${flags.length ? `<div class="mc-head-sub"><div class="mc-flags">${flags.join("")}</div></div>` : ""}
          </div>
          <div class="mc-teams">
            <span>${esc(m.homeTeam.name_ch)}</span>
            <span class="mc-vs">vs</span>
            <span>${esc(m.awayTeam.name_ch)}</span>
          </div>
          ${oddsHtml}
        </button>
      `;
    })
    .join("");

  els.matchList.querySelectorAll(".match-card").forEach((card) => {
    card.addEventListener("click", () => {
      selectMatch(card.dataset.id);
    });
  });
}

async function showTopPicks(silent = false) {
  const isSilent = silent === true;
  state.activeView = "top_picks";
  state.selectedMatchId = null;
  syncNavState("top_picks");
  renderMatchList();
  if (!isSilent) {
    els.contentPane.innerHTML = renderStateBox("正在掃描未開波球賽", "系統正在整理今日精選推介。");
  }

  try {
    let data;
    if (IS_LOCAL_API) {
      const res = await fetch("/api/top-picks?limit=8");
      if (!res.ok) throw new Error("無法讀取今日精選");
      data = await res.json();
    } else {
      if (!state.staticSnapshot) await fetchStaticSnapshot();
      data = state.staticSnapshot.top_picks || { picks: [], total_scanned: 0 };
    }

    const nowMs = Date.now();
    const freshPicks = (data.picks || []).filter((p) => !isStartedNow(p, nowMs)).slice(0, 12);
    const freshSteady = (data.steady_picks || []).filter((p) => !isStartedNow(p, nowMs)).slice(0, 16);
    const freshHighWin = (data.high_win_picks || []).filter((p) => !isStartedNow(p, nowMs)).slice(0, 10);
    const brakeOn = Boolean(data.drawdown_brake_active);
    state.topPicks = freshPicks;

    const upcomingCount = getActiveMatches().filter((m) => !isStartedNow(m, nowMs)).length;
    const rawActiveList =
      state.picksTab === "high_win"
        ? freshHighWin
        : state.picksTab === "steady"
          ? freshSteady
          : freshPicks;

    const matchMarketGroup = (p, grp) => {
      if (grp === "ALL") return true;
      const mk = (p.best_pick?.market || "").toUpperCase();
      if (grp === "HAD_FHA") return mk === "HAD" || mk === "FHA";
      if (grp === "HDC") return mk === "HDC";
      if (grp === "GOALS") return mk === "HIL" || mk === "FHL";
      if (grp === "CORNERS") return mk === "CHL" || mk === "FCH";
      return true;
    };
    const activeList = rawActiveList.filter((p) => matchMarketGroup(p, state.picksMarketFilter));
    const mkFilterDefs = [
      { id: "ALL", label: "全部 7 盤" },
      { id: "HAD_FHA", label: "主客和 (全/半)" },
      { id: "HDC", label: "讓球" },
      { id: "GOALS", label: "入球大細 (全/半)" },
      { id: "CORNERS", label: "角球 (全/半)" },
    ];
    const mkFilterHtml = mkFilterDefs
      .map((f) => {
        const cnt = rawActiveList.filter((p) => matchMarketGroup(p, f.id)).length;
        return `<button class="pill ${state.picksMarketFilter === f.id ? "is-active" : ""}" data-mkf="${f.id}" type="button">${f.label} (${cnt})</button>`;
      })
      .join("");

    const renderPickCards = (list) =>
      list
        .map((p) => {
          const tierCls = p.sniper_tier?.tier === "S" ? "state-s" : "";
          const steamAlert = cleanCopy(p.odds_movement?.alerts?.[0]?.text || "");
          return `
          <button class="pick-card" data-id="${esc(p.match_id)}" type="button">
            <div class="pick-meta">
              <span><strong class="mono u-wt-500">${esc(p.frontEndId)}</strong> · ${esc(p.tournament.name_ch)}</span>
              <span class="mono">${fmtKickOff(p.kickOffTime)}</span>
            </div>
            <div class="u-row-8">
              ${
                state.picksTab === "high_win"
                  ? `<span class="tag tag-accent">高勝率 >= 65%</span>`
                  : state.picksTab === "steady"
                    ? `<span class="tag tag-accent">折讓 1.70-2.99</span>`
                    : tierTagHtml(p.sniper_tier)
              }
              ${p.double_undervalued && p.sharp_fair_odds ? `<span class="tag tag-seal mono">雙重低估 · 外圍 ${fmtOdds(p.sharp_fair_odds)}</span>` : ""}
              ${state.picksTab === "mode_c" && p.sharp_lead_steam ? `<span class="tag tag-seal">外圍領先跌水</span>` : ""}
              ${state.picksTab === "mode_c" && p.value_profile === "UNDERDOG_VALUE" ? `<span class="tag tag-amber">中高賠價值盤</span>` : ""}
              ${state.picksTab === "mode_c" && p.suggested_units > 0 ? `<span class="tag mono">1/5 Kelly ${Number(p.suggested_units).toFixed(1)}u (${fmtStakeHkd(p.suggested_units)})</span>` : ""}
              ${p.lock_status === "LOCKED_FINAL" ? `<span class="tag tag-accent">${p.lineup_confirmed ? "已確認正選" : "臨場已鎖定"}</span>` : (p.lock_status === "EARLY_WATCH" ? `<span class="tag">${fmtLockCountdown(p, nowMs)}</span>` : "")}
              ${p.sharp_edge_pct !== null && p.sharp_edge_pct !== undefined && Number(p.sharp_edge_pct) >= 1.0 ? `<span class="tag tag-seal mono">銳盤錯價 +${Number(p.sharp_edge_pct).toFixed(1)}%</span>` : ""}
              ${p.pred_clv_pct !== null && p.pred_clv_pct !== undefined && Number(p.pred_clv_pct) >= 0.8 ? `<span class="tag tag-seal mono">預測跌水 +${Number(p.pred_clv_pct).toFixed(1)}%</span>` : ""}
              ${p.all_factor && p.all_factor.score !== null && p.all_factor.score !== undefined ? `<span class="tag tag-seal mono">綜合 ${p.all_factor.score}</span>` : ""}
              ${p.sniper_tier?.news_risk ? `<span class="quiet-flag is-danger"><span class="status-dot is-danger" aria-hidden="true"></span>新聞警號</span>` : ""}
              ${p.key_absence_risk ? `<span class="quiet-flag is-danger">主力缺陣</span>` : ""}
              ${p.weather_alert ? `<span class="quiet-flag is-amber">${esc(p.weather_alert)}</span>` : ""}
              ${p.odds_movement?.has_steam ? `<span class="quiet-flag is-amber">急跌水</span>` : ""}
              ${p.odds_movement?.has_drift ? `<span class="quiet-flag is-danger">升水異動</span>` : ""}
            </div>
            <div class="pick-match">${esc(p.homeTeam.name_ch)} vs ${esc(p.awayTeam.name_ch)}</div>
            <div class="pick-verdict">
              <div>
                <div class="pick-market">${esc(p.best_pick.market_ch)}首選</div>
                <div class="pick-selection">${esc(p.best_pick.selection)}</div>
              </div>
              <div class="pick-odds-col">
                <div class="pick-odds">${fmtOdds(p.best_pick.odds)}</div>
                ${
                  p.best_pick.fair_odds && Number(p.best_pick.fair_odds) < Number(p.best_pick.odds)
                    ? `<div class="pick-prob mono">合理 ${fmtOdds(p.best_pick.fair_odds)} (+${(Number(p.best_pick.odds) - Number(p.best_pick.fair_odds)).toFixed(2)}) · ${fmtPct(p.best_pick.prob)}</div>`
                    : `<div class="pick-prob">校準勝率 ${fmtPct(p.best_pick.prob)}</div>`
                }
              </div>
            </div>
            <div class="pick-foot">
              <span class="num">${esc(p.confidence_label)} · EV ${fmtEv(p.best_pick.ev)}</span>
              <span class="u-meta-muted">${esc(cleanCopy(p.consensus?.label || p.data_badge))}</span>
            </div>
            ${steamAlert ? `<div class="pick-alert">${esc(steamAlert)}</div>` : ""}
            <div class="pick-reason">${esc(cleanCopy(p.top_reason))}</div>
          </button>
        `;
        })
        .join("");

    const emptyBlock =
      state.picksTab === "high_win"
        ? renderStateBox(
            "暫無 >= 65% 高勝率參考場次",
            `已掃描 ${upcomingCount} 場未開波賽事，暫未有具歷史數據支撐且校準勝率 >= 65% 嘅 HAD/HIL 場次。`,
            "查看全部球賽",
            "gotoMatchesBtn"
          )
        : state.picksTab === "steady"
          ? renderStateBox(
              "暫無達標折讓中賠場次（1.70-2.99）",
              `已掃描 ${upcomingCount} 場未開波賽事，暫未有同時符合賠率 1.70-2.99、合理賠率低過馬會開盤（EV >= +3.0% 或雙重低估 EV >= +2.0%）且模型共識穩定嘅場次。`,
              "查看高盈利價值盤",
              "switchModeCBtn"
            )
          : renderStateBox(
              "今日暫無達標盈利價值盤（寧缺勿濫）",
              `已掃描 ${upcomingCount} 場未開波賽事，暫未有場次通過 1.70-2.99 折讓盈利門檻（合理賠率低過馬會且 EV >= +3.5%）。你可以切換睇「折讓中賠 1.70-2.99」或保留本金。`,
              freshSteady.length ? `睇折讓中賠 1.70-2.99 (${freshSteady.length} 場)` : "查看全部球賽",
              freshSteady.length ? "switchSteadyBtn" : "gotoMatchesBtn"
            );

    const dailyCapHkd = fmtStakeHkd(5.0);
    els.contentPane.innerHTML = `
      <div class="section-head">
        <div>
          <h2>今日精選高信心重心（<span class="num">${upcomingCount}</span> 場未開波）</h2>
          ${brakeOn ? `<p class="u-meta">回撤保護已啟動（近 10 場實戰偏弱）：建議注碼已自動減半以保護本金。</p>` : ""}
        </div>
        <div class="u-row-4" role="tablist" aria-label="精選模式切換">
          <button class="nav-tab ${state.picksTab === "mode_c" ? "is-active" : ""}" id="tabModeC" type="button" role="tab" aria-selected="${state.picksTab === "mode_c"}">高盈利價值盤 (${freshPicks.length})</button>
          <button class="nav-tab ${state.picksTab === "steady" ? "is-active" : ""}" id="tabSteady" type="button" role="tab" aria-selected="${state.picksTab === "steady"}">折讓中賠 1.70-2.99 (${freshSteady.length})</button>
          <button class="nav-tab ${state.picksTab === "high_win" ? "is-active" : ""}" id="tabHighWin" type="button" role="tab" aria-selected="${state.picksTab === "high_win"}">高勝率 >= 65% (${freshHighWin.length})</button>
        </div>
      </div>
      <div class="bankroll-bar">
        <div class="bankroll-field">
          <label class="bankroll-label" for="bankrollInput">個人總本金 (HK$)</label>
          <input class="bankroll-input mono" id="bankrollInput" type="number" min="500" max="10000000" step="500" value="${state.bankroll}" inputmode="numeric" />
        </div>
        <span class="bankroll-note">1.0u = 本金 1% (${fmtStakeHkd(1.0)}) · 單日風險上限 5.0u (${dailyCapHkd}) · 只存於本機瀏覽器</span>
      </div>
      <div class="league-pills u-mb-16" id="picksMarketPills" role="group" aria-label="指定 7 大盤口篩選">${mkFilterHtml}</div>
      ${activeList.length ? `<div class="picks-grid">${renderPickCards(activeList)}</div>` : emptyBlock}
    `;

    document.getElementById("picksMarketPills")?.querySelectorAll(".pill").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.picksMarketFilter = btn.dataset.mkf || "ALL";
        showTopPicks();
      });
    });

    document.getElementById("bankrollInput")?.addEventListener("change", (ev) => {
      const val = Math.round(Number(ev.target.value));
      if (Number.isFinite(val) && val >= 500 && val <= 10000000) {
        state.bankroll = val;
        try { localStorage.setItem(BANKROLL_STORAGE_KEY, String(val)); } catch {}
        showTopPicks();
      }
    });

    document.getElementById("tabModeC")?.addEventListener("click", () => {
      state.picksTab = "mode_c";
      showTopPicks();
    });
    document.getElementById("tabSteady")?.addEventListener("click", () => {
      state.picksTab = "steady";
      showTopPicks();
    });
    document.getElementById("tabHighWin")?.addEventListener("click", () => {
      state.picksTab = "high_win";
      showTopPicks();
    });
    document.getElementById("switchModeCBtn")?.addEventListener("click", () => {
      state.picksTab = "mode_c";
      showTopPicks();
    });
    document.getElementById("switchSteadyBtn")?.addEventListener("click", () => {
      state.picksTab = "steady";
      showTopPicks();
    });
    document.getElementById("switchHighWinBtn")?.addEventListener("click", () => {
      state.picksTab = "high_win";
      showTopPicks();
    });
    document.getElementById("gotoMatchesBtn")?.addEventListener("click", () => {
      state.activeView = "matches";
      syncNavState("matches");
    });

    els.contentPane.querySelectorAll(".pick-card").forEach((el) => {
      el.addEventListener("click", () => selectMatch(el.dataset.id));
    });
  } catch (err) {
    els.contentPane.innerHTML = renderStateBox(
      "載入今日精選失敗",
      err.message || "請稍後重試。",
      "重新載入",
      "errTopPicksBtn"
    );
    document.getElementById("errTopPicksBtn")?.addEventListener("click", showTopPicks);
  }
}

async function showLiveScores(silent = false) {
  const isSilent = silent === true;
  state.activeView = "live_scores";
  state.selectedMatchId = null;
  syncNavState("live_scores");
  renderMatchList();
  if (!isSilent && !state.liveFetchedMs) {
    els.contentPane.innerHTML = renderStateBox("正在連線即時比分", "正在從 ESPN 全球比分同馬會同步實時比數、分鐘與角球。");
  }

  if (!state.liveFetchedMs || (!isSilent && Date.now() - state.liveFetchedMs > 15 * 1000)) {
    await fetchLiveScoreboard(!isSilent);
    renderMatchList();
  }

  const nowMs = Date.now();
  const inItems = [];
  const postItems = [];
  const preItems = [];
  const matchedEspnIds = new Set();

  for (const m of state.matches) {
    const live = state.liveByMatchId.get(m.id);
    if (m.espn_event_id) matchedEspnIds.add(String(m.espn_event_id));
    const st = live ? live.state : (isEndedNow(m, nowMs) ? "post" : isStartedNow(m, nowMs) ? "in" : "pre");
    const an = state.staticSnapshot?.analyses?.[m.id];
    const bp = an?.summary?.best_pick || null;
    const item = {
      matchId: m.id,
      frontEndId: m.frontEndId,
      tournament: m.tournament?.name_ch || "",
      kickOffTime: m.kickOffTime,
      kickOffTs: m.kickOffTs,
      home: m.homeTeam?.name_ch || m.homeTeam?.name_en || "",
      away: m.awayTeam?.name_ch || m.awayTeam?.name_en || "",
      state: st,
      clock: live?.clock || (st === "in" ? "進行中" : st === "post" ? "完場" : fmtKickOff(m.kickOffTime)),
      homeScore: live?.homeScore ?? null,
      awayScore: live?.awayScore ?? null,
      corners: live?.corners ?? null,
      homeCorner: live?.homeCorner ?? null,
      awayCorner: live?.awayCorner ?? null,
      events: live?.events || [],
      oddsSuspended: Boolean(m.odds_suspended),
      bestPick: bp,
      tier: an?.sniper_tier?.tier || m.tier || "",
      clickable: true,
    };
    if (st === "in") inItems.push(item);
    else if (st === "post") postItems.push(item);
    else {
      const koMs = getKickOffMs(m);
      if (koMs !== null && koMs - nowMs <= 12 * 3600 * 1000) {
        preItems.push(item);
      }
    }
  }

  // Also include today's ESPN completed / live matches whose HKJC entry already rolled off after FT
  for (const ev of state.espnEvents) {
    if (matchedEspnIds.has(ev.espn_id)) continue;
    const already = state.matches.some((m) => teamsRoughlyMatch(m.homeTeam?.name_en, ev.home_en) && teamsRoughlyMatch(m.awayTeam?.name_en, ev.away_en));
    if (already) continue;
    if (ev.state === "post") {
      postItems.push({
        matchId: null,
        frontEndId: "ESPN",
        tournament: ev.league_en || "國際賽事",
        kickOffTime: ev.date,
        kickOffTs: Date.parse(ev.date || "") / 1000 || 0,
        home: ev.home_en,
        away: ev.away_en,
        state: "post",
        clock: ev.clock || "完場",
        homeScore: ev.homeScore,
        awayScore: ev.awayScore,
        corners: null,
        homeCorner: null,
        awayCorner: null,
        events: ev.events || [],
        oddsSuspended: false,
        bestPick: null,
        tier: "",
        clickable: false,
      });
    }
  }

  if (!state.liveFilterTouched) {
    state.liveFilter = inItems.length ? "in" : (postItems.length ? "post" : "pre");
  }

  const activeItems =
    state.liveFilter === "post" ? postItems : (state.liveFilter === "pre" ? preItems : inItems);

  const fmtLiveUpdated = () => {
    if (!state.liveFetchedMs) return "同步中";
    try {
      return new Date(state.liveFetchedMs).toLocaleTimeString("zh-HK", {
        timeZone: "Asia/Hong_Kong",
        hour: "2-digit",
        minute: "2-digit",
        second: "2-digit",
        hour12: false,
      });
    } catch {
      return "";
    }
  };

  const renderLiveCard = (it) => {
    const scoreTxt =
      it.homeScore !== null && it.awayScore !== null
        ? `${it.homeScore} - ${it.awayScore}`
        : (it.state === "pre" ? "vs" : "0 - 0");
    const cornTxt =
      it.homeCorner !== null && it.awayCorner !== null
        ? `角球 ${it.homeCorner}-${it.awayCorner} (共 ${it.corners})`
        : it.corners !== null
          ? `角球 ${it.corners}`
          : "";
    const evHtml = (it.events || []).length
      ? `<div class="live-events">${it.events
          .map((e) => {
            const sideCh = e.side === "H" ? "主" : e.side === "A" ? "客" : "";
            return `<span class="live-ev-item ${e.isRed ? "is-red" : ""}"><span class="mono">${esc(e.minute)}</span><span>${esc(sideCh)} ${esc(e.player)}${e.tag ? ` ${esc(e.tag)}` : ""}</span></span>`;
          })
          .join("")}</div>`
      : "";
    const totG = it.homeScore !== null && it.awayScore !== null ? Number(it.homeScore) + Number(it.awayScore) : null;
    const pickHtml = it.bestPick
      ? `<div class="live-pick-foot">
          <span>模型首選：<strong>${esc(it.bestPick.market_ch)} · ${esc(it.bestPick.selection)}</strong> <span class="mono">@${fmtOdds(it.bestPick.odds)}</span></span>
          <span class="mono u-meta-muted">${totG !== null ? `現共 ${totG} 球` : `勝率 ${fmtPct(it.bestPick.prob)}`}</span>
        </div>`
      : "";
    const clockTag =
      it.state === "in"
        ? `<span class="quiet-flag is-pos"><span class="status-dot" aria-hidden="true"></span>${esc(it.clock || "進行中")}</span>`
        : it.state === "post"
          ? `<span class="tag mono">${esc(it.clock || "完場")}</span>`
          : `<span class="tag mono">${esc(fmtKickOff(it.kickOffTime))}</span>`;

    const inner = `
      <div class="live-card-head">
        <span><strong class="mono u-wt-500">${esc(it.frontEndId)}</strong> · ${esc(it.tournament)}</span>
        <div class="u-row-8">
          ${cornTxt ? `<span class="tag mono">${esc(cornTxt)}</span>` : ""}
          ${it.oddsSuspended ? `<span class="quiet-flag is-amber">暫時封盤</span>` : ""}
          ${clockTag}
        </div>
      </div>
      <div class="live-scoreline">
        <span class="live-team is-home">${esc(it.home)}</span>
        <span class="live-score-box">${esc(scoreTxt)}</span>
        <span class="live-team is-away">${esc(it.away)}</span>
      </div>
      ${evHtml}
      ${pickHtml}
    `;
    if (it.clickable && it.matchId) {
      return `<button class="live-card ${it.state === "in" ? "is-inplay" : ""}" data-id="${esc(it.matchId)}" type="button">${inner}</button>`;
    }
    return `<article class="live-card">${inner}</article>`;
  };

  const emptyBlock =
    state.liveFilter === "in"
      ? renderStateBox(
          "目前暫無進行中球賽",
          "現時未有馬會賽事正進行中。你可以切換睇「今日已完場」賽果或「即將開波」賽程。",
          preItems.length ? `睇即將開波 (${preItems.length} 場)` : "查看今日精選",
          preItems.length ? "liveGotoPreBtn" : "liveGotoPicksBtn"
        )
      : state.liveFilter === "post"
        ? renderStateBox(
            "暫無今日已完場紀錄",
            "今日暫未有已完場比數紀錄，可切換睇進行中或即將開波場次。",
            "睇即將開波",
            "liveGotoPreBtn"
          )
        : renderStateBox(
            "12 小時內暫無即將開波賽事",
            "可以去「今日精選」或左側列表查看稍後賽程。",
            "查看今日精選",
            "liveGotoPicksBtn"
          );

  els.contentPane.innerHTML = `
    <div class="section-head">
      <div>
        <h2>即時比分（<span class="num">${inItems.length}</span> 場進行中）</h2>
        <p class="u-meta">瀏覽器每 20 秒直連 ESPN 全球實時比分並合併馬會即時角球，點擊馬會賽事可即時查看 7 大盤口分析。</p>
      </div>
      <div class="u-row-4" role="tablist" aria-label="即時比分篩選">
        <button class="nav-tab ${state.liveFilter === "in" ? "is-active" : ""}" id="liveTabIn" type="button" role="tab" aria-selected="${state.liveFilter === "in"}">進行中 (${inItems.length})</button>
        <button class="nav-tab ${state.liveFilter === "post" ? "is-active" : ""}" id="liveTabPost" type="button" role="tab" aria-selected="${state.liveFilter === "post"}">今日已完場 (${postItems.length})</button>
        <button class="nav-tab ${state.liveFilter === "pre" ? "is-active" : ""}" id="liveTabPre" type="button" role="tab" aria-selected="${state.liveFilter === "pre"}">即將開波 (${preItems.length})</button>
      </div>
    </div>
    <div class="live-toolbar">
      <span class="u-meta mono">實時更新：${esc(fmtLiveUpdated())} · 每 20 秒自動刷新${state.liveError ? ` · ${esc(state.liveError)}` : ""}</span>
      <button class="btn btn-secondary" id="btnLiveNowRefresh" type="button">即時刷新比分</button>
    </div>
    ${activeItems.length ? `<div class="live-grid">${activeItems.map(renderLiveCard).join("")}</div>` : emptyBlock}
  `;

  document.getElementById("liveTabIn")?.addEventListener("click", () => {
    state.liveFilter = "in";
    state.liveFilterTouched = true;
    showLiveScores(true);
  });
  document.getElementById("liveTabPost")?.addEventListener("click", () => {
    state.liveFilter = "post";
    state.liveFilterTouched = true;
    showLiveScores(true);
  });
  document.getElementById("liveTabPre")?.addEventListener("click", () => {
    state.liveFilter = "pre";
    state.liveFilterTouched = true;
    showLiveScores(true);
  });
  document.getElementById("liveGotoPreBtn")?.addEventListener("click", () => {
    state.liveFilter = "pre";
    state.liveFilterTouched = true;
    showLiveScores(true);
  });
  document.getElementById("liveGotoPicksBtn")?.addEventListener("click", () => showTopPicks(false));
  document.getElementById("btnLiveNowRefresh")?.addEventListener("click", async () => {
    const btn = document.getElementById("btnLiveNowRefresh");
    if (btn) { btn.disabled = true; btn.textContent = "刷新中"; }
    await fetchLiveScoreboard(true);
    renderMatchList();
    await showLiveScores(true);
  });

  els.contentPane.querySelectorAll("button.live-card[data-id]").forEach((el) => {
    el.addEventListener("click", () => selectMatch(el.dataset.id));
  });
}

async function showParlays(silent = false) {
  const isSilent = silent === true;
  state.activeView = "parlays";
  state.selectedMatchId = null;
  syncNavState("parlays");
  renderMatchList();
  if (!isSilent) {
    els.contentPane.innerHTML = renderStateBox("正在整理智能過關組合", "正在從未開波高共識場次篩選獨立關次。");
  }

  try {
    let data;
    if (IS_LOCAL_API) {
      const res = await fetch("/api/parlays");
      if (!res.ok) throw new Error("無法讀取過關組合");
      data = await res.json();
    } else {
      if (!state.staticSnapshot) await fetchStaticSnapshot();
      data = state.staticSnapshot.parlays || { parlays: [], total_scanned: 0, stable_matches_found: 0 };
    }

    const nowMs = Date.now();
    const parlays = (data.parlays || []).filter(
      (t) => Array.isArray(t.legs) && t.legs.length >= 2 && t.legs.every((lg) => !isStartedNow(lg, nowMs))
    );

    if (!parlays.length) {
      els.contentPane.innerHTML = renderStateBox(
        "暫無合適過關組合",
        "現時未開波嘅高共識場次不足以組成過關飛，請稍後更新數據或直接查看單場分析。",
        "更新數據",
        "reloadParlaysBtn"
      );
      document.getElementById("reloadParlaysBtn")?.addEventListener("click", async () => {
        await fetchMatches(true);
        await showParlays();
      });
      return;
    }

    els.contentPane.innerHTML = `
      <div class="section-head">
        <div>
          <h2>智能過關組合（<span class="num">${parlays.length}</span> 組）</h2>
          <p>嚴格過濾已開波及模型分歧場次，每場只取最穩一關。點擊任何一關可查看該場完整數據。</p>
        </div>
      </div>
      <div class="parlay-stack">
        ${parlays
          .map(
            (t) => `
          <article class="panel">
            <div class="parlay-head">
              <div>
                <div class="u-row-8">
                  <span class="tag tag-amber">${esc(cleanCopy(t.badge))}</span>
                  <span class="tag mono">${t.leg_count} 串 1</span>
                </div>
                <h3 class="parlay-title u-mt-4">${esc(cleanCopy(t.title))}</h3>
                <p class="u-meta u-mt-4">${esc(cleanCopy(t.subtitle))}</p>
              </div>
              <div class="parlay-metrics">
                <div class="parlay-stat">
                  <div class="kpi-label">綜合賠率</div>
                  <div class="kpi-value is-amber">${t.combined_odds}</div>
                </div>
                <div class="parlay-stat">
                  <div class="kpi-label">過關命中率</div>
                  <div class="kpi-value is-accent">${t.combined_prob}%</div>
                </div>
                <div class="parlay-stat">
                  <div class="kpi-label">預期價值</div>
                  <div class="kpi-value">${fmtEv(t.combined_ev)}</div>
                </div>
              </div>
            </div>
            <div class="parlay-legs">
              ${t.legs
                .map(
                  (lg, i) => `
                <button class="parlay-leg" data-id="${esc(lg.match_id)}" type="button">
                  <div>
                    <div class="leg-title">
                      <span class="mono u-muted u-mr-8">第 ${i + 1} 關 · ${esc(lg.frontEndId)}</span>
                      ${esc(lg.match_title)}
                      <span class="u-meta-muted u-ml-8">${esc(lg.tournament)}</span>
                    </div>
                    <div class="leg-sub">
                      開波 <span class="mono">${fmtKickOff(lg.kickOffTime)}</span> · ${esc(cleanCopy(lg.consensus))} · ${esc(cleanCopy(lg.reason))}
                    </div>
                  </div>
                  <div class="leg-pick">
                    <div class="leg-sel">${esc(lg.market_ch)}：${esc(lg.selection)}</div>
                    <div class="leg-meta">賠率 ${fmtOdds(lg.odds)} · 勝率 ${fmtPct(lg.prob)} · ${fmtEv(lg.ev)}</div>
                  </div>
                </button>
              `
                )
                .join("")}
            </div>
          </article>
        `
          )
          .join("")}
      </div>
    `;

    els.contentPane.querySelectorAll(".parlay-leg").forEach((el) => {
      el.addEventListener("click", () => selectMatch(el.dataset.id));
    });
  } catch (err) {
    els.contentPane.innerHTML = renderStateBox(
      "載入過關組合失敗",
      err.message || "請稍後重試。",
      "重新載入",
      "errParlaysBtn"
    );
    document.getElementById("errParlaysBtn")?.addEventListener("click", showParlays);
  }
}

async function showTracker(silent = false) {
  const isSilent = silent === true;
  state.activeView = "tracker";
  state.selectedMatchId = null;
  syncNavState("tracker");
  renderMatchList();
  if (!isSilent) {
    els.contentPane.innerHTML = renderStateBox("正在讀取實戰戰績帳本", "正在核對已鎖定推介與官方賽果紀錄。");
  }

  try {
    let tr;
    if (IS_LOCAL_API) {
      const res = await fetch("/api/tracker");
      if (!res.ok) throw new Error("無法讀取戰績帳本");
      tr = await res.json();
    } else {
      if (!state.staticSnapshot) await fetchStaticSnapshot();
      tr = state.staticSnapshot.tracker || {
        total_tracked: 0, settled_count: 0, pending_count: 0,
        wins: 0, pushes: 0, losses: 0, hit_rate: null,
        s_tier_hit_rate: null, s_tier_settled: 0,
        total_profit: 0, roi_pct: null, recent_10_outcomes: [],
        by_market: [], records: [],
      };
    }

    const mInfo = state.modelInfo || {};
    const bt = (IS_LOCAL_API ? tr.backtest : state.staticSnapshot?.backtest) || {
      market_baseline: mInfo.market_baseline,
      markets: mInfo.backtest_markets,
    };
    const mktBase = bt?.market_baseline || null;
    const btMarkets = bt?.markets || null;

    const mkNames = {
      HAD: "主客和 (HAD)",
      FHA: "半場主客和 (FHA)",
      HDC: "讓球盤 (HDC)",
      HIL: "入球大細 2.5 (HIL)",
      FHL: "半場入球大細 1.5 (FHL)",
      CHL: "角球大細 (CHL)",
    };
    const btRowsHtml = btMarkets
      ? ["HAD", "FHA", "HDC", "HIL", "FHL", "CHL"]
          .map((mk) => {
            const r = btMarkets[mk];
            if (!r || !r.samples) return "";
            const b60 = (r.selectivity_curve || []).find((x) => x.min_prob_pct === 60);
            const b60Txt = b60 && b60.samples > 0 ? `${b60.hit_rate}% (${b60.samples}場)` : "樣本不足";
            const eceTxt = r.cal_ece !== null && r.cal_ece !== undefined ? `${r.cal_ece}%` : "-";
            const statusTag = r.allow_in_top_picks
              ? `<span class="tag tag-accent">獲准推介</span>`
              : `<span class="tag">僅供參考</span>`;
            const note = r.has_odds ? "" : `<br><span class="u-meta-muted">無歷史賠率，只計校準</span>`;
            return `<tr>
              <td><strong>${esc(mkNames[mk] || mk)}</strong>${note}</td>
              <td class="is-num">${(r.samples || 0).toLocaleString()}</td>
              <td class="is-num">${r.overall_hit_rate !== null && r.overall_hit_rate !== undefined ? `${r.overall_hit_rate}%` : "-"}</td>
              <td class="is-num">${b60Txt}</td>
              <td class="is-num">${eceTxt}</td>
              <td class="is-num">${statusTag}</td>
            </tr>`;
          })
          .join("")
      : "";

    const backtestSectionHtml = btRowsHtml
      ? `<section class="panel">
          <div class="panel-head">
            <h3 class="panel-title">各玩法樣本外歷史回測（Isotonic 校準後）</h3>
            <span class="tag">獨立測試集驗證</span>
          </div>
          ${
            mktBase && mktBase.mkt_log_loss_1x2
              ? `<div class="kpi-row u-mb-16">
                  <div class="kpi-cell">
                    <div class="kpi-label">ML v9 Log-Loss</div>
                    <div class="kpi-value is-accent">${mktBase.ml_log_loss_1x2}</div>
                  </div>
                  <div class="kpi-cell">
                    <div class="kpi-label">淨賠率基準 Log-Loss</div>
                    <div class="kpi-value">${mktBase.mkt_log_loss_1x2}</div>
                  </div>
                  <div class="kpi-cell">
                    <div class="kpi-label">ML vs 淨賠率命中率</div>
                    <div class="kpi-value">${mktBase.ml_accuracy_1x2}% / ${mktBase.mkt_accuracy_1x2}%</div>
                  </div>
                  <div class="kpi-cell">
                    <div class="kpi-label">${bt?.profit_simulation?.h1?.bets ? "樣本外 H1 / H2 策略 ROI" : "樣本外 +EV 實測 ROI"}</div>
                    <div class="kpi-value ${Number(bt?.profit_simulation?.roi_pct ?? mInfo.val_ev_roi) > 0 ? "is-accent" : ""}">${
                      bt?.profit_simulation?.h1?.bets
                        ? `${bt.profit_simulation.h1.roi_pct > 0 ? "+" : ""}${bt.profit_simulation.h1.roi_pct}% / ${bt.profit_simulation.h2.roi_pct > 0 ? "+" : ""}${bt.profit_simulation.h2.roi_pct}% (${bt.profit_simulation.bets}注 · DD ${bt.profit_simulation.max_drawdown_u}u)`
                        : mInfo.val_ev_bets
                          ? `${Number(mInfo.val_ev_roi) > 0 ? "+" : ""}${mInfo.val_ev_roi}% (${Number(mInfo.val_ev_bets).toLocaleString()} 注)`
                          : (mktBase.samples || 0).toLocaleString()
                    }</div>
                  </div>
                </div>`
              : ""
          }
          <div class="table-wrap">
            <table class="data-table">
              <thead>
                <tr>
                  <th>玩法</th>
                  <th class="is-num">測試場數</th>
                  <th class="is-num">整體命中率</th>
                  <th class="is-num">校準 >= 60% 命中率</th>
                  <th class="is-num">校準誤差 ECE</th>
                  <th class="is-num">推介資格</th>
                </tr>
              </thead>
              <tbody>${btRowsHtml}</tbody>
            </table>
          </div>
        </section>`
      : "";
    const profitCls = tr.total_profit > 0 ? "is-accent" : tr.total_profit < 0 ? "is-danger" : "";
    const profitSign = tr.total_profit > 0 ? "+" : "";
    const roiStr = tr.roi_pct !== null && tr.roi_pct !== undefined ? `${tr.roi_pct > 0 ? "+" : ""}${tr.roi_pct}%` : "待開獎";
    const hitStr = tr.hit_rate !== null && tr.hit_rate !== undefined ? `${tr.hit_rate}%` : "待開獎";
    const sHitStr =
      tr.s_tier_hit_rate !== null && tr.s_tier_hit_rate !== undefined
        ? `${tr.s_tier_hit_rate}% (${tr.s_tier_settled}場)`
        : "待開獎";

    const formStripHtml = (tr.recent_10_outcomes || []).length
      ? tr.recent_10_outcomes.map((o) => `<span class="outcome-tag o-${esc(o)}">${outcomeCh(o)}</span>`).join("")
      : `<span class="u-meta">已鎖定嘅開波前推介會喺完場後自動核對官方賽果並更新。</span>`;

    const marketTableHtml = (tr.by_market || []).length
      ? `<section class="panel">
          <div class="panel-head"><h3 class="panel-title">各玩法實戰命中統計</h3></div>
          <div class="table-wrap">
            <table class="data-table">
              <thead><tr><th>玩法</th><th>贏 / 走 / 輸</th><th class="is-num">命中率</th><th class="is-num">平注盈虧</th></tr></thead>
              <tbody>
                ${tr.by_market
                  .map(
                    (mk) => `<tr>
                      <td><strong>${esc(mk.market)}</strong></td>
                      <td class="mono">${mk.wins} / ${mk.pushes} / ${mk.losses}</td>
                      <td class="is-num">${mk.hit_rate !== null ? `${mk.hit_rate}%` : "-"}</td>
                      <td class="is-num ${mk.profit >= 0 ? "ev-pos" : "ev-neg"}">${mk.profit > 0 ? "+" : ""}${mk.profit}</td>
                    </tr>`
                  )
                  .join("")}
              </tbody>
            </table>
          </div>
        </section>`
      : "";

    const clvStr =
      tr.avg_clv_pct !== null && tr.avg_clv_pct !== undefined
        ? `${tr.avg_clv_pct > 0 ? "+" : ""}${tr.avg_clv_pct}%`
        : "待更新";
    const clvCls = tr.avg_clv_pct > 0 ? "is-accent" : tr.avg_clv_pct < 0 ? "is-danger" : "";
    const posClvStr =
      tr.positive_clv_rate !== null && tr.positive_clv_rate !== undefined
        ? `${tr.positive_clv_rate}%`
        : "待更新";

    const buildEquitySvg = () => {
      const pts = tr.equity_curve || [];
      if (pts.length < 5) {
        const lastCum = pts.length ? pts[pts.length - 1].cum_profit : 0;
        return `<div class="chart-caption u-mt-12"><span>累積平注盈虧曲線將於結算滿 5 場後繪製（現有 ${pts.length} 場結算 · 累計 ${lastCum > 0 ? "+" : ""}${Number(lastCum).toFixed(2)} 單位）。</span></div>`;
      }
      const W = 560, H = 148, padL = 40, padR = 16, padT = 16, padB = 24;
      const vals = [0, ...pts.map((p) => Number(p.cum_profit || 0))];
      const minV = Math.min(-1, ...vals);
      const maxV = Math.max(1, ...vals);
      const span = Math.max(maxV - minV, 0.5);
      const xOf = (i) => padL + (i / (vals.length - 1)) * (W - padL - padR);
      const yOf = (v) => padT + ((maxV - v) / span) * (H - padT - padB);
      const y0 = yOf(0);
      const poly = vals.map((v, i) => `${xOf(i).toFixed(1)},${yOf(v).toFixed(1)}`).join(" ");
      const lastV = vals[vals.length - 1];
      const strokeCol = lastV >= 0 ? "var(--pos)" : "var(--danger)";
      return `
        <div class="chart-wrap u-mt-16">
          <svg class="chart-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="累積平注盈虧曲線圖">
            <line x1="${padL}" y1="${y0.toFixed(1)}" x2="${W - padR}" y2="${y0.toFixed(1)}" stroke="var(--border-strong)" stroke-dasharray="4 4" stroke-width="1" />
            <text x="${padL - 8}" y="${(y0 + 4).toFixed(1)}" text-anchor="end" fill="var(--text-muted)" font-size="11" font-family="IBM Plex Mono, monospace">0</text>
            <text x="${padL - 8}" y="${padT + 4}" text-anchor="end" fill="var(--text-muted)" font-size="11" font-family="IBM Plex Mono, monospace">${maxV > 0 ? "+" : ""}${maxV.toFixed(1)}</text>
            <text x="${padL - 8}" y="${H - padB + 4}" text-anchor="end" fill="var(--text-muted)" font-size="11" font-family="IBM Plex Mono, monospace">${minV.toFixed(1)}</text>
            <polyline fill="none" stroke="${strokeCol}" stroke-width="2" points="${poly}" />
            <circle cx="${xOf(vals.length - 1).toFixed(1)}" cy="${yOf(lastV).toFixed(1)}" r="3.5" fill="${strokeCol}" />
          </svg>
          <div class="chart-caption">
            <span>累積平注盈虧走勢（固定 1 單位 · ${pts.length} 場結算）</span>
            <span class="mono">最新：${lastV > 0 ? "+" : ""}${lastV.toFixed(2)} 單位</span>
          </div>
        </div>`;
    };

    const buildCalibrationSection = () => {
      const hadBt = (bt.markets || {}).HAD || {};
      let bins = hadBt.calibration_bins || [];
      if (!bins.length && (hadBt.buckets || []).length) {
        const midMap = { "50-55%": 52.5, "55-60%": 57.5, "60-65%": 62.5, "65%+": 73.0 };
        bins = hadBt.buckets
          .filter((b) => b.samples > 0 && b.hit_rate !== null && b.hit_rate !== undefined)
          .map((b) => ({
            bucket: b.bucket,
            samples: b.samples,
            avg_pred: midMap[b.bucket] || 60.0,
            hit_rate: b.hit_rate,
          }));
        const sel70 = (hadBt.selectivity_curve || []).find((s) => s.min_prob_pct === 70 && s.samples > 0 && s.hit_rate !== null);
        if (sel70) {
          bins.push({ bucket: "70%+", samples: sel70.samples, avg_pred: 77.0, hit_rate: sel70.hit_rate });
        }
      }
      if (!bins.length) return "";
      const W = 640, H = 260, padL = 52, padR = 28, padT = 20, padB = 34;
      const lo = 40, hi = 85;
      const xOf = (v) => padL + ((Math.max(lo, Math.min(hi, v)) - lo) / (hi - lo)) * (W - padL - padR);
      const yOf = (v) => padT + ((hi - Math.max(lo, Math.min(hi, v))) / (hi - lo)) * (H - padT - padB);
      const gridTicks = [45, 55, 65, 75, 85];
      const gridSvg = gridTicks
        .map(
          (t) => `
          <line x1="${padL}" y1="${yOf(t).toFixed(1)}" x2="${W - padR}" y2="${yOf(t).toFixed(1)}" stroke="var(--border)" stroke-width="1" />
          <text x="${padL - 8}" y="${(yOf(t) + 4).toFixed(1)}" text-anchor="end" fill="var(--text-muted)" font-size="11" font-family="IBM Plex Mono, monospace">${t}%</text>
          <text x="${xOf(t).toFixed(1)}" y="${H - 10}" text-anchor="middle" fill="var(--text-muted)" font-size="11" font-family="IBM Plex Mono, monospace">${t}%</text>`
        )
        .join("");
      const poly = bins.map((b) => `${xOf(b.avg_pred).toFixed(1)},${yOf(b.hit_rate).toFixed(1)}`).join(" ");
      const dots = bins
        .map((b) => {
          const cx = xOf(b.avg_pred);
          const cy = yOf(b.hit_rate);
          const lblX = Math.max(padL + 24, Math.min(W - padR - 20, cx));
          const lblY = cy < padT + 22 ? cy + 18 : cy - 10;
          return `
          <circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="4.5" fill="var(--accent)" stroke="var(--bg)" stroke-width="2" />
          <text x="${lblX.toFixed(1)}" y="${lblY.toFixed(1)}" text-anchor="middle" fill="var(--text)" font-size="11" font-family="IBM Plex Mono, monospace">${Number(b.hit_rate).toFixed(1)}%</text>`;
        })
        .join("");
      const rowsHtml = bins
        .map(
          (b) => `<tr>
            <td class="mono">${esc(b.bucket)}</td>
            <td class="is-num">${fmtPct(b.avg_pred)}</td>
            <td class="is-num u-wt-500">${fmtPct(b.hit_rate)}</td>
            <td class="is-num">${(b.samples || 0).toLocaleString()}</td>
          </tr>`
        )
        .join("");
      return `
        <section class="panel">
          <div class="panel-head">
            <h3 class="panel-title">樣本外機率校準驗證</h3>
            <span class="tag tag-seal mono">ECE ${mInfo.val_ece_1x2 ?? "-"}%</span>
          </div>
          <div class="chart-wrap u-mb-16">
            <svg class="chart-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="模型預測機率與實際命中率校準曲線">
              ${gridSvg}
              <line x1="${xOf(lo).toFixed(1)}" y1="${yOf(lo).toFixed(1)}" x2="${xOf(hi).toFixed(1)}" y2="${yOf(hi).toFixed(1)}" stroke="var(--text-muted)" stroke-dasharray="5 4" stroke-width="1.2" />
              <polyline fill="none" stroke="var(--accent)" stroke-width="2.2" points="${poly}" />
              ${dots}
            </svg>
            <div class="chart-caption">
              <span>橫軸：模型預測勝率 · 縱軸：樣本外實際命中率（虛線為完美校準線）</span>
              <span>越貼近虛線代表勝率數字越誠實</span>
            </div>
          </div>
          <div class="table-wrap">
            <table class="data-table">
              <thead><tr><th>預測勝率區間</th><th class="is-num">預測均值</th><th class="is-num">實際命中率</th><th class="is-num">驗證場數</th></tr></thead>
              <tbody>${rowsHtml}</tbody>
            </table>
          </div>
        </section>`;
    };

    const buildLeagueScorecard = () => {
      const ls = bt.league_skill || {};
      const entries = Object.entries(ls);
      if (!entries.length) return "";
      const lgNameMap = {
        E0: "英格蘭超級聯賽", E1: "英格蘭冠軍聯賽", E2: "英格蘭甲組聯賽", E3: "英格蘭乙組聯賽",
        SP1: "西班牙甲組聯賽", SP2: "西班牙乙組聯賽", I1: "意大利甲組聯賽", I2: "意大利乙組聯賽",
        D1: "德國甲組聯賽", D2: "德國乙組聯賽", F1: "法國甲組聯賽", F2: "法國乙組聯賽",
        N1: "荷蘭甲組聯賽", B1: "比利時甲組聯賽", P1: "葡萄牙超級聯賽", T1: "土耳其超級聯賽",
        G1: "希臘超級聯賽", SC0: "蘇格蘭超級聯賽", SC1: "蘇格蘭冠軍聯賽",
        NOR: "挪威超級聯賽", SWE: "瑞典超級聯賽", DNK: "丹麥超級聯賽", AUT: "奧地利甲組聯賽",
        SWZ: "瑞士超級聯賽", POL: "波蘭甲組聯賽", BRA: "巴西甲組聯賽", ARG: "阿根廷甲組聯賽",
        JPN: "日本職業聯賽", USA: "美國職業聯賽", MEX: "墨西哥超級聯賽", CHN: "中國超級聯賽",
      };
      const tierOrd = { A: 0, B: 1, C: 2 };
      entries.sort((a, b) => {
        const ta = tierOrd[a[1].tier] ?? 1;
        const tb = tierOrd[b[1].tier] ?? 1;
        if (ta !== tb) return ta - tb;
        return (b[1].high_conf_hit_rate ?? b[1].accuracy ?? 0) - (a[1].high_conf_hit_rate ?? a[1].accuracy ?? 0);
      });
      const rows = entries
        .map(([code, v]) => {
          const badge =
            v.tier === "A"
              ? `<span class="tag tag-accent">Tier A 優先</span>`
              : v.tier === "C"
              ? `<span class="tag tag-danger">Tier C 禁 S 級</span>`
              : `<span class="tag">Tier B 正常</span>`;
          const hcTxt =
            v.high_conf_hit_rate !== null && v.high_conf_hit_rate !== undefined
              ? `<span class="u-wt-500">${fmtPct(v.high_conf_hit_rate)}</span> <span class="u-meta-muted">(${v.high_conf_samples}場)</span>`
              : "-";
          return `<tr>
            <td><span class="u-wt-500">${esc(lgNameMap[code] || code)}</span> <span class="mono u-meta-muted">${esc(code)}</span></td>
            <td class="is-num">${(v.samples || 0).toLocaleString()}</td>
            <td class="is-num">${fmtPct(v.accuracy)}</td>
            <td class="is-num">${hcTxt}</td>
            <td class="is-num">${Number(v.log_loss).toFixed(4)}</td>
            <td class="is-num">${badge}</td>
          </tr>`;
        })
        .join("");
      return `
        <section class="panel">
          <div class="panel-head">
            <h3 class="panel-title">28 聯賽實測榜</h3>
            <span class="panel-sub">Tier C 自動封鎖 S 級</span>
          </div>
          <div class="table-wrap">
            <table class="data-table">
              <thead>
                <tr>
                  <th>聯賽</th>
                  <th class="is-num">測試場數</th>
                  <th class="is-num">整體命中</th>
                  <th class="is-num">>= 60% 命中率</th>
                  <th class="is-num">Log-Loss</th>
                  <th class="is-num">系統分級</th>
                </tr>
              </thead>
              <tbody>${rows}</tbody>
            </table>
          </div>
        </section>`;
    };

    const recordsHtml = (tr.records || []).length
      ? tr.records
          .map((r) => {
            const stKey = r.status === "settled" ? r.outcome : "PENDING";
            const profTxt = r.profit !== null && r.profit !== undefined ? `${r.profit > 0 ? "+" : ""}${r.profit}` : "-";
            const profCls = r.profit > 0 ? "ev-pos" : r.profit < 0 ? "ev-neg" : "";
            const tierTag = r.tier === "S" ? `<span class="tag tag-amber">S 級</span>` : `<span class="tag">A 級</span>`;
            const leadTxt = r.lead_hours !== null && r.lead_hours !== undefined ? ` · 賽前 ${r.lead_hours}h 鎖定` : "";
            const clvTag =
              r.closing_odds && r.clv_pct !== null && r.clv_pct !== undefined
                ? `<br><span class="mono u-fs-12 ${r.clv_pct > 0 ? "ev-pos" : r.clv_pct < 0 ? "ev-neg" : "u-muted"}">收市 ${fmtOdds(r.closing_odds)} (CLV ${r.clv_pct > 0 ? "+" : ""}${Number(r.clv_pct).toFixed(1)}%)</span>`
                : "";
            return `<tr>
              <td><span class="mono u-wt-500">${esc(r.frontEndId)}</span><br><span class="mono u-meta-muted">${fmtKickOff(r.kickOffTime)}${leadTxt}</span></td>
              <td>${esc(r.home_ch)} vs ${esc(r.away_ch)}<br><span class="u-meta-muted">${esc(r.tournament)}</span></td>
              <td>${tierTag}</td>
              <td><span class="u-wt-500">${esc(r.selection)}</span><br><span class="mono u-meta-muted">鎖定 ${fmtOdds(r.odds)} · ${esc(r.market_ch)}</span>${clvTag}</td>
              <td class="is-num"><span class="u-wt-500">${r.ft_score ? esc(r.ft_score) : "未完場"}</span>${r.corners !== null && r.corners !== undefined ? `<br><span class="u-meta-muted">角球 ${r.corners}</span>` : ""}</td>
              <td class="is-num"><span class="outcome-tag o-${esc(stKey)}">${outcomeCh(r.outcome)}</span> <span class="${profCls} u-ml-8">${profTxt}</span></td>
            </tr>`;
          })
          .join("")
      : `<tr><td colspan="6" class="u-center-pad">暫未有鎖定紀錄，系統會喺下次同步時自動鎖定未開波推介。</td></tr>`;

    els.contentPane.innerHTML = `
      <div class="section-head">
        <div>
          <h2>實戰戰績與公開驗證</h2>
          <p>所有推介於開波前鎖定寫入 GitHub 公開帳本，完場後自動讀取官方比數及角球總數結算。</p>
        </div>
      </div>

      <section class="panel">
        <div class="audit-bar">
          <div class="audit-copy">
            <strong>不可竄改公開審計</strong>：每筆推介於開波前自動提交至 Git 公開歷史紀錄，絕無事後改寫。
          </div>
          <a class="audit-link" href="https://github.com/ting121500/football-ai-advisor/commits/main/docs/data/predictions_ledger.json" target="_blank" rel="noopener noreferrer">
            查閱 GitHub 鎖定歷史
          </a>
        </div>
        <div class="panel-head">
          <h3 class="panel-title">真實賽果累計表現（共追蹤 <span class="mono">${tr.total_tracked}</span> 場）</h3>
          <span class="panel-sub">已結算 ${tr.settled_count} · 待開獎 ${tr.pending_count}</span>
        </div>
        <div class="kpi-row">
          <div class="kpi-cell">
            <div class="kpi-label">實戰總命中率</div>
            <div class="kpi-value is-accent">${hitStr}</div>
          </div>
          <div class="kpi-cell">
            <div class="kpi-label">S 級狙擊命中率</div>
            <div class="kpi-value is-amber">${sHitStr}</div>
          </div>
          <div class="kpi-cell">
            <div class="kpi-label">模擬平注淨盈虧</div>
            <div class="kpi-value ${profitCls}">${profitSign}${tr.total_profit} 單位</div>
          </div>
          <div class="kpi-cell">
            <div class="kpi-label">實戰回報率 (ROI)</div>
            <div class="kpi-value ${profitCls}">${roiStr}</div>
          </div>
        </div>
        <div class="kpi-substrip">
          <span>平均收市盤對比 (CLV)：<strong class="mono ${clvCls}">${clvStr}</strong></span>
          <span>跑贏收市盤比例：<strong class="mono">${posClvStr}</strong></span>
          <span>勝 / 走 / 負：<strong class="mono">${tr.wins} / ${tr.pushes} / ${tr.losses}</strong></span>
          ${
            tr.weighted_roi_pct !== null && tr.weighted_roi_pct !== undefined
              ? `<span>分級注碼 ROI：<strong class="mono ${tr.weighted_roi_pct >= 0 ? "ev-pos" : "ev-neg"}">${tr.weighted_roi_pct > 0 ? "+" : ""}${tr.weighted_roi_pct}%</strong></span>`
              : ""
          }
          ${
            tr.high_roi_band && tr.high_roi_band.samples > 0
              ? `<span>黃金賠率帶 (>= 1.70)：<strong class="mono ${tr.high_roi_band.roi_pct >= 0 ? "ev-pos" : "ev-neg"}">${tr.high_roi_band.hit_rate}% 命中 · ${tr.high_roi_band.roi_pct > 0 ? "+" : ""}${tr.high_roi_band.roi_pct}% ROI (${tr.high_roi_band.samples}場)</strong></span>`
              : ""
          }
        </div>
        ${buildEquitySvg()}
        <div class="u-mt-16 u-meta-muted">近 10 場結算走勢（左舊右新）</div>
        <div class="form-row">${formStripHtml}</div>
      </section>

      <section class="panel">
        <div class="panel-head">
          <h3 class="panel-title">樣本外歷史驗證基準（<span class="mono">${(mInfo.validation_samples || 0).toLocaleString()}</span> 場未見賽事）</h3>
          <span class="tag">5-Fold 時間序列驗證</span>
        </div>
        <div class="kpi-row">
          <div class="kpi-cell">
            <div class="kpi-label">S 級樣本外命中率</div>
            <div class="kpi-value is-amber">${mInfo.s_tier_val_accuracy ?? "-"}%</div>
          </div>
          <div class="kpi-cell">
            <div class="kpi-label">高共識命中率</div>
            <div class="kpi-value is-accent">${mInfo.high_consensus_accuracy_1x2 ?? "-"}%</div>
          </div>
          <div class="kpi-cell">
            <div class="kpi-label">機率校準誤差 (ECE)</div>
            <div class="kpi-value">${mInfo.val_ece_1x2 ?? "-"}%</div>
          </div>
          <div class="kpi-cell">
            <div class="kpi-label">正 EV 平注 ROI</div>
            <div class="kpi-value is-accent">${mInfo.val_ev_roi > 0 ? "+" : ""}${mInfo.val_ev_roi ?? "-"}%</div>
          </div>
        </div>
      </section>

      ${backtestSectionHtml}

      ${buildCalibrationSection()}

      ${buildLeagueScorecard()}

      ${marketTableHtml}

      <section class="panel">
        <div class="panel-head">
          <h3 class="panel-title">最近鎖定心水與結算紀錄</h3>
          <span class="panel-sub">每 15 分鐘自動核對</span>
        </div>
        <div class="table-wrap">
          <table class="data-table">
            <thead>
              <tr>
                <th>編號 / 開波</th>
                <th>賽事</th>
                <th>級別</th>
                <th>鎖定推介</th>
                <th class="is-num">官方賽果</th>
                <th class="is-num">結果 / 盈虧</th>
              </tr>
            </thead>
            <tbody>${recordsHtml}</tbody>
          </table>
        </div>
      </section>
    `;
  } catch (err) {
    els.contentPane.innerHTML = renderStateBox(
      "載入實戰戰績失敗",
      err.message || "請稍後重試。",
      "重新載入",
      "errTrackerBtn"
    );
    document.getElementById("errTrackerBtn")?.addEventListener("click", showTracker);
  }
}

async function selectMatch(matchId, silent = false) {
  const isSilent = silent === true;
  state.activeView = "match";
  state.selectedMatchId = matchId;
  syncNavState("match");
  renderMatchList();
  if (!isSilent) {
    els.contentPane.innerHTML = renderStateBox("正在載入賽事分析", "正在整理 7 大盤口數據、模型機率同賠率走勢。");
  }

  try {
    let data;
    if (IS_LOCAL_API) {
      const res = await fetch(`/api/matches/${encodeURIComponent(matchId)}/analyze`);
      if (!res.ok) throw new Error("呢場賽事可能已完場或暫時無法讀取");
      data = await res.json();
    } else {
      if (!state.staticSnapshot) await fetchStaticSnapshot();
      data = state.staticSnapshot.analyses?.[matchId];
      if (!data) throw new Error("搵唔到呢場賽事分析，請按右上角更新數據。");
    }
    renderMatchAnalysis(data);
  } catch (err) {
    els.contentPane.innerHTML = renderStateBox(
      "分析載入失敗",
      err.message || "請稍後重試。",
      "返回今日精選",
      "errMatchBackBtn"
    );
    document.getElementById("errMatchBackBtn")?.addEventListener("click", showTopPicks);
  }
}

function renderMatchAnalysis(d) {
  const m = d.match;
  const s = d.summary;
  const p = d.probabilities;
  const bp = s.best_pick;
  const cons = d.consensus || {};
  const st = d.sniper_tier || {};
  const om = d.odds_movement || null;
  const isLiveNow = isStartedNow(m);
  const heroTierCls = st.tier === "S" ? "state-s" : st.tier === "NO_BET" ? "state-nobet" : "";

  const buildRows = (opts, bestObj, showMain = false) =>
    (opts || [])
      .map((o) => {
        const isBest =
          bestObj &&
          o.selection === bestObj.selection &&
          (o.line === undefined || o.line === bestObj.line);
        return `
          <tr class="${isBest ? "is-best" : ""}">
            <td>${esc(o.selection)} ${showMain && o.main ? '<span class="tag u-ml-8">主盤</span>' : ""}${isBest ? ' <span class="tag tag-seal u-ml-8">首選</span>' : ""}</td>
            <td class="is-num u-wt-500">${fmtOdds(o.odds)}</td>
            <td class="is-num">${fmtPct(o.prob)}</td>
            <td class="is-num">${fmtEv(o.ev)}</td>
          </tr>`;
      })
      .join("");

  const mkts = d.markets || {};
  const hadRows = buildRows(mkts.HAD?.options, mkts.HAD?.best, false);
  const hdcRows = buildRows(mkts.HDC?.options, mkts.HDC?.best, true);
  const hilRows = buildRows(mkts.HIL?.options, mkts.HIL?.best, true);
  const fhlRows = buildRows(mkts.FHL?.options, mkts.FHL?.best, true);
  const chlRows = buildRows(mkts.CHL?.options, mkts.CHL?.best, true);
  const fchRows = buildRows(mkts.FCH?.options, mkts.FCH?.best, true);
  const fhaRows = buildRows(mkts.FHA?.options, mkts.FHA?.best, false);

  const renderScoreCells = (items, isValue = false, labelKey = "score", valueTag = "") =>
    (items || [])
      .map(
        (c) => `
      <div class="score-cell ${isValue ? "is-value" : ""}">
        <div>
          <div class="score-main">${esc(c[labelKey])}</div>
          <div class="score-sub">${valueTag ? `${esc(valueTag)} · ` : ""}機率 <span class="mono">${fmtPct(c.prob)}</span></div>
        </div>
        <div class="u-right">
          <div class="mono u-wt-500">${c.odds ? fmtOdds(c.odds) : "-"}</div>
          <div class="u-fs-12">${c.ev !== null ? fmtEv(c.ev) : ""}</div>
        </div>
      </div>`
      )
      .join("");

  const renderOddsMoveCard = () => {
    if (!om || !om.had_changes || !Object.keys(om.had_changes).length) return "";
    const sides = [
      { k: "H", lbl: `主勝 (${m.homeTeam.name_ch})` },
      { k: "D", lbl: "和局" },
      { k: "A", lbl: `客勝 (${m.awayTeam.name_ch})` },
    ];
    const boxes = sides
      .map(({ k, lbl }) => {
        const ch = om.had_changes[k];
        if (!ch) return "";
        const dp = Number(ch.delta_prob_pct || 0);
        const cls = dp >= 1.5 ? "om-up" : dp <= -1.5 ? "om-dn" : "om-flat";
        const note = dp >= 3.0 ? "跌水 " : dp <= -3.5 ? "升水 " : "";
        return `<div class="om-cell">
          <div class="om-lbl">${esc(lbl)}</div>
          <div class="om-val">${fmtOdds(ch.open)} / ${fmtOdds(ch.now)}</div>
          <div class="om-delta ${cls}">${note}${dp > 0 ? "+" : ""}${dp.toFixed(1)}%</div>
        </div>`;
      })
      .join("");

    const summaryNote =
      (om.alerts || []).length
        ? `<div class="u-mt-8 u-meta-muted">共偵測到 ${om.alerts.length} 項水位異動，數值如上列三格（已同步 ${om.updates || 1} 次）。</div>`
        : `<div class="u-mt-8 u-meta-muted">初盤與現盤水位平穩，暫無明顯急跌水異動（已同步 ${om.updates || 1} 次）。</div>`;

    const statusTag = om.has_steam
      ? `<span class="tag tag-amber">資金跌水</span>`
      : om.has_drift
      ? `<span class="tag tag-danger">升水異動</span>`
      : `<span class="panel-sub">水位平穩</span>`;

    return `<section class="panel">
      <div class="panel-head">
        <h3 class="panel-title">臨場賠率異動（初盤 / 現盤）</h3>
        ${statusTag}
      </div>
      <div class="om-grid">${boxes}</div>
      ${summaryNote}
    </section>`;
  };

  const renderIntlOddsCard = () => {
    const io = d.intl_odds;
    if (!io) return "";
    const hadOpts = mkts.HAD?.options || [];
    const hkH = hadOpts.find((x) => x.code === "H")?.odds ?? "-";
    const hkD = hadOpts.find((x) => x.code === "D")?.odds ?? "-";
    const hkA = hadOpts.find((x) => x.code === "A")?.odds ?? "-";
    return `<section class="panel">
      <div class="panel-head">
        <h3 class="panel-title">跨盤口賠率對比（HKJC vs ${esc(io.provider || "國際莊家")}）</h3>
        ${io.over_under ? `<span class="tag mono">國際大細線 ${io.over_under}</span>` : ""}
      </div>
      <div class="om-grid">
        <div class="om-cell">
          <div class="om-lbl">主勝 (${esc(m.homeTeam.name_ch)})</div>
          <div class="om-val">${hkH} / ${io.H ?? "-"}</div>
          <div class="om-delta ${io.hkjc_edge_H >= 2 ? "om-up" : io.hkjc_edge_H <= -2 ? "om-dn" : "om-flat"}">國際隱含 ${io.prob_H ?? "-"}%</div>
        </div>
        <div class="om-cell">
          <div class="om-lbl">和局</div>
          <div class="om-val">${hkD} / ${io.D ?? "-"}</div>
          <div class="om-delta om-flat">國際隱含 ${io.prob_D ?? "-"}%</div>
        </div>
        <div class="om-cell">
          <div class="om-lbl">客勝 (${esc(m.awayTeam.name_ch)})</div>
          <div class="om-val">${hkA} / ${io.A ?? "-"}</div>
          <div class="om-delta ${io.hkjc_edge_A >= 2 ? "om-up" : io.hkjc_edge_A <= -2 ? "om-dn" : "om-flat"}">國際隱含 ${io.prob_A ?? "-"}%</div>
        </div>
      </div>
    </section>`;
  };

  const renderMatchContextCard = () => {
    const ctx = d.match_context;
    if (!ctx) return "";
    const wx = ctx.weather;
    const ref = ctx.referee;
    const inj = ctx.injuries;
    const ldr = ctx.leaders;
    const notes = ctx.notes || [];
    if (!wx && !ref && !inj && !ldr && !notes.length) return "";
    const fmtInj = (arr) =>
      arr && arr.length
        ? arr.map((x) => `${esc(x.name)} (${esc(x.status)})`).join(" · ")
        : "暫無官方傷停紀錄";
    const fmtLdr = (o) =>
      o && o.top_scorer ? `${esc(o.top_scorer)}${o.goals ? ` (${o.goals} 球)` : ""}` : "暫無資料";
    const refText = ref
      ? ref.has_history
        ? `${esc(ref.name)} · ${esc(ref.style)}（歷史 ${ref.matches} 場：場均 ${ref.avg_goals} 球 · ${ref.avg_cards} 牌 · 紅牌率 ${ref.red_rate}）`
        : `${esc(ref.name)}（歷史庫暫少於 10 場）`
      : null;
    const wxText = wx
      ? `${esc(wx.city)} · ${esc(wx.label)}（${wx.temp_c !== null && wx.temp_c !== undefined ? `${wx.temp_c}°C` : "N/A"} · 降雨 ${wx.precip_mm}mm/h · 風速 ${wx.wind_kmh !== null && wx.wind_kmh !== undefined ? `${wx.wind_kmh}km/h` : "N/A"}）`
      : null;
    return `<section class="panel">
      <div class="panel-head">
        <h3 class="panel-title">賽前實戰情報（傷停 · 球證 · 天氣）</h3>
        ${notes.length ? `<span class="tag tag-danger">${notes.length} 項影響修正</span>` : `<span class="panel-sub">已納入模型計算</span>`}
      </div>
      ${notes.length ? `<div class="u-mb-12">${notes.map((n) => `<p class="u-meta">· ${esc(n)}</p>`).join("")}</div>` : ""}
      <div class="teams-grid">
        ${
          wxText
            ? `<div class="team-col">
                <h4>開波實時天氣</h4>
                <p class="u-meta">${wxText}</p>
              </div>`
            : ""
        }
        ${
          refText
            ? `<div class="team-col">
                <h4>主球證執法檔案</h4>
                <p class="u-meta">${refText}</p>
              </div>`
            : ""
        }
        ${
          inj || ldr
            ? `<div class="team-col">
                <h4>主隊傷停與射手 (${esc(m.homeTeam.name_ch)})</h4>
                <p class="u-meta">頭號射手：${fmtLdr(ldr?.home)}</p>
                <p class="u-meta">官方傷停：${fmtInj(inj?.home)}</p>
              </div>
              <div class="team-col">
                <h4>客隊傷停與射手 (${esc(m.awayTeam.name_ch)})</h4>
                <p class="u-meta">頭號射手：${fmtLdr(ldr?.away)}</p>
                <p class="u-meta">官方傷停：${fmtInj(inj?.away)}</p>
              </div>`
            : ""
        }
      </div>
    </section>`;
  };

  const renderLineupsCard = () => {
    const lu = d.lineups;
    if (!lu || (!(lu.home || []).length && !(lu.away || []).length)) return "";
    return `<section class="panel">
      <div class="panel-head">
        <h3 class="panel-title">臨場正選陣容</h3>
        <span class="tag tag-accent">已公布</span>
      </div>
      <div class="teams-grid">
        <div class="team-col">
          <h4>主隊正選 (${esc(m.homeTeam.name_ch)})</h4>
          <p class="u-meta">${(lu.home || []).map((n) => esc(n)).join(" · ") || "暫未公布"}</p>
        </div>
        <div class="team-col">
          <h4>客隊正選 (${esc(m.awayTeam.name_ch)})</h4>
          <p class="u-meta">${(lu.away || []).map((n) => esc(n)).join(" · ") || "暫未公布"}</p>
        </div>
      </div>
    </section>`;
  };

  const renderNewsCard = () => {
    const ni = d.news_intel;
    if (!ni || !(ni.articles || []).length) return "";
    const sideLabel = (sd) => (sd === "H" ? m.homeTeam.name_ch : sd === "A" ? m.awayTeam.name_ch : "雙方相關");
    const tagCls = (t) =>
      t === "核心傷停" || t === "傷停警號" || t === "易帥動盪"
        ? "tag-danger"
        : t === "輪換風險"
        ? "tag-amber"
        : t === "主力復出"
        ? "tag-accent"
        : "";
    const rows = ni.articles
      .map(
        (a) => `<a class="news-item" href="${esc(a.url || "#")}" target="_blank" rel="noopener noreferrer">
          <div class="u-minw-0">
            <div class="news-title">${esc(cleanCopy(a.title))}</div>
            <div class="news-meta">${esc(sideLabel(a.team_side))} · ${esc(a.source)}${a.published ? ` · <span class="mono">${esc(a.published)}</span>` : ""}</div>
          </div>
          <span class="tag ${tagCls(a.tag)} u-shrink-0">${esc(a.tag)}</span>
        </a>`
      )
      .join("");
    const impactTxt = ni.impact_summary ? `<p class="u-meta u-mb-12">${esc(ni.impact_summary)}</p>` : "";
    return `<section class="panel">
      <div class="panel-head">
        <h3 class="panel-title">賽前新聞（72 小時）</h3>
        ${ni.has_risk ? `<span class="tag tag-danger">風險新聞</span>` : `<span class="panel-sub">已納入模型評估</span>`}
      </div>
      ${impactTxt}
      <div class="news-list">${rows}</div>
    </section>`;
  };

  const renderTeamBox = (t, sideLabel) => {
    const hasPublicStats = Boolean(t.rank || t.record || (t.recent_form && t.recent_form.length));
    const formHtml = (t.recent_form || []).length
      ? t.recent_form
          .map((f) => {
            const ch = f.res === "W" ? "勝" : f.res === "D" ? "和" : "負";
            return `<span class="form-chip f-${f.res}" title="${esc(f.date)} vs ${esc(f.opponent)} (${esc(f.score)})">${ch}</span>`;
          })
          .join("")
      : `<span class="u-meta-muted">此聯賽暫無公開近 5 場紀錄</span>`;

    if (!hasPublicStats) {
      return `
        <div class="team-col">
          <h4>${sideLabel}：${esc(t.name_ch)}<span class="team-en">${esc(t.name_en)}</span></h4>
          <div class="stat-line"><span>數據來源</span><span class="u-wt-500">盤口隱含實力推算</span></div>
          <div class="stat-line"><span>模型推算勝率</span><span class="u-wt-500">${t.implied_win_pct ?? "-"}%</span></div>
          <div class="stat-line"><span>預期今場入球</span><span class="u-wt-500">${t.implied_xg ?? "-"} 球</span></div>
          <p class="u-mt-8 u-meta-muted">此聯賽未收錄公開積分榜，建議以小注參考。</p>
        </div>
      `;
    }

    return `
      <div class="team-col">
        <h4>${sideLabel}：${esc(t.name_ch)}<span class="team-en">${esc(t.name_en)}</span></h4>
        <div class="stat-line"><span>聯賽排名</span><span>${t.rank ? `第 ${t.rank} 位 / ${t.total_teams}` : "盤口推算"}</span></div>
        <div class="stat-line"><span>今季戰績 / 積分</span><span>${t.record ? `${t.record} (${t.points}分)` : "盤口推算"}</span></div>
        <div class="stat-line"><span>場均入球 / 失球</span><span>${t.gf_pg !== null ? `${t.gf_pg} / ${t.ga_pg}` : `預期 ${t.implied_xg ?? "-"} 球`}</span></div>
        <div class="stat-line"><span>備戰休息日數</span><span>${t.rest_days ? `${t.rest_days} 日` : "未收錄"}</span></div>
        ${t.congestion_14d !== null && t.congestion_14d !== undefined ? `<div class="stat-line"><span>近 14 日賽程</span><span>${t.congestion_14d} 場</span></div>` : ""}
        ${t.tsr_pct !== null && t.tsr_pct !== undefined ? `<div class="stat-line"><span>近 5 場射門佔比 (TSR)</span><span>${t.tsr_pct}%</span></div>` : ""}
        ${t.avg_cards !== null && t.avg_cards !== undefined ? `<div class="stat-line"><span>場均紀律牌數</span><span>${t.avg_cards}</span></div>` : ""}
        ${t.tactical_style && t.tactical_style !== "未分類" && t.tactical_style !== "樣本不足" ? `<div class="stat-line"><span>戰術風格</span><span>${esc(t.tactical_style)}</span></div>` : ""}
        ${t.stakes ? `<div class="stat-line"><span>戰意評估</span><span>${esc(t.stakes.label)}</span></div>` : ""}
        ${t.avg_corners_for !== null && t.avg_corners_for !== undefined ? `<div class="stat-line"><span>場均開出角球</span><span>${t.avg_corners_for} 個</span></div>` : ""}
        ${t.elo ? `<div class="stat-line"><span>實力評分 (Elo)</span><span>${t.elo}</span></div>` : `<div class="stat-line"><span>模型推算勝率</span><span>${t.implied_win_pct ?? "-"}%</span></div>`}
        <div class="u-mt-12 u-meta-muted">近 5 場走勢（左舊右新）</div>
        <div class="form-row">${formHtml}</div>
      </div>
    `;
  };

  const renderGlassBoxCard = () => {
    const evList = d.evidence_checklist || [];
    const mbList = d.model_breakdown || [];
    if (!evList.length && !mbList.length) return "";
    const okCnt = evList.filter((x) => x.ok).length;
    const evHtml = evList
      .map(
        (x) => `
        <div class="evidence-item">
          <span class="ev-dot ${x.ok ? "is-ok" : "is-miss"}" aria-hidden="true"></span>
          <div>
            <div class="ev-label">${esc(x.label)}</div>
            <div class="ev-detail">${esc(x.detail || (x.ok ? "已核實" : "未覆蓋"))}</div>
          </div>
        </div>`
      )
      .join("");
    const mbRows = mbList
      .map(
        (mRow) => `<tr>
          <td><strong>${esc(mRow.name)}</strong></td>
          <td class="is-num">${mRow.H}%</td>
          <td class="is-num">${mRow.D}%</td>
          <td class="is-num">${mRow.A}%</td>
          <td class="is-num">${esc(mRow.vote)}</td>
          <td class="is-num">${mRow.agrees ? `<span class="tag tag-accent">一致</span>` : `<span class="tag tag-danger">分歧</span>`}</td>
        </tr>`
      )
      .join("");
    const mbHtml = mbList.length
      ? `<details class="model-details">
          <summary>
            <span>展開查看 ${mbList.length} 個子模型獨立預測明細</span>
            <span class="tag mono">${cons.agreement || mbList.length}/${cons.total || mbList.length} 共識</span>
          </summary>
          <div class="table-wrap">
            <table class="data-table">
              <thead>
                <tr>
                  <th>子模型</th>
                  <th class="is-num">主勝</th>
                  <th class="is-num">和局</th>
                  <th class="is-num">客勝</th>
                  <th class="is-num">獨立傾向</th>
                  <th class="is-num">共識</th>
                </tr>
              </thead>
              <tbody>${mbRows}</tbody>
            </table>
          </div>
        </details>`
      : "";
    return `
      <section class="panel">
        <div class="panel-head">
          <h3 class="panel-title">模型拆解與數據覆蓋</h3>
          <span class="panel-sub">已核實 ${okCnt}/${evList.length} 項</span>
        </div>
        ${evList.length ? `<div class="evidence-grid">${evHtml}</div>` : ""}
        ${mbHtml}
      </section>`;
  };

  const h2hHtml = (d.team_stats.h2h || []).length
    ? `<section class="panel">
        <div class="panel-head"><h3 class="panel-title">近期對賽往績</h3></div>
        <div class="table-wrap">
          <table class="data-table">
            <thead><tr><th>日期</th><th>主隊</th><th class="is-num">比數</th><th>客隊</th></tr></thead>
            <tbody>
              ${d.team_stats.h2h
                .map(
                  (x) =>
                    `<tr><td class="mono">${esc(x.date)}</td><td>${esc(x.home)}</td><td class="is-num"><strong>${x.fthg} - ${x.ftag}</strong></td><td>${esc(x.away)}</td></tr>`
                )
                .join("")}
            </tbody>
          </table>
        </div>
      </section>`
    : "";

  const kickerLabel =
    st.tier === "S"
      ? "S 級狙擊首選"
      : st.tier === "NO_BET"
      ? "未達精選門檻（僅供參考）"
      : "模型綜合首選";

  const detailLive = m?.id ? state.liveByMatchId.get(m.id) : null;
  const detailLiveScore = isLiveNow || detailLive?.state === "post" ? fmtLiveScore(m, true) : "";
  const renderDetailScoreboard = () => {
    if (!detailLive || detailLive.homeScore === null || detailLive.awayScore === null) return "";
    if (detailLive.state !== "in" && detailLive.state !== "post") return "";
    const cornLine =
      detailLive.homeCorner !== null && detailLive.awayCorner !== null
        ? ` · 角球 ${detailLive.homeCorner} - ${detailLive.awayCorner} (共 ${detailLive.corners})`
        : detailLive.corners !== null
          ? ` · 角球 ${detailLive.corners}`
          : "";
    const evListHtml = (detailLive.events || []).length
      ? `<div class="live-events">${detailLive.events
          .map((e) => {
            const sideCh = e.side === "H" ? m.homeTeam.name_ch : e.side === "A" ? m.awayTeam.name_ch : "";
            return `<span class="live-ev-item ${e.isRed ? "is-red" : ""}"><span class="mono">${esc(e.minute)}</span><span>${esc(sideCh)} ${esc(e.player)}${e.tag ? ` ${esc(e.tag)}` : ""}</span></span>`;
          })
          .join("")}</div>`
      : "";
    return `
      <section class="detail-scoreboard ${detailLive.state === "post" ? "is-post" : ""}" aria-label="即時比分">
        <div class="detail-sb-main">
          <div class="detail-sb-team is-home">${esc(m.homeTeam.name_ch)}</div>
          <div class="detail-sb-center">
            <div class="detail-sb-score">${detailLive.homeScore} : ${detailLive.awayScore}</div>
            <div class="detail-sb-clock">${esc(detailLive.clock || (detailLive.state === "post" ? "完場" : "進行中"))}${esc(cornLine)} · ${esc(detailLive.source)}</div>
          </div>
          <div class="detail-sb-team is-away">${esc(m.awayTeam.name_ch)}</div>
        </div>
        ${evListHtml}
      </section>
    `;
  };
  const suspSet = new Set(m.suspended_markets || []);
  const isMktSusp = (mk) => Boolean(m.odds_suspended || suspSet.has("ALL") || suspSet.has(mk));
  const mktSubHtml = (mk, bestObj) => {
    const parts = [];
    if (isMktSusp(mk)) parts.push(`<span class="tag tag-amber">暫時封盤 · 最後開盤價</span>`);
    else if (bestObj) parts.push(`<span class="panel-sub">${esc(bestObj.selection)}</span>`);
    return parts.join("");
  };

  els.contentPane.innerHTML = `
    <button class="btn-back-mobile" id="btnBackMobile" type="button">
      <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
        <path d="M15 18l-6-6 6-6" />
      </svg>
      <span>返回球賽列表</span>
    </button>

    <div class="detail-head">
      <div>
        <div class="detail-meta-row">
          <span class="mono u-wt-500">${esc(m.frontEndId)}</span>
          <span>·</span>
          <span>${esc(m.tournament.name_ch)}</span>
          <span>·</span>
          <span class="mono">${fmtKickOff(m.kickOffTime)}</span>
          ${isLiveNow ? `<span class="quiet-flag is-pos"><span class="status-dot" aria-hidden="true"></span>進行中${detailLiveScore ? ` ${esc(detailLiveScore)}` : ""}</span>` : ""}
          ${m.odds_suspended ? `<span class="quiet-flag is-amber">暫時封盤</span>` : ""}
        </div>
        <h2 class="detail-title">${esc(m.homeTeam.name_ch)} <span class="u-muted u-wt-400">vs</span> ${esc(m.awayTeam.name_ch)}</h2>
        <div class="detail-sub">${esc(m.homeTeam.name_en)} vs ${esc(m.awayTeam.name_en)}</div>
      </div>
      <div class="detail-badges">
        ${tierTagHtml(st)}
        <span class="quiet-flag ${cons.stable ? "is-pos" : "is-danger"}">${esc(cleanCopy(cons.label || "模型共識"))}</span>
        <span class="u-meta-muted">${esc(cleanCopy(d.data_coverage.badge))}</span>
      </div>
    </div>

    ${renderDetailScoreboard()}

    ${
      m.odds_suspended
        ? `<div class="nobet-alert" role="status"><strong>馬會暫時封盤：</strong>以下保留最後一次開盤賠率與模型分析供參考，重開盤後系統會自動更新實盤。</div>`
        : ""
    }

    ${
      st.tier === "NO_BET"
        ? `<div class="nobet-alert" role="alert"><strong>紀律提示（建議觀望）：</strong>${esc(cleanCopy(st.reason || "今場變數較大，建議跳過唔買，保留本金。"))}</div>`
        : ""
    }

    <section class="verdict-board ${heroTierCls}" aria-label="核心推介">
      <div class="verdict-top">
        <div>
          <div class="verdict-kicker">${kickerLabel} · ${bp ? esc(bp.market_ch) : "綜合分析"}</div>
          <div class="verdict-selection">${bp ? esc(bp.selection) : "暫無合適盤口"}</div>
          <div class="verdict-tags">
            <span class="mono">${esc(s.confidence_label)} · 信心 ${s.confidence_pct}%</span>
            ${bp ? `<span class="mono">校準勝率 <strong>${fmtPct(bp.prob)}</strong> · EV ${fmtEv(bp.ev)}</span>` : ""}
            ${s.suggested_units > 0 && st.tier !== "NO_BET" ? `<span class="tag tag-seal mono">1/5 Kelly ${Number(s.suggested_units).toFixed(1)}u (${fmtStakeHkd(s.suggested_units)})</span>` : ""}
          </div>
        </div>
        ${
          bp
            ? `<div class="verdict-odds-panel">
                <div>
                  <div class="verdict-odds-label">現時賠率</div>
                  <div class="verdict-fair">合理賠率 ${fmtOdds(bp.fair_odds)}</div>
                </div>
                <div class="verdict-odds-value">${fmtOdds(bp.odds)}</div>
              </div>`
            : ""
        }
      </div>

      ${
        s.safe_pick || s.value_pick
          ? `<div class="alt-grid">
              ${
                s.safe_pick
                  ? `<div class="alt-item">
                      <div>
                        <div class="alt-label">穩陣之選（${esc(s.safe_pick.market_ch)}）</div>
                        <div class="alt-val">${esc(s.safe_pick.selection)}</div>
                      </div>
                      <div class="alt-meta">${fmtOdds(s.safe_pick.odds)} · ${fmtPct(s.safe_pick.prob)}</div>
                    </div>`
                  : ""
              }
              ${
                s.value_pick
                  ? `<div class="alt-item">
                      <div>
                        <div class="alt-label">高值搏之選（${esc(s.value_pick.market_ch)}）</div>
                        <div class="alt-val">${esc(s.value_pick.selection)}</div>
                      </div>
                      <div class="alt-meta">${fmtOdds(s.value_pick.odds)} · ${fmtEv(s.value_pick.ev)}</div>
                    </div>`
                  : ""
              }
            </div>`
          : ""
      }

      ${(() => {
        const af = d.all_factor_verdict;
        if (!af || !(af.factors || []).length) return "";
        const dotCls = { positive: "is-pos", risk: "is-risk", neutral: "is-neu", missing: "is-miss" };
        const scoreCls = af.composite_score >= 72 ? "tag-seal" : af.risk_count >= 2 ? "tag-danger" : "";
        const cells = af.factors
          .map(
            (f) => `
            <div class="af-cell ${f.status === "risk" ? "is-risk" : ""}">
              <span class="af-dot ${dotCls[f.status] || "is-miss"}" aria-hidden="true"></span>
              <div>
                <div class="af-cell-lbl">${esc(f.label)}</div>
                <div class="af-cell-note">${esc(f.note)}</div>
              </div>
            </div>`
          )
          .join("");
        return `
          <div class="af-box" aria-label="全因素拍板評分">
            <div class="af-head">
              <div class="af-title">全因素拍板 <span class="u-meta-muted u-ml-8">已核對 ${af.available_count}/${af.factors.length} 項 · ${esc(af.action_label)}</span></div>
              <div class="u-row-8">
                <span class="tag ${scoreCls} mono">綜合 ${af.composite_score}/100</span>
                <span class="u-meta-muted mono">${af.positive_count} 利好 · ${af.risk_count} 風險</span>
              </div>
            </div>
            <div class="af-summary">${esc(af.one_line_summary)}</div>
            <div class="af-grid">${cells}</div>
          </div>`;
      })()}

      ${(() => {
        const hasOmCard = Boolean(om && om.had_changes && Object.keys(om.had_changes).length);
        const dedupedReasons = (s.reasons || []).filter((r) => {
          if (!hasOmCard) return true;
          const clean = cleanCopy(r);
          return !/^明顯升水：|^急跌水：/.test(clean);
        });
        return `<ul class="reasons-list">${dedupedReasons.map((r) => `<li>${esc(cleanCopy(r))}</li>`).join("")}</ul>`;
      })()}
    </section>

    ${renderOddsMoveCard()}
    ${renderIntlOddsCard()}
    ${renderMatchContextCard()}
    ${renderLineupsCard()}
    ${renderNewsCard()}
    ${renderGlassBoxCard()}

    <section class="panel">
      <div class="panel-head">
        <h3 class="panel-title">全場機率與預期指標</h3>
        <span class="panel-sub">預期比數 ${p.expected_home_goals} : ${p.expected_away_goals}${p.expected_ht_goals !== undefined ? ` · 半場 ${p.expected_ht_goals} 球 / ${p.expected_ht_corners ?? "-"} 角` : ""}</span>
      </div>
      <div class="prob-bar" aria-label="主和客機率分佈">
        <div class="pb-h" style="width:${p.home_win}%">${p.home_win >= 14 ? `主 ${fmtPct(p.home_win)}` : ""}</div>
        <div class="pb-d" style="width:${p.draw}%">${p.draw >= 14 ? `和 ${fmtPct(p.draw)}` : ""}</div>
        <div class="pb-a" style="width:${p.away_win}%">${p.away_win >= 14 ? `客 ${fmtPct(p.away_win)}` : ""}</div>
      </div>
      <div class="prob-legend">
        <span class="prob-legend-item"><span class="prob-swatch pb-h" aria-hidden="true"></span>主勝 <span class="mono">${fmtPct(p.home_win)}</span></span>
        <span class="prob-legend-item"><span class="prob-swatch pb-d" aria-hidden="true"></span>和局 <span class="mono">${fmtPct(p.draw)}</span></span>
        <span class="prob-legend-item"><span class="prob-swatch pb-a" aria-hidden="true"></span>客勝 <span class="mono">${fmtPct(p.away_win)}</span></span>
      </div>
      <div class="kpi-row">
        <div class="kpi-cell"><div class="kpi-label">預期總入球</div><div class="kpi-value">${p.expected_total_goals}</div></div>
        <div class="kpi-cell"><div class="kpi-label">預期總角球</div><div class="kpi-value is-amber">${p.expected_corners}</div></div>
        <div class="kpi-cell"><div class="kpi-label">入球大 2.5</div><div class="kpi-value is-accent">${fmtPct(p.over_25)}</div></div>
        <div class="kpi-cell"><div class="kpi-label">兩隊都有入球</div><div class="kpi-value">${fmtPct(p.btts_yes)}</div></div>
      </div>
      <div class="ht-triplet">
        <div class="ht-cell"><span class="u-muted">半場主勝</span><span class="mono u-wt-500">${fmtPct(p.ht_home)}</span></div>
        <div class="ht-cell"><span class="u-muted">半場和局</span><span class="mono u-wt-500">${fmtPct(p.ht_draw)}</span></div>
        <div class="ht-cell"><span class="u-muted">半場客勝</span><span class="mono u-wt-500">${fmtPct(p.ht_away)}</span></div>
      </div>
    </section>

    <div class="markets-grid">
      ${hadRows ? `<section class="panel"><div class="panel-head"><h3 class="panel-title">主客和 (HAD)</h3>${mktSubHtml("HAD", mkts.HAD?.best)}</div><div class="table-wrap"><table class="data-table"><thead><tr><th>選項</th><th class="is-num">賠率</th><th class="is-num">勝率</th><th class="is-num">EV</th></tr></thead><tbody>${hadRows}</tbody></table></div></section>` : `<div class="empty-market-note"><span>主客和 (HAD)</span><span>暫未開盤</span></div>`}

      ${hdcRows ? `<section class="panel"><div class="panel-head"><h3 class="panel-title">讓球盤 (HDC)</h3>${mktSubHtml("HDC", mkts.HDC?.best)}</div><div class="table-wrap"><table class="data-table"><thead><tr><th>讓球選項</th><th class="is-num">賠率</th><th class="is-num">贏盤率</th><th class="is-num">EV</th></tr></thead><tbody>${hdcRows}</tbody></table></div></section>` : `<div class="empty-market-note"><span>讓球盤 (HDC)</span><span>暫未開盤</span></div>`}

      ${hilRows ? `<section class="panel"><div class="panel-head"><h3 class="panel-title">入球大細 (HIL)</h3>${mktSubHtml("HIL", mkts.HIL?.best)}</div><div class="table-wrap"><table class="data-table"><thead><tr><th>球數線</th><th class="is-num">賠率</th><th class="is-num">命中率</th><th class="is-num">EV</th></tr></thead><tbody>${hilRows}</tbody></table></div></section>` : `<div class="empty-market-note"><span>入球大細 (HIL)</span><span>暫未開盤</span></div>`}

      ${fhlRows ? `<section class="panel"><div class="panel-head"><h3 class="panel-title">半場入球大細 (FHL)</h3>${mktSubHtml("FHL", mkts.FHL?.best)}</div><div class="table-wrap"><table class="data-table"><thead><tr><th>半場球數線</th><th class="is-num">賠率</th><th class="is-num">命中率</th><th class="is-num">EV</th></tr></thead><tbody>${fhlRows}</tbody></table></div></section>` : `<div class="empty-market-note"><span>半場入球大細 (FHL)</span><span>暫未開盤</span></div>`}

      ${chlRows ? `<section class="panel"><div class="panel-head"><h3 class="panel-title">角球大細 (CHL)</h3>${mktSubHtml("CHL", mkts.CHL?.best)}</div><div class="table-wrap"><table class="data-table"><thead><tr><th>角球線</th><th class="is-num">賠率</th><th class="is-num">命中率</th><th class="is-num">EV</th></tr></thead><tbody>${chlRows}</tbody></table></div></section>` : `<div class="empty-market-note"><span>角球大細 (CHL)</span><span>暫未開盤</span></div>`}

      ${fchRows ? `<section class="panel"><div class="panel-head"><h3 class="panel-title">半場角球大細 (FCH)</h3>${mktSubHtml("FCH", mkts.FCH?.best)}</div><div class="table-wrap"><table class="data-table"><thead><tr><th>半場角球線</th><th class="is-num">賠率</th><th class="is-num">命中率</th><th class="is-num">EV</th></tr></thead><tbody>${fchRows}</tbody></table></div></section>` : `<div class="empty-market-note"><span>半場角球大細 (FCH)</span><span>暫未開盤</span></div>`}

      ${fhaRows ? `<section class="panel"><div class="panel-head"><h3 class="panel-title">半場主客和 (FHA)</h3>${mktSubHtml("FHA", mkts.FHA?.best)}</div><div class="table-wrap"><table class="data-table"><thead><tr><th>半場選項</th><th class="is-num">賠率</th><th class="is-num">勝率</th><th class="is-num">EV</th></tr></thead><tbody>${fhaRows}</tbody></table></div></section>` : `<div class="empty-market-note"><span>半場主客和 (FHA)</span><span>暫未開盤</span></div>`}
    </div>

    <section class="panel">
      <div class="panel-head"><h3 class="panel-title">兩隊實戰數據對比</h3></div>
      <div class="teams-grid">
        ${renderTeamBox(d.team_stats.home, "主隊")}
        ${renderTeamBox(d.team_stats.away, "客隊")}
      </div>
    </section>

    ${h2hHtml}
  `;

  document.getElementById("btnBackMobile")?.addEventListener("click", () => {
    state.activeView = "matches";
    syncNavState("matches");
  });
}

// Event Listeners
els.searchInput.addEventListener("input", (e) => {
  state.searchQuery = e.target.value;
  renderMatchList();
});

els.btnTheme?.addEventListener("click", () => {
  const cur = document.documentElement.getAttribute("data-theme") || "dark";
  applyTheme(cur === "dark" ? "light" : "dark");
});

els.btnRefresh.addEventListener("click", async () => {
  await Promise.all([fetchMatches(true), fetchLiveScoreboard(true)]);
  if (state.activeView === "match" && state.selectedMatchId) {
    await selectMatch(state.selectedMatchId);
  } else if (state.activeView === "live_scores") {
    await showLiveScores(true);
  } else if (state.activeView === "parlays") {
    await showParlays();
  } else if (state.activeView === "tracker") {
    await showTracker();
  } else if (state.activeView === "top_picks") {
    await showTopPicks();
  }
});

els.btnTopPicks?.addEventListener("click", showTopPicks);
els.btnLiveScores?.addEventListener("click", showLiveScores);
els.btnParlays?.addEventListener("click", showParlays);
els.btnTracker?.addEventListener("click", showTracker);

if (els.mobileNav) {
  els.mobileNav.querySelectorAll(".mnav-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const tab = btn.dataset.tab;
      if (tab === "matches") {
        state.activeView = "matches";
        syncNavState("matches");
      } else if (tab === "top_picks") {
        showTopPicks();
      } else if (tab === "live_scores") {
        showLiveScores();
      } else if (tab === "parlays") {
        showParlays();
      } else if (tab === "tracker") {
        showTracker();
      }
    });
  });
}

let _autoReloadBusy = false;

async function refreshActiveViewSilent() {
  const savedWinY = window.scrollY;
  const savedPaneY = els.contentPane ? els.contentPane.scrollTop : 0;
  if (state.activeView === "top_picks") await showTopPicks(true);
  else if (state.activeView === "live_scores") await showLiveScores(true);
  else if (state.activeView === "parlays") await showParlays(true);
  else if (state.activeView === "tracker") await showTracker(true);
  else if (state.activeView === "match" && state.selectedMatchId) {
    if (IS_LOCAL_API || state.staticSnapshot?.analyses?.[state.selectedMatchId]) {
      await selectMatch(state.selectedMatchId, true);
    } else {
      await showTopPicks(true);
    }
  }
  requestAnimationFrame(() => {
    window.scrollTo(0, savedWinY);
    if (els.contentPane) els.contentPane.scrollTop = savedPaneY;
  });
}

async function applyFreshSnapshotInPlace(fresh) {
  state.staticSnapshot = fresh;
  state.matches = fresh.matches || [];
  state.leagues = fresh.leagues || [];
  state.modelInfo = fresh.model || {};
  state.snapshotFetchedAt = Number(fresh.fetched_at || 0);
  state.lastLoadedMs = Date.now();
  state.lifecycleSig = computeLifecycleSig(state.matches);
  rebuildLiveMatchIndex();

  updateStatusBanner();
  renderLeaguePills();
  renderMatchList();
  await refreshActiveViewSilent();
}

async function checkForFreshSnapshot(forceCheck = false) {
  if (_autoReloadBusy || document.hidden) return;
  const nowMs = Date.now();
  const fastMode = hasLiveOrUpcomingSoon(state.matches, nowMs);
  const minGap = forceCheck ? 6 * 1000 : (fastMode ? 14 * 1000 : 28 * 1000);
  if (nowMs - state.lastCheckMs < minGap) return;
  state.lastCheckMs = nowMs;
  _autoReloadBusy = true;

  try {
    if (IS_LOCAL_API) {
      await fetchMatches(false);
      await refreshActiveViewSilent();
      return;
    }

    const prevTs = Number(state.snapshotFetchedAt || 0);
    let needSnapshotFetch = false;

    // 1. Poll tiny ~90-byte version.json first (15s during live/kickoff/suspended, 30s quiet)
    const vRes = await fetch(`./data/version.json?t=${Date.now()}`, { cache: "no-store" });
    if (vRes.ok) {
      const ver = await vRes.json();
      state.hasLiveOrSoon = Boolean(ver.has_live_or_soon);
      // Auto self-upgrade open tabs when a newer JS/CSS bundle is deployed
      if (APP_BUILD_HASH && ver.app_hash && ver.app_hash !== APP_BUILD_HASH) {
        let guarded = "";
        try { guarded = sessionStorage.getItem(RELOAD_GUARD_KEY) || ""; } catch {}
        if (guarded !== ver.app_hash) {
          try { sessionStorage.setItem(RELOAD_GUARD_KEY, ver.app_hash); } catch {}
          window.location.reload();
          return;
        }
      }
      const nextTs = Number(ver.fetched_at || 0);
      if (nextTs > 0 && nextTs !== prevTs) {
        needSnapshotFetch = true;
      } else if (!state.matches.length && nextTs > 0) {
        needSnapshotFetch = true;
      }
    } else {
      // Fallback if version.json is temporarily unavailable
      needSnapshotFetch = true;
    }

    if (needSnapshotFetch) {
      const sRes = await fetch(`./data/snapshot.json?t=${Date.now()}`, { cache: "no-store" });
      if (!sRes.ok) return;
      const fresh = await sRes.json();
      const nextTs = Number(fresh.fetched_at || 0);
      if (nextTs !== prevTs || !state.matches.length) {
        await applyFreshSnapshotInPlace(fresh);
      }
    }
  } catch {
    // Keep current snapshot intact on transient network hiccup
  } finally {
    _autoReloadBusy = false;
  }
}

document.addEventListener("visibilitychange", () => {
  if (!document.hidden) {
    updateStatusBanner();
    checkForFreshSnapshot(true);
  }
});

window.addEventListener("focus", () => {
  updateStatusBanner();
  checkForFreshSnapshot(true);
});

window.addEventListener("pageshow", (ev) => {
  if (ev.persisted) {
    updateStatusBanner();
    checkForFreshSnapshot(true);
  }
});

window.addEventListener("online", () => {
  checkForFreshSnapshot(true);
});

// 15-second heartbeat: instant kickoff-boundary UI flip + 20s ESPN real-time scores + adaptive version.json polling
setInterval(async () => {
  const nowMs = Date.now();
  updateStatusBanner();
  if (state.matches.length) {
    const nextSig = computeLifecycleSig(state.matches, nowMs);
    const lifecycleChanged = Boolean(state.lifecycleSig && nextSig !== state.lifecycleSig);
    state.lifecycleSig = nextSig;
    renderLeaguePills();
    renderMatchList();
    if (lifecycleChanged) {
      await fetchLiveScoreboard(true);
      renderMatchList();
      await refreshActiveViewSilent();
      checkForFreshSnapshot(true);
      return;
    }
  }
  if (!document.hidden && (state.activeView === "live_scores" || hasLiveOrUpcomingSoon(state.matches, nowMs))) {
    const liveChanged = await fetchLiveScoreboard(false);
    if (liveChanged) {
      renderMatchList();
      if (state.activeView === "live_scores" || state.activeView === "match") {
        await refreshActiveViewSilent();
      }
    }
  }
  checkForFreshSnapshot(false);
}, 15 * 1000);

// Boot
(async function init() {
  initTheme();
  await fetchMatches(false);
  state.lifecycleSig = computeLifecycleSig(state.matches);
  await showTopPicks();
  state.lastCheckMs = Date.now();
  // Hydrate real-time ESPN live scores in background right after first paint
  fetchLiveScoreboard(false).then((changed) => {
    if (changed) {
      renderMatchList();
      if (state.activeView === "live_scores" || state.activeView === "match") {
        refreshActiveViewSilent();
      }
    }
  });
})();
