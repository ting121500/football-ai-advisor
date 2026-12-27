const IS_LOCAL_API =
  window.location.hostname === "127.0.0.1" ||
  window.location.hostname === "localhost";

const MAX_LIVE_MS = 120 * 60 * 1000;
const ENDED_STATUS_TOKENS = [
  "CLOSE", "COMPLET", "RESULT", "FINAL", "END", "SETTL",
  "CANCEL", "POSTPON", "ABANDON", "VOID", "PAYOUT",
];

const THEME_STORAGE_KEY = "advisor_theme";

const state = {
  matches: [],
  leagues: [],
  selectedLeague: "ALL",
  searchQuery: "",
  selectedMatchId: null,
  activeView: "top_picks",
  picksTab: "mode_c", // "mode_c" | "high_win"
  topPicks: [],
  staticSnapshot: null,
  lastLoadedMs: 0,
  snapshotFetchedAt: 0,
  liveScoreCheckedAt: 0,
  liveScores: {},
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
  const next = theme === "light" ? "light" : "dark";
  document.documentElement.setAttribute("data-theme", next);
  try {
    localStorage.setItem(THEME_STORAGE_KEY, next);
  } catch {
    // Ignore storage errors in private browsing
  }
  if (els.btnTheme) {
    els.btnTheme.setAttribute("aria-pressed", String(next === "light"));
    els.btnTheme.setAttribute("aria-label", next === "light" ? "切換深色模式" : "切換淺色模式");
  }
  if (els.metaThemeColor) {
    els.metaThemeColor.setAttribute("content", next === "light" ? "#f6f6f4" : "#121314");
  }
}

function initTheme() {
  let saved = "dark";
  try {
    const raw = localStorage.getItem(THEME_STORAGE_KEY);
    if (raw === "light" || raw === "dark") saved = raw;
  } catch {
    saved = "dark";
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
  if (koMs !== null && nowMs - koMs > MAX_LIVE_MS) return true;
  return false;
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
  const desktopTabs = [els.btnTopPicks, els.btnParlays, els.btnTracker].filter(Boolean);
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

function fmtEv(ev) {
  if (ev === null || ev === undefined) return "-";
  const sign = ev > 0 ? "+" : "";
  const cls = ev >= 2.0 ? "ev-pos" : ev >= -2.5 ? "ev-mid" : "ev-neg";
  return `<span class="${cls}">${sign}${ev.toFixed(1)}%</span>`;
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

function fmtHktClock(tsSec) {
  if (!tsSec) return "";
  const d = new Date(tsSec * 1000);
  const hh = String(d.getHours()).padStart(2, "0");
  const mm = String(d.getMinutes()).padStart(2, "0");
  return `${hh}:${mm}`;
}

function updateStatusBanner() {
  const updTime = fmtHktTime(state.snapshotFetchedAt);
  const liveClock = fmtHktClock(state.liveScoreCheckedAt);
  if (updTime && liveClock) {
    els.statusLine.textContent = `v7 · 盤口 ${updTime} · 比數 ${liveClock}`;
  } else {
    els.statusLine.textContent = updTime ? `v7 · 更新：${updTime}` : "v7";
  }
}

function _normTeamKey(name) {
  return String(name || "")
    .toLowerCase()
    .replace(/[^a-z0-9\s]/g, " ")
    .replace(/\b(fc|cf|sc|ac|afc|club|de|cd|ud|fk|sk|bk|if)\b/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

function _teamNameMatches(hkjcEn, espnNames) {
  const a = _normTeamKey(hkjcEn);
  if (!a) return false;
  const aToks = a.split(" ").filter((t) => t.length >= 3);
  for (const raw of espnNames) {
    const b = _normTeamKey(raw);
    if (!b) continue;
    if (a === b || a.includes(b) || b.includes(a)) return true;
    if (aToks.length && aToks.every((t) => b.includes(t))) return true;
  }
  return false;
}

function getLiveScoreForMatch(m) {
  const live = state.liveScores[m.id];
  if (live) return live;
  const rr = m.runningResult;
  if (rr && rr.homeScore !== null && rr.homeScore !== undefined && rr.awayScore !== null && rr.awayScore !== undefined) {
    return {
      homeScore: rr.homeScore,
      awayScore: rr.awayScore,
      clock: isStartedNow(m) ? "進行中" : "",
      state: isStartedNow(m) ? "in" : "pre",
      source: "HKJC",
    };
  }
  return null;
}

async function refreshLiveScoresFromESPN() {
  const nowMs = Date.now();
  // Query ESPN scoreboards for active/soon-to-kickoff leagues (from 30m before kickoff to 4h after)
  const slugSet = new Set();
  const candidates = [];
  for (const m of state.matches) {
    if (!m.espn_slug) continue;
    const koMs = parseKickOffMs(m);
    if (koMs && koMs <= nowMs + 30 * 60 * 1000 && nowMs - koMs <= 4 * 3600 * 1000) {
      slugSet.add(m.espn_slug);
      candidates.push(m);
    }
  }
  if (!slugSet.size) {
    state.liveScoreCheckedAt = Date.now() / 1000;
    return 0;
  }

  let matched = 0;
  const fetches = Array.from(slugSet).map(async (slug) => {
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), 5500);
    try {
      const r = await fetch(
        `https://site.api.espn.com/apis/site/v2/sports/soccer/${encodeURIComponent(slug)}/scoreboard?_t=${Date.now()}`,
        { cache: "no-store", signal: ctrl.signal }
      );
      if (!r.ok) return [];
      const j = await r.json();
      return (j.events || []).map((ev) => ({ slug, ev }));
    } catch {
      return [];
    } finally {
      clearTimeout(timer);
    }
  });

  const results = await Promise.allSettled(fetches);
  const eventsBySlug = new Map();
  for (const res of results) {
    if (res.status !== "fulfilled") continue;
    for (const item of res.value) {
      if (!eventsBySlug.has(item.slug)) eventsBySlug.set(item.slug, []);
      eventsBySlug.get(item.slug).push(item.ev);
    }
  }

  for (const m of candidates) {
    const evs = eventsBySlug.get(m.espn_slug) || [];
    for (const ev of evs) {
      const comp = (ev.competitions || [])[0];
      const comps = (comp && comp.competitors) || [];
      const hComp = comps.find((c) => c.homeAway === "home");
      const aComp = comps.find((c) => c.homeAway === "away");
      if (!hComp || !aComp) continue;
      const hNames = [hComp.team?.displayName, hComp.team?.shortDisplayName, hComp.team?.name].filter(Boolean);
      const aNames = [aComp.team?.displayName, aComp.team?.shortDisplayName, aComp.team?.name].filter(Boolean);
      if (_teamNameMatches(m.homeTeam?.name_en, hNames) && _teamNameMatches(m.awayTeam?.name_en, aNames)) {
        const stObj = (comp.status || ev.status || {});
        const stType = stObj.type || {};
        const stState = stType.state || "pre"; // "pre" | "in" | "post"
        if (stState === "in" || stState === "post") {
          const shortDetail = String(stType.shortDetail || stObj.displayClock || "").trim();
          let clockLbl = shortDetail;
          if (stState === "post") clockLbl = "完場";
          else if (/^HT$/i.test(shortDetail)) clockLbl = "半場";
          state.liveScores[m.id] = {
            homeScore: hComp.score ?? "0",
            awayScore: aComp.score ?? "0",
            clock: clockLbl || "進行中",
            state: stState,
            source: "ESPN",
          };
          matched += 1;
        }
        break;
      }
    }
  }

  state.liveScoreCheckedAt = Date.now() / 1000;
  return matched;
}

async function fetchStaticSnapshot() {
  const res = await fetch(`./data/snapshot.json?t=${Date.now()}`, { cache: "no-store" });
  if (!res.ok) throw new Error("無法讀取雲端數據快照");
  state.staticSnapshot = await res.json();
  return state.staticSnapshot;
}

async function fetchMatches(refresh = false) {
  const prevFetchedAt = state.snapshotFetchedAt || 0;
  els.btnRefresh.disabled = true;
  els.btnRefresh.textContent = "更新中";
  let feedbackText = "";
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

    if (!IS_LOCAL_API) {
      await refreshLiveScoresFromESPN();
    }

    if (refresh) {
      if (state.snapshotFetchedAt > prevFetchedAt && prevFetchedAt > 0) {
        feedbackText = "盤口已更新";
      } else {
        feedbackText = "比數已刷新";
      }
    }

    updateStatusBanner();
    renderLeaguePills();
    renderMatchList();
  } catch (err) {
    els.statusLine.textContent = "v7 · 連線失敗";
    els.matchList.innerHTML = renderStateBox(
      "無法讀取即時賽事",
      err.message || "請檢查網絡連線後再試。",
      "重新嘗試",
      "retryMatchesBtn"
    );
    document.getElementById("retryMatchesBtn")?.addEventListener("click", () => fetchMatches(true));
  } finally {
    els.btnRefresh.disabled = false;
    if (feedbackText) {
      els.btnRefresh.textContent = feedbackText;
      setTimeout(() => {
        if (!els.btnRefresh.disabled) {
          els.btnRefresh.textContent = IS_LOCAL_API ? "更新賠率" : "更新數據";
        }
      }, 2200);
    } else {
      els.btnRefresh.textContent = IS_LOCAL_API ? "更新賠率" : "更新數據";
    }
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
      const liveScore = getLiveScoreForMatch(m);
      const isLive = isStartedNow(m, nowMs) || (liveScore && liveScore.state === "in");
      const isFinishedLive = liveScore && liveScore.state === "post";
      const stateCls = isLive
        ? "state-live"
        : m.tier === "S"
        ? "state-s"
        : m.tier === "NO_BET"
        ? "state-nobet"
        : "";
      const liveTag = isFinishedLive
        ? `<span class="tag mono">完場 ${esc(liveScore.homeScore)}-${esc(liveScore.awayScore)}</span>`
        : liveScore && liveScore.state === "in"
        ? `<span class="live-score-pill"><span class="status-dot" aria-hidden="true"></span>${esc(liveScore.homeScore)}-${esc(liveScore.awayScore)} · ${esc(liveScore.clock)}</span>`
        : isLive
        ? `<span class="tag tag-accent"><span class="status-dot" aria-hidden="true"></span>進行中</span>`
        : "";
      const sTag = m.tier === "S" ? `<span class="tag tag-amber">S 級</span>` : "";
      const steamTag = m.odds_movement?.has_steam ? `<span class="tag tag-amber">跌水</span>` : "";
      const newsTag = m.has_news_risk ? `<span class="tag tag-danger">新聞警號</span>` : "";
      const oddsHtml = had
        ? `
          <div class="mc-odds">
            <div class="odd-cell"><span>主</span><span>${had.H ?? "-"}</span></div>
            <div class="odd-cell"><span>和</span><span>${had.D ?? "-"}</span></div>
            <div class="odd-cell"><span>客</span><span>${had.A ?? "-"}</span></div>
          </div>`
        : `<div class="mc-odds"><div class="odd-cell" style="grid-column:span 3"><span>多玩法盤口</span><span>查看分析</span></div></div>`;

      return `
        <button class="match-card ${stateCls} ${isSelected ? "is-selected" : ""}" data-id="${esc(m.id)}" type="button" aria-pressed="${isSelected}">
          <div class="mc-head">
            <div class="mc-head-left">
              <span class="mc-code">${esc(m.frontEndId)}</span>
              <span class="mc-league">${esc(m.tournament.name_ch)}</span>
            </div>
            <div class="mc-head-right">
              ${sTag}${steamTag}${newsTag}${liveTag}
              <span class="mono">${fmtKickOff(m.kickOffTime)}</span>
            </div>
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

async function showTopPicks() {
  state.activeView = "top_picks";
  state.selectedMatchId = null;
  syncNavState("top_picks");
  renderMatchList();
  els.contentPane.innerHTML = renderStateBox("正在掃描未開波球賽", "系統正在整理今日精選推介。");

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
    const freshPicks = (data.picks || []).filter((p) => !isStartedNow(p, nowMs)).slice(0, 8);
    const freshHighWin = (data.high_win_picks || []).filter((p) => !isStartedNow(p, nowMs)).slice(0, 10);
    state.topPicks = freshPicks;

    const upcomingCount = getActiveMatches().filter((m) => !isStartedNow(m, nowMs)).length;
    const activeList = state.picksTab === "high_win" ? freshHighWin : freshPicks;

    const renderPickCards = (list) =>
      list
        .map((p) => {
          const tierCls = p.sniper_tier?.tier === "S" ? "state-s" : "";
          const steamAlert = cleanCopy(p.odds_movement?.alerts?.[0]?.text || "");
          return `
          <button class="pick-card ${tierCls}" data-id="${esc(p.match_id)}" type="button">
            <div class="pick-meta">
              <span><strong class="mono">${esc(p.frontEndId)}</strong> · ${esc(p.tournament.name_ch)}</span>
              <span class="mono">${fmtKickOff(p.kickOffTime)}</span>
            </div>
            <div style="display:flex;gap:6px;flex-wrap:wrap;align-items:center">
              ${state.picksTab === "high_win" ? `<span class="tag tag-accent">高勝率 >= 65%</span>` : tierTagHtml(p.sniper_tier)}
              ${p.all_factor && p.all_factor.score !== null && p.all_factor.score !== undefined ? `<span class="tag mono">綜合 ${p.all_factor.score} 分</span>` : ""}
              ${p.sniper_tier?.news_risk ? `<span class="tag tag-danger">新聞警號</span>` : ""}
              ${p.odds_movement?.has_steam ? `<span class="tag tag-amber">急跌水</span>` : ""}
              ${p.odds_movement?.has_drift ? `<span class="tag tag-danger">升水異動</span>` : ""}
            </div>
            <div class="pick-match">${esc(p.homeTeam.name_ch)} vs ${esc(p.awayTeam.name_ch)}</div>
            <div class="pick-verdict">
              <div>
                <div class="pick-market">${esc(p.best_pick.market_ch)}首選</div>
                <div class="pick-selection">${esc(p.best_pick.selection)}</div>
              </div>
              <div class="pick-odds-col">
                <div class="pick-odds">${p.best_pick.odds}</div>
                <div class="pick-prob">校準勝率 ${p.best_pick.prob}%</div>
              </div>
            </div>
            <div class="pick-foot">
              <span class="num">${esc(p.confidence_label)} · EV ${p.best_pick.ev > 0 ? "+" : ""}${p.best_pick.ev}%</span>
              <span class="tag ${p.consensus?.stable ? "tag-accent" : "tag-danger"}">${esc(cleanCopy(p.consensus?.label || p.data_badge))}</span>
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
        : renderStateBox(
            "今日暫無達標精選（寧缺勿濫）",
            `已掃描 ${upcomingCount} 場未開波賽事，但未有場次同時通過校準勝率（>= 56%）與正值搏率門檻。你可以切換睇「高勝率參考 (>= 65%)」或保留本金。`,
            freshHighWin.length ? `睇高勝率參考 (${freshHighWin.length} 場)` : "查看全部球賽",
            freshHighWin.length ? "switchHighWinBtn" : "gotoMatchesBtn"
          );

    els.contentPane.innerHTML = `
      <div class="section-head">
        <div>
          <h2>今日精選高信心重心（<span class="num">${upcomingCount}</span> 場未開波）</h2>
        </div>
        <div class="desktop-nav" style="display:flex" role="tablist" aria-label="精選模式切換">
          <button class="nav-tab ${state.picksTab === "mode_c" ? "is-active" : ""}" id="tabModeC" type="button" role="tab" aria-selected="${state.picksTab === "mode_c"}">正值搏精選 (${freshPicks.length})</button>
          <button class="nav-tab ${state.picksTab === "high_win" ? "is-active" : ""}" id="tabHighWin" type="button" role="tab" aria-selected="${state.picksTab === "high_win"}">高勝率參考 >= 65% (${freshHighWin.length})</button>
        </div>
      </div>
      ${activeList.length ? `<div class="picks-grid">${renderPickCards(activeList)}</div>` : emptyBlock}
    `;

    document.getElementById("tabModeC")?.addEventListener("click", () => {
      state.picksTab = "mode_c";
      showTopPicks();
    });
    document.getElementById("tabHighWin")?.addEventListener("click", () => {
      state.picksTab = "high_win";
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

async function showParlays() {
  state.activeView = "parlays";
  state.selectedMatchId = null;
  syncNavState("parlays");
  renderMatchList();
  els.contentPane.innerHTML = renderStateBox("正在整理智能過關組合", "正在從未開波高共識場次篩選獨立關次。");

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
                <div style="display:flex;gap:8px;align-items:center">
                  <span class="tag tag-amber">${esc(cleanCopy(t.badge))}</span>
                  <span class="tag mono">${t.leg_count} 串 1</span>
                </div>
                <h3 class="parlay-title">${esc(cleanCopy(t.title))}</h3>
                <p style="font-size:13px;color:var(--text-secondary);margin-top:4px">${esc(cleanCopy(t.subtitle))}</p>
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
                      <span class="mono" style="color:var(--text-muted);margin-right:8px">第 ${i + 1} 關 · ${esc(lg.frontEndId)}</span>
                      ${esc(lg.match_title)}
                      <span class="tag" style="margin-left:8px">${esc(lg.tournament)}</span>
                    </div>
                    <div class="leg-sub">
                      開波 <span class="mono">${fmtKickOff(lg.kickOffTime)}</span> · ${esc(cleanCopy(lg.consensus))} · ${esc(cleanCopy(lg.reason))}
                    </div>
                  </div>
                  <div class="leg-pick">
                    <div class="leg-sel">${esc(lg.market_ch)}：${esc(lg.selection)}</div>
                    <div class="leg-meta">賠率 ${lg.odds} · 勝率 ${lg.prob}% · ${fmtEv(lg.ev)}</div>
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

async function showTracker() {
  state.activeView = "tracker";
  state.selectedMatchId = null;
  syncNavState("tracker");
  renderMatchList();
  els.contentPane.innerHTML = renderStateBox("正在讀取實戰戰績帳本", "正在核對已鎖定推介與官方賽果紀錄。");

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

    const mkNames = { HAD: "主客和 (HAD)", HDC: "讓球盤 (HDC)", HIL: "入球大細 2.5 (HIL)", CHL: "角球大細 (CHL)" };
    const btRowsHtml = btMarkets
      ? ["HAD", "HDC", "HIL", "CHL"]
          .map((mk) => {
            const r = btMarkets[mk];
            if (!r) return "";
            const b60 = (r.selectivity_curve || []).find((x) => x.min_prob_pct === 60);
            const b60Txt = b60 && b60.samples > 0 ? `${b60.hit_rate}% (${b60.samples}場)` : "樣本不足";
            const eceTxt = r.cal_ece !== null && r.cal_ece !== undefined ? `${r.cal_ece}%` : "-";
            const statusTag = r.allow_in_top_picks
              ? `<span class="tag tag-accent">獲准推介</span>`
              : `<span class="tag">僅供參考</span>`;
            const note = r.has_odds ? "" : `<br><span style="font-size:11px;color:var(--text-muted)">無歷史賠率，只計校準</span>`;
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
              ? `<div class="kpi-row" style="margin-bottom:16px">
                  <div class="kpi-cell">
                    <div class="kpi-label">ML v7 Log-Loss</div>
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
                    <div class="kpi-label">對比樣本數</div>
                    <div class="kpi-value">${(mktBase.samples || 0).toLocaleString()}</div>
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
      : `<span style="font-size:13px;color:var(--text-secondary)">已鎖定嘅開波前推介會喺完場後自動核對官方賽果並更新。</span>`;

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
      if (pts.length < 2) {
        return `<div class="chart-caption"><span>累積平注盈虧曲線將於結算滿 2 場後自動繪製（現有 ${pts.length} 場已結算）。</span></div>`;
      }
      const W = 560, H = 150, padL = 38, padR = 16, padT = 14, padB = 24;
      const vals = [0, ...pts.map((p) => Number(p.cum_profit || 0))];
      const minV = Math.min(-1, ...vals);
      const maxV = Math.max(1, ...vals);
      const span = Math.max(maxV - minV, 0.5);
      const xOf = (i) => padL + (i / (vals.length - 1)) * (W - padL - padR);
      const yOf = (v) => padT + ((maxV - v) / span) * (H - padT - padB);
      const y0 = yOf(0);
      const poly = vals.map((v, i) => `${xOf(i).toFixed(1)},${yOf(v).toFixed(1)}`).join(" ");
      const lastV = vals[vals.length - 1];
      const strokeCol = lastV >= 0 ? "var(--accent)" : "var(--danger)";
      return `
        <div class="chart-wrap">
          <svg class="chart-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="累積平注盈虧曲線圖">
            <line x1="${padL}" y1="${y0.toFixed(1)}" x2="${W - padR}" y2="${y0.toFixed(1)}" stroke="var(--border-strong)" stroke-dasharray="4 4" stroke-width="1" />
            <text x="${padL - 6}" y="${(y0 + 4).toFixed(1)}" text-anchor="end" fill="var(--text-muted)" font-size="10" font-family="IBM Plex Mono, monospace">0</text>
            <text x="${padL - 6}" y="${padT + 4}" text-anchor="end" fill="var(--text-muted)" font-size="10" font-family="IBM Plex Mono, monospace">${maxV > 0 ? "+" : ""}${maxV.toFixed(1)}</text>
            <text x="${padL - 6}" y="${H - padB + 4}" text-anchor="end" fill="var(--text-muted)" font-size="10" font-family="IBM Plex Mono, monospace">${minV.toFixed(1)}</text>
            <polyline fill="none" stroke="${strokeCol}" stroke-width="2.2" points="${poly}" />
            <circle cx="${xOf(vals.length - 1).toFixed(1)}" cy="${yOf(lastV).toFixed(1)}" r="3.5" fill="${strokeCol}" />
          </svg>
          <div class="chart-caption">
            <span>累積平注盈虧走勢（每場固定 1 單位，共 ${pts.length} 場結算）</span>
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
      const W = 560, H = 200, padL = 44, padR = 24, padT = 16, padB = 30;
      const lo = 45, hi = 85;
      const xOf = (v) => padL + ((Math.max(lo, Math.min(hi, v)) - lo) / (hi - lo)) * (W - padL - padR);
      const yOf = (v) => padT + ((hi - Math.max(lo, Math.min(hi, v))) / (hi - lo)) * (H - padT - padB);
      const gridTicks = [50, 60, 70, 80];
      const gridSvg = gridTicks
        .map(
          (t) => `
          <line x1="${padL}" y1="${yOf(t).toFixed(1)}" x2="${W - padR}" y2="${yOf(t).toFixed(1)}" stroke="var(--border)" stroke-width="1" />
          <text x="${padL - 6}" y="${(yOf(t) + 3.5).toFixed(1)}" text-anchor="end" fill="var(--text-muted)" font-size="10" font-family="IBM Plex Mono, monospace">${t}%</text>
          <text x="${xOf(t).toFixed(1)}" y="${H - 8}" text-anchor="middle" fill="var(--text-muted)" font-size="10" font-family="IBM Plex Mono, monospace">${t}%</text>`
        )
        .join("");
      const poly = bins.map((b) => `${xOf(b.avg_pred).toFixed(1)},${yOf(b.hit_rate).toFixed(1)}`).join(" ");
      const dots = bins
        .map(
          (b) => `
          <circle cx="${xOf(b.avg_pred).toFixed(1)}" cy="${yOf(b.hit_rate).toFixed(1)}" r="4.5" fill="var(--accent)" stroke="var(--bg)" stroke-width="1.5" />
          <text x="${xOf(b.avg_pred).toFixed(1)}" y="${(yOf(b.hit_rate) - 9).toFixed(1)}" text-anchor="middle" fill="var(--text)" font-size="10" font-family="IBM Plex Mono, monospace">${b.hit_rate}%</text>`
        )
        .join("");
      const rowsHtml = bins
        .map(
          (b) => `<tr>
            <td class="mono">${esc(b.bucket)}</td>
            <td class="is-num">${b.avg_pred}%</td>
            <td class="is-num"><strong>${b.hit_rate}%</strong></td>
            <td class="is-num">${(b.samples || 0).toLocaleString()}</td>
          </tr>`
        )
        .join("");
      return `
        <section class="panel">
          <div class="panel-head">
            <h3 class="panel-title">機率校準驗證曲線（Reliability Diagram）</h3>
            <span class="tag tag-accent mono">ECE ${mInfo.val_ece_1x2 ?? "-"}%</span>
          </div>
          <div class="chart-wrap" style="margin-top:0;margin-bottom:14px">
            <svg class="chart-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="模型預測機率與實際命中率校準曲線">
              ${gridSvg}
              <line x1="${xOf(lo).toFixed(1)}" y1="${yOf(lo).toFixed(1)}" x2="${xOf(hi).toFixed(1)}" y2="${yOf(hi).toFixed(1)}" stroke="var(--text-muted)" stroke-dasharray="5 4" stroke-width="1.2" />
              <polyline fill="none" stroke="var(--accent)" stroke-width="2" points="${poly}" />
              ${dots}
            </svg>
            <div class="chart-caption">
              <span>橫軸：模型預測勝率 · 縱軸：樣本外實際命中率（虛線為完美校準對角線）</span>
              <span>越貼近虛線代表勝率數字越誠實可信</span>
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
              ? `<strong>${v.high_conf_hit_rate}%</strong> <span style="font-size:11px;color:var(--text-muted)">(${v.high_conf_samples}場)</span>`
              : "-";
          return `<tr>
            <td><strong>${esc(lgNameMap[code] || code)}</strong> <span class="mono" style="font-size:11px;color:var(--text-muted)">${esc(code)}</span></td>
            <td class="is-num">${(v.samples || 0).toLocaleString()}</td>
            <td class="is-num">${v.accuracy}%</td>
            <td class="is-num">${hcTxt}</td>
            <td class="is-num">${v.log_loss}</td>
            <td class="is-num">${badge}</td>
          </tr>`;
        })
        .join("");
      return `
        <section class="panel">
          <div class="panel-head">
            <h3 class="panel-title">28 聯賽實測可預測性成績表（樣本外）</h3>
            <span class="tag">Tier C 自動封鎖 S 級</span>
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
                ? `<br><span class="mono ${r.clv_pct > 0 ? "ev-pos" : r.clv_pct < 0 ? "ev-neg" : ""}" style="font-size:11px">收市 ${r.closing_odds} (CLV ${r.clv_pct > 0 ? "+" : ""}${r.clv_pct}%)</span>`
                : "";
            return `<tr>
              <td><span class="mono" style="font-weight:600">${esc(r.frontEndId)}</span><br><span class="mono" style="font-size:11px;color:var(--text-muted)">${fmtKickOff(r.kickOffTime)}${leadTxt}</span></td>
              <td>${esc(r.home_ch)} vs ${esc(r.away_ch)}<br><span style="font-size:12px;color:var(--text-muted)">${esc(r.tournament)}</span></td>
              <td>${tierTag}</td>
              <td><strong>${esc(r.selection)}</strong><br><span class="mono" style="font-size:12px;color:var(--text-secondary)">鎖定 ${r.odds} · ${esc(r.market_ch)}</span>${clvTag}</td>
              <td class="is-num"><strong>${r.ft_score ? esc(r.ft_score) : "未完場"}</strong>${r.corners !== null && r.corners !== undefined ? `<br><span style="font-size:12px;color:var(--text-muted)">角球 ${r.corners}</span>` : ""}</td>
              <td class="is-num"><span class="outcome-tag o-${esc(stKey)}">${outcomeCh(r.outcome)}</span> <span class="${profCls}" style="margin-left:6px">${profTxt}</span></td>
            </tr>`;
          })
          .join("")
      : `<tr><td colspan="6" style="text-align:center;color:var(--text-muted);padding:20px">暫未有鎖定紀錄，系統會喺下次同步時自動鎖定未開波推介。</td></tr>`;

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
          <span class="tag mono">已結算 ${tr.settled_count} · 待開獎 ${tr.pending_count}</span>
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
          <div class="kpi-cell">
            <div class="kpi-label">平均 CLV (收市對比)</div>
            <div class="kpi-value ${clvCls}">${clvStr}</div>
          </div>
          <div class="kpi-cell">
            <div class="kpi-label">跑贏收市盤比例</div>
            <div class="kpi-value">${posClvStr}</div>
          </div>
        </div>
        ${buildEquitySvg()}
        <div style="margin-top:16px;font-size:12px;color:var(--text-muted)">近 10 場結算走勢（左舊右新）</div>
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

async function selectMatch(matchId) {
  state.activeView = "match";
  state.selectedMatchId = matchId;
  syncNavState("match");
  renderMatchList();
  els.contentPane.innerHTML = renderStateBox("正在載入賽事分析", "正在整理 7 大盤口數據、模型機率同賠率走勢。");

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
  const liveScore = getLiveScoreForMatch(m);
  const isLiveNow = isStartedNow(m) || (liveScore && liveScore.state === "in");
  const detailLiveBadge =
    liveScore && liveScore.state === "post"
      ? `<span class="tag mono">完場比數 ${esc(liveScore.homeScore)} : ${esc(liveScore.awayScore)}</span>`
      : liveScore && liveScore.state === "in"
      ? `<span class="live-score-pill"><span class="status-dot" aria-hidden="true"></span>即時 ${esc(liveScore.homeScore)} : ${esc(liveScore.awayScore)} · ${esc(liveScore.clock)}</span>`
      : isLiveNow
      ? `<span class="tag tag-accent"><span class="status-dot" aria-hidden="true"></span>進行中</span>`
      : "";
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
            <td>${esc(o.selection)} ${showMain && o.main ? '<span class="tag" style="margin-left:6px">主盤</span>' : ""}${isBest ? ' <span class="tag tag-accent">首選</span>' : ""}</td>
            <td class="is-num"><strong>${o.odds}</strong></td>
            <td class="is-num">${o.prob}%</td>
            <td class="is-num">${fmtEv(o.ev)}</td>
          </tr>`;
      })
      .join("");

  const hadRows = buildRows(d.markets.HAD.options, d.markets.HAD.best, false);
  const hdcRows = buildRows(d.markets.HDC.options, d.markets.HDC.best, true);
  const hilRows = buildRows(d.markets.HIL.options, d.markets.HIL.best, true);
  const chlRows = buildRows(d.markets.CHL.options, d.markets.CHL.best, true);
  const fhaRows = buildRows(d.markets.FHA.options, d.markets.FHA.best, false);

  const renderScoreCells = (items, isValue = false, labelKey = "score", valueTag = "") =>
    (items || [])
      .map(
        (c) => `
      <div class="score-cell ${isValue ? "is-value" : ""}">
        <div>
          <div class="score-main">${esc(c[labelKey])}</div>
          <div class="score-sub">${valueTag ? `${esc(valueTag)} · ` : ""}機率 <span class="mono">${c.prob}%</span></div>
        </div>
        <div style="text-align:right">
          <div class="mono" style="font-size:15px;font-weight:600">${c.odds ? c.odds : "-"}</div>
          <div style="font-size:12px">${c.ev !== null ? fmtEv(c.ev) : ""}</div>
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
          <div class="om-val">${ch.open} / ${ch.now}</div>
          <div class="om-delta ${cls}">${note}${dp > 0 ? "+" : ""}${dp.toFixed(1)}%</div>
        </div>`;
      })
      .join("");

    const alertsHtml = (om.alerts || []).length
      ? `<div style="display:flex;flex-direction:column;gap:4px">${om.alerts
          .map(
            (a) =>
              `<div style="font-size:13px;color:${a.type === "steam" ? "var(--amber)" : "var(--danger)"}">${esc(cleanCopy(a.text))}</div>`
          )
          .join("")}</div>`
      : `<div style="font-size:13px;color:var(--text-secondary)">初盤與現盤水位平穩，暫無明顯急跌水異動（已更新 ${om.updates || 1} 次）。</div>`;

    const statusTag = om.has_steam
      ? `<span class="tag tag-amber">資金跌水</span>`
      : om.has_drift
      ? `<span class="tag tag-danger">升水異動</span>`
      : `<span class="tag">水位平穩</span>`;

    return `<section class="panel">
      <div class="panel-head">
        <h3 class="panel-title">臨場賠率異動（初盤 / 現盤）</h3>
        ${statusTag}
      </div>
      <div class="om-grid">${boxes}</div>
      ${alertsHtml}
    </section>`;
  };

  const renderIntlOddsCard = () => {
    const io = d.intl_odds;
    if (!io) return "";
    const hadOpts = d.markets.HAD?.options || [];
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
          <p style="font-size:13px;color:var(--text-secondary)">${(lu.home || []).map((n) => esc(n)).join(" · ") || "暫未公布"}</p>
        </div>
        <div class="team-col">
          <h4>客隊正選 (${esc(m.awayTeam.name_ch)})</h4>
          <p style="font-size:13px;color:var(--text-secondary)">${(lu.away || []).map((n) => esc(n)).join(" · ") || "暫未公布"}</p>
        </div>
      </div>
    </section>`;
  };

  const renderNewsCard = () => {
    const ni = d.news_intel;
    if (!ni || !(ni.articles || []).length) return "";
    const sideLabel = (sd) => (sd === "H" ? m.homeTeam.name_ch : sd === "A" ? m.awayTeam.name_ch : "雙方相關");
    const tagCls = (t) =>
      t === "傷停警號" || t === "易帥動盪"
        ? "tag-danger"
        : t === "輪換風險"
        ? "tag-amber"
        : t === "主力復出"
        ? "tag-accent"
        : "";
    const rows = ni.articles
      .map(
        (a) => `<a class="news-item" href="${esc(a.url || "#")}" target="_blank" rel="noopener noreferrer">
          <div style="min-width:0">
            <div class="news-title">${esc(cleanCopy(a.title))}</div>
            <div class="news-meta">${esc(sideLabel(a.team_side))} · ${esc(a.source)}${a.published ? ` · <span class="mono">${esc(a.published)}</span>` : ""}</div>
          </div>
          <span class="tag ${tagCls(a.tag)}" style="flex-shrink:0">${esc(a.tag)}</span>
        </a>`
      )
      .join("");
    return `<section class="panel">
      <div class="panel-head">
        <h3 class="panel-title">賽前新聞情報（過去 72 小時）</h3>
        ${ni.has_risk ? `<span class="tag tag-danger">偵測到風險新聞</span>` : `<span class="tag">一般參考</span>`}
      </div>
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
      : `<span style="font-size:12px;color:var(--text-muted)">此聯賽暫無公開近 5 場紀錄</span>`;

    if (!hasPublicStats) {
      return `
        <div class="team-col">
          <h4>${sideLabel}：${esc(t.name_ch)}<span class="team-en">${esc(t.name_en)}</span></h4>
          <div class="stat-line"><span>數據來源</span><strong>盤口隱含實力推算</strong></div>
          <div class="stat-line"><span>模型推算勝率</span><strong>${t.implied_win_pct ?? "-"}%</strong></div>
          <div class="stat-line"><span>預期今場入球</span><strong>${t.implied_xg ?? "-"} 球</strong></div>
          <p style="margin-top:8px;font-size:12px;color:var(--text-muted)">此聯賽未收錄公開積分榜，建議以小注參考。</p>
        </div>
      `;
    }

    return `
      <div class="team-col">
        <h4>${sideLabel}：${esc(t.name_ch)}<span class="team-en">${esc(t.name_en)}</span></h4>
        <div class="stat-line"><span>聯賽排名</span><strong>${t.rank ? `第 ${t.rank} 位 / ${t.total_teams}` : "盤口推算"}</strong></div>
        <div class="stat-line"><span>今季戰績 / 積分</span><strong>${t.record ? `${t.record} (${t.points}分)` : "盤口推算"}</strong></div>
        <div class="stat-line"><span>場均入球 / 失球</span><strong>${t.gf_pg !== null ? `${t.gf_pg} / ${t.ga_pg}` : `預期 ${t.implied_xg ?? "-"} 球`}</strong></div>
        <div class="stat-line"><span>備戰休息日數</span><strong>${t.rest_days ? `${t.rest_days} 日` : "未收錄"}</strong></div>
        ${t.congestion_14d !== null && t.congestion_14d !== undefined ? `<div class="stat-line"><span>近 14 日賽程</span><strong>${t.congestion_14d} 場</strong></div>` : ""}
        ${t.tsr_pct !== null && t.tsr_pct !== undefined ? `<div class="stat-line"><span>近 5 場射門佔比 (TSR)</span><strong>${t.tsr_pct}%</strong></div>` : ""}
        ${t.avg_cards !== null && t.avg_cards !== undefined ? `<div class="stat-line"><span>場均紀律牌數</span><strong>${t.avg_cards}</strong></div>` : ""}
        ${t.stakes ? `<div class="stat-line"><span>戰意評估</span><strong>${esc(t.stakes.label)}</strong></div>` : ""}
        ${t.avg_corners_for !== null && t.avg_corners_for !== undefined ? `<div class="stat-line"><span>場均開出角球</span><strong>${t.avg_corners_for} 個</strong></div>` : ""}
        ${t.elo ? `<div class="stat-line"><span>實力評分 (Elo)</span><strong>${t.elo}</strong></div>` : `<div class="stat-line"><span>模型推算勝率</span><strong>${t.implied_win_pct ?? "-"}%</strong></div>`}
        <div style="margin-top:12px;font-size:12px;color:var(--text-muted)">近 5 場走勢（左舊右新）</div>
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
          <h3 class="panel-title">數據來源覆蓋與白盒模型拆解</h3>
          <span class="tag ${okCnt >= 4 ? "tag-accent" : ""} mono">數據完整度 ${okCnt}/${evList.length}</span>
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
          <span class="tag mono">${esc(m.frontEndId)}</span>
          <span class="tag">${esc(m.tournament.name_ch)}</span>
          <span class="tag mono">${fmtKickOff(m.kickOffTime)}</span>
          ${detailLiveBadge}
        </div>
        <h2 class="detail-title">${esc(m.homeTeam.name_ch)} <span style="color:var(--text-muted);font-weight:400">vs</span> ${esc(m.awayTeam.name_ch)}</h2>
        <div class="detail-sub">${esc(m.homeTeam.name_en)} vs ${esc(m.awayTeam.name_en)}</div>
      </div>
      <div class="detail-badges">
        ${tierTagHtml(st)}
        <span class="tag ${cons.stable ? "tag-accent" : "tag-danger"}">${esc(cleanCopy(cons.label || "模型共識"))}</span>
        <span class="tag">${esc(cleanCopy(d.data_coverage.badge))}${d.data_coverage.regime ? ` · ${esc(d.data_coverage.regime)}` : ""}</span>
      </div>
    </div>

    ${
      st.tier === "NO_BET"
        ? `<div class="nobet-alert" role="alert"><strong>紀律提示（建議觀望 / 跳過）：</strong>${esc(cleanCopy(st.reason || "今場變數較大，建議跳過唔買，保留本金。"))}</div>`
        : ""
    }

    <section class="verdict-board ${heroTierCls}" aria-label="核心推介">
      <div class="verdict-top">
        <div>
          <div class="verdict-kicker">${kickerLabel} · ${bp ? esc(bp.market_ch) : "綜合分析"}</div>
          <div class="verdict-selection">${bp ? esc(bp.selection) : "暫無合適盤口"}</div>
          <div class="verdict-tags">
            <span class="tag mono">${esc(s.confidence_label)} · 信心 ${s.confidence_pct}%</span>
            ${bp ? `<span class="tag tag-accent mono">勝率 ${bp.prob}% · EV ${bp.ev > 0 ? "+" : ""}${bp.ev}%</span>` : ""}
          </div>
        </div>
        ${
          bp
            ? `<div class="verdict-odds-panel">
                <div>
                  <div class="verdict-odds-label">現時賠率</div>
                  <div class="verdict-fair">合理賠率 ${bp.fair_odds}</div>
                </div>
                <div class="verdict-odds-value">${bp.odds}</div>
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
                      <div class="alt-meta">${s.safe_pick.odds} · ${s.safe_pick.prob}%</div>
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
                      <div class="alt-meta">${s.value_pick.odds} · ${fmtEv(s.value_pick.ev)}</div>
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
        const scoreCls = af.composite_score >= 72 ? "tag-accent" : af.risk_count >= 2 ? "tag-danger" : "";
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
          <div class="af-box" aria-label="全因素綜合拍板評分">
            <div class="af-head">
              <div class="af-title">全因素綜合拍板（已核對 ${af.available_count}/8 維度） · ${esc(af.action_label)}</div>
              <div style="display:flex;gap:6px;flex-wrap:wrap">
                <span class="tag ${scoreCls} mono">綜合 ${af.composite_score} / 100</span>
                <span class="tag mono">${af.positive_count} 利好 · ${af.risk_count} 風險</span>
              </div>
            </div>
            <div class="af-summary">${esc(af.one_line_summary)}</div>
            <div class="af-grid">${cells}</div>
          </div>`;
      })()}

      <ul class="reasons-list">
        ${(s.reasons || []).map((r) => `<li>${esc(cleanCopy(r))}</li>`).join("")}
      </ul>
    </section>

    ${renderOddsMoveCard()}
    ${renderIntlOddsCard()}
    ${renderLineupsCard()}
    ${renderNewsCard()}
    ${renderGlassBoxCard()}

    <section class="panel">
      <div class="panel-head">
        <h3 class="panel-title">全場賽果機率與核心指標</h3>
        <span class="panel-sub">預期比數 ${p.expected_home_goals} : ${p.expected_away_goals}</span>
      </div>
      <div class="prob-bar" aria-label="主和客機率分佈">
        <div class="pb-h" style="width:${p.home_win}%">主 ${p.home_win}%</div>
        <div class="pb-d" style="width:${p.draw}%">和 ${p.draw}%</div>
        <div class="pb-a" style="width:${p.away_win}%">客 ${p.away_win}%</div>
      </div>
      <div class="kpi-row">
        <div class="kpi-cell"><div class="kpi-label">預期總入球</div><div class="kpi-value">${p.expected_total_goals}</div></div>
        <div class="kpi-cell"><div class="kpi-label">預期總角球</div><div class="kpi-value is-amber">${p.expected_corners}</div></div>
        <div class="kpi-cell"><div class="kpi-label">入球大 2.5</div><div class="kpi-value is-accent">${p.over_25}%</div></div>
        <div class="kpi-cell"><div class="kpi-label">兩隊都有入球</div><div class="kpi-value">${p.btts_yes}%</div></div>
        <div class="kpi-cell"><div class="kpi-label">半場主 / 和 / 客</div><div class="kpi-value" style="font-size:14px">${p.ht_home}% / ${p.ht_draw}% / ${p.ht_away}%</div></div>
      </div>
    </section>

    <div class="markets-grid">
      <section class="panel">
        <div class="panel-head"><h3 class="panel-title">主客和 (HAD)</h3>${d.markets.HAD.best ? `<span class="tag tag-accent">${esc(d.markets.HAD.best.selection)}</span>` : ""}</div>
        ${hadRows ? `<div class="table-wrap"><table class="data-table"><thead><tr><th>選項</th><th class="is-num">賠率</th><th class="is-num">勝率</th><th class="is-num">EV</th></tr></thead><tbody>${hadRows}</tbody></table></div>` : `<p style="font-size:13px;color:var(--text-muted)">暫未開出主客和盤口。</p>`}
      </section>

      <section class="panel">
        <div class="panel-head"><h3 class="panel-title">讓球盤 (HDC)</h3>${d.markets.HDC.best ? `<span class="tag tag-accent">${esc(d.markets.HDC.best.selection)}</span>` : ""}</div>
        ${hdcRows ? `<div class="table-wrap"><table class="data-table"><thead><tr><th>讓球選項</th><th class="is-num">賠率</th><th class="is-num">贏盤率</th><th class="is-num">EV</th></tr></thead><tbody>${hdcRows}</tbody></table></div>` : `<p style="font-size:13px;color:var(--text-muted)">暫未開出讓球盤口。</p>`}
      </section>

      <section class="panel">
        <div class="panel-head"><h3 class="panel-title">入球大細 (HIL)</h3>${d.markets.HIL.best ? `<span class="tag tag-accent">${esc(d.markets.HIL.best.selection)}</span>` : ""}</div>
        ${hilRows ? `<div class="table-wrap"><table class="data-table"><thead><tr><th>球數線</th><th class="is-num">賠率</th><th class="is-num">命中率</th><th class="is-num">EV</th></tr></thead><tbody>${hilRows}</tbody></table></div>` : `<p style="font-size:13px;color:var(--text-muted)">暫未開出大細盤口。</p>`}
      </section>

      <section class="panel">
        <div class="panel-head"><h3 class="panel-title">角球大細 (CHL)</h3>${d.markets.CHL.best ? `<span class="tag tag-accent">${esc(d.markets.CHL.best.selection)}</span>` : ""}</div>
        ${chlRows ? `<div class="table-wrap"><table class="data-table"><thead><tr><th>角球線</th><th class="is-num">賠率</th><th class="is-num">命中率</th><th class="is-num">EV</th></tr></thead><tbody>${chlRows}</tbody></table></div>` : `<p style="font-size:13px;color:var(--text-muted)">暫未開出角球大細盤口。</p>`}
      </section>

      <section class="panel">
        <div class="panel-head"><h3 class="panel-title">半場主客和 (FHA)</h3>${d.markets.FHA.best ? `<span class="tag tag-accent">${esc(d.markets.FHA.best.selection)}</span>` : ""}</div>
        ${fhaRows ? `<div class="table-wrap"><table class="data-table"><thead><tr><th>半場選項</th><th class="is-num">賠率</th><th class="is-num">勝率</th><th class="is-num">EV</th></tr></thead><tbody>${fhaRows}</tbody></table></div>` : `<p style="font-size:13px;color:var(--text-muted)">暫未開出半場主客和盤口。</p>`}
      </section>

      <section class="panel">
        <div class="panel-head"><h3 class="panel-title">半全場 (HFT)</h3><span class="panel-sub">最穩 4 項 + 值搏</span></div>
        <div class="score-grid">
          ${renderScoreCells(d.markets.HFT.top_combos, false, "label", "")}
          ${renderScoreCells(d.markets.HFT.value_combos, true, "label", "值搏")}
        </div>
      </section>

      <section class="panel" style="grid-column: 1 / -1">
        <div class="panel-head"><h3 class="panel-title">精選波膽參考 (CRS)</h3><span class="panel-sub">最可能比數 + 值搏</span></div>
        <div class="score-grid is-wide">
          ${renderScoreCells(d.markets.CRS.top_scores, false, "score", "")}
          ${renderScoreCells(d.markets.CRS.value_scores, true, "score", "值搏")}
        </div>
      </section>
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
  await fetchMatches(true);
  if (state.activeView === "match" && state.selectedMatchId) {
    await selectMatch(state.selectedMatchId);
  } else if (state.activeView === "parlays") {
    await showParlays();
  } else if (state.activeView === "tracker") {
    await showTracker();
  } else if (state.activeView === "top_picks") {
    await showTopPicks();
  }
});

els.btnTopPicks?.addEventListener("click", showTopPicks);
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
      } else if (tab === "parlays") {
        showParlays();
      } else if (tab === "tracker") {
        showTracker();
      }
    });
  });
}

document.addEventListener("visibilitychange", async () => {
  if (!document.hidden && Date.now() - state.lastLoadedMs > 5 * 60 * 1000) {
    await fetchMatches(false);
    if (state.activeView === "top_picks") await showTopPicks();
    else if (state.activeView === "parlays") await showParlays();
    else if (state.activeView === "tracker") await showTracker();
  }
});

setInterval(() => {
  if (!state.matches.length) return;
  updateStatusBanner();
  renderLeaguePills();
  renderMatchList();
}, 60 * 1000);

// Boot
(async function init() {
  initTheme();
  await fetchMatches(false);
  await showTopPicks();
})();
