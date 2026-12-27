const IS_LOCAL_API =
  window.location.hostname === "127.0.0.1" ||
  window.location.hostname === "localhost";

const MAX_LIVE_MS = 120 * 60 * 1000; // Hide matches kicked off > 120 mins ago
const ENDED_STATUS_TOKENS = [
  "CLOSE", "COMPLET", "RESULT", "FINAL", "END", "SETTL",
  "CANCEL", "POSTPON", "ABANDON", "VOID", "PAYOUT",
];

const state = {
  matches: [],
  leagues: [],
  selectedLeague: "ALL",
  searchQuery: "",
  selectedMatchId: null,
  activeView: "top_picks", // "matches" | "top_picks" | "parlays" | "tracker" | "match"
  topPicks: [],
  staticSnapshot: null,
  lastLoadedMs: 0,
  snapshotFetchedAt: 0,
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
  btnTopPicks: document.getElementById("btnTopPicks"),
  btnParlays: document.getElementById("btnParlays"),
  btnTracker: document.getElementById("btnTracker"),
  mobileNav: document.getElementById("mobileNav"),
};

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
  if (st && ENDED_STATUS_TOKENS.some((tok) => st.includes(tok))) {
    return true;
  }
  const koMs = getKickOffMs(obj);
  if (koMs !== null && nowMs - koMs > MAX_LIVE_MS) {
    return true;
  }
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

function setMobilePane(pane) {
  document.body.setAttribute("data-mobile-pane", pane);
  if (els.mobileNav) {
    const activeTab = pane === "match" ? "matches" : pane;
    els.mobileNav.querySelectorAll(".mnav-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.tab === activeTab);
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

function starsHtml(n) {
  return "★".repeat(n) + "☆".repeat(Math.max(0, 5 - n));
}

function esc(str) {
  if (str === null || str === undefined) return "";
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function tierBadgeHtml(st) {
  if (!st || !st.tier) return "";
  if (st.tier === "S") return `<span class="badge badge-tier-s">${esc(st.label || "🎯 S 級・狙擊極穩")}</span>`;
  if (st.tier === "NO_BET") return `<span class="badge badge-tier-nobet">${esc(st.label || "🛑 建議觀望 / 跳過")}</span>`;
  return `<span class="badge badge-tier-a">${esc(st.label || "⭐ A 級・精選重心")}</span>`;
}

function outcomeCh(o) {
  if (o === "WIN") return "全贏";
  if (o === "HALF_WIN") return "贏半";
  if (o === "PUSH") return "走盤";
  if (o === "HALF_LOSS") return "輸半";
  if (o === "LOSE") return "輸";
  return "待開獎";
}

function updateStatusBanner() {
  const activeCount = getActiveMatches().length;
  const mInfo = state.modelInfo || {};
  const histCount = mInfo.total_historical_matches || 0;
  const ensCount = mInfo.ensemble_models || 6;
  const sAcc = mInfo.s_tier_val_accuracy
    ? ` · S 級狙擊驗證 ${mInfo.s_tier_val_accuracy}%`
    : mInfo.high_consensus_accuracy_1x2
    ? ` · 高共識驗證 ${mInfo.high_consensus_accuracy_1x2}%`
    : "";
  const updTime = fmtHktTime(state.snapshotFetchedAt);
  const modeTag = IS_LOCAL_API ? "即時連線" : "雲端自動同步";
  const staleMin = state.snapshotFetchedAt ? Math.floor((Date.now() - state.snapshotFetchedAt * 1000) / 60000) : 0;
  const staleNote = !IS_LOCAL_API && staleMin >= 45 ? ` · 提示：數據已過 ${staleMin} 分鐘，已自動隱藏完場賽事` : "";
  els.statusLine.textContent = `ML v5 ${modeTag} · ${activeCount} 場進行中/未開波 · ${ensCount} 模型訓練 ${histCount.toLocaleString()} 場${sAcc}（更新：${updTime}${staleNote}）`;
}

async function fetchStaticSnapshot() {
  const res = await fetch(`./data/snapshot.json?t=${Date.now()}`, { cache: "no-store" });
  if (!res.ok) throw new Error("無法讀取雲端最新數據快照");
  state.staticSnapshot = await res.json();
  return state.staticSnapshot;
}

async function fetchMatches(refresh = false) {
  els.btnRefresh.disabled = true;
  els.btnRefresh.textContent = "更新中...";
  try {
    let data;
    if (IS_LOCAL_API) {
      const res = await fetch(`/api/matches?refresh=${refresh ? "true" : "false"}`);
      data = await res.json();
    } else {
      data = await fetchStaticSnapshot();
    }

    state.matches = data.matches || [];
    state.modelInfo = data.model || {};
    state.snapshotFetchedAt = data.fetched_at || 0;
    state.lastLoadedMs = Date.now();

    updateStatusBanner();
    renderLeaguePills();
    renderMatchList();
  } catch (err) {
    els.statusLine.textContent = "載入數據失敗，請稍後重試";
    els.matchList.innerHTML = `<div class="loading-box">讀取球賽失敗：${esc(err.message)}</div>`;
  } finally {
    els.btnRefresh.disabled = false;
    els.btnRefresh.textContent = IS_LOCAL_API ? "更新賠率" : "重新載入";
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
    `<button class="pill ${state.selectedLeague === "ALL" ? "active" : ""}" data-league="ALL">全部 (${active.length})</button>`,
    ...leaguesSorted.map(
      (lg) =>
        `<button class="pill ${state.selectedLeague === lg.code ? "active" : ""}" data-league="${esc(lg.code)}">${esc(lg.name_ch)} (${lg.count})</button>`
    ),
  ];
  els.leaguePills.innerHTML = pills.join("");
  els.leaguePills.querySelectorAll(".pill").forEach((btn) => {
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
  els.matchCountText.textContent = `顯示 ${list.length} / ${active.length} 場未完場賽事`;

  if (!list.length) {
    els.matchList.innerHTML = `<div class="loading-box">暫無未完場或符合條件嘅賽事，請稍後按右上角重新載入</div>`;
    return;
  }

  els.matchList.innerHTML = list
    .map((m) => {
      const had = m.odds?.HAD;
      const isSelected = m.id === state.selectedMatchId;
      const isLive = isStartedNow(m, nowMs);
      const liveTag = isLive ? `<span class="live-tag">進行中</span>` : "";
      const sTag = m.tier === "S" ? `<span class="s-mini-tag">🎯 S 級</span>` : "";
      const steamTag = m.odds_movement?.has_steam ? `<span class="steam-tag">🔥 急跌水</span>` : "";
      const oddsHtml = had
        ? `
          <div class="mc-odds">
            <div class="odd-chip"><span>主</span><span>${had.H ?? "-"}</span></div>
            <div class="odd-chip"><span>和</span><span>${had.D ?? "-"}</span></div>
            <div class="odd-chip"><span>客</span><span>${had.A ?? "-"}</span></div>
          </div>`
        : `<div class="mc-odds"><div class="odd-chip" style="grid-column:span 3"><span>讓球 / 大小 / 角球 / 半全場</span><span>點擊分析</span></div></div>`;

      return `
        <div class="match-card ${isSelected ? "selected" : ""}" data-id="${esc(m.id)}">
          <div class="mc-meta">
            <div><span class="mc-id">${esc(m.frontEndId)}</span>${esc(m.tournament.name_ch)}</div>
            <div style="display:flex;gap:4px;align-items:center">${sTag}${steamTag}${liveTag}<span>${fmtKickOff(m.kickOffTime)}</span></div>
          </div>
          <div class="mc-teams">
            <span>${esc(m.homeTeam.name_ch)}</span>
            <span class="mc-vs">VS</span>
            <span>${esc(m.awayTeam.name_ch)}</span>
          </div>
          ${oddsHtml}
        </div>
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
  setMobilePane("top_picks");
  renderMatchList();
  els.contentPane.innerHTML = `<div class="loading-box">正在以 6 模型深度集成 ML v4 掃描全部未開波球賽...</div>`;
  try {
    let data;
    if (IS_LOCAL_API) {
      const res = await fetch("/api/top-picks?limit=8");
      data = await res.json();
    } else {
      if (!state.staticSnapshot) await fetchStaticSnapshot();
      data = state.staticSnapshot.top_picks || { picks: [], total_scanned: 0 };
    }

    // Real-time client filter: strictly exclude already started or ended matches
    const nowMs = Date.now();
    const freshPicks = (data.picks || [])
      .filter((p) => !isStartedNow(p, nowMs))
      .slice(0, 8);
    state.topPicks = freshPicks;

    const upcomingCount = getActiveMatches().filter((m) => !isStartedNow(m, nowMs)).length;

    if (!freshPicks.length) {
      els.contentPane.innerHTML = `<div class="loading-box">目前未開波嘅精選場次已過開波時間，請按右上角「重新載入」拉取最新賽程，或者直接撳「揀球賽」睇進行中賽事。</div>`;
      return;
    }

    els.contentPane.innerHTML = `
      <div class="section-heading">
        <div>
          <h2>今日精選高信心重心（現存 ${upcomingCount} 場未開波）</h2>
          <p>由 6 模型分層集成 ML v5 嚴格篩選：優先置頂「🎯 S 級・狙擊極穩」場次，並自動剔除模型分歧或異常升水嘅「🛑 建議跳過」場次。</p>
        </div>
        <div style="display:flex;gap:8px">
          <button class="btn btn-indigo desktop-only" id="inlineTrackerBtn" type="button">📊 睇實戰戰績</button>
          <button class="btn btn-emerald desktop-only" id="inlineParlayBtn" type="button">睇智能過關組合 →</button>
        </div>
      </div>
      <div class="top-picks-grid">
        ${freshPicks
          .map((p) => {
            const tierCls = p.sniper_tier?.tier === "S" ? "tier-s" : "";
            const steamAlert = p.odds_movement?.alerts?.[0]?.text || "";
            return `
          <div class="tp-card ${tierCls}" data-id="${esc(p.match_id)}">
            <div class="tp-top">
              <span><strong style="color:var(--gold)">${esc(p.frontEndId)}</strong> · ${esc(p.tournament.name_ch)}</span>
              <span>${fmtKickOff(p.kickOffTime)}</span>
            </div>
            <div style="display:flex;gap:6px;flex-wrap:wrap;align-items:center">
              ${tierBadgeHtml(p.sniper_tier)}
              ${p.odds_movement?.has_steam ? `<span class="steam-tag">🔥 急跌水</span>` : ""}
              ${p.odds_movement?.has_drift ? `<span class="drift-tag">⚠️ 升水異動</span>` : ""}
            </div>
            <div class="tp-match">${esc(p.homeTeam.name_ch)} vs ${esc(p.awayTeam.name_ch)}</div>
            <div class="tp-verdict">
              <div>
                <div style="font-size:11px;color:var(--text-muted)">${esc(p.best_pick.market_ch)}首選</div>
                <div class="tp-pick-label">${esc(p.best_pick.selection)}</div>
              </div>
              <div style="text-align:right">
                <div class="tp-odds">@ ${p.best_pick.odds}</div>
                <div style="font-size:11px;color:var(--text-muted)">勝率 ${p.best_pick.prob}%</div>
              </div>
            </div>
            <div style="display:flex;justify-content:space-between;align-items:center;font-size:12px;gap:6px;flex-wrap:wrap">
              <span style="color:#fbbf24">${starsHtml(p.confidence_stars)} ${p.confidence_label} (${p.confidence_pct}%)</span>
              <span class="badge ${p.consensus?.stable ? "badge-green" : "badge-warn"}">${esc(p.consensus?.label || p.data_badge)}</span>
            </div>
            ${steamAlert ? `<div style="font-size:12px;color:#fb923c">${esc(steamAlert)}</div>` : ""}
            <div class="tp-reason">${esc(p.top_reason)}</div>
          </div>
        `;
          })
          .join("")}
      </div>
    `;

    document.getElementById("inlineParlayBtn")?.addEventListener("click", showParlays);
    document.getElementById("inlineTrackerBtn")?.addEventListener("click", showTracker);
    els.contentPane.querySelectorAll(".tp-card").forEach((el) => {
      el.addEventListener("click", () => selectMatch(el.dataset.id));
    });
  } catch (err) {
    els.contentPane.innerHTML = `<div class="loading-box">載入今日精選失敗：${esc(err.message)}</div>`;
  }
}

async function showParlays() {
  state.activeView = "parlays";
  state.selectedMatchId = null;
  setMobilePane("parlays");
  renderMatchList();
  els.contentPane.innerHTML = `<div class="loading-box">正在以 6 模型共識引擎篩選未開波嘅最穩陣過關組合...</div>`;

  try {
    let data;
    if (IS_LOCAL_API) {
      const res = await fetch("/api/parlays");
      data = await res.json();
    } else {
      if (!state.staticSnapshot) await fetchStaticSnapshot();
      data = state.staticSnapshot.parlays || { parlays: [], total_scanned: 0, stable_matches_found: 0 };
    }

    // Real-time client filter: only keep parlays where EVERY leg is still upcoming (not started/ended)
    const nowMs = Date.now();
    const parlays = (data.parlays || []).filter(
      (t) => Array.isArray(t.legs) && t.legs.length >= 2 && t.legs.every((lg) => !isStartedNow(lg, nowMs))
    );

    if (!parlays.length) {
      els.contentPane.innerHTML = `<div class="loading-box">現時未開波嘅高共識過關組合已過開波時間，請按右上角「重新載入」更新最新賽程，或直接揀單場分析。</div>`;
      return;
    }

    els.contentPane.innerHTML = `
      <div class="section-heading">
        <div>
          <h2>智能過關組合提議（嚴格過濾已開波與分歧場）</h2>
          <p>從未開波賽事中篩選出 6 模型意見一致嘅場次，每場只取最穩一關避免關聯風險。撳任何一關即睇該場詳細分析。</p>
        </div>
      </div>
      <div class="parlay-list">
        ${parlays
          .map(
            (t) => `
          <div class="parlay-card">
            <div class="parlay-header">
              <div>
                <div style="display:flex;gap:8px;align-items:center;margin-bottom:4px">
                  <span class="badge badge-gold">${esc(t.badge)}</span>
                  <span class="badge badge-blue">${t.leg_count} 串 1</span>
                </div>
                <div class="parlay-title">${esc(t.title)}</div>
                <div style="font-size:12.5px;color:var(--text-muted);margin-top:3px">${esc(t.subtitle)}</div>
              </div>
              <div class="parlay-metrics">
                <div class="parlay-stat">
                  <div class="parlay-stat-lbl">綜合總賠率</div>
                  <div class="parlay-stat-val" style="color:var(--gold)">${t.combined_odds} 倍</div>
                </div>
                <div class="parlay-stat">
                  <div class="parlay-stat-lbl">過關命中率</div>
                  <div class="parlay-stat-val" style="color:#34d399">${t.combined_prob}%</div>
                </div>
                <div class="parlay-stat">
                  <div class="parlay-stat-lbl">綜合預期價值</div>
                  <div class="parlay-stat-val">${fmtEv(t.combined_ev)}</div>
                </div>
              </div>
            </div>
            <div class="parlay-legs">
              ${t.legs
                .map(
                  (lg, i) => `
                <div class="parlay-leg" data-id="${esc(lg.match_id)}">
                  <div>
                    <div class="parlay-leg-main">
                      <span style="color:var(--gold);margin-right:6px">第 ${i + 1} 關 [${esc(lg.frontEndId)}]</span>
                      ${esc(lg.match_title)}
                      <span class="badge badge-neutral" style="margin-left:6px;padding:2px 7px;font-size:11px">${esc(lg.tournament)}</span>
                    </div>
                    <div class="parlay-leg-sub">
                      開波 ${fmtKickOff(lg.kickOffTime)} · ${esc(lg.consensus)} · ${esc(lg.reason)}
                    </div>
                  </div>
                  <div style="text-align:right;white-space:nowrap">
                    <div style="font-size:14.5px;font-weight:800;color:#34d399">${esc(lg.market_ch)}：${esc(lg.selection)}</div>
                    <div style="font-size:12.5px;color:var(--text-muted);margin-top:2px">
                      <strong style="color:var(--gold)">@ ${lg.odds}</strong> · 勝率 ${lg.prob}% · ${fmtEv(lg.ev)}
                    </div>
                  </div>
                </div>
              `
                )
                .join("")}
            </div>
          </div>
        `
          )
          .join("")}
      </div>
    `;

    els.contentPane.querySelectorAll(".parlay-leg").forEach((el) => {
      el.addEventListener("click", () => selectMatch(el.dataset.id));
    });
  } catch (err) {
    els.contentPane.innerHTML = `<div class="loading-box">載入過關組合失敗：${esc(err.message)}</div>`;
  }
}

async function showTracker() {
  state.activeView = "tracker";
  state.selectedMatchId = null;
  setMobilePane("tracker");
  renderMatchList();
  els.contentPane.innerHTML = `<div class="loading-box">正在讀取實戰核對戰績帳本與官方賽果紀錄...</div>`;

  try {
    let tr;
    if (IS_LOCAL_API) {
      const res = await fetch("/api/tracker");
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
    const profitColor = tr.total_profit > 0 ? "#34d399" : tr.total_profit < 0 ? "#fb7185" : "var(--text)";
    const profitSign = tr.total_profit > 0 ? "+" : "";
    const roiStr = tr.roi_pct !== null && tr.roi_pct !== undefined ? `${tr.roi_pct > 0 ? "+" : ""}${tr.roi_pct}%` : "等待開獎";
    const hitStr = tr.hit_rate !== null && tr.hit_rate !== undefined ? `${tr.hit_rate}%` : "等待開獎";
    const sHitStr = tr.s_tier_hit_rate !== null && tr.s_tier_hit_rate !== undefined
      ? `${tr.s_tier_hit_rate}% (${tr.s_tier_settled}場)`
      : "等待開獎";

    const formStripHtml = (tr.recent_10_outcomes || []).length
      ? tr.recent_10_outcomes.map((o) => `<span class="outcome-pill o-${esc(o)}">${outcomeCh(o)}</span>`).join("")
      : `<span style="font-size:12.5px;color:var(--text-muted)">首批開波前鎖定嘅心水將於完場後自動核對官方賽果並即時更新。</span>`;

    const marketTableHtml = (tr.by_market || []).length
      ? `<div class="card">
          <div class="card-title">各玩法實戰命中統計</div>
          <div class="table-scroll">
            <table class="market-table">
              <thead><tr><th>玩法</th><th>贏 / 走 / 輸</th><th>命中率</th><th>平注盈虧 (單位)</th></tr></thead>
              <tbody>
                ${tr.by_market
                  .map(
                    (mk) => `<tr>
                      <td><strong>${esc(mk.market)}</strong></td>
                      <td>${mk.wins} 贏 / ${mk.pushes} 走 / ${mk.losses} 輸</td>
                      <td><strong>${mk.hit_rate !== null ? `${mk.hit_rate}%` : "-"}</strong></td>
                      <td class="${mk.profit >= 0 ? "ev-pos" : "ev-neg"}">${mk.profit > 0 ? "+" : ""}${mk.profit}</td>
                    </tr>`
                  )
                  .join("")}
              </tbody>
            </table>
          </div>
        </div>`
      : "";

    const recordsHtml = (tr.records || []).length
      ? tr.records
          .map((r) => {
            const stKey = r.status === "settled" ? r.outcome : "PENDING";
            const profTxt = r.profit !== null && r.profit !== undefined
              ? `${r.profit > 0 ? "+" : ""}${r.profit}`
              : "-";
            const profCls = r.profit > 0 ? "ev-pos" : r.profit < 0 ? "ev-neg" : "";
            const tierTag = r.tier === "S"
              ? `<span class="s-mini-tag">🎯 S 級</span>`
              : `<span class="badge badge-neutral" style="padding:1px 6px;font-size:10.5px">⭐ A 級</span>`;
            return `<tr>
              <td><strong style="color:var(--gold)">${esc(r.frontEndId)}</strong><br><small style="color:var(--text-muted)">${fmtKickOff(r.kickOffTime)}</small></td>
              <td>${esc(r.home_ch)} vs ${esc(r.away_ch)}<br><small style="color:var(--text-muted)">${esc(r.tournament)}</small></td>
              <td>${tierTag}</td>
              <td><strong>${esc(r.selection)}</strong><br><small style="color:var(--gold)">@ ${r.odds} (${esc(r.market_ch)})</small></td>
              <td><strong>${r.ft_score ? esc(r.ft_score) : "未完場"}</strong>${r.corners !== null && r.corners !== undefined ? `<br><small style="color:var(--text-muted)">角球 ${r.corners}</small>` : ""}</td>
              <td><span class="outcome-pill o-${esc(stKey)}">${outcomeCh(r.outcome)}</span> <span class="${profCls}" style="margin-left:4px;font-weight:700">${profTxt}</span></td>
            </tr>`;
          })
          .join("")
      : `<tr><td colspan="6" style="text-align:center;color:var(--text-muted);padding:18px">暫未有鎖定紀錄，雲端排程將於下次同步自動鎖定今日未開波精選心水。</td></tr>`;

    els.contentPane.innerHTML = `
      <div class="section-heading">
        <div>
          <h2>📊 AI 實戰戰績追蹤（官方賽果自動核對）</h2>
          <p>每場推介均喺開波前自動鎖定寫入公開帳本（唔會事後改盤），完場後系統自動讀取官方全場／半場比數及角球總數結算真戰績。</p>
        </div>
      </div>

      <div class="card">
        <div class="card-title">
          <span>真實賽果累計表現（共追蹤 ${tr.total_tracked} 場）</span>
          <span class="badge badge-blue">已結算 ${tr.settled_count} 場 · 待開獎 ${tr.pending_count} 場</span>
        </div>
        <div class="kpi-grid">
          <div class="kpi-item">
            <div class="kpi-label">實戰總命中率</div>
            <div class="kpi-val" style="color:#34d399">${hitStr}</div>
          </div>
          <div class="kpi-item">
            <div class="kpi-label">🎯 S 級狙擊命中率</div>
            <div class="kpi-val" style="color:#fbbf24">${sHitStr}</div>
          </div>
          <div class="kpi-item">
            <div class="kpi-label">模擬平注淨盈虧</div>
            <div class="kpi-val" style="color:${profitColor}">${profitSign}${tr.total_profit} 單位</div>
          </div>
          <div class="kpi-item">
            <div class="kpi-label">實戰回報率 (ROI)</div>
            <div class="kpi-val" style="color:${profitColor}">${roiStr}</div>
          </div>
          <div class="kpi-item">
            <div class="kpi-label">戰績明細</div>
            <div class="kpi-val" style="font-size:13.5px">${tr.wins} 贏 · ${tr.pushes} 走 · ${tr.losses} 輸</div>
          </div>
        </div>
        <div style="margin-top:12px;font-size:12px;color:var(--text-muted)">近 10 場結算走勢（左舊右新）：</div>
        <div class="tracker-form-strip">${formStripHtml}</div>
      </div>

      <div class="card">
        <div class="card-title">
          <span>ML v5 嚴格樣本外歷史驗證基準（${(mInfo.validation_samples || 0).toLocaleString()} 場未見賽事）</span>
          <span class="badge badge-green">5-Fold 時間序列驗證</span>
        </div>
        <div class="kpi-grid">
          <div class="kpi-item">
            <div class="kpi-label">🎯 S 級狙擊樣本外命中率</div>
            <div class="kpi-val" style="color:#fbbf24">${mInfo.s_tier_val_accuracy ?? "-"}% <small style="font-size:11px;color:var(--text-muted)">(${mInfo.s_tier_val_samples ?? 0}場)</small></div>
          </div>
          <div class="kpi-item">
            <div class="kpi-label">高共識樣本外命中率</div>
            <div class="kpi-val" style="color:#34d399">${mInfo.high_consensus_accuracy_1x2 ?? "-"}%</div>
          </div>
          <div class="kpi-item">
            <div class="kpi-label">機率校準誤差 (ECE)</div>
            <div class="kpi-val" style="color:var(--blue)">${mInfo.val_ece_1x2 ?? "-"}%</div>
          </div>
          <div class="kpi-item">
            <div class="kpi-label">正 EV 模擬平注 ROI</div>
            <div class="kpi-val" style="color:#34d399">${mInfo.val_ev_roi > 0 ? "+" : ""}${mInfo.val_ev_roi ?? "-"}%</div>
          </div>
        </div>
      </div>

      ${marketTableHtml}

      <div class="card">
        <div class="card-title"><span>最近鎖定心水與結算紀錄</span><span style="font-size:12px;color:var(--text-muted)">開波前鎖定 · 每 15 分鐘自動核對</span></div>
        <div class="table-scroll">
          <table class="market-table">
            <thead><tr><th>編號 / 開波</th><th>賽事</th><th>級別</th><th>鎖定推介</th><th>官方賽果</th><th>結果 / 盈虧</th></tr></thead>
            <tbody>${recordsHtml}</tbody>
          </table>
        </div>
      </div>
    `;
  } catch (err) {
    els.contentPane.innerHTML = `<div class="loading-box">載入實戰戰績失敗：${esc(err.message)}</div>`;
  }
}

async function selectMatch(matchId) {
  state.activeView = "match";
  state.selectedMatchId = matchId;
  setMobilePane("match");
  renderMatchList();
  els.contentPane.innerHTML = `<div class="loading-box">正在以 6 模型深度集成分析球賽數據、7 大玩法同各盤口值搏率...</div>`;

  try {
    let data;
    if (IS_LOCAL_API) {
      const res = await fetch(`/api/matches/${encodeURIComponent(matchId)}/analyze`);
      if (!res.ok) throw new Error("無法分析呢場賽事（可能已完場）");
      data = await res.json();
    } else {
      if (!state.staticSnapshot) await fetchStaticSnapshot();
      data = state.staticSnapshot.analyses?.[matchId];
      if (!data) throw new Error("搵唔到呢場賽事分析，請按右上角重新載入最新數據");
    }
    renderMatchAnalysis(data);
  } catch (err) {
    els.contentPane.innerHTML = `<div class="loading-box">分析出錯：${esc(err.message)}</div>`;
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
  const heroTierCls = st.tier === "S" ? "tier-s" : st.tier === "NO_BET" ? "tier-nobet" : "";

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
        const cls = dp >= 1.5 ? "om-delta-up" : dp <= -1.5 ? "om-delta-dn" : "om-delta-flat";
        const arrow = dp >= 3.0 ? "🔥 跌水 " : dp <= -3.5 ? "⚠️ 升水 " : "";
        return `<div class="om-box">
          <div style="font-size:11px;color:var(--text-muted)">${esc(lbl)}</div>
          <div class="om-val">${ch.open} → ${ch.now}</div>
          <div class="${cls}">${arrow}${dp > 0 ? "+" : ""}${dp.toFixed(1)}%</div>
        </div>`;
      })
      .join("");
    const alertsHtml = (om.alerts || []).length
      ? `<div style="margin-top:6px;display:flex;flex-direction:column;gap:4px">${om.alerts
          .map((a) => `<div style="font-size:12.5px;color:${a.type === "steam" ? "#fb923c" : "#fb7185"}">${esc(a.text)}</div>`)
          .join("")}</div>`
      : `<div style="font-size:12px;color:var(--text-muted)">目前初盤與現盤水位平穩，暫無大額急跌水異動（已追蹤更新 ${om.updates || 1} 次）。</div>`;

    return `<div class="card">
      <div class="card-title">
        <span>📈 臨場賠率異動追蹤（初盤 vs 現盤）</span>
        ${om.has_steam ? `<span class="steam-tag">🔥 偵測到資金跌水</span>` : om.has_drift ? `<span class="drift-tag">⚠️ 偵測到升水異動</span>` : `<span class="badge badge-neutral">水位平穩</span>`}
      </div>
      <div class="odds-move-grid">${boxes}</div>
      ${alertsHtml}
    </div>`;
  };

  const buildRows = (opts, bestObj, showMain = false) =>
    (opts || [])
      .map((o) => {
        const isBest =
          bestObj &&
          o.selection === bestObj.selection &&
          (o.line === undefined || o.line === bestObj.line);
        return `
          <tr class="${isBest ? "is-best" : ""}">
            <td>${isBest ? "⭐ " : ""}${esc(o.selection)} ${
          showMain && o.main
            ? '<span class="badge badge-neutral" style="padding:1px 6px;font-size:10px">主盤</span>'
            : ""
        }</td>
            <td><strong>${o.odds}</strong></td>
            <td>${o.prob}%</td>
            <td>${fmtEv(o.ev)}</td>
          </tr>`;
      })
      .join("");

  const hadRows = buildRows(d.markets.HAD.options, d.markets.HAD.best, false);
  const hdcRows = buildRows(d.markets.HDC.options, d.markets.HDC.best, true);
  const hilRows = buildRows(d.markets.HIL.options, d.markets.HIL.best, true);
  const chlRows = buildRows(d.markets.CHL.options, d.markets.CHL.best, true);
  const fhaRows = buildRows(d.markets.FHA.options, d.markets.FHA.best, false);

  const topHftHtml = (d.markets.HFT.top_combos || [])
    .map(
      (c) => `
      <div class="crs-box">
        <div>
          <div class="crs-score">${esc(c.label)}</div>
          <div style="font-size:11px;color:var(--text-muted)">機會率 ${c.prob}%</div>
        </div>
        <div style="text-align:right">
          <div style="font-size:15px;font-weight:800;color:var(--gold)">${c.odds ? `@ ${c.odds}` : "-"}</div>
          <div style="font-size:11px">${c.ev !== null ? fmtEv(c.ev) : ""}</div>
        </div>
      </div>`
    )
    .join("");

  const valHftHtml = (d.markets.HFT.value_combos || [])
    .map(
      (c) => `
      <div class="crs-box crs-value">
        <div>
          <div class="crs-score">${esc(c.label)}</div>
          <div style="font-size:11px;color:#fbbf24">值搏半全場 · ${c.prob}%</div>
        </div>
        <div style="text-align:right">
          <div style="font-size:15px;font-weight:800;color:var(--gold)">@ ${c.odds}</div>
          <div style="font-size:11px">${fmtEv(c.ev)}</div>
        </div>
      </div>`
    )
    .join("");

  const topCrsHtml = (d.markets.CRS.top_scores || [])
    .map(
      (c) => `
      <div class="crs-box">
        <div>
          <div class="crs-score">${esc(c.score)}</div>
          <div style="font-size:11px;color:var(--text-muted)">機會率 ${c.prob}%</div>
        </div>
        <div style="text-align:right">
          <div style="font-size:15px;font-weight:800;color:var(--gold)">${c.odds ? `@ ${c.odds}` : "-"}</div>
          <div style="font-size:11px">${c.ev !== null ? fmtEv(c.ev) : ""}</div>
        </div>
      </div>`
    )
    .join("");

  const valCrsHtml = (d.markets.CRS.value_scores || [])
    .map(
      (c) => `
      <div class="crs-box crs-value">
        <div>
          <div class="crs-score">${esc(c.score)}</div>
          <div style="font-size:11px;color:#fbbf24">值搏波膽 · ${c.prob}%</div>
        </div>
        <div style="text-align:right">
          <div style="font-size:15px;font-weight:800;color:var(--gold)">@ ${c.odds}</div>
          <div style="font-size:11px">${fmtEv(c.ev)}</div>
        </div>
      </div>`
    )
    .join("");

  const renderTeamBox = (t, sideLabel) => {
    const hasPublicStats = Boolean(t.rank || t.record || (t.recent_form && t.recent_form.length));
    const formHtml = (t.recent_form || []).length
      ? t.recent_form
          .map((f) => {
            const ch = f.res === "W" ? "勝" : f.res === "D" ? "和" : "負";
            return `<span class="f-badge f-${f.res}" title="${esc(f.date)} vs ${esc(f.opponent)} (${esc(f.score)})">${ch}</span>`;
          })
          .join("")
      : `<span style="font-size:12px;color:var(--text-dim)">此聯賽暫無公開近 5 場紀錄，已以盤口隱含實力推算</span>`;

    if (!hasPublicStats) {
      return `
        <div class="team-box">
          <h4>${sideLabel}：${esc(t.name_ch)} <span style="font-size:12px;font-weight:400;color:var(--text-muted)">${esc(t.name_en)}</span></h4>
          <div class="stat-row"><span>數據來源</span><strong style="color:var(--blue)">盤口隱含實力推算</strong></div>
          <div class="stat-row"><span>模型推算勝率</span><strong style="color:#34d399">${t.implied_win_pct ?? "-"}%</strong></div>
          <div class="stat-row"><span>預期今場入球</span><strong>${t.implied_xg ?? "-"} 球</strong></div>
          <div style="margin-top:8px;font-size:11.5px;color:var(--text-muted)">提示：冷門聯賽未收錄公開積分榜，建議以小注參考。</div>
        </div>
      `;
    }

    return `
      <div class="team-box">
        <h4>${sideLabel}：${esc(t.name_ch)} <span style="font-size:12px;font-weight:400;color:var(--text-muted)">${esc(t.name_en)}</span></h4>
        <div class="stat-row"><span>聯賽排名</span><strong>${t.rank ? `第 ${t.rank} 位 / ${t.total_teams}` : "盤口推算"}</strong></div>
        <div class="stat-row"><span>今季戰績 / 積分</span><strong>${t.record ? `${t.record} (${t.points}分)` : "盤口推算"}</strong></div>
        <div class="stat-row"><span>場均入球 / 失球</span><strong>${t.gf_pg !== null ? `${t.gf_pg} 入 / ${t.ga_pg} 失` : `預期入 ${t.implied_xg ?? "-"} 球`}</strong></div>
        <div class="stat-row"><span>備戰休息日數</span><strong>${t.rest_days ? `${t.rest_days} 日` : "未收錄"}</strong></div>
        ${t.avg_corners_for !== null && t.avg_corners_for !== undefined ? `<div class="stat-row"><span>場均開出角球</span><strong>${t.avg_corners_for} 個</strong></div>` : ""}
        ${t.elo ? `<div class="stat-row"><span>實力評分 (Elo)</span><strong>${t.elo}</strong></div>` : `<div class="stat-row"><span>模型推算勝率</span><strong style="color:#34d399">${t.implied_win_pct ?? "-"}%</strong></div>`}
        <div style="margin-top:8px;font-size:11.5px;color:var(--text-muted)">近 5 場走勢（左舊右新）：</div>
        <div class="form-badges">${formHtml}</div>
      </div>
    `;
  };

  const h2hHtml = (d.team_stats.h2h || []).length
    ? `<div class="card">
        <div class="card-title">近期對賽往績 (Head-to-Head)</div>
        <div class="table-scroll">
          <table class="market-table">
            <thead><tr><th>日期</th><th>主隊</th><th>比數</th><th>客隊</th></tr></thead>
            <tbody>
              ${d.team_stats.h2h
                .map(
                  (x) => `<tr><td>${esc(x.date)}</td><td>${esc(x.home)}</td><td><strong>${x.fthg} - ${x.ftag}</strong></td><td>${esc(x.away)}</td></tr>`
                )
                .join("")}
            </tbody>
          </table>
        </div>
      </div>`
    : "";

  els.contentPane.innerHTML = `
    <button class="btn-back-mobile" id="btnBackMobile" type="button">← 返回球賽列表</button>

    <div class="match-hero-header">
      <div>
        <div style="display:flex;gap:6px;align-items:center;margin-bottom:6px;flex-wrap:wrap">
          <span class="badge badge-gold">${esc(m.frontEndId)}</span>
          <span class="badge badge-neutral">${esc(m.tournament.name_ch)}</span>
          <span class="badge badge-neutral">開波：${fmtKickOff(m.kickOffTime)}</span>
          ${isLiveNow ? `<span class="live-tag">進行中</span>` : ""}
        </div>
        <h2 class="match-title-big">${esc(m.homeTeam.name_ch)} <span style="color:var(--text-dim);font-weight:400">vs</span> ${esc(m.awayTeam.name_ch)}</h2>
        <div class="match-sub-en">${esc(m.homeTeam.name_en)} vs ${esc(m.awayTeam.name_en)}</div>
      </div>
      <div style="display:flex;gap:6px;flex-wrap:wrap">
        ${tierBadgeHtml(st)}
        <span class="badge ${cons.stable ? "badge-green" : "badge-warn"}">${esc(cons.label || "模型共識")}</span>
        <span class="badge badge-blue">${esc(d.data_coverage.badge)}${d.data_coverage.regime ? ` · ${esc(d.data_coverage.regime)}` : ""}</span>
      </div>
    </div>

    ${
      st.tier === "NO_BET"
        ? `<div class="nobet-banner"><strong>🛑 紀律提示（建議觀望 / 跳過）：</strong>${esc(st.reason || "今場變數較大，建議跳過唔買，保留本金。")}</div>`
        : ""
    }

    <!-- Primary Recommendation Banner -->
    <div class="hero-pick-card ${heroTierCls}">
      <div class="hero-pick-top">
        <div>
          <div class="hero-tag">${st.tier === "S" ? "🎯 S 級狙擊首選" : st.tier === "NO_BET" ? "僅供參考（未達精選門檻）" : "AI 6 模型分層集成首選"} · ${bp ? esc(bp.market_ch) : "綜合分析"}</div>
          <div class="hero-main-selection">${bp ? esc(bp.selection) : "暫無合適盤口"}</div>
          <div style="margin-top:8px;display:flex;gap:8px;align-items:center;flex-wrap:wrap">
            <span class="badge badge-gold">${starsHtml(s.confidence_stars)} ${esc(s.confidence_label)} (${s.confidence_pct}%)</span>
            ${bp ? `<span class="badge badge-green">模型勝率 ${bp.prob}% · 預期價值 ${bp.ev > 0 ? "+" : ""}${bp.ev}%</span>` : ""}
          </div>
        </div>
        ${
          bp
            ? `<div class="hero-odds-box">
                <div>
                  <div style="font-size:11px;color:var(--text-muted)">現時賠率</div>
                  <div class="hero-odds-meta">合理賠率約 ${bp.fair_odds}</div>
                </div>
                <div class="hero-odds-num">${bp.odds}</div>
              </div>`
            : ""
        }
      </div>

      <div class="alt-picks-row">
        ${
          s.safe_pick
            ? `<div class="alt-pick-box">
                <div class="alt-pick-title">穩陣之選（${esc(s.safe_pick.market_ch)}）</div>
                <div class="alt-pick-val">
                  <span>${esc(s.safe_pick.selection)}</span>
                  <span style="color:var(--gold)">@ ${s.safe_pick.odds} <small style="color:#34d399">(${s.safe_pick.prob}%)</small></span>
                </div>
              </div>`
            : ""
        }
        ${
          s.value_pick
            ? `<div class="alt-pick-box">
                <div class="alt-pick-title">高值搏之選（${esc(s.value_pick.market_ch)}）</div>
                <div class="alt-pick-val">
                  <span>${esc(s.value_pick.selection)}</span>
                  <span style="color:var(--gold)">@ ${s.value_pick.odds} <small>${fmtEv(s.value_pick.ev)}</small></span>
                </div>
              </div>`
            : ""
        }
      </div>

      <ul class="reasons-list">
        ${(s.reasons || []).map((r) => `<li>${esc(r)}</li>`).join("")}
      </ul>
    </div>

    ${renderOddsMoveCard()}

    <!-- Probability & Expected Goals / Corners -->
    <div class="card">
      <div class="card-title">
        <span>全場賽果機率與核心預期指標</span>
        <span style="font-size:12px;color:var(--text-muted)">預期比數 ${p.expected_home_goals} : ${p.expected_away_goals}</span>
      </div>
      <div class="prob-bar-track">
        <div class="pb-h" style="width:${p.home_win}%">主 ${p.home_win}%</div>
        <div class="pb-d" style="width:${p.draw}%">和 ${p.draw}%</div>
        <div class="pb-a" style="width:${p.away_win}%">客 ${p.away_win}%</div>
      </div>
      <div class="kpi-grid">
        <div class="kpi-item"><div class="kpi-label">預期總入球</div><div class="kpi-val">${p.expected_total_goals} 球</div></div>
        <div class="kpi-item"><div class="kpi-label">預期總角球</div><div class="kpi-val" style="color:var(--gold)">${p.expected_corners} 個</div></div>
        <div class="kpi-item"><div class="kpi-label">入球大 2.5 機會</div><div class="kpi-val" style="color:var(--green)">${p.over_25}%</div></div>
        <div class="kpi-item"><div class="kpi-label">兩隊都有入球 (ML)</div><div class="kpi-val" style="color:var(--blue)">${p.btts_yes}%</div></div>
        <div class="kpi-item"><div class="kpi-label">半場主/和/客</div><div class="kpi-val" style="font-size:13.5px">${p.ht_home}% / ${p.ht_draw}% / ${p.ht_away}%</div></div>
      </div>
    </div>

    <!-- All 7 Markets Breakdown -->
    <div class="markets-grid">
      <div class="card">
        <div class="card-title"><span>主客和 (HAD)</span>${d.markets.HAD.best ? `<span class="badge badge-green">心水：${esc(d.markets.HAD.best.selection)}</span>` : ""}</div>
        ${
          hadRows
            ? `<div class="table-scroll"><table class="market-table"><thead><tr><th>選項</th><th>賠率</th><th>勝率</th><th>值搏 EV</th></tr></thead><tbody>${hadRows}</tbody></table></div>`
            : `<div style="font-size:13px;color:var(--text-muted)">暫未開出主客和盤口</div>`
        }
      </div>

      <div class="card">
        <div class="card-title"><span>讓球盤 (HDC)</span>${d.markets.HDC.best ? `<span class="badge badge-green">心水：${esc(d.markets.HDC.best.selection)}</span>` : ""}</div>
        ${
          hdcRows
            ? `<div class="table-scroll"><table class="market-table"><thead><tr><th>讓球選項</th><th>賠率</th><th>贏盤率</th><th>值搏 EV</th></tr></thead><tbody>${hdcRows}</tbody></table></div>`
            : `<div style="font-size:13px;color:var(--text-muted)">暫未開出讓球盤口</div>`
        }
      </div>

      <div class="card">
        <div class="card-title"><span>入球大細 (HIL)</span>${d.markets.HIL.best ? `<span class="badge badge-green">心水：${esc(d.markets.HIL.best.selection)}</span>` : ""}</div>
        ${
          hilRows
            ? `<div class="table-scroll"><table class="market-table"><thead><tr><th>球數線</th><th>賠率</th><th>命中率</th><th>值搏 EV</th></tr></thead><tbody>${hilRows}</tbody></table></div>`
            : `<div style="font-size:13px;color:var(--text-muted)">暫未開出大細盤口</div>`
        }
      </div>

      <div class="card">
        <div class="card-title"><span>角球大細 (CHL) · 預期 ${p.expected_corners} 個</span>${d.markets.CHL.best ? `<span class="badge badge-green">心水：${esc(d.markets.CHL.best.selection)}</span>` : ""}</div>
        ${
          chlRows
            ? `<div class="table-scroll"><table class="market-table"><thead><tr><th>角球線</th><th>賠率</th><th>命中率</th><th>值搏 EV</th></tr></thead><tbody>${chlRows}</tbody></table></div>`
            : `<div style="font-size:13px;color:var(--text-muted)">暫未開出角球大細盤口</div>`
        }
      </div>

      <div class="card">
        <div class="card-title"><span>半場主客和 (FHA)</span>${d.markets.FHA.best ? `<span class="badge badge-green">心水：${esc(d.markets.FHA.best.selection)}</span>` : ""}</div>
        ${
          fhaRows
            ? `<div class="table-scroll"><table class="market-table"><thead><tr><th>半場選項</th><th>賠率</th><th>勝率</th><th>值搏 EV</th></tr></thead><tbody>${fhaRows}</tbody></table></div>`
            : `<div style="font-size:13px;color:var(--text-muted)">暫未開出半場主客和盤口</div>`
        }
      </div>

      <div class="card">
        <div class="card-title"><span>半全場 (HFT)</span><span style="font-size:12px;color:var(--text-muted)">最穩 Top 4 + 值搏冷門</span></div>
        <div class="crs-grid">
          ${topHftHtml}
          ${valHftHtml}
        </div>
      </div>

      <div class="card" style="grid-column: 1 / -1">
        <div class="card-title"><span>精選波膽參考 (CRS)</span><span style="font-size:12px;color:var(--text-muted)">最可能比數 + 值搏冷門波膽</span></div>
        <div class="crs-grid" style="grid-template-columns: repeat(auto-fit, minmax(150px, 1fr))">
          ${topCrsHtml}
          ${valCrsHtml}
        </div>
      </div>
    </div>

    <!-- Team Stats -->
    <div class="card">
      <div class="card-title">兩隊實戰數據對比</div>
      <div class="teams-compare">
        ${renderTeamBox(d.team_stats.home, "主隊")}
        ${renderTeamBox(d.team_stats.away, "客隊")}
      </div>
    </div>

    ${h2hHtml}
  `;

  document.getElementById("btnBackMobile")?.addEventListener("click", () => {
    state.activeView = "matches";
    setMobilePane("matches");
  });
}

// Event listeners
els.searchInput.addEventListener("input", (e) => {
  state.searchQuery = e.target.value;
  renderMatchList();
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

els.btnTopPicks.addEventListener("click", showTopPicks);
els.btnParlays.addEventListener("click", showParlays);
els.btnTracker?.addEventListener("click", showTracker);

if (els.mobileNav) {
  els.mobileNav.querySelectorAll(".mnav-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const tab = btn.dataset.tab;
      if (tab === "matches") {
        state.activeView = "matches";
        setMobilePane("matches");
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

// Auto-refresh when returning to the tab after > 5 minutes
document.addEventListener("visibilitychange", async () => {
  if (!document.hidden && Date.now() - state.lastLoadedMs > 5 * 60 * 1000) {
    await fetchMatches(false);
    if (state.activeView === "top_picks") await showTopPicks();
    else if (state.activeView === "parlays") await showParlays();
    else if (state.activeView === "tracker") await showTracker();
  }
});

// Auto-hide newly ended matches every 60 seconds even if page stays open
setInterval(() => {
  if (!state.matches.length) return;
  updateStatusBanner();
  renderLeaguePills();
  renderMatchList();
}, 60 * 1000);

// Boot
(async function init() {
  await fetchMatches(false);
  await showTopPicks();
})();
