const IS_LOCAL_API =
  window.location.hostname === "127.0.0.1" ||
  window.location.hostname === "localhost";

const state = {
  matches: [],
  leagues: [],
  selectedLeague: "ALL",
  searchQuery: "",
  selectedMatchId: null,
  activeView: "top_picks", // "matches" | "top_picks" | "parlays" | "match"
  topPicks: [],
  staticSnapshot: null,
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
  mobileNav: document.getElementById("mobileNav"),
};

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
    state.leagues = data.leagues || [];

    const mInfo = data.model || {};
    const histCount = mInfo.total_historical_matches || 0;
    const ensCount = mInfo.ensemble_models || 5;
    const hcAcc = mInfo.high_consensus_accuracy_1x2 ? ` · 高共識驗證 ${mInfo.high_consensus_accuracy_1x2}%` : "";
    const updTime = fmtHktTime(data.fetched_at);
    const modeTag = IS_LOCAL_API ? "即時連線" : "雲端自動同步";
    els.statusLine.textContent = `7 玩法${modeTag} · ${data.total} 場 · ${ensCount} 模型深度訓練 ${histCount.toLocaleString()} 場${hcAcc}（${updTime}）`;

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
  const pills = [
    `<button class="pill ${state.selectedLeague === "ALL" ? "active" : ""}" data-league="ALL">全部 (${state.matches.length})</button>`,
    ...state.leagues.map(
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
  const q = state.searchQuery.trim().toLowerCase();
  return state.matches.filter((m) => {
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
  const list = getFilteredMatches();
  els.matchCountText.textContent = `顯示 ${list.length} / ${state.matches.length} 場賽事`;

  if (!list.length) {
    els.matchList.innerHTML = `<div class="loading-box">搵唔到符合條件嘅賽事</div>`;
    return;
  }

  els.matchList.innerHTML = list
    .map((m) => {
      const had = m.odds?.HAD;
      const isSelected = m.id === state.selectedMatchId;
      const liveTag = m.inplay ? `<span class="live-tag">即場</span>` : "";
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
            <div>${liveTag} ${fmtKickOff(m.kickOffTime)}</div>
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
  els.contentPane.innerHTML = `<div class="loading-box">正在以 5 模型深度集成 ML 掃描全部球賽...</div>`;
  try {
    let data;
    if (IS_LOCAL_API) {
      const res = await fetch("/api/top-picks?limit=8");
      data = await res.json();
    } else {
      if (!state.staticSnapshot) await fetchStaticSnapshot();
      data = state.staticSnapshot.top_picks || { picks: [], total_scanned: 0 };
    }
    state.topPicks = data.picks || [];

    if (!state.topPicks.length) {
      els.contentPane.innerHTML = `<div class="loading-box">暫時未有足夠開盤賽事，請直接揀一場球賽分析。</div>`;
      return;
    }

    els.contentPane.innerHTML = `
      <div class="section-heading">
        <div>
          <h2>今日精選高信心重心（共掃描 ${data.total_scanned} 場）</h2>
          <p>由 6 季大數據訓練嘅 5 模型深度集成交叉驗證，優先揀出模型高度一致、正值搏率（+EV）嘅場次。撳任何一張卡睇完整 7 玩法拆解。</p>
        </div>
        <button class="btn btn-emerald desktop-only" id="inlineParlayBtn" type="button">睇智能過關組合 →</button>
      </div>
      <div class="top-picks-grid">
        ${state.topPicks
          .map(
            (p) => `
          <div class="tp-card" data-id="${esc(p.match_id)}">
            <div class="tp-top">
              <span><strong style="color:var(--gold)">${esc(p.frontEndId)}</strong> · ${esc(p.tournament.name_ch)}</span>
              <span>${fmtKickOff(p.kickOffTime)}</span>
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
            <div class="tp-reason">${esc(p.top_reason)}</div>
          </div>
        `
          )
          .join("")}
      </div>
    `;

    document.getElementById("inlineParlayBtn")?.addEventListener("click", showParlays);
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
  els.contentPane.innerHTML = `<div class="loading-box">正在以 5 模型共識引擎篩選最穩陣嘅過關組合（2串1 / 3串1 / 4串1）...</div>`;

  try {
    let data;
    if (IS_LOCAL_API) {
      const res = await fetch("/api/parlays");
      data = await res.json();
    } else {
      if (!state.staticSnapshot) await fetchStaticSnapshot();
      data = state.staticSnapshot.parlays || { parlays: [], total_scanned: 0, stable_matches_found: 0 };
    }
    const parlays = data.parlays || [];

    if (!parlays.length) {
      els.contentPane.innerHTML = `<div class="loading-box">目前未開波嘅高共識賽事不足以組成過關，建議直接揀單場分析。</div>`;
      return;
    }

    els.contentPane.innerHTML = `
      <div class="section-heading">
        <div>
          <h2>智能過關組合提議（已過濾分歧場）</h2>
          <p>從 ${data.total_scanned} 場未開波賽事中，嚴格篩選出 ${data.stable_matches_found} 場模型意見一致嘅比賽，每場只取最穩一關避免關聯風險。撳任何一關即睇該場詳細分析。</p>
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

async function selectMatch(matchId) {
  state.activeView = "match";
  state.selectedMatchId = matchId;
  setMobilePane("match");
  renderMatchList();
  els.contentPane.innerHTML = `<div class="loading-box">正在以 5 模型深度集成分析球賽數據、7 大玩法同各盤口值搏率...</div>`;

  try {
    let data;
    if (IS_LOCAL_API) {
      const res = await fetch(`/api/matches/${encodeURIComponent(matchId)}/analyze`);
      if (!res.ok) throw new Error("無法分析呢場賽事");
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
    const formHtml = (t.recent_form || []).length
      ? t.recent_form
          .map((f) => {
            const ch = f.res === "W" ? "勝" : f.res === "D" ? "和" : "負";
            return `<span class="f-badge f-${f.res}" title="${esc(f.date)} vs ${esc(f.opponent)} (${esc(f.score)})">${ch}</span>`;
          })
          .join("")
      : `<span style="font-size:12px;color:var(--text-dim)">暫無近 5 場詳細紀錄</span>`;

    return `
      <div class="team-box">
        <h4>${sideLabel}：${esc(t.name_ch)} <span style="font-size:12px;font-weight:400;color:var(--text-muted)">${esc(t.name_en)}</span></h4>
        <div class="stat-row"><span>聯賽排名</span><strong>${t.rank ? `第 ${t.rank} 位 / ${t.total_teams}` : "未收錄"}</strong></div>
        <div class="stat-row"><span>今季戰績 / 積分</span><strong>${t.record ? `${t.record} (${t.points}分)` : "未收錄"}</strong></div>
        <div class="stat-row"><span>場均入球 / 失球</span><strong>${t.gf_pg !== null ? `${t.gf_pg} 入 / ${t.ga_pg} 失` : "未收錄"}</strong></div>
        <div class="stat-row"><span>備戰休息日數</span><strong>${t.rest_days ? `${t.rest_days} 日` : "未收錄"}</strong></div>
        <div class="stat-row"><span>場均開出角球</span><strong>${t.avg_corners_for !== null && t.avg_corners_for !== undefined ? `${t.avg_corners_for} 個` : "未收錄"}</strong></div>
        <div class="stat-row"><span>實力評分 (Elo)</span><strong>${t.elo ? t.elo : "未收錄"}</strong></div>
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
          ${m.inplay ? `<span class="live-tag">即場進行中</span>` : ""}
        </div>
        <h2 class="match-title-big">${esc(m.homeTeam.name_ch)} <span style="color:var(--text-dim);font-weight:400">vs</span> ${esc(m.awayTeam.name_ch)}</h2>
        <div class="match-sub-en">${esc(m.homeTeam.name_en)} vs ${esc(m.awayTeam.name_en)}</div>
      </div>
      <div style="display:flex;gap:6px;flex-wrap:wrap">
        <span class="badge ${cons.stable ? "badge-green" : "badge-warn"}">${esc(cons.label || "模型共識")}</span>
        <span class="badge badge-blue">${esc(d.data_coverage.badge)}</span>
      </div>
    </div>

    <!-- Primary Recommendation Banner -->
    <div class="hero-pick-card">
      <div class="hero-pick-top">
        <div>
          <div class="hero-tag">AI 5 模型深度集成首選 · ${bp ? esc(bp.market_ch) : "綜合分析"}</div>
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
        <div class="kpi-item"><div class="kpi-label">兩隊都有入球</div><div class="kpi-val" style="color:var(--blue)">${p.btts_yes}%</div></div>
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
  } else if (state.activeView === "top_picks") {
    await showTopPicks();
  }
});

els.btnTopPicks.addEventListener("click", showTopPicks);
els.btnParlays.addEventListener("click", showParlays);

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
      }
    });
  });
}

// Boot
(async function init() {
  await fetchMatches(false);
  await showTopPicks();
})();
