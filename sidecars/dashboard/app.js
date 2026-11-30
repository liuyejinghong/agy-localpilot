(() => {
  const apiFetch = window.sidecar?.fetch
    ? window.sidecar.fetch.bind(window.sidecar)
    : window.fetch.bind(window);
  const $ = (id) => document.getElementById(id);

  const CAT_LABELS = {
    script_error: '[脚本报错]',
    flow_stall: '[流程卡死]',
    visual_ui: '[画面UI异常]',
    perf_leak: '[性能劣化]',
  };
  const WARMUP_ORDER = ['allocating_gpu', 'loading_weights', 'starting_server', 'ready'];
  const ACTIVE_WARMUP_STAGES = new Set(WARMUP_ORDER.slice(0, 3));
  const ACTIVE_POLL_MS = 1000;
  const IDLE_POLL_MS = 3000;
  const pageToken = new URLSearchParams(window.location.search).get('token') || '';

  const ui = {
    catFilter: 'all',
    lastFramePath: '',
    lastFrameStamp: 0,
    data: null,
    etag: '',
    pollTimer: 0,
    inFlight: false,
  };

  // ---------- Host theme sync (light/dark adaptive) ----------
  function syncScheme() {
    const probe = document.createElement('span');
    probe.style.cssText = 'position:absolute;visibility:hidden;color:var(--color-background, var(--background, #f7f7f8))';
    document.documentElement.appendChild(probe);
    const c = getComputedStyle(probe).color;
    probe.remove();
    const nums = (c.match(/[\d.]+/g) || []).map(Number);
    if (nums.length < 3) return;
    const scale = c.startsWith('color(') ? 1 : 255;
    const [r, g, b] = nums.slice(0, 3).map((v) => v / scale);
    const lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    const theme = lum < 0.5 ? 'dark' : 'light';
    if (document.documentElement.dataset.theme !== theme) {
      document.documentElement.dataset.theme = theme;
    }
  }
  syncScheme();
  new MutationObserver(syncScheme).observe(document.documentElement, {
    attributes: true,
    attributeFilter: ['style'],
  });

  const esc = (s) =>
    String(s ?? '').replace(/[&<>"']/g, (c) => (
      { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]
    ));

  function showToast(msg, isErr = false) {
    const el = $('toast-banner');
    if (!msg) {
      el.classList.add('hidden');
      return;
    }
    el.textContent = msg;
    el.classList.toggle('is-err', isErr);
    el.classList.remove('hidden');
    clearTimeout(showToast._t);
    showToast._t = setTimeout(() => el.classList.add('hidden'), 4200);
  }

  function setLiveStatus(kind, text) {
    const pill = $('live-pill');
    pill.classList.toggle('is-live', kind === 'live');
    pill.classList.toggle('is-err', kind === 'err');
    $('live-label').textContent = text;
  }

  function fmtSec(v) {
    if (!Number.isFinite(Number(v))) return '—';
    const n = Math.max(0, Math.round(Number(v)));
    const m = Math.floor(n / 60);
    const s = n % 60;
    return m > 0 ? `${m}m${String(s).padStart(2, '0')}s` : `${s}s`;
  }

  // ---------- Section 1: Engine & 30% Preflight ----------
  function renderPreflight(data) {
    const cfg = data?.config || { selectedTier: 'balanced', executionHost: 'auto' };
    const pf = data?.preflight;

    for (const btn of document.querySelectorAll('.tier-card')) {
      btn.classList.toggle('active', btn.dataset.tier === cfg.selectedTier);
    }

    if (pf?.hardware) {
      const hw = pf.hardware;
      const totGb = hw.totalRamGb ?? (hw.totalRamBytes / 1024 ** 3).toFixed(0);
      const avGb = hw.availRamGb ?? (hw.availRamBytes / 1024 ** 3).toFixed(1);
      $('hw-meta').textContent = `${hw.cpu || 'Host'} · ${avGb}/${totGb} GB`;
    }

    const svcBadge = $('service-badge');
    if (pf?.serviceOnline) {
      svcBadge.textContent = `决策服务在线 (${pf.health?.host || 'ready'})`;
      svcBadge.className = 'pill pill-live';
    } else {
      svcBadge.textContent = '决策服务休眠 · 0% 闲置';
      svcBadge.className = 'pill pill-muted';
    }

    if (pf?.tiers) {
      for (const tierKey of ['best', 'balanced', 'cloud']) {
        const info = pf.tiers[tierKey];
        if (!info) continue;
        const badgeEl = document.querySelector(`[data-tier-badge="${tierKey}"]`);
        const metaEl = document.querySelector(`[data-tier-meta="${tierKey}"]`);
        if (badgeEl) {
          if (tierKey === 'cloud') {
            badgeEl.textContent = pf.cloud?.apiKeyPresent ? '[云端 0% 本机]' : '[需 API Key]';
            badgeEl.className = `tier-badge ${pf.cloud?.apiKeyPresent ? 'badge-blue' : 'badge-amber'}`;
          } else if (info.localAllowed) {
            badgeEl.textContent = '[适合本机]';
            badgeEl.className = 'tier-badge badge-green';
          } else {
            badgeEl.textContent = '[本机>30% · 推荐Colab]';
            badgeEl.className = 'tier-badge badge-amber';
          }
          badgeEl.title = info.reason || '';
        }
        if (metaEl) {
          const ramTxt = info.estimatedLocalRamPct > 0 ? `${info.estimatedLocalRamPct}% RAM` : '0% RAM';
          metaEl.textContent = `${info.model || tierKey} · ${ramTxt}`;
        }
      }
    }

    // Colab auth + 4-step warmup progress
    const colab = pf?.colab;
    $('colab-auth-label').textContent = colab?.authenticated
      ? `Colab (${colab.email}) 预热进度`
      : 'Colab 预热进度（未登录）';

    const warmupStage =
      data?.activeRun?.warmupStage || pf?.health?.warmupStage || 'idle';
    const stageIdx = WARMUP_ORDER.indexOf(warmupStage);
    for (const el of document.querySelectorAll('.wstep')) {
      const idx = WARMUP_ORDER.indexOf(el.dataset.wstep);
      el.classList.remove('done', 'active');
      if (stageIdx >= 0) {
        if (idx < stageIdx || (stageIdx === WARMUP_ORDER.length - 1 && idx === stageIdx)) {
          el.classList.add('done');
        } else if (idx === stageIdx) {
          el.classList.add('active');
        }
      }
    }
  }

  // ---------- Section 2: Live Run Progress ----------
  function renderRun(data) {
    const run = data?.activeRun;
    const modeBadge = $('run-mode-badge');

    if (!run) {
      modeBadge.textContent = 'IDLE';
      modeBadge.className = 'pill pill-muted';
      $('run-timer').textContent = '— / —';
      $('run-project').textContent = '等待任务启动';
      $('run-episode').textContent = 'Ep —';
      $('run-steps').innerHTML = '<span class="section-note">无活跃步骤 · 通过 CLI 或 Skill 启动试玩</span>';
      $('run-action-name').textContent = '—';
      $('run-action-conf').textContent = '—';
      $('live-frame').classList.add('hidden');
      $('frame-empty').classList.remove('hidden');
      return;
    }

    const kind = String(run.kind || 'Verify');
    const status = String(run.status || 'running');
    modeBadge.textContent = `${kind} · ${status}`;
    modeBadge.className = `pill ${status === 'running' ? 'pill-primary' : status === 'failed' ? 'pill-warn' : 'pill-live'}`;
    $('run-timer').textContent = `${fmtSec(run.elapsedSec)} / ${fmtSec(run.budgetSec)}`;
    $('run-project').textContent = run.project || run.runId || 'Active Run';
    $('run-episode').textContent = `Ep ${run.episode ?? 1}`;

    const steps = Array.isArray(run.steps) ? run.steps : [];
    if (steps.length === 0) {
      $('run-steps').innerHTML = '<span class="section-note">执行中…</span>';
    } else {
      $('run-steps').innerHTML = steps
        .map((s) => `<span class="step-chip ${esc(s.state || 'pending')}">${esc(s.title || s.name)}</span>`)
        .join('');
    }

    const act = run.currentAction;
    if (act?.name) {
      $('run-action-name').textContent = act.name;
      const conf = Number.isFinite(Number(act.confidence))
        ? `${Math.round(Number(act.confidence) * 100)}%`
        : '—';
      const dur = Number.isFinite(Number(act.forSec)) ? `${Number(act.forSec).toFixed(1)}s` : '';
      $('run-action-conf').textContent = dur ? `conf ${conf} · ${dur}` : `conf ${conf}`;
    } else {
      $('run-action-name').textContent = '—';
      $('run-action-conf').textContent = '—';
    }

    const fp = run.latestFramePath || '';
    const img = $('live-frame');
    const empty = $('frame-empty');
    if (fp) {
      const now = Date.now();
      if (fp !== ui.lastFramePath || now - ui.lastFrameStamp > 1200) {
        ui.lastFramePath = fp;
        ui.lastFrameStamp = now;
        const tokenPart = pageToken ? `&token=${encodeURIComponent(pageToken)}` : '';
        img.src = `/api/frame?v=${now}${tokenPart}`;
        img.classList.remove('hidden');
        empty.classList.add('hidden');
      }
    } else {
      img.classList.add('hidden');
      empty.classList.remove('hidden');
    }
  }

  // ---------- Section 3: 4-Category Deduplicated Issue Feed ----------
  function renderIssues(data) {
    const issues = Array.isArray(data?.issues) ? data.issues : [];
    const counts = data?.issueCounts || {
      all: issues.length,
      script_error: 0,
      flow_stall: 0,
      visual_ui: 0,
      perf_leak: 0,
      blocker: 0,
      warning: 0,
      notice: 0,
    };

    $('issue-total-note').textContent = `${counts.all} 条`;
    const sevParts = [];
    if (counts.blocker) sevParts.push(`Blocker ${counts.blocker}`);
    if (counts.warning) sevParts.push(`Warn ${counts.warning}`);
    if (counts.notice) sevParts.push(`Notice ${counts.notice}`);
    $('issue-sev-summary').textContent = sevParts.join(' · ');

    for (const el of document.querySelectorAll('[data-cnt]')) {
      const k = el.dataset.cnt;
      el.textContent = String(counts[k] ?? 0);
    }

    const visible = ui.catFilter === 'all'
      ? issues
      : issues.filter((i) => i.category === ui.catFilter);

    const feed = $('issue-feed');
    if (visible.length === 0) {
      feed.innerHTML = '<div class="empty-note">当前过滤条件下无异常记录</div>';
      return;
    }

    feed.innerHTML = visible
      .slice(0, 60)
      .map((item) => {
        const sev = item.severity || 'warning';
        const cat = CAT_LABELS[item.category] || '[其他]';
        const tVal = Number.isFinite(Number(item.t)) ? `t=${Number(item.t).toFixed(1)}s` : '';
        const cnt = Number(item.count || 1);
        return `<div class="issue-row" title="${esc(item.signature || item.summary)}">
          <span class="sev-tag sev-${esc(sev)}">${esc(sev)}</span>
          <span class="cat-tag">${esc(cat)}</span>
          <span class="issue-summary">${esc(item.summary)}</span>
          <span class="issue-meta tabular-nums">
            <span class="dup-count">×${cnt}</span>
            <span>${esc(tVal)}</span>
          </span>
        </div>`;
      })
      .join('');
  }

  // ---------- Section 4: Telemetry Sparklines ----------
  function drawSparkline(svgId, seriesList, { minZero = false } = {}) {
    const svg = $(svgId);
    const W = 180;
    const H = 42;
    const pad = 3;
    const allVals = [];
    for (const s of seriesList) {
      for (const v of s.values) {
        if (Number.isFinite(v)) allVals.push(v);
      }
    }
    if (allVals.length < 2) {
      svg.innerHTML = `<line x1="0" y1="${H - 6}" x2="${W}" y2="${H - 6}" stroke="var(--lp-border)" stroke-dasharray="3 3" stroke-width="1"/>`;
      return;
    }

    const minV = minZero ? 0 : Math.min(...allVals);
    const maxV = Math.max(...allVals);
    const span = Math.max(0.001, maxV - minV);

    const paths = seriesList
      .map((s) => {
        const pts = [];
        const len = s.values.length;
        for (let i = 0; i < len; i++) {
          const v = s.values[i];
          if (!Number.isFinite(v)) continue;
          const x = len === 1 ? W : (i / (len - 1)) * W;
          const y = H - pad - ((v - minV) / span) * (H - pad * 2);
          pts.push(`${x.toFixed(1)},${y.toFixed(1)}`);
        }
        if (pts.length < 2) return '';
        const dash = s.dashed ? ' stroke-dasharray="3 2"' : '';
        return `<polyline fill="none" stroke="${s.color}" stroke-width="${s.width || 1.7}" stroke-linecap="round" stroke-linejoin="round"${dash} points="${pts.join(' ')}" />`;
      })
      .join('');

    svg.innerHTML = paths;
  }

  function renderTelemetry(data) {
    const list = Array.isArray(data?.telemetry) ? data.telemetry : [];
    const last = list[list.length - 1];

    if (!last) {
      $('bridge-overhead').textContent = 'Bridge — ms';
      $('val-fps').textContent = '—';
      $('val-hitch').textContent = '—';
      $('val-mem').textContent = '—';
      $('val-go').textContent = '—';
      drawSparkline('svg-fps', []);
      drawSparkline('svg-hitch', []);
      drawSparkline('svg-mem', []);
      drawSparkline('svg-go', []);
      return;
    }

    const bo = Number.isFinite(last.bridgeOverheadMs) ? `${last.bridgeOverheadMs.toFixed(2)} ms` : '— ms';
    const dl = Number.isFinite(last.decisionLatencyMs) ? ` · Decide ${Math.round(last.decisionLatencyMs)}ms` : '';
    $('bridge-overhead').textContent = `Bridge ${bo}${dl}`;

    $('val-fps').textContent = `${last.fps != null ? Math.round(last.fps) : '—'} / ${last.fps1Low != null ? Math.round(last.fps1Low) : '—'}`;
    $('val-hitch').textContent = last.maxHitchMs != null ? `${last.maxHitchMs.toFixed(1)} ms` : '—';
    $('val-mem').textContent = `${last.monoUsedMb != null ? Math.round(last.monoUsedMb) : '—'} / ${last.totalAllocMb != null ? Math.round(last.totalAllocMb) : '—'}`;
    $('val-go').textContent = `${last.goCount ?? '—'} · GC ${last.gcCount ?? '—'}`;

    drawSparkline('svg-fps', [
      { values: list.map((p) => p.fps), color: 'var(--lp-chart-1)', width: 1.8 },
      { values: list.map((p) => p.fps1Low), color: 'var(--lp-warning)', width: 1.3, dashed: true },
    ], { minZero: true });

    drawSparkline('svg-hitch', [
      { values: list.map((p) => p.maxHitchMs), color: 'var(--lp-error)', width: 1.7 },
    ], { minZero: true });

    drawSparkline('svg-mem', [
      { values: list.map((p) => p.totalAllocMb), color: 'var(--lp-chart-2)', width: 1.6 },
      { values: list.map((p) => p.monoUsedMb), color: 'var(--lp-chart-1)', width: 1.4, dashed: true },
    ], { minZero: true });

    drawSparkline('svg-go', [
      { values: list.map((p) => p.goCount), color: 'var(--lp-primary)', width: 1.7 },
    ]);
  }

  function renderAll(data) {
    ui.data = data;
    if (data?.etag) ui.etag = data.etag;
    renderPreflight(data);
    renderRun(data);
    renderIssues(data);
    renderTelemetry(data);
  }

  // ---------- Interactions ----------
  $('tier-grid').addEventListener('click', async (ev) => {
    const card = ev.target.closest('.tier-card');
    if (!card) return;
    const selectedTier = card.dataset.tier;
    try {
      const res = await apiFetch('/api/tier', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ selectedTier }),
      });
      const body = await res.json();
      if (!res.ok || body.ok === false) {
        showToast(body.error || '切换档位失败', true);
        return;
      }
      if (body.state) renderAll(body.state);
      showToast(`已切换决策档位：${selectedTier}`);
    } catch (err) {
      showToast(`切换失败：${err.message || err}`, true);
    }
  });

  $('btn-preflight-refresh').addEventListener('click', async () => {
    const ok = await pollState({ force: true });
    if (ok) {
      showToast('已刷新 30% 本机预检与 Colab 状态');
    } else {
      showToast('刷新失败，请稍后重试', true);
    }
  });

  $('btn-stop-colab').addEventListener('click', async () => {
    const btn = $('btn-stop-colab');
    btn.disabled = true;
    try {
      const res = await apiFetch('/api/colab/stop', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: '{}',
      });
      const body = await res.json();
      if (body.ok) {
        showToast(body.output || 'Colab 会话已停止');
        void pollState({ force: true });
      } else {
        showToast(body.error || '停止 Colab 失败', true);
      }
    } catch (err) {
      showToast(`停止 Colab 失败：${err.message || err}`, true);
    } finally {
      btn.disabled = false;
    }
  });

  $('issue-filters').addEventListener('click', (ev) => {
    const btn = ev.target.closest('.filter-btn');
    if (!btn) return;
    ui.catFilter = btn.dataset.cat;
    for (const b of document.querySelectorAll('.filter-btn')) {
      b.classList.toggle('active', b === btn);
    }
    if (ui.data) renderIssues(ui.data);
  });

  $('live-frame').addEventListener('error', () => {
    $('live-frame').classList.add('hidden');
    $('frame-empty').classList.remove('hidden');
  });

  // ---------- Visibility-gated ETag state sync (gateway-safe, 0% hidden CPU) ----------
  function isRunActive(data) {
    if (data?.activeRun?.status === 'running') return true;
    const stage = data?.activeRun?.warmupStage || data?.preflight?.health?.warmupStage || '';
    return ACTIVE_WARMUP_STAGES.has(stage);
  }

  function clearPollTimer() {
    if (ui.pollTimer) {
      clearTimeout(ui.pollTimer);
      ui.pollTimer = 0;
    }
  }

  async function pollState({ force = false } = {}) {
    clearPollTimer();
    if (!force && document.visibilityState === 'hidden') return false;
    if (ui.inFlight) return false;
    ui.inFlight = true;

    let ok = false;
    let delay = IDLE_POLL_MS;
    try {
      const url = force
        ? '/api/state?force=1'
        : `/api/state${ui.etag ? `?etag=${encodeURIComponent(ui.etag)}` : ''}`;
      const fetchOpts = { method: 'GET' };
      if (typeof AbortSignal?.timeout === 'function') {
        fetchOpts.signal = AbortSignal.timeout(8000);
      }
      const res = await apiFetch(url, fetchOpts);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const body = await res.json();
      if (body?.etag) ui.etag = body.etag;
      if (!body?.unchanged) {
        renderAll(body);
      }
      const active = isRunActive(ui.data);
      setLiveStatus('live', active ? '实时' : '就绪');
      if (!ui.data?.preflight) {
        delay = 600;
      } else {
        delay = active ? ACTIVE_POLL_MS : IDLE_POLL_MS;
      }
      ok = true;
    } catch {
      setLiveStatus('err', '重连中');
      delay = IDLE_POLL_MS;
    } finally {
      ui.inFlight = false;
      if (document.visibilityState !== 'hidden') {
        ui.pollTimer = setTimeout(() => void pollState(), delay);
      }
    }
    return ok;
  }

  document.addEventListener('visibilitychange', () => {
    if (document.visibilityState === 'visible') {
      void pollState();
    } else {
      clearPollTimer();
    }
  });

  window.addEventListener('focus', () => {
    if (document.visibilityState !== 'hidden') {
      void pollState();
    }
  });

  // Paint shell synchronously and defer first network fetch until after window.load
  // so Antigravity's iframe.onload fires immediately without waiting on API calls.
  renderAll({ config: { selectedTier: 'cloud', executionHost: 'auto' }, issues: [], telemetry: [] });
  if (document.readyState === 'complete') {
    void pollState();
  } else {
    window.addEventListener('load', () => void pollState(), { once: true });
  }
})();
