/**
 * Event-driven, stat-gated incremental reader for Contract C (~/.cache/agy-localpilot/).
 *
 * Uses fs.watch + incremental byte offsets with ZERO background polling timers
 * so the sidecar consumes 0.0% CPU when idle and stays well under 30 MB RSS.
 */
import { EventEmitter } from 'node:events';
import {
  closeSync,
  existsSync,
  mkdirSync,
  openSync,
  readFileSync,
  readSync,
  statSync,
  watch,
} from 'node:fs';
import { join } from 'node:path';
import {
  getActiveRunPath,
  getCacheDir,
  getConfigPath,
  getRunDir,
  getRunIssuesPath,
  getRunTelemetryPath,
  getRunsDir,
  getStateDir,
  isSafeRunId,
  readConfig,
  readJsonSafe,
} from './paths.mjs';

const MAX_TELEMETRY_POINTS = 120;
const SEVERITY_RANK = { blocker: 0, warning: 1, notice: 2 };
const VALID_CATEGORIES = new Set([
  'script_error',
  'flow_stall',
  'visual_ui',
  'perf_leak',
]);

function safeStat(filePath) {
  try {
    const st = statSync(filePath);
    return { mtimeMs: st.mtimeMs, size: st.size, fp: `${st.mtimeMs}:${st.size}` };
  } catch {
    return null;
  }
}

function readAppendedLines(filePath, state) {
  const st = safeStat(filePath);
  if (!st) {
    const hadData = state.offset > 0 || state.partial.length > 0;
    state.offset = 0;
    state.partial = '';
    return { reset: hadData, lines: [] };
  }

  let reset = false;
  if (st.size < state.offset) {
    // File was truncated or recreated
    state.offset = 0;
    state.partial = '';
    reset = true;
  }
  if (st.size === state.offset) {
    return { reset, lines: [] };
  }

  const delta = st.size - state.offset;
  const buf = Buffer.allocUnsafe(delta);
  let fd;
  try {
    fd = openSync(filePath, 'r');
    const bytesRead = readSync(fd, buf, 0, delta, state.offset);
    state.offset += bytesRead;
    const chunk = state.partial + buf.subarray(0, bytesRead).toString('utf-8');
    const parts = chunk.split('\n');
    state.partial = parts.pop() || '';
    const lines = [];
    for (const raw of parts) {
      const trimmed = raw.trim();
      if (!trimmed) continue;
      try {
        lines.push(JSON.parse(trimmed));
      } catch {
        // Ignore malformed partial JSONL line
      }
    }
    return { reset, lines };
  } catch {
    return { reset, lines: [] };
  } finally {
    if (fd !== undefined) {
      try {
        closeSync(fd);
      } catch {
        // ignore
      }
    }
  }
}

export function createRunStore({ cacheDir = getCacheDir() } = {}) {
  const emitter = new EventEmitter();
  let configFp = '';
  let activeRunFp = '';
  let config = readConfig(cacheDir);
  let activeRun = null;
  let currentRunId = null;

  const issuesReader = { offset: 0, partial: '' };
  const telemetryReader = { offset: 0, partial: '' };
  const issuesMap = new Map();
  let telemetry = [];

  const watchers = new Map();
  let debounceTimer = null;
  let closed = false;

  function resetRunBuffers(nextRunId) {
    currentRunId = nextRunId;
    issuesReader.offset = 0;
    issuesReader.partial = '';
    telemetryReader.offset = 0;
    telemetryReader.partial = '';
    issuesMap.clear();
    telemetry = [];
  }

  function ingestIssue(item) {
    if (!item || typeof item !== 'object') return;
    const category = VALID_CATEGORIES.has(item.category) ? item.category : 'script_error';
    const severity = item.severity in SEVERITY_RANK ? item.severity : 'warning';
    const signature = String(item.signature || item.summary || `${category}:unknown`).slice(0, 160);
    const dedupKey = `${category}:${signature}`;
    const prev = issuesMap.get(dedupKey);
    const incomingCount = Number.isFinite(Number(item.count)) ? Math.max(1, Number(item.count)) : 1;

    if (!prev) {
      issuesMap.set(dedupKey, {
        ts: item.ts || new Date().toISOString(),
        t: Number.isFinite(Number(item.t)) ? Number(item.t) : 0,
        category,
        severity,
        signature,
        summary: String(item.summary || signature),
        count: incomingCount,
        framePath: item.framePath || null,
      });
      return;
    }

    // Merge deduplicated issue: keep higher severity, latest timestamp, accumulate/take max count
    const bestSev =
      (SEVERITY_RANK[severity] ?? 9) < (SEVERITY_RANK[prev.severity] ?? 9)
        ? severity
        : prev.severity;
    issuesMap.set(dedupKey, {
      ...prev,
      ts: item.ts || prev.ts,
      t: Number.isFinite(Number(item.t)) ? Number(item.t) : prev.t,
      severity: bestSev,
      summary: item.summary ? String(item.summary) : prev.summary,
      count: incomingCount > prev.count ? incomingCount : prev.count + 1,
      framePath: item.framePath || prev.framePath,
    });
  }

  function ingestTelemetry(item) {
    if (!item || typeof item !== 'object') return;
    telemetry.push({
      ts: item.ts || null,
      t: Number.isFinite(Number(item.t)) ? Number(item.t) : telemetry.length,
      fps: Number.isFinite(Number(item.fps)) ? Number(item.fps) : null,
      fps1Low: Number.isFinite(Number(item.fps1Low)) ? Number(item.fps1Low) : null,
      maxHitchMs: Number.isFinite(Number(item.maxHitchMs)) ? Number(item.maxHitchMs) : null,
      monoUsedMb: Number.isFinite(Number(item.monoUsedMb)) ? Number(item.monoUsedMb) : null,
      totalAllocMb: Number.isFinite(Number(item.totalAllocMb)) ? Number(item.totalAllocMb) : null,
      goCount: Number.isFinite(Number(item.goCount)) ? Number(item.goCount) : null,
      gcCount: Number.isFinite(Number(item.gcCount)) ? Number(item.gcCount) : null,
      bridgeOverheadMs: Number.isFinite(Number(item.bridgeOverheadMs))
        ? Number(item.bridgeOverheadMs)
        : null,
      decisionLatencyMs: Number.isFinite(Number(item.decisionLatencyMs))
        ? Number(item.decisionLatencyMs)
        : null,
    });
    if (telemetry.length > MAX_TELEMETRY_POINTS) {
      telemetry.splice(0, telemetry.length - MAX_TELEMETRY_POINTS);
    }
  }

  function syncRunWatcher() {
    if (closed) return;
    const prevRunKey = 'activeRunDir';
    const existing = watchers.get(prevRunKey);
    if (!currentRunId) {
      if (existing) {
        existing.watcher.close();
        watchers.delete(prevRunKey);
      }
      return;
    }
    const dir = getRunDir(currentRunId, cacheDir);
    if (existing && existing.dir === dir) return;
    if (existing) {
      existing.watcher.close();
      watchers.delete(prevRunKey);
    }
    if (existsSync(dir)) {
      try {
        const w = watch(dir, { persistent: false }, () => scheduleRefresh());
        w.on('error', () => {});
        watchers.set(prevRunKey, { dir, watcher: w });
      } catch {
        // Ignore watch errors on transient directories
      }
    }
  }

  function refresh() {
    let changed = false;

    const cfgPath = getConfigPath(cacheDir);
    const nextCfgFp = safeStat(cfgPath)?.fp || '';
    if (nextCfgFp !== configFp) {
      configFp = nextCfgFp;
      config = readConfig(cacheDir);
      changed = true;
    }

    const activePath = getActiveRunPath(cacheDir);
    const nextRunFp = safeStat(activePath)?.fp || '';
    if (nextRunFp !== activeRunFp) {
      activeRunFp = nextRunFp;
      activeRun = readJsonSafe(activePath, null);
      changed = true;
    }

    const rawRunId = activeRun?.runId ? String(activeRun.runId) : null;
    const nextRunId = rawRunId && isSafeRunId(rawRunId) ? rawRunId : null;
    if (nextRunId !== currentRunId) {
      resetRunBuffers(nextRunId);
      changed = true;
    }

    if (currentRunId) {
      const issuesRes = readAppendedLines(getRunIssuesPath(currentRunId, cacheDir), issuesReader);
      if (issuesRes.reset) {
        issuesMap.clear();
        changed = true;
      }
      if (issuesRes.lines.length > 0) {
        for (const item of issuesRes.lines) ingestIssue(item);
        changed = true;
      }

      const telRes = readAppendedLines(
        getRunTelemetryPath(currentRunId, cacheDir),
        telemetryReader
      );
      if (telRes.reset) {
        telemetry = [];
        changed = true;
      }
      if (telRes.lines.length > 0) {
        for (const item of telRes.lines) ingestTelemetry(item);
        changed = true;
      }
    }

    syncRunWatcher();
    return changed;
  }

  function scheduleRefresh() {
    if (closed || debounceTimer) return;
    debounceTimer = setTimeout(() => {
      debounceTimer = null;
      if (closed) return;
      if (refresh()) {
        emitter.emit('change', getSnapshot());
      }
    }, 60);
    debounceTimer.unref?.();
  }

  function startWatching() {
    if (closed) return;
    try {
      mkdirSync(getStateDir(cacheDir), { recursive: true });
      mkdirSync(getRunsDir(cacheDir), { recursive: true });
    } catch {
      // Ignore permission errors in read-only sandboxes
    }

    const dirsToWatch = [
      ['cacheRoot', cacheDir],
      ['stateDir', getStateDir(cacheDir)],
      ['runsDir', getRunsDir(cacheDir)],
    ];
    for (const [key, dir] of dirsToWatch) {
      if (watchers.has(key) || !existsSync(dir)) continue;
      try {
        const w = watch(dir, { persistent: false }, () => scheduleRefresh());
        w.on('error', () => {});
        watchers.set(key, { dir, watcher: w });
      } catch {
        // Ignore watch errors
      }
    }
    refresh();
    syncRunWatcher();
  }

  function getSnapshot() {
    const issues = [...issuesMap.values()].sort((a, b) => {
      const sa = SEVERITY_RANK[a.severity] ?? 9;
      const sb = SEVERITY_RANK[b.severity] ?? 9;
      if (sa !== sb) return sa - sb;
      return (b.t || 0) - (a.t || 0);
    });

    const issueCounts = {
      all: issues.length,
      script_error: 0,
      flow_stall: 0,
      visual_ui: 0,
      perf_leak: 0,
      blocker: 0,
      warning: 0,
      notice: 0,
    };
    for (const issue of issues) {
      if (issue.category in issueCounts) issueCounts[issue.category] += 1;
      if (issue.severity in issueCounts) issueCounts[issue.severity] += 1;
    }

    return {
      config,
      activeRun,
      issues,
      issueCounts,
      telemetry,
      updatedAt: new Date().toISOString(),
    };
  }

  function close() {
    closed = true;
    if (debounceTimer) {
      clearTimeout(debounceTimer);
      debounceTimer = null;
    }
    for (const entry of watchers.values()) {
      try {
        entry.watcher.close();
      } catch {
        // ignore
      }
    }
    watchers.clear();
    emitter.removeAllListeners();
  }

  // Initial synchronous load
  refresh();

  return {
    getSnapshot,
    refresh,
    startWatching,
    close,
    on: (ev, cb) => emitter.on(ev, cb),
    off: (ev, cb) => emitter.off(ev, cb),
  };
}

export function readDecisionUsageSummary(cacheDir = getCacheDir()) {
  const ledgerPath = join(cacheDir, 'decision_usage.jsonl');
  const summary = {
    ledgerPath,
    calls: 0,
    totalInputTokens: 0,
    totalEstimatedCostUsd: 0,
    byModel: {},
    lastCallAt: null,
  };
  if (!existsSync(ledgerPath)) return summary;
  try {
    const raw = readFileSync(ledgerPath, 'utf-8');
    for (const line of raw.split('\n')) {
      const trimmed = line.trim();
      if (!trimmed) continue;
      let rec;
      try {
        rec = JSON.parse(trimmed);
      } catch {
        continue;
      }
      if (!rec || typeof rec !== 'object') continue;
      const model = String(rec.model || 'gemini-decision-1');
      const tok = Number.isFinite(Number(rec.inputTokens)) ? Math.max(0, Number(rec.inputTokens)) : 0;
      const cost = Number.isFinite(Number(rec.estimatedCostUsd)) ? Math.max(0, Number(rec.estimatedCostUsd)) : 0;
      summary.calls += 1;
      summary.totalInputTokens += tok;
      summary.totalEstimatedCostUsd += cost;
      if (rec.ts) summary.lastCallAt = String(rec.ts);
      if (!summary.byModel[model]) {
        summary.byModel[model] = { calls: 0, inputTokens: 0, estimatedCostUsd: 0 };
      }
      summary.byModel[model].calls += 1;
      summary.byModel[model].inputTokens += tok;
      summary.byModel[model].estimatedCostUsd += cost;
    }
    summary.totalEstimatedCostUsd = Number(summary.totalEstimatedCostUsd.toFixed(8));
    for (const m of Object.keys(summary.byModel)) {
      summary.byModel[m].estimatedCostUsd = Number(summary.byModel[m].estimatedCostUsd.toFixed(8));
    }
  } catch {
    return summary;
  }
  return summary;
}
