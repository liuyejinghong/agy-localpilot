#!/usr/bin/env node
/**
 * agy-localpilot CLI
 *
 * Commands:
 *   doctor   Inspect 30% machine preflight, Colab OAuth, decision service, venv, and plugin link
 *   tier     Get or set selectedTier (best|balanced|cloud) and executionHost (auto|local|colab|cloud)
 *   start    Start the local Python decision server on demand (port 18910)
 *   probe    Run a single interactive playtest probe (delegates to Python runner)
 *   regress  Run a regression playtest suite (delegates to Python runner)
 *   stop     Stop Colab GPU sessions and/or local decision server
 *   status   Show Contract C active run, deduplicated issue counts, telemetry, and service health
 */
import { spawn, spawnSync } from 'node:child_process';
import { existsSync, lstatSync, readlinkSync } from 'node:fs';
import { homedir } from 'node:os';
import { join } from 'node:path';
import {
  PLUGIN_ROOT,
  VALID_HOSTS,
  VALID_TIERS,
  getCacheDir,
  getDecisionUrl,
  getPythonVenvBin,
  readConfig,
  readPluginVersion,
  writeConfig,
} from '../core/paths.mjs';
import {
  fetchDecisionHealth,
  getPreflight,
  stopColabSessions,
  syncDecisionTier,
} from '../core/preflight.mjs';
import { createRunStore } from '../core/store.mjs';

const USAGE = `agy-localpilot v${readPluginVersion()} - Zero-idle-overhead game playtesting pilot

Usage:
  agy-localpilot doctor [--force] [--json]
  agy-localpilot tier [best|balanced|cloud] [--host auto|local|colab|cloud] [--json]
  agy-localpilot start [--tier best|balanced|cloud] [--host auto|local|colab|cloud] [--json]
  agy-localpilot run --harness <harness.py[:symbol]> [--bridge-json <path>|--project <dir>] [--mode verify|goal|explore|regress] [--budget <sec>] [--resume] [--no-decision] [--json] [extra args...]
  agy-localpilot play <look|click|hover|drag|scroll|key|type|wait|sweep|reflect|memory|audit|aesthetic-pack|critique> [--bridge-json <path>|--project <dir>] [--grid] [--out <dir>] [--json] ...
  agy-localpilot probe [--bridge-json <path>|--project <dir>] [--mode verify|goal|explore|regress] [--budget <sec>] [--json] [extra args...]
  agy-localpilot regress [--project <dir>] [--suite <suite.py[:symbol]>] [--budget <sec>] [--json] [extra args...]
  agy-localpilot stop [--colab] [--session <name>] [--all] [--json]
  agy-localpilot status [--json]
`;

function parseArgs(argv, { valueFlags = [], boolFlags = [], passUnknown = false } = {}) {
  const valueSet = new Set(valueFlags);
  const boolSet = new Set(boolFlags);
  const opts = {};
  const positionals = [];
  const passthrough = [];

  let i = 0;
  while (i < argv.length) {
    const tok = argv[i];
    if (tok === '--') {
      passthrough.push(...argv.slice(i + 1));
      break;
    }
    if (tok.startsWith('--')) {
      const eq = tok.indexOf('=');
      const key = eq >= 0 ? tok.slice(2, eq) : tok.slice(2);
      const inlineVal = eq >= 0 ? tok.slice(eq + 1) : undefined;
      if (boolSet.has(key)) {
        opts[key] = inlineVal === undefined ? true : inlineVal !== 'false';
        i += 1;
        continue;
      }
      if (valueSet.has(key)) {
        let val = inlineVal;
        if (val === undefined) {
          i += 1;
          if (i >= argv.length) throw new Error(`Missing value for --${key}`);
          val = argv[i];
        }
        opts[key] = val;
        i += 1;
        continue;
      }
      if (passUnknown) {
        passthrough.push(tok);
        i += 1;
        continue;
      }
      throw new Error(`Unknown option: --${key}`);
    }
    positionals.push(tok);
    i += 1;
  }
  return { opts, positionals, passthrough };
}

function checkPluginSymlink() {
  const linkPath = join(homedir(), '.gemini', 'config', 'plugins', 'agy-localpilot');
  try {
    const st = lstatSync(linkPath);
    const target = st.isSymbolicLink() ? readlinkSync(linkPath) : linkPath;
    return { installed: true, linkPath, target, isSymlink: st.isSymbolicLink() };
  } catch {
    return { installed: false, linkPath, target: null, isSymlink: false };
  }
}

async function cmdDoctor(argv) {
  const { opts } = parseArgs(argv, { boolFlags: ['force', 'json', 'help'] });
  if (opts.help) {
    process.stdout.write(USAGE);
    return 0;
  }
  const [preflight, config, pluginLink] = await Promise.all([
    getPreflight({ force: Boolean(opts.force) }),
    Promise.resolve(readConfig()),
    Promise.resolve(checkPluginSymlink()),
  ]);
  const pyBin = getPythonVenvBin();
  const report = {
    version: readPluginVersion(),
    cacheDir: getCacheDir(),
    decisionUrl: getDecisionUrl(),
    config,
    pluginLink,
    pythonVenv: { path: pyBin, exists: existsSync(pyBin) },
    preflight,
  };

  if (opts.json) {
    process.stdout.write(JSON.stringify(report, null, 2) + '\n');
    return 0;
  }

  const hw = preflight.hardware || {};
  const lines = [
    `Agy LocalPilot Doctor (v${report.version})`,
    `Hardware:   ${hw.cpu || 'unknown'} | RAM ${hw.availRamGb ?? '?'} / ${hw.totalRamGb ?? '?'} GB available`,
    `Service:    ${preflight.serviceOnline ? `online (${report.decisionUrl})` : `sleeping (${report.decisionUrl}, 0 idle Python processes)`} [${preflight.source}]`,
    `Config:     tier=${config.selectedTier}, host=${config.executionHost}`,
    `Colab Auth: ${preflight.colab?.authenticated ? `authenticated (${preflight.colab.email}, expires ${preflight.colab.expiresIn || 'n/a'})` : `unavailable (${preflight.colab?.error || 'not signed in'})`}`,
    `Cloud Key:  ${preflight.cloud?.apiKeyPresent ? 'present' : 'not set (GOOGLE_API_KEY / GEMINI_API_KEY)'}`,
    `Python:     ${report.pythonVenv.exists ? pyBin : `missing (${pyBin})`}`,
    `Plugin:     ${pluginLink.installed ? `${pluginLink.linkPath} -> ${pluginLink.target}` : 'not linked'}`,
    '',
    '30% Developer-Machine Preflight Tiers:',
  ];
  for (const key of ['best', 'balanced', 'cloud']) {
    const t = preflight.tiers?.[key];
    if (!t) continue;
    const mark = config.selectedTier === key ? '*' : ' ';
    const badge = key === 'cloud'
      ? '[云端 0% 本机]'
      : t.localAllowed
        ? '[适合本机]'
        : '[本机>30% · 推荐Colab]';
    lines.push(` ${mark} ${key.padEnd(8)} ${badge} -> host=${t.recommendedHost} | ${t.model} (${t.estimatedLocalRamPct}% RAM, ${t.estimatedGpuDutyPct}% GPU)`);
    lines.push(`            ${t.reason}`);
  }
  process.stdout.write(lines.join('\n') + '\n');
  return 0;
}

async function cmdTier(argv) {
  const { opts, positionals } = parseArgs(argv, {
    valueFlags: ['host'],
    boolFlags: ['json', 'help'],
  });
  if (opts.help) {
    process.stdout.write(USAGE);
    return 0;
  }

  let cfg = readConfig();
  const patch = {};
  if (positionals[0]) {
    const tier = positionals[0].trim();
    if (!VALID_TIERS.has(tier)) {
      throw new Error(`Invalid tier "${tier}". Expected one of: best, balanced, cloud`);
    }
    patch.selectedTier = tier;
  }
  if (opts.host) {
    const host = opts.host.trim();
    if (!VALID_HOSTS.has(host)) {
      throw new Error(`Invalid host "${host}". Expected one of: auto, local, colab, cloud`);
    }
    patch.executionHost = host;
  }
  let serverSynced = false;
  if (Object.keys(patch).length > 0) {
    cfg = writeConfig(patch);
    const syncRes = await syncDecisionTier(cfg);
    serverSynced = syncRes.synced;
  }

  if (opts.json) {
    process.stdout.write(JSON.stringify({ ...cfg, serverSynced }, null, 2) + '\n');
  } else {
    const syncSuffix = serverSynced ? ' (synced to live decision server)' : '';
    process.stdout.write(`selectedTier=${cfg.selectedTier} executionHost=${cfg.executionHost}${syncSuffix}\n`);
  }
  return 0;
}

async function cmdStatus(argv) {
  const { opts } = parseArgs(argv, { boolFlags: ['json', 'help'] });
  if (opts.help) {
    process.stdout.write(USAGE);
    return 0;
  }
  const store = createRunStore();
  const snapshot = store.getSnapshot();
  store.close();
  const health = await fetchDecisionHealth();
  const out = {
    version: readPluginVersion(),
    decisionService: health,
    ...snapshot,
  };

  if (opts.json) {
    process.stdout.write(JSON.stringify(out, null, 2) + '\n');
    return 0;
  }

  const run = snapshot.activeRun;
  const lastTel = snapshot.telemetry[snapshot.telemetry.length - 1];
  const lines = [
    `Agy LocalPilot Status (v${out.version})`,
    `Config:   tier=${snapshot.config.selectedTier}, host=${snapshot.config.executionHost}`,
    `Decision: ${health.online ? `online (${health.data?.model || 'ready'}, host=${health.data?.host || 'local'})` : 'sleeping'}`,
    `Run:      ${run ? `${run.runId} | ${run.kind || 'Verify'} | ${run.status || 'running'} | ep=${run.episode ?? 1} | ${run.elapsedSec ?? 0}s/${run.budgetSec ?? '?'}s` : '(idle)'}`,
    `Issues:   total=${snapshot.issueCounts.all} (blocker=${snapshot.issueCounts.blocker}, warning=${snapshot.issueCounts.warning}, notice=${snapshot.issueCounts.notice})`,
    `Perf:     ${lastTel ? `FPS=${lastTel.fps ?? '-'} (1%Low=${lastTel.fps1Low ?? '-'}) | Hitch=${lastTel.maxHitchMs ?? '-'}ms | Mem=${lastTel.monoUsedMb ?? '-'}/${lastTel.totalAllocMb ?? '-'}MB | Bridge=${lastTel.bridgeOverheadMs ?? '-'}ms` : '(no telemetry)'}`,
  ];
  process.stdout.write(lines.join('\n') + '\n');
  return 0;
}

async function cmdStart(argv) {
  const { opts } = parseArgs(argv, {
    valueFlags: ['tier', 'host'],
    boolFlags: ['json', 'help'],
  });
  if (opts.help) {
    process.stdout.write(USAGE);
    return 0;
  }
  if (opts.tier || opts.host) {
    const patch = {};
    if (opts.tier) {
      if (!VALID_TIERS.has(opts.tier)) throw new Error(`Invalid tier: ${opts.tier}`);
      patch.selectedTier = opts.tier;
    }
    if (opts.host) {
      if (!VALID_HOSTS.has(opts.host)) throw new Error(`Invalid host: ${opts.host}`);
      patch.executionHost = opts.host;
    }
    writeConfig(patch);
  }

  const existing = await fetchDecisionHealth();
  if (existing.online) {
    const res = { ok: true, alreadyRunning: true, url: getDecisionUrl(), health: existing.data };
    process.stdout.write(opts.json ? JSON.stringify(res, null, 2) + '\n' : `Decision service already online at ${res.url}\n`);
    return 0;
  }

  const pyBin = getPythonVenvBin();
  if (!existsSync(pyBin)) {
    const res = { ok: false, error: `Python venv not found at ${pyBin}` };
    process.stdout.write(opts.json ? JSON.stringify(res, null, 2) + '\n' : `Error: ${res.error}\n`);
    return 1;
  }

  const cfg = readConfig();
  const serverArgs = ['-m', 'localpilot.decision.server', '--tier', cfg.selectedTier];
  if (cfg.executionHost && cfg.executionHost !== 'auto') {
    serverArgs.push('--backend-host', cfg.executionHost);
  }

  const child = spawn(pyBin, serverArgs, {
    cwd: join(PLUGIN_ROOT, 'python'),
    detached: true,
    stdio: 'ignore',
  });
  child.unref();

  // Wait up to 4s for health check
  let health = { online: false, data: null };
  for (let i = 0; i < 16; i++) {
    await new Promise((r) => setTimeout(r, 250));
    health = await fetchDecisionHealth({ timeoutMs: 400 });
    if (health.online) break;
  }

  const res = {
    ok: health.online,
    pid: child.pid,
    url: getDecisionUrl(),
    health: health.data,
    error: health.online ? null : 'Decision server did not become healthy within 4s',
  };
  if (opts.json) {
    process.stdout.write(JSON.stringify(res, null, 2) + '\n');
  } else if (res.ok) {
    process.stdout.write(`Decision service started (pid=${child.pid}) at ${res.url}\n`);
  } else {
    process.stderr.write(`Error: ${res.error}\n`);
  }
  return res.ok ? 0 : 1;
}

function delegateToPythonRaw(subcmd, argv) {
  const venvPy = getPythonVenvBin();
  const pyBin = existsSync(venvPy) ? venvPy : 'python3';
  const pyRoot = join(PLUGIN_ROOT, 'python');
  const existingPyPath = process.env.PYTHONPATH || '';
  const pythonPath = existingPyPath ? `${pyRoot}:${existingPyPath}` : pyRoot;

  const res = spawnSync(pyBin, ['-m', 'localpilot.cli', subcmd, ...argv], {
    cwd: pyRoot,
    env: {
      ...process.env,
      PYTHONPATH: pythonPath,
      AGY_LOCALPILOT_CACHE_DIR: getCacheDir(),
    },
    stdio: 'inherit',
  });
  return res.status ?? 1;
}

function delegateToPythonCli(subcmd, argv) {
  const { opts, positionals, passthrough } = parseArgs(argv, {
    valueFlags: ['harness', 'project', 'bridge-json', 'mode', 'suite', 'budget'],
    boolFlags: ['resume', 'no-decision', 'fail-on-blocker', 'no-fail-on-blocker', 'json', 'help'],
    passUnknown: true,
  });
  if (opts.help) {
    process.stdout.write(USAGE);
    return 0;
  }

  const venvPy = getPythonVenvBin();
  const pyBin = existsSync(venvPy) ? venvPy : 'python3';
  const pyRoot = join(PLUGIN_ROOT, 'python');
  const existingPyPath = process.env.PYTHONPATH || '';
  const pythonPath = existingPyPath ? `${pyRoot}:${existingPyPath}` : pyRoot;

  const pyArgs = ['-m', 'localpilot.cli', subcmd];
  if (opts.harness) pyArgs.push('--harness', opts.harness);
  if (opts.project) pyArgs.push('--project', opts.project);
  if (opts['bridge-json']) pyArgs.push('--bridge-json', opts['bridge-json']);
  if (opts.mode) pyArgs.push('--mode', opts.mode);
  if (opts.suite) pyArgs.push('--suite', opts.suite);
  if (opts.budget) pyArgs.push('--budget', opts.budget);
  if (opts.resume) pyArgs.push('--resume');
  if (opts['no-decision']) pyArgs.push('--no-decision');
  if (opts['fail-on-blocker']) pyArgs.push('--fail-on-blocker');
  if (opts['no-fail-on-blocker']) pyArgs.push('--no-fail-on-blocker');
  if (opts.json) pyArgs.push('--json');
  pyArgs.push(...positionals, ...passthrough);

  const res = spawnSync(pyBin, pyArgs, {
    cwd: pyRoot,
    env: {
      ...process.env,
      PYTHONPATH: pythonPath,
      AGY_LOCALPILOT_CACHE_DIR: getCacheDir(),
    },
    stdio: 'inherit',
  });
  return res.status ?? 1;
}

async function cmdStop(argv) {
  const { opts } = parseArgs(argv, {
    valueFlags: ['session'],
    boolFlags: ['colab', 'all', 'json', 'help'],
  });
  if (opts.help) {
    process.stdout.write(USAGE);
    return 0;
  }
  const colabRes = await stopColabSessions({ sessionName: opts.session || '' });
  let serverStopped = false;
  if (opts.all || !opts.colab) {
    try {
      const r = await fetch(`${getDecisionUrl()}/v1/shutdown`, {
        method: 'POST',
        signal: AbortSignal.timeout(5000),
      });
      serverStopped = r.ok;
    } catch {
      serverStopped = false;
    }
  }
  const out = { ok: colabRes.ok, colab: colabRes, serverStopped };
  if (opts.json) {
    process.stdout.write(JSON.stringify(out, null, 2) + '\n');
  } else {
    process.stdout.write(
      `Colab: ${colabRes.ok ? colabRes.output : `error (${colabRes.error})`}\n` +
      `Decision Server: ${serverStopped ? 'shutdown requested' : 'not running or no shutdown route'}\n`
    );
  }
  return colabRes.ok ? 0 : 1;
}

async function main() {
  const [sub, ...rest] = process.argv.slice(2);
  if (!sub || sub === '-h' || sub === '--help') {
    process.stdout.write(USAGE);
    return 0;
  }
  switch (sub) {
    case 'doctor':
      return cmdDoctor(rest);
    case 'tier':
      return cmdTier(rest);
    case 'start':
      return cmdStart(rest);
    case 'run':
      return delegateToPythonCli('run', rest);
    case 'play':
      return delegateToPythonRaw('play', rest);
    case 'probe':
      return delegateToPythonCli('probe', rest);
    case 'regress':
      return delegateToPythonCli('regress', rest);
    case 'stop':
      return cmdStop(rest);
    case 'status':
      return cmdStatus(rest);
    default:
      process.stderr.write(`Unknown command: ${sub}\n\n${USAGE}`);
      return 2;
  }
}

main()
  .then((code) => process.exit(code))
  .catch((err) => {
    process.stderr.write(`Error: ${err instanceof Error ? err.message : String(err)}\n`);
    process.exit(1);
  });
