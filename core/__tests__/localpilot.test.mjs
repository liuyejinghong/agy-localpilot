import assert from 'node:assert/strict';
import { execFileSync, spawn } from 'node:child_process';
import {
  mkdirSync,
  mkdtempSync,
  rmSync,
  symlinkSync,
  writeFileSync,
  appendFileSync,
} from 'node:fs';
import { homedir, tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import {
  getActiveRunPath,
  getRunDir,
  getRunIssuesPath,
  getRunTelemetryPath,
  isSafeRunId,
  isSafeSessionName,
  readConfig,
  writeConfig,
  writeJsonAtomic,
} from '../paths.mjs';
import {
  evaluateTierRecommendations,
  parseVmStatAvailableBytes,
  stopColabSessions,
  syncDecisionTier,
} from '../preflight.mjs';
import { createServer } from 'node:http';
import { createRunStore } from '../store.mjs';

const GIB = 1024 ** 3;
const PLUGIN_ROOT = new URL('../../', import.meta.url).pathname;

test('parseVmStatAvailableBytes computes available bytes from macOS vm_stat', () => {
  const sample = `
Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                                    1000.
Pages active:                                 50000.
Pages inactive:                                2000.
Pages speculative:                              500.
Pages wired down:                             10000.
Pages purgeable:                                500.
`;
  const bytes = parseVmStatAvailableBytes(sample);
  assert.equal(bytes, (1000 + 2000 + 500 + 500) * 16384);
});

test('evaluateTierRecommendations enforces 30% rule on 36GB and 64GB machines', () => {
  const mac36 = evaluateTierRecommendations({
    totalRamBytes: 36 * GIB,
    availRamBytes: 18 * GIB,
    colabAuthenticated: true,
    cloudApiKeyPresent: true,
  });
  assert.equal(mac36.best.localAllowed, false);
  assert.equal(mac36.best.exceeds30PctRule, true);
  assert.equal(mac36.best.recommendedHost, 'colab');

  assert.equal(mac36.balanced.localAllowed, true);
  assert.equal(mac36.balanced.exceeds30PctRule, false);
  assert.equal(mac36.balanced.recommendedHost, 'local');

  assert.equal(mac36.cloud.recommendedHost, 'cloud');
  assert.equal(mac36.cloud.estimatedLocalRamBytes, 0);

  // 16GB laptop: 9B (5.4GB = 33.8% > 30%) should auto-recommend colab
  const mac16 = evaluateTierRecommendations({
    totalRamBytes: 16 * GIB,
    availRamBytes: 8 * GIB,
    colabAuthenticated: true,
    cloudApiKeyPresent: false,
  });
  assert.equal(mac16.balanced.localAllowed, false);
  assert.equal(mac16.balanced.recommendedHost, 'colab');

  // 64GB workstation: 27B (16.5GB = 25.8% <= 30%) should be allowed locally
  const mac64 = evaluateTierRecommendations({
    totalRamBytes: 64 * GIB,
    availRamBytes: 40 * GIB,
    colabAuthenticated: true,
    cloudApiKeyPresent: false,
  });
  assert.equal(mac64.best.localAllowed, true);
  assert.equal(mac64.best.recommendedHost, 'local');
});

test('createRunStore incrementally tails issues.jsonl & telemetry.jsonl with dedup', () => {
  const dir = mkdtempSync(join(tmpdir(), 'lp-store-'));
  try {
    writeConfig({ selectedTier: 'best', executionHost: 'colab' }, dir);
    const runId = 'run-test-001';
    writeJsonAtomic(getActiveRunPath(dir), {
      runId,
      project: 'yudian',
      kind: 'Verify',
      status: 'running',
      warmupStage: 'ready',
      budgetSec: 60,
      elapsedSec: 12,
      episode: 1,
      steps: [{ name: 'boot', title: 'Boot Scene', state: 'done' }],
      currentAction: { name: 'place_belt', confidence: 0.91, forSec: 1.2 },
    });

    const issuesPath = getRunIssuesPath(runId, dir);
    const telPath = getRunTelemetryPath(runId, dir);
    mkdirSync(join(dir, 'runs', runId), { recursive: true });

    writeFileSync(
      issuesPath,
      JSON.stringify({
        ts: '2026-11-30T06:00:00Z',
        t: 4.2,
        category: 'script_error',
        severity: 'warning',
        signature: 'NullRef:BeltPlacer',
        summary: 'NullReferenceException in BeltPlacer.Tick',
        count: 1,
      }) + '\n'
    );
    writeFileSync(
      telPath,
      JSON.stringify({
        ts: '2026-11-30T06:00:00Z',
        t: 1,
        fps: 60,
        fps1Low: 52,
        maxHitchMs: 18.2,
        monoUsedMb: 120,
        totalAllocMb: 410,
        goCount: 1520,
        gcCount: 2,
        bridgeOverheadMs: 0.42,
      }) + '\n'
    );

    const store = createRunStore({ cacheDir: dir });
    let snap = store.getSnapshot();
    assert.equal(snap.config.selectedTier, 'best');
    assert.equal(snap.activeRun.runId, runId);
    assert.equal(snap.issues.length, 1);
    assert.equal(snap.issues[0].count, 1);
    assert.equal(snap.telemetry.length, 1);

    // Append duplicate signature (upgraded to blocker) + same signature in another category + new telemetry point
    appendFileSync(
      issuesPath,
      JSON.stringify({
        ts: '2026-11-30T06:00:05Z',
        t: 9.5,
        category: 'script_error',
        severity: 'blocker',
        signature: 'NullRef:BeltPlacer',
        summary: 'NullReferenceException in BeltPlacer.Tick',
        count: 3,
      }) +
        '\n' +
        JSON.stringify({
          ts: '2026-11-30T06:00:06Z',
          t: 10.0,
          category: 'flow_stall',
          severity: 'warning',
          signature: 'NullRef:BeltPlacer',
          summary: 'Stall after BeltPlacer failure',
          count: 1,
        }) +
        '\n'
    );
    appendFileSync(
      telPath,
      JSON.stringify({
        ts: '2026-11-30T06:00:05Z',
        t: 2,
        fps: 58,
        fps1Low: 49,
        maxHitchMs: 22.1,
        monoUsedMb: 124,
        totalAllocMb: 418,
        goCount: 1545,
        gcCount: 3,
        bridgeOverheadMs: 0.39,
      }) + '\n'
    );

    const changed = store.refresh();
    assert.equal(changed, true);
    snap = store.getSnapshot();
    assert.equal(snap.issues.length, 2);
    assert.equal(snap.issues[0].severity, 'blocker');
    assert.equal(snap.issues[0].count, 3);
    assert.equal(snap.issueCounts.blocker, 1);
    assert.equal(snap.issueCounts.warning, 1);
    assert.equal(snap.telemetry.length, 2);

    // Clearing active_run.json resets buffers & tears down run watcher safely
    store.startWatching();
    writeJsonAtomic(getActiveRunPath(dir), { runId: null, status: 'idle' });
    assert.equal(store.refresh(), true);
    assert.equal(store.getSnapshot().issues.length, 0);
    store.close();
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('path safety rejects runId traversal and sessionName argument injection', async () => {
  assert.equal(isSafeRunId('run-001_a.b'), true);
  assert.equal(isSafeRunId('../etc'), false);
  assert.equal(isSafeRunId('a/b'), false);
  assert.equal(isSafeRunId('..'), false);
  assert.throws(() => getRunDir('../escape', '/tmp/cache'), /Invalid runId/);

  assert.equal(isSafeSessionName('lp-bench_1.0'), true);
  assert.equal(isSafeSessionName('-flag'), false);
  assert.equal(isSafeSessionName('--help'), false);
  assert.equal(isSafeSessionName('bad space'), false);

  const stopRes = await stopColabSessions({ sessionName: '--help' });
  assert.equal(stopRes.ok, false);
  assert.match(stopRes.error, /Invalid sessionName/);
});

test('syncDecisionTier forwards tier switch to live decision server and handles offline cleanly', async () => {
  const received = [];
  const srv = createServer((req, res) => {
    let body = '';
    req.on('data', (c) => (body += c));
    req.on('end', () => {
      received.push({ url: req.url, method: req.method, body: JSON.parse(body) });
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ ok: true }));
    });
  });
  await new Promise((r) => srv.listen(0, '127.0.0.1', r));
  const { port } = srv.address();
  try {
    const res1 = await syncDecisionTier(
      { selectedTier: 'best', executionHost: 'auto' },
      { decisionUrl: `http://127.0.0.1:${port}` }
    );
    assert.equal(res1.synced, true);
    assert.deepEqual(received[0], {
      url: '/v1/tier',
      method: 'POST',
      body: { tier: 'best', host: null },
    });

    const res2 = await syncDecisionTier(
      { selectedTier: 'cloud', executionHost: 'cloud' },
      { decisionUrl: `http://127.0.0.1:${port}` }
    );
    assert.equal(res2.synced, true);
    assert.deepEqual(received[1].body, { tier: 'cloud', host: 'cloud' });
  } finally {
    await new Promise((r) => srv.close(r));
  }

  // Offline server should return synced: false without throwing
  const offline = await syncDecisionTier(
    { selectedTier: 'balanced', executionHost: 'auto' },
    { decisionUrl: 'http://127.0.0.1:1', timeoutMs: 300 }
  );
  assert.equal(offline.synced, false);
});

test('CLI doctor, tier, and status work with isolated cacheDir', () => {
  const dir = mkdtempSync(join(tmpdir(), 'lp-cli-'));
  const cliPath = join(PLUGIN_ROOT, 'bin', 'agy-localpilot.mjs');
  const env = { ...process.env, AGY_LOCALPILOT_CACHE_DIR: dir };
  try {
    const tierOut = execFileSync(process.execPath, [cliPath, 'tier', 'best', '--host', 'colab', '--json'], {
      env,
      encoding: 'utf-8',
    });
    const tierJson = JSON.parse(tierOut);
    assert.equal(tierJson.selectedTier, 'best');
    assert.equal(tierJson.executionHost, 'colab');
    assert.deepEqual(readConfig(dir), { selectedTier: 'best', executionHost: 'colab' });

    const docOut = execFileSync(process.execPath, [cliPath, 'doctor', '--json'], {
      env,
      encoding: 'utf-8',
    });
    const docJson = JSON.parse(docOut);
    assert.equal(docJson.config.selectedTier, 'best');
    assert.ok(docJson.preflight.tiers.best);
    assert.ok(docJson.preflight.tiers.balanced);
    assert.ok(docJson.preflight.tiers.cloud);

    const statusOut = execFileSync(process.execPath, [cliPath, 'status', '--json'], {
      env,
      encoding: 'utf-8',
    });
    const statusJson = JSON.parse(statusOut);
    assert.equal(statusJson.config.selectedTier, 'best');
    assert.equal(statusJson.issueCounts.all, 0);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('Sidecar dashboard serves /, /api/state (ETag), /api/tier, and /api/frame', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'lp-sidecar-'));
  const frameFile = join(dir, 'latest.jpg');
  // Minimal valid JPEG header bytes
  writeFileSync(frameFile, Buffer.from([0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10, 0xff, 0xd9]));
  writeJsonAtomic(getActiveRunPath(dir), {
    runId: 'run-sse-1',
    project: 'yudian',
    kind: 'Goal',
    status: 'running',
    latestFramePath: frameFile,
  });

  const port = 19800 + Math.floor(Math.random() * 900);
  const token = 'test-sidecar-token';
  const mainPath = join(PLUGIN_ROOT, 'sidecars', 'dashboard', 'main.mjs');

  const child = spawn(
    process.execPath,
    [
      '--import',
      join(homedir(), '.gemini', 'antigravity', 'lib', 'node_modules', 'sidecar_sdk', 'register_loader.js'),
      mainPath,
    ],
    {
      env: {
        ...process.env,
        ANTIGRAVITY_LS_ADDRESS: '127.0.0.1:1',
        ANTIGRAVITY_CSRF_TOKEN: 'dummy-csrf',
        ANTIGRAVITY_SIDECAR_WEB_PORT: String(port),
        ANTIGRAVITY_SIDECAR_UI_TOKEN: token,
        AGY_LOCALPILOT_CACHE_DIR: dir,
      },
      stdio: ['ignore', 'pipe', 'pipe'],
    }
  );

  try {
    // Wait until server prints listening
    await new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject(new Error('Sidecar failed to start')), 5000);
      child.stdout.on('data', (chunk) => {
        if (String(chunk).includes('listening on')) {
          clearTimeout(timer);
          resolve();
        }
      });
      child.on('exit', (code) => {
        clearTimeout(timer);
        reject(new Error(`Sidecar exited early with code ${code}`));
      });
    });

    const base = `http://127.0.0.1:${port}`;
    const htmlRes = await fetch(`${base}/`);
    assert.equal(htmlRes.status, 200);
    const html = await htmlRes.text();
    assert.ok(html.includes('Agy LocalPilot'));

    const stateRes = await fetch(`${base}/api/state?force=1`);
    assert.equal(stateRes.status, 200);
    const state = await stateRes.json();
    assert.equal(state.activeRun.runId, 'run-sse-1');
    assert.ok(typeof state.etag === 'string' && state.etag.length > 0);
    assert.ok(state.preflight.tiers.balanced);

    // ETag unchanged short-circuit
    const unchangedRes = await fetch(`${base}/api/state?etag=${encodeURIComponent(state.etag)}`);
    assert.equal(unchangedRes.status, 200);
    const unchangedBody = await unchangedRes.json();
    assert.equal(unchangedBody.unchanged, true);
    assert.equal(unchangedBody.etag, state.etag);

    const frameRes = await fetch(`${base}/api/frame`);
    assert.equal(frameRes.status, 200);
    assert.equal(frameRes.headers.get('content-type'), 'image/jpeg');
    const frameBuf = Buffer.from(await frameRes.arrayBuffer());
    assert.equal(frameBuf[0], 0xff);
    assert.equal(frameBuf[1], 0xd8);

    // POST /api/tier with token bumps ETag
    const tierRes = await fetch(`${base}/api/tier`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'x-sidecar-token': token,
      },
      body: JSON.stringify({ selectedTier: 'cloud' }),
    });
    assert.equal(tierRes.status, 200);
    const tierBody = await tierRes.json();
    assert.equal(tierBody.ok, true);
    assert.equal(tierBody.config.selectedTier, 'cloud');
    assert.notEqual(tierBody.state.etag, state.etag);

    // Old ETag now returns full updated state
    const updatedRes = await fetch(`${base}/api/state?etag=${encodeURIComponent(state.etag)}`);
    assert.equal(updatedRes.status, 200);
    const updatedBody = await updatedRes.json();
    assert.equal(updatedBody.unchanged, undefined);
    assert.equal(updatedBody.config.selectedTier, 'cloud');

    // Legacy SSE /api/stream must not exist (blocks Antigravity's per-sidecar gateway)
    const streamRes = await fetch(`${base}/api/stream`);
    assert.equal(streamRes.status, 404);

    // Security: /api/colab/stop rejects flag injection
    const badStop = await fetch(`${base}/api/colab/stop`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'x-sidecar-token': token },
      body: JSON.stringify({ sessionName: '--help' }),
    });
    assert.equal(badStop.status, 400);

    // Security: /api/frame rejects outside path, symlink escape, and fake magic bytes
    const outsideDir = mkdtempSync(join(tmpdir(), 'lp-outside-'));
    try {
      const outsideFile = join(outsideDir, 'secret.jpg');
      writeFileSync(outsideFile, Buffer.from([0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10, 0xff, 0xd9]));

      // 1) Direct path outside CACHE_DIR -> 403
      writeJsonAtomic(getActiveRunPath(dir), {
        runId: 'run-sse-1',
        latestFramePath: outsideFile,
      });
      const outRes = await fetch(`${base}/api/frame`);
      assert.equal(outRes.status, 403);

      // 2) Symlink inside CACHE_DIR pointing outside -> 403
      const linkPath = join(dir, 'escape.jpg');
      symlinkSync(outsideFile, linkPath);
      writeJsonAtomic(getActiveRunPath(dir), {
        runId: 'run-sse-1',
        latestFramePath: linkPath,
      });
      const symRes = await fetch(`${base}/api/frame`);
      assert.equal(symRes.status, 403);

      // 3) Fake .jpg inside CACHE_DIR without JPEG magic bytes -> 400
      const fakeJpg = join(dir, 'fake.jpg');
      writeFileSync(fakeJpg, 'not-a-jpeg-file');
      writeJsonAtomic(getActiveRunPath(dir), {
        runId: 'run-sse-1',
        latestFramePath: fakeJpg,
      });
      const fakeRes = await fetch(`${base}/api/frame`);
      assert.equal(fakeRes.status, 400);
    } finally {
      rmSync(outsideDir, { recursive: true, force: true });
    }
  } finally {
    if (child.exitCode === null) {
      child.kill('SIGTERM');
      await new Promise((r) => child.once('exit', r));
    }
    rmSync(dir, { recursive: true, force: true });
  }
});

test('CLI play --help delegates cleanly to Python play_cli', () => {
  const cliPath = join(PLUGIN_ROOT, 'bin', 'agy-localpilot.mjs');
  const out = execFileSync(process.execPath, [cliPath, 'play', '--help'], {
    encoding: 'utf8',
    timeout: 10000,
  });
  assert.match(out, /agy-localpilot play/);
  assert.match(out, /look/);
  assert.match(out, /audit/);
  assert.match(out, /input-smoke/);
  assert.match(out, /restart-check/);
});

test('CLI status summarizes decision_usage.jsonl and release-smoke --help delegates cleanly', () => {
  const dir = mkdtempSync(join(tmpdir(), 'lp-usage-'));
  const cliPath = join(PLUGIN_ROOT, 'bin', 'agy-localpilot.mjs');
  try {
    writeFileSync(
      join(dir, 'decision_usage.jsonl'),
      JSON.stringify({ model: 'gemini-decision-1', inputTokens: 1500, estimatedCostUsd: 0.00015, ts: '2026-12-08T00:00:00Z' }) +
        '\n' +
        JSON.stringify({ model: 'gemini-decision-1', inputTokens: 2500, estimatedCostUsd: 0.00025, ts: '2026-12-08T00:01:00Z' }) +
        '\n'
    );
    const statusJson = JSON.parse(
      execFileSync(process.execPath, [cliPath, 'status', '--json'], {
        env: { ...process.env, AGY_LOCALPILOT_CACHE_DIR: dir },
        encoding: 'utf8',
      })
    );
    assert.equal(statusJson.decisionUsage.calls, 2);
    assert.equal(statusJson.decisionUsage.totalInputTokens, 4000);
    assert.equal(statusJson.decisionUsage.totalEstimatedCostUsd, 0.0004);

    const relHelp = execFileSync(process.execPath, [cliPath, 'release-smoke', '--help'], {
      encoding: 'utf8',
      timeout: 10000,
    });
    assert.match(relHelp, /--inspect-log-only/);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
