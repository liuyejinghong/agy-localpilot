/**
 * Agy LocalPilot Sidecar Dashboard backend.
 *
 * Event-driven architecture:
 * - fs.watch + stat-gated incremental JSONL reader (0 server polling timers -> 0.0% idle CPU)
 * - ETag-gated GET /api/state (compatible with Antigravity's per-sidecar HTTP gateway)
 * - REST /api/state, /api/preflight, /api/tier, /api/colab/stop, /api/frame
 */
import { existsSync, readFileSync, realpathSync, statSync } from 'node:fs';
import { dirname, extname, join, sep } from 'node:path';
import { fileURLToPath } from 'node:url';
import { SidecarApp, Response } from 'sidecar_sdk';
import {
  VALID_HOSTS,
  VALID_TIERS,
  getCacheDir,
  isSafeSessionName,
  readPluginVersion,
  writeConfig,
} from '../../core/paths.mjs';
import {
  getPreflight,
  stopColabSessions,
  syncDecisionTier,
} from '../../core/preflight.mjs';
import { createRunStore } from '../../core/store.mjs';

const __dirname = dirname(fileURLToPath(import.meta.url));
const PLUGIN_VERSION = readPluginVersion();
const CACHE_DIR = getCacheDir();

const STATIC = {
  '/styles.css': ['styles.css', 'text/css; charset=utf-8'],
  '/app.js': ['app.js', 'application/javascript; charset=utf-8'],
};

const IMAGE_MIME = {
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.png': 'image/png',
  '.webp': 'image/webp',
};

const store = createRunStore({ cacheDir: CACHE_DIR });
store.startWatching();

let cachedPreflight = null;
let preflightPromise = null;
let stateRev = 1;

function currentEtag() {
  return `${PLUGIN_VERSION}:${stateRev}:${cachedPreflight?.checkedAt || 'cold'}`;
}

async function ensurePreflight({ force = false } = {}) {
  if (!force && cachedPreflight) return cachedPreflight;
  if (!force && preflightPromise) return preflightPromise;
  preflightPromise = getPreflight({ force })
    .then((res) => {
      cachedPreflight = res;
      stateRev += 1;
      return res;
    })
    .finally(() => {
      preflightPromise = null;
    });
  return preflightPromise;
}

function buildPayload(snapshot = store.getSnapshot()) {
  return {
    version: PLUGIN_VERSION,
    etag: currentEtag(),
    ...snapshot,
    preflight: cachedPreflight,
  };
}

store.on('change', () => {
  stateRev += 1;
});

const app = new SidecarApp();

app.page('/', () =>
  readFileSync(join(__dirname, 'index.html'), 'utf-8').replace(
    '__PLUGIN_VERSION__',
    PLUGIN_VERSION ? `v${PLUGIN_VERSION}` : ''
  )
);

for (const [route, [file, contentType]] of Object.entries(STATIC)) {
  app.api(
    route,
    () => new Response(readFileSync(join(__dirname, file), 'utf-8'), { contentType }),
    'GET'
  );
}

app.api(
  '/api/state',
  async (data) => {
    if (store.refresh()) stateRev += 1;
    const force = data?.force === '1';
    if (force) {
      await ensurePreflight({ force: true });
    } else if (!cachedPreflight) {
      void ensurePreflight({ force: false }).catch(() => {});
    }
    const etag = currentEtag();
    if (!force && typeof data?.etag === 'string' && data.etag === etag) {
      return { unchanged: true, etag };
    }
    return buildPayload();
  },
  'GET'
);

app.api(
  '/api/preflight',
  async (data) => {
    const res = await ensurePreflight({ force: data?.force === '1' });
    return res;
  },
  'GET'
);

app.api(
  '/api/tier',
  async (data) => {
    const patch = {};
    if (typeof data?.selectedTier === 'string') {
      const tier = data.selectedTier.trim();
      if (!VALID_TIERS.has(tier)) {
        return new Response(
          JSON.stringify({ ok: false, error: `Invalid tier: ${tier}` }),
          { contentType: 'application/json', status: 400 }
        );
      }
      patch.selectedTier = tier;
    }
    if (typeof data?.executionHost === 'string') {
      const host = data.executionHost.trim();
      if (!VALID_HOSTS.has(host)) {
        return new Response(
          JSON.stringify({ ok: false, error: `Invalid executionHost: ${host}` }),
          { contentType: 'application/json', status: 400 }
        );
      }
      patch.executionHost = host;
    }
    const config = writeConfig(patch, CACHE_DIR);
    const syncRes = await syncDecisionTier(config);
    if (syncRes.synced) {
      cachedPreflight = await getPreflight({ force: true });
    }
    store.refresh();
    stateRev += 1;
    return { ok: true, config, serverSynced: syncRes.synced, state: buildPayload() };
  },
  'POST'
);

function hasValidImageMagic(buf, ext) {
  if (!buf || buf.length < 3) return false;
  if (ext === '.jpg' || ext === '.jpeg') {
    return buf[0] === 0xff && buf[1] === 0xd8 && buf[2] === 0xff;
  }
  if (ext === '.png') {
    return (
      buf.length >= 8 &&
      buf[0] === 0x89 &&
      buf[1] === 0x50 &&
      buf[2] === 0x4e &&
      buf[3] === 0x47 &&
      buf[4] === 0x0d &&
      buf[5] === 0x0a &&
      buf[6] === 0x1a &&
      buf[7] === 0x0a
    );
  }
  if (ext === '.webp') {
    return (
      buf.length >= 12 &&
      buf.subarray(0, 4).toString('ascii') === 'RIFF' &&
      buf.subarray(8, 12).toString('ascii') === 'WEBP'
    );
  }
  return false;
}

app.api(
  '/api/colab/stop',
  async (data) => {
    const sessionName =
      typeof data?.sessionName === 'string' ? data.sessionName.trim() : '';
    if (sessionName && !isSafeSessionName(sessionName)) {
      return new Response(
        JSON.stringify({ ok: false, error: `Invalid sessionName: ${sessionName}` }),
        { contentType: 'application/json', status: 400 }
      );
    }
    const result = await stopColabSessions({ sessionName });
    cachedPreflight = await getPreflight({ force: true });
    store.refresh();
    stateRev += 1;
    return result;
  },
  'POST'
);

app.api(
  '/api/frame',
  () => {
    store.refresh();
    const snap = store.getSnapshot();
    const framePath = snap.activeRun?.latestFramePath;
    if (!framePath || typeof framePath !== 'string' || !existsSync(framePath)) {
      return new Response(JSON.stringify({ ok: false, error: 'No active frame' }), {
        contentType: 'application/json',
        status: 404,
      });
    }
    let realCache;
    let realFrame;
    try {
      realCache = realpathSync(CACHE_DIR);
      realFrame = realpathSync(framePath);
    } catch {
      return new Response(JSON.stringify({ ok: false, error: 'Frame unavailable' }), {
        contentType: 'application/json',
        status: 404,
      });
    }
    if (!realFrame.startsWith(realCache + sep)) {
      return new Response(
        JSON.stringify({ ok: false, error: 'Frame path outside cache directory' }),
        { contentType: 'application/json', status: 403 }
      );
    }
    const ext = extname(realFrame).toLowerCase();
    const contentType = IMAGE_MIME[ext];
    if (!contentType) {
      return new Response(JSON.stringify({ ok: false, error: 'Unsupported frame format' }), {
        contentType: 'application/json',
        status: 400,
      });
    }
    try {
      const st = statSync(realFrame);
      if (!st.isFile() || st.size <= 0 || st.size > 10 * 1024 * 1024) {
        return new Response(JSON.stringify({ ok: false, error: 'Frame unavailable' }), {
          contentType: 'application/json',
          status: 404,
        });
      }
      const buf = readFileSync(realFrame);
      if (!hasValidImageMagic(buf, ext)) {
        return new Response(JSON.stringify({ ok: false, error: 'Invalid image header' }), {
          contentType: 'application/json',
          status: 400,
        });
      }
      return new Response(buf, {
        contentType,
        headers: { 'Cache-Control': 'no-store' },
      });
    } catch {
      return new Response(JSON.stringify({ ok: false, error: 'Failed to read frame' }), {
        contentType: 'application/json',
        status: 404,
      });
    }
  },
  'GET'
);

await app.run();

// Warm preflight cache in background so first GET /api/state returns immediately
void ensurePreflight({ force: false }).catch(() => {});

function shutdown() {
  store.close();
  app.close().finally(() => process.exit(0));
}

process.on('SIGINT', shutdown);
process.on('SIGTERM', shutdown);
