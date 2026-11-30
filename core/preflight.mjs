/**
 * 3-tier SystemOne preflight doctor & Colab control (Contract B).
 *
 * Queries the local Python Decision Service (http://127.0.0.1:18910) when awake,
 * and falls back instantaneously to a zero-dependency Node implementation when
 * the Python server is sleeping (preserving 0 idle Python processes).
 */
import { execFile } from 'node:child_process';
import { existsSync } from 'node:fs';
import { arch, freemem, platform, totalmem } from 'node:os';
import { promisify } from 'node:util';
import { getColabBin, getDecisionUrl, isSafeSessionName } from './paths.mjs';

const execFileAsync = promisify(execFile);
const GIB = 1024 ** 3;

const TIER_SPECS = {
  best: {
    id: 'best',
    label: '最佳性能 27B',
    model: 'baselabs/mammoth-1',
    estimatedLocalRamBytes: Math.round(16.5 * GIB),
    estimatedGpuDutyPct: 38.0,
    cloudOnly: false,
  },
  balanced: {
    id: 'balanced',
    label: '均衡性能 9B',
    model: 'baselabs/elephant-1',
    estimatedLocalRamBytes: Math.round(5.4 * GIB),
    estimatedGpuDutyPct: 14.0,
    cloudOnly: false,
  },
  cloud: {
    id: 'cloud',
    label: '云端 API',
    model: 'gemini-decision-1',
    estimatedLocalRamBytes: 0,
    estimatedGpuDutyPct: 0.0,
    cloudOnly: true,
  },
};

let cachedCpuBrand = null;
let colabCache = { checkedAt: 0, value: null };
const COLAB_CACHE_TTL_MS = 60_000;

export function parseVmStatAvailableBytes(vmStatOutput) {
  const pageMatch = vmStatOutput.match(/page size of (\d+) bytes/i);
  const pageSize = pageMatch ? Number(pageMatch[1]) : 16384;
  if (!Number.isFinite(pageSize) || pageSize <= 0) return null;

  const pick = (label) => {
    const re = new RegExp(`Pages ${label}:\\s+(\\d+)\\.`, 'i');
    const m = vmStatOutput.match(re);
    return m ? Number(m[1]) : 0;
  };

  const availPages =
    pick('free') + pick('inactive') + pick('speculative') + pick('purgeable');
  if (availPages <= 0) return null;
  return availPages * pageSize;
}

async function getCpuBrand() {
  if (cachedCpuBrand !== null) return cachedCpuBrand;
  if (platform() === 'darwin') {
    try {
      const { stdout } = await execFileAsync('sysctl', ['-n', 'machdep.cpu.brand_string'], {
        timeout: 1500,
      });
      const brand = stdout.trim();
      if (brand) {
        cachedCpuBrand = brand;
        return brand;
      }
    } catch {
      // Fallback below
    }
  }
  cachedCpuBrand = `${platform()} ${arch()}`;
  return cachedCpuBrand;
}

async function getAvailableRamBytes() {
  if (platform() === 'darwin') {
    try {
      const { stdout } = await execFileAsync('vm_stat', [], { timeout: 1500 });
      const parsed = parseVmStatAvailableBytes(stdout);
      if (parsed !== null) return parsed;
    } catch {
      // Fallback to os.freemem()
    }
  }
  return freemem();
}

export async function checkColabAuth({ force = false, colabBin = getColabBin() } = {}) {
  const now = Date.now();
  if (!force && colabCache.value && now - colabCache.checkedAt < COLAB_CACHE_TTL_MS) {
    return colabCache.value;
  }

  if (!existsSync(colabBin)) {
    const res = {
      available: false,
      authenticated: false,
      email: null,
      expiresIn: null,
      error: `colab binary not found at ${colabBin}`,
    };
    colabCache = { checkedAt: now, value: res };
    return res;
  }

  try {
    const { stdout } = await execFileAsync(colabBin, ['--auth=oauth2', 'whoami'], {
      timeout: 3000,
    });
    const emailMatch = stdout.match(/^Email:\s*(.+)$/m);
    const expiresMatch = stdout.match(/^Expires in:\s*(.+)$/m);
    const email = emailMatch ? emailMatch[1].trim() : null;
    const expiresIn = expiresMatch ? expiresMatch[1].trim() : null;
    const res = {
      available: true,
      authenticated: Boolean(email),
      email,
      expiresIn,
      error: email ? null : 'Unauthenticated colab session',
    };
    colabCache = { checkedAt: now, value: res };
    return res;
  } catch (err) {
    const msg = (err?.stderr || err?.message || String(err)).trim().split('\n')[0];
    const res = {
      available: true,
      authenticated: false,
      email: null,
      expiresIn: null,
      error: msg || 'colab whoami failed',
    };
    colabCache = { checkedAt: now, value: res };
    return res;
  }
}

/**
 * Pure 30% developer-machine rule evaluator (exported for unit tests).
 */
export function evaluateTierRecommendations({
  totalRamBytes,
  availRamBytes,
  colabAuthenticated = false,
  cloudApiKeyPresent = false,
}) {
  const safeTotal = Math.max(1, Number(totalRamBytes) || 1);
  const safeAvail = Math.max(0, Number(availRamBytes) || 0);
  const tiers = {};

  for (const [key, spec] of Object.entries(TIER_SPECS)) {
    const ramBytes = spec.estimatedLocalRamBytes;
    const ramPct = Number(((ramBytes / safeTotal) * 100).toFixed(1));
    // Scale GPU duty down on >=64GB workstation machines (e.g. M3 Max / Ultra)
    const gpuDutyPct =
      key === 'best' && safeTotal >= 64 * GIB ? 24.0 : spec.estimatedGpuDutyPct;

    if (spec.cloudOnly) {
      tiers[key] = {
        id: key,
        label: spec.label,
        model: spec.model,
        recommendedHost: 'cloud',
        localAllowed: false,
        estimatedLocalRamBytes: 0,
        estimatedLocalRamPct: 0.0,
        estimatedGpuDutyPct: 0.0,
        exceeds30PctRule: false,
        reason: cloudApiKeyPresent
          ? '云端 0% 本机内存占用，已检测到 API Key'
          : '云端 0% 本机内存占用（需配置 GOOGLE_API_KEY / GEMINI_API_KEY）',
      };
      continue;
    }

    const ramWithinTotal30 = ramBytes <= 0.3 * safeTotal;
    const ramWithinAvail50 = ramBytes <= 0.5 * safeAvail;
    const gpuWithin30 = gpuDutyPct <= 30.0;
    const localAllowed = ramWithinTotal30 && ramWithinAvail50 && gpuWithin30;
    const exceeds30PctRule = !ramWithinTotal30 || !gpuWithin30;

    let recommendedHost = 'local';
    let reason = `预计占用 ${ramPct}% 内存 / ${gpuDutyPct}% GPU，符合 30% 本机红线`;

    if (!localAllowed) {
      recommendedHost = colabAuthenticated ? 'colab' : 'cloud';
      if (!ramWithinTotal30) {
        reason = `预计占用 ${(ramBytes / GIB).toFixed(1)} GB (${ramPct}% > 30% 红线)，推荐 ${
          recommendedHost === 'colab' ? 'Colab GPU' : '云端 API'
        }`;
      } else if (!ramWithinAvail50) {
        reason = `当前可用内存仅 ${(safeAvail / GIB).toFixed(1)} GB（需 >=2x 模型体积），推荐 ${
          recommendedHost === 'colab' ? 'Colab GPU' : '云端 API'
        }`;
      } else {
        reason = `预计 GPU 占空比 ${gpuDutyPct}% > 30% 红线，推荐 ${
          recommendedHost === 'colab' ? 'Colab GPU' : '云端 API'
        }`;
      }
    }

    tiers[key] = {
      id: key,
      label: spec.label,
      model: spec.model,
      recommendedHost,
      localAllowed,
      estimatedLocalRamBytes: ramBytes,
      estimatedLocalRamPct: ramPct,
      estimatedGpuDutyPct: gpuDutyPct,
      exceeds30PctRule,
      reason,
    };
  }

  return tiers;
}

export async function fetchDecisionHealth({ decisionUrl = getDecisionUrl(), timeoutMs = 600 } = {}) {
  try {
    const res = await fetch(`${decisionUrl}/v1/health`, {
      signal: AbortSignal.timeout(timeoutMs),
    });
    if (!res.ok) return { online: false, status: res.status, data: null };
    const data = await res.json();
    return { online: true, status: res.status, data };
  } catch {
    return { online: false, status: 0, data: null };
  }
}

export async function syncDecisionTier(
  config,
  { decisionUrl = getDecisionUrl(), timeoutMs = 8000 } = {}
) {
  try {
    const res = await fetch(`${decisionUrl}/v1/tier`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        tier: config.selectedTier,
        host: config.executionHost === 'auto' ? null : config.executionHost,
      }),
      signal: AbortSignal.timeout(timeoutMs),
    });
    if (!res.ok) return { synced: false, status: res.status, data: null };
    const data = await res.json().catch(() => null);
    return { synced: true, status: res.status, data };
  } catch {
    return { synced: false, status: 0, data: null };
  }
}

export async function getPreflight({
  force = false,
  tryService = true,
  decisionUrl = getDecisionUrl(),
  colabBin = getColabBin(),
} = {}) {
  let serviceHealth = { online: false, status: 0, data: null };
  if (tryService) {
    serviceHealth = await fetchDecisionHealth({ decisionUrl, timeoutMs: 500 });
    if (serviceHealth.online) {
      try {
        const res = await fetch(`${decisionUrl}/v1/preflight`, {
          signal: AbortSignal.timeout(8000),
        });
        if (res.ok) {
          const remote = await res.json();
          return {
            ...remote,
            source: 'service',
            serviceOnline: true,
            health: serviceHealth.data,
            checkedAt: new Date().toISOString(),
          };
        }
      } catch {
        // Fall through to instant Node fallback
      }
    }
  }

  const [cpu, availRamBytes, colab] = await Promise.all([
    getCpuBrand(),
    getAvailableRamBytes(),
    checkColabAuth({ force, colabBin }),
  ]);
  const totalRamBytes = totalmem();
  const cloudApiKeyPresent = Boolean(
    (process.env.GOOGLE_API_KEY || '').trim() || (process.env.GEMINI_API_KEY || '').trim()
  );
  const tiers = evaluateTierRecommendations({
    totalRamBytes,
    availRamBytes,
    colabAuthenticated: colab.authenticated,
    cloudApiKeyPresent,
  });

  return {
    source: 'node-fallback',
    serviceOnline: serviceHealth.online,
    health: serviceHealth.data,
    hardware: {
      cpu,
      platform: platform(),
      arch: arch(),
      totalRamBytes,
      availRamBytes,
      totalRamGb: Number((totalRamBytes / GIB).toFixed(1)),
      availRamGb: Number((availRamBytes / GIB).toFixed(1)),
    },
    colab,
    cloud: {
      apiKeyPresent: cloudApiKeyPresent,
    },
    tiers,
    checkedAt: new Date().toISOString(),
  };
}

export async function stopColabSessions({ sessionName = '', colabBin = getColabBin() } = {}) {
  const cleanSession = typeof sessionName === 'string' ? sessionName.trim() : '';
  if (cleanSession && !isSafeSessionName(cleanSession)) {
    return { ok: false, output: '', error: `Invalid sessionName: "${cleanSession}"` };
  }
  if (!existsSync(colabBin)) {
    return { ok: false, error: `colab binary not found at ${colabBin}` };
  }
  const args = ['--auth=oauth2', 'stop'];
  if (cleanSession) {
    args.push('-s', cleanSession);
  }
  try {
    const { stdout, stderr } = await execFileAsync(colabBin, args, { timeout: 15_000 });
    return {
      ok: true,
      output: (stdout || stderr || 'Colab session stopped').trim(),
      error: null,
    };
  } catch (err) {
    const out = `${err?.stdout || ''}\n${err?.stderr || ''}`.trim();
    // "No active sessions" is effectively already stopped
    if (/no (active|running) session/i.test(out)) {
      return { ok: true, output: out, error: null };
    }
    return {
      ok: false,
      output: out,
      error: (err?.stderr || err?.message || String(err)).trim().split('\n')[0],
    };
  }
}
