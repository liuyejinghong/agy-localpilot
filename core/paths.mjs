/**
 * Canonical paths and atomic JSON persistence for Agy LocalPilot (Contract C).
 */
import {
  existsSync,
  mkdirSync,
  readFileSync,
  renameSync,
  writeFileSync,
} from 'node:fs';
import { homedir } from 'node:os';
import { delimiter, dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = dirname(fileURLToPath(import.meta.url));
export const PLUGIN_ROOT = dirname(__dirname);

export const VALID_TIERS = new Set(['best', 'balanced', 'cloud']);
export const VALID_HOSTS = new Set(['auto', 'local', 'colab', 'cloud']);
export const RUN_ID_RE = /^[A-Za-z0-9._-]{1,128}$/;
export const SESSION_NAME_RE = /^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$/;

export function isSafeRunId(runId) {
  if (typeof runId !== 'string') return false;
  return RUN_ID_RE.test(runId) && runId !== '.' && !runId.includes('..');
}

export function isSafeSessionName(name) {
  if (typeof name !== 'string') return false;
  return SESSION_NAME_RE.test(name);
}

export function getCacheDir() {
  return process.env.AGY_LOCALPILOT_CACHE_DIR || join(homedir(), '.cache', 'agy-localpilot');
}

export function getConfigPath(cacheDir = getCacheDir()) {
  return join(cacheDir, 'config.json');
}

export function getStateDir(cacheDir = getCacheDir()) {
  return join(cacheDir, 'state');
}

export function getActiveRunPath(cacheDir = getCacheDir()) {
  return join(getStateDir(cacheDir), 'active_run.json');
}

export function getRunsDir(cacheDir = getCacheDir()) {
  return join(cacheDir, 'runs');
}

export function getRunDir(runId, cacheDir = getCacheDir()) {
  const id = String(runId ?? '');
  if (!isSafeRunId(id)) {
    throw new Error(`Invalid runId: "${id}"`);
  }
  return join(getRunsDir(cacheDir), id);
}

export function getRunIssuesPath(runId, cacheDir = getCacheDir()) {
  return join(getRunDir(runId, cacheDir), 'issues.jsonl');
}

export function getRunTelemetryPath(runId, cacheDir = getCacheDir()) {
  return join(getRunDir(runId, cacheDir), 'telemetry.jsonl');
}

export function getDecisionUrl() {
  return (process.env.AGY_LOCALPILOT_DECISION_URL || 'http://127.0.0.1:18910').replace(/\/+$/, '');
}

export function getColabBin() {
  if (process.env.AGY_LOCALPILOT_COLAB_BIN) {
    return process.env.AGY_LOCALPILOT_COLAB_BIN;
  }
  const pathDirs = (process.env.PATH || '').split(delimiter).filter(Boolean);
  for (const dir of pathDirs) {
    const candidate = join(dir, 'colab');
    if (existsSync(candidate)) return candidate;
  }
  return join(homedir(), '.local', 'bin', 'colab');
}

export function getPythonVenvBin() {
  return join(PLUGIN_ROOT, 'python', '.venv', 'bin', 'python');
}

export function readPluginVersion() {
  try {
    const raw = JSON.parse(readFileSync(join(PLUGIN_ROOT, 'plugin.json'), 'utf-8'));
    return typeof raw?.version === 'string' && raw.version.trim() ? raw.version.trim() : '0.1.0';
  } catch {
    return '0.1.0';
  }
}

export function readJsonSafe(filePath, fallback = null) {
  try {
    if (!existsSync(filePath)) return fallback;
    const text = readFileSync(filePath, 'utf-8').trim();
    if (!text) return fallback;
    return JSON.parse(text);
  } catch {
    return fallback;
  }
}

export function writeJsonAtomic(filePath, data) {
  mkdirSync(dirname(filePath), { recursive: true });
  const tmpPath = `${filePath}.${process.pid}.${Date.now()}.tmp`;
  writeFileSync(tmpPath, JSON.stringify(data, null, 2) + '\n', 'utf-8');
  renameSync(tmpPath, filePath);
}

export function defaultConfig() {
  return {
    selectedTier: 'balanced',
    executionHost: 'auto',
  };
}

export function normalizeConfig(raw) {
  const base = defaultConfig();
  if (!raw || typeof raw !== 'object') return base;
  const selectedTier = VALID_TIERS.has(raw.selectedTier) ? raw.selectedTier : base.selectedTier;
  const executionHost = VALID_HOSTS.has(raw.executionHost) ? raw.executionHost : base.executionHost;
  return { selectedTier, executionHost };
}

export function readConfig(cacheDir = getCacheDir()) {
  return normalizeConfig(readJsonSafe(getConfigPath(cacheDir), null));
}

export function writeConfig(patch, cacheDir = getCacheDir()) {
  const current = readConfig(cacheDir);
  const next = normalizeConfig({ ...current, ...patch });
  writeJsonAtomic(getConfigPath(cacheDir), next);
  return next;
}
