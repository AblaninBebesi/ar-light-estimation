// Общее для скриптов работы с планшетом через adb.
import { execFileSync } from 'node:child_process';
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

export const PORT = 5173;
export const ADB_TCP_PORT = 5555;

const exe = process.platform === 'win32' ? 'adb.exe' : 'adb';
const sdkDirs = [
  process.env.ANDROID_HOME,
  process.env.ANDROID_SDK_ROOT,
  process.env.LOCALAPPDATA && join(process.env.LOCALAPPDATA, 'Android', 'Sdk'),
  process.env.HOME && join(process.env.HOME, 'Library', 'Android', 'sdk'),
  process.env.HOME && join(process.env.HOME, 'Android', 'Sdk'),
].filter(Boolean);
export const ADB = sdkDirs.map((d) => join(d, 'platform-tools', exe)).find((p) => existsSync(p)) ?? 'adb';

// Последний известный адрес планшета в Wi-Fi (не в git).
const IP_FILE = join(dirname(fileURLToPath(import.meta.url)), '..', '.tablet-wifi');

export function adb(args, opts = {}) {
  return execFileSync(ADB, args, { encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'], timeout: 15000, ...opts });
}

/** Подключённые устройства: [{ serial, wifi }] — wifi = подключение по сети (serial вида ip:port). */
export function devices() {
  return adb(['devices'])
    .split('\n')
    .slice(1)
    .map((l) => l.trim().split(/\s+/))
    .filter(([serial, state]) => serial && state === 'device')
    .map(([serial]) => ({ serial, wifi: /:\d+$/.test(serial) }));
}

export function savedWifiAddress() {
  try {
    return readFileSync(IP_FILE, 'utf8').trim() || null;
  } catch {
    return null;
  }
}

export function saveWifiAddress(addr) {
  writeFileSync(IP_FILE, `${addr}\n`);
}

export function reverse(serial) {
  adb(['-s', serial, 'reverse', `tcp:${PORT}`, `tcp:${PORT}`]);
}

export const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
