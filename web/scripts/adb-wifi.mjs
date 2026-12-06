// Перевод планшета на adb по Wi-Fi: один раз с кабелем, дальше — без него.
//   npm run tablet:wifi
// 1) планшет подключён по USB → узнаём его адрес в Wi-Fi;
// 2) adb tcpip 5555 → adb connect <ip>:5555;
// 3) adb reverse по Wi-Fi — на планшете страница по-прежнему http://localhost:5173 (защищённый контекст).
// Режим сбрасывается при перезагрузке планшета — тогда снова подключить кабель и повторить.
import { ADB_TCP_PORT, PORT, adb, devices, reverse, saveWifiAddress, sleep } from './adb-common.mjs';

function fail(msg) {
  console.error(`[wifi] ${msg}`);
  process.exit(1);
}

const usb = devices().filter((d) => !d.wifi);
if (!usb.length) fail('планшет по USB не найден: подключите кабель (с включённой отладкой по USB) и повторите');
if (usb.length > 1) fail(`подключено несколько устройств по USB: ${usb.map((d) => d.serial).join(', ')} — оставьте одно`);
const serial = usb[0].serial;

const ipOut = adb(['-s', serial, 'shell', 'ip', '-f', 'inet', 'addr', 'show', 'wlan0']);
const ip = /inet (\d+\.\d+\.\d+\.\d+)/.exec(ipOut)?.[1];
if (!ip) fail('у планшета нет адреса в Wi-Fi: подключите его к той же сети, что и компьютер');
const addr = `${ip}:${ADB_TCP_PORT}`;
console.log(`[wifi] планшет ${serial}, адрес в Wi-Fi ${ip}`);

adb(['-s', serial, 'tcpip', String(ADB_TCP_PORT)]);
let connected = false;
for (let attempt = 0; attempt < 8 && !connected; attempt++) {
  await sleep(1000);
  try {
    const out = adb(['connect', addr]);
    connected = /connected to/.test(out) && devices().some((d) => d.serial === addr);
  } catch {
    // планшет ещё перезапускает adb — пробуем снова
  }
}
if (!connected) {
  fail(`не удалось подключиться к ${addr}. Проверьте, что ПК и планшет в одной сети и сеть не изолирует устройства друг от друга`);
}
saveWifiAddress(addr);
reverse(addr);
console.log(`[wifi] подключено по Wi-Fi (${addr}), порт ${PORT} проброшен. Кабель можно отключить.`);
console.log(`[wifi] на планшете: http://localhost:${PORT}/capture.html`);
console.log('[wifi] после перезагрузки планшета режим сбросится — снова кабель и npm run tablet:wifi');
