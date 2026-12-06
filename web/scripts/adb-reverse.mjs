// Пробрасывает порт dev-сервера на планшет (adb reverse) — по USB или по Wi-Fi,
// чтобы на планшете страница открывалась как http://localhost:5173 (защищённый контекст).
// Проброс сбрасывается при переподключении — тогда: npm run tablet.
// Если планшет уже переводили на Wi-Fi (npm run tablet:wifi), сначала пробуем переподключиться по сети.
// Никогда не завершается с ошибкой, чтобы не мешать запуску dev-сервера.
import { PORT, adb, devices, reverse, savedWifiAddress } from './adb-common.mjs';

try {
  let list = devices();
  const saved = savedWifiAddress();
  if (saved && !list.some((d) => d.serial === saved)) {
    try {
      adb(['connect', saved], { timeout: 5000 });
      list = devices();
    } catch {
      // планшет вне сети или перезагружался — тогда только USB
    }
  }
  if (!list.length) {
    console.warn('[adb] планшет не найден: подключите кабель (или npm run tablet:wifi) и выполните npm run tablet');
  }
  for (const d of list) {
    try {
      reverse(d.serial);
      console.log(`[adb] порт ${PORT} проброшен на ${d.serial} (${d.wifi ? 'Wi-Fi' : 'USB'}): http://localhost:${PORT}/capture.html`);
    } catch (e) {
      console.warn(`[adb] ${d.serial}: не удалось пробросить порт (${e.message.split('\n')[0]})`);
    }
  }
} catch (e) {
  console.warn(`[adb] не удалось пробросить порт (${e.message.split('\n')[0]}). Установлен ли adb (Android platform-tools)?`);
}
