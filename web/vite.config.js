import { defineConfig } from 'vite';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { dataFiles, libraryApi, nnApi, processRunner, reportSink, sessionSink } from './dev-server/plugins.js';

const here = dirname(fileURLToPath(import.meta.url));
const dataDir = resolve(here, '../data');
const cvDir = resolve(here, '../cv');
const nnDir = resolve(here, '../nn');

export default defineConfig({
  plugins: [reportSink(dataDir), sessionSink(dataDir), processRunner(dataDir, cvDir), libraryApi(dataDir, cvDir), nnApi(nnDir), dataFiles(dataDir)],
  server: {
    // Явно IPv4: adb reverse пробрасывает порт планшета на 127.0.0.1,
    // а "localhost" в Node на Windows может означать только ::1.
    host: '127.0.0.1',
    port: 5173,
    strictPort: true,
    // data/ и cv/ меняются во время съёмки и обработки — не перезагружать из-за этого страницу
    watch: { ignored: ['**/data/**', '**/cv/**'] },
  },
  build: {
    rolldownOptions: {
      input: {
        main: resolve(here, 'index.html'),
        check: resolve(here, 'check.html'),
        capture: resolve(here, 'capture.html'),
        ar: resolve(here, 'ar.html'),
      },
    },
  },
});
