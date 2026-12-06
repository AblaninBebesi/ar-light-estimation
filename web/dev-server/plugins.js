// Плагины dev-сервера Vite: приём отчётов и сессий с планшета, раздача файлов из data/,
// запуск обработки (cv/pipeline/run.py). Работают только в `npm run dev`.
import { spawn } from 'node:child_process';
import { createReadStream } from 'node:fs';
import { appendFile, mkdir, readFile, readdir, stat, writeFile } from 'node:fs/promises';
import { extname, resolve, sep } from 'node:path';

const ID_RE = /^[\p{L}\p{N}_-]{1,80}$/u;
const MIME = {
  '.json': 'application/json',
  '.hdr': 'application/octet-stream',
  '.bin': 'application/octet-stream',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.png': 'image/png',
  '.txt': 'text/plain; charset=utf-8',
};

function readBody(req, limit) {
  return new Promise((resolveBody, reject) => {
    const chunks = [];
    let size = 0;
    req.on('data', (c) => {
      size += c.length;
      if (size > limit) {
        reject(new Error('слишком большой запрос'));
        req.destroy();
        return;
      }
      chunks.push(c);
    });
    req.on('end', () => resolveBody(Buffer.concat(chunks)));
    req.on('error', reject);
  });
}

function sendJson(res, status, obj) {
  res.statusCode = status;
  res.setHeader('Content-Type', 'application/json; charset=utf-8');
  res.end(JSON.stringify(obj));
}

/** POST /api/report — отчёт страницы проверки → data/device-reports/. */
export function reportSink(dataDir) {
  const dir = resolve(dataDir, 'device-reports');
  return {
    name: 'report-sink',
    configureServer(server) {
      server.middlewares.use('/api/report', async (req, res) => {
        if (req.method !== 'POST') return sendJson(res, 405, { error: 'POST only' });
        try {
          const report = JSON.parse((await readBody(req, 20_000_000)).toString('utf8'));
          const id = String(report.id ?? Date.now()).replace(/[^\w-]/g, '');
          await mkdir(dir, { recursive: true });

          // Снимки кадров приходят как data URL — сохраняем отдельными файлами.
          const snapshots = report.snapshots ?? {};
          delete report.snapshots;
          const saved = [];
          for (const [name, dataUrl] of Object.entries(snapshots)) {
            const m = /^data:image\/(jpeg|png);base64,(.+)$/.exec(dataUrl ?? '');
            if (!m) continue;
            const file = `report-${id}-${name.replace(/[^\w-]/g, '')}.${m[1] === 'jpeg' ? 'jpg' : 'png'}`;
            await writeFile(resolve(dir, file), Buffer.from(m[2], 'base64'));
            saved.push(file);
          }
          report.snapshotFiles = saved;

          const file = `report-${id}.json`;
          await writeFile(resolve(dir, file), JSON.stringify(report, null, 2));
          server.config.logger.info(`[report] сохранён data/device-reports/${file}`);
          sendJson(res, 200, { ok: true, file });
        } catch (e) {
          sendJson(res, 400, { error: String(e) });
        }
      });
    },
  };
}

/**
 * Приём сессий захвата → data/sessions/<id>/:
 *   POST /api/session/start?id=…        JSON с метаданными → meta.json
 *   POST /api/session/frame?id=…&n=…    JPEG кадра → frames/000001.jpg
 *   POST /api/session/finish?id=…       JSON сессии → session.json
 *   POST /api/session/viewlog?id=…      запись журнала AR-просмотра → view_log.jsonl (+ кадр view/000001.jpg)
 */
export function sessionSink(dataDir) {
  const root = resolve(dataDir, 'sessions');
  return {
    name: 'session-sink',
    configureServer(server) {
      server.middlewares.use('/api/session', async (req, res) => {
        if (req.method !== 'POST') return sendJson(res, 405, { error: 'POST only' });
        const url = new URL(req.url, 'http://local');
        const id = url.searchParams.get('id') ?? '';
        if (!ID_RE.test(id)) return sendJson(res, 400, { error: 'неверный id сессии' });
        const dir = resolve(root, id);
        try {
          if (url.pathname === '/start') {
            const meta = JSON.parse((await readBody(req, 1_000_000)).toString('utf8'));
            await mkdir(resolve(dir, 'frames'), { recursive: true });
            await writeFile(resolve(dir, 'meta.json'), JSON.stringify(meta, null, 2));
            server.config.logger.info(`[session] начата data/sessions/${id}`);
            return sendJson(res, 200, { ok: true, dir: `data/sessions/${id}` });
          }
          if (url.pathname === '/frame') {
            const n = Number(url.searchParams.get('n'));
            if (!Number.isInteger(n) || n < 1 || n > 99999) return sendJson(res, 400, { error: 'неверный номер кадра' });
            const body = await readBody(req, 10_000_000);
            await mkdir(resolve(dir, 'frames'), { recursive: true });
            await writeFile(resolve(dir, 'frames', `${String(n).padStart(6, '0')}.jpg`), body);
            return sendJson(res, 200, { ok: true });
          }
          if (url.pathname === '/finish') {
            const session = JSON.parse((await readBody(req, 50_000_000)).toString('utf8'));
            await mkdir(dir, { recursive: true });
            await writeFile(resolve(dir, 'session.json'), JSON.stringify(session, null, 1));
            const frames = (await readdir(resolve(dir, 'frames')).catch(() => [])).length;
            server.config.logger.info(`[session] завершена data/sessions/${id}: ${frames} кадров`);
            return sendJson(res, 200, { ok: true, dir: `data/sessions/${id}`, frames });
          }
          if (url.pathname === '/viewlog') {
            // журнал просмотра: поза, найденный поворот курса, экспозиция, маленький кадр — для разбора на ПК
            const rec = JSON.parse((await readBody(req, 2_000_000)).toString('utf8'));
            const m = typeof rec.thumb === 'string' && rec.thumb.match(/^data:image\/jpeg;base64,(.+)$/);
            delete rec.thumb;
            if (m && Number.isInteger(rec.n) && rec.n > 0 && rec.n < 100000) {
              await mkdir(resolve(dir, 'view'), { recursive: true });
              rec.thumb = `view/${String(rec.n).padStart(6, '0')}.jpg`;
              await writeFile(resolve(dir, rec.thumb), Buffer.from(m[1], 'base64'));
            }
            await appendFile(resolve(dir, 'view_log.jsonl'), JSON.stringify(rec) + '\n');
            return sendJson(res, 200, { ok: true });
          }
          sendJson(res, 404, { error: 'нет такого метода' });
        } catch (e) {
          sendJson(res, 400, { error: String(e) });
        }
      });
    },
  };
}

/**
 * Обработка сессии на ПК (этапы 1–5 + экспорт для AR) по запросу с планшета:
 *   POST /api/process?id=…&ceiling=2.7   — запустить (если уже идёт — вернуть состояние)
 *   GET  /api/process/status?id=…        — { state: running|done|error, stage, total, lines, seconds }
 */
export function processRunner(dataDir, cvDir) {
  const jobs = new Map();
  const python = process.env.PYTHON || (process.platform === 'win32' ? 'python' : 'python3');
  const status = (job) => ({
    state: job.state,
    stage: job.stage,
    total: job.total,
    stageName: job.stageName,
    lines: job.lines.slice(-25),
    seconds: Math.round((Date.now() - job.started) / 1000),
    exitCode: job.exitCode,
  });
  return {
    name: 'process-runner',
    configureServer(server) {
      // GET /api/sessions — список сессий и что для них уже посчитано (для предпросмотра на ПК)
      server.middlewares.use('/api/sessions', async (req, res) => {
        const root = resolve(dataDir, 'sessions');
        const names = (await readdir(root, { withFileTypes: true }).catch(() => [])).filter((d) => d.isDirectory()).map((d) => d.name);
        const list = [];
        for (const name of names) {
          const has = async (f) => stat(resolve(root, name, f)).then(() => true, () => false);
          list.push({ id: name, lights: await has('out/lights.json'), viewer: await has('out/viewer/viewer.json'), session: await has('session.json') });
        }
        sendJson(res, 200, list);
      });
      server.middlewares.use('/api/process', (req, res) => {
        const url = new URL(req.url, 'http://local');
        const id = url.searchParams.get('id') ?? '';
        if (!ID_RE.test(id)) return sendJson(res, 400, { error: 'неверный id сессии' });
        if (url.pathname === '/status' && req.method === 'GET') {
          const job = jobs.get(id);
          return job ? sendJson(res, 200, status(job)) : sendJson(res, 404, { state: 'none' });
        }
        if (url.pathname !== '/' || req.method !== 'POST') return sendJson(res, 405, { error: 'POST /api/process или GET /api/process/status' });
        const running = jobs.get(id);
        if (running && running.state === 'running') return sendJson(res, 200, status(running));
        const ceiling = Number(url.searchParams.get('ceiling') ?? 2.7);
        if (!(ceiling > 1.5 && ceiling < 6)) return sendJson(res, 400, { error: 'высота потолка — от 1,5 до 6 м' });
        const sessionDir = resolve(dataDir, 'sessions', id);
        const job = { state: 'running', stage: 0, total: 0, stageName: '', lines: [], started: Date.now(), exitCode: null };
        jobs.set(id, job);
        const child = spawn(python, ['-m', 'pipeline.run', sessionDir, '--ceiling-height', String(ceiling)], {
          cwd: cvDir,
          env: { ...process.env, PYTHONIOENCODING: 'utf-8', PYTHONUNBUFFERED: '1' },
        });
        const onData = (buf) => {
          for (const line of buf.toString('utf8').split(/\r?\n/)) {
            if (!line.trim()) continue;
            job.lines.push(line);
            if (job.lines.length > 400) job.lines.shift();
            const m = /^STAGE (\d+)\/(\d+): (.*)$/.exec(line);
            if (m) [job.stage, job.total, job.stageName] = [Number(m[1]), Number(m[2]), m[3]];
          }
        };
        child.stdout.on('data', onData);
        child.stderr.on('data', onData);
        child.on('close', (code) => {
          job.exitCode = code;
          job.state = code === 0 ? 'done' : 'error';
          server.config.logger.info(`[process] ${id}: ${job.state} за ${Math.round((Date.now() - job.started) / 1000)} с`);
        });
        child.on('error', (e) => {
          job.state = 'error';
          job.lines.push(`не удалось запустить ${python}: ${e.message}`);
        });
        server.config.logger.info(`[process] ${id}: запуск, потолок ${ceiling} м`);
        return sendJson(res, 200, status(job));
      });
    },
  };
}

/** GET /data/… — только чтение файлов из data/ (для просмотра результатов в браузере). */
export function dataFiles(dataDir) {
  const root = resolve(dataDir);
  return {
    name: 'data-files',
    configureServer(server) {
      server.middlewares.use('/data', async (req, res, next) => {
        if (req.method !== 'GET' && req.method !== 'HEAD') return next();
        try {
          const rel = decodeURIComponent(new URL(req.url, 'http://local').pathname);
          const file = resolve(root, `.${rel}`);
          if (file !== root && !file.startsWith(root + sep)) return sendJson(res, 403, { error: 'вне data/' });
          const st = await stat(file);
          if (!st.isFile()) return next();
          res.setHeader('Content-Type', MIME[extname(file).toLowerCase()] ?? 'application/octet-stream');
          res.setHeader('Content-Length', st.size);
          res.setHeader('Cache-Control', 'no-cache');
          if (req.method === 'HEAD') return res.end();
          createReadStream(file).pipe(res);
        } catch {
          next();
        }
      });
    },
  };
}

/**
 * Библиотека панорам (cv/pipeline/library.py, каталог data/library.json): место → варианты освещения.
 *   GET  /api/library        — каталог { places: [{ id, name, spot_hint, reference, variants: [...] }] }
 *   POST /api/library/add    — JSON { place, name, session, label, tags: {k: v}, spot } → добавить вариант
 *                              и заново совместить все варианты места (python -m pipeline.library add …)
 */
export function libraryApi(dataDir, cvDir) {
  const python = process.env.PYTHON || (process.platform === 'win32' ? 'python' : 'python3');
  const PLACE_RE = /^[\p{L}\p{N}_-]{1,40}$/u;
  const clean = (s, n = 80) => String(s ?? '').replace(/[\r\n]/g, ' ').slice(0, n);
  return {
    name: 'library-api',
    configureServer(server) {
      server.middlewares.use('/api/library', async (req, res) => {
        const url = new URL(req.url, 'http://local');
        if (req.method === 'GET' && url.pathname === '/') {
          const text = await readFile(resolve(dataDir, 'library.json'), 'utf8').catch(() => '{"places": []}');
          return sendJson(res, 200, JSON.parse(text));
        }
        if (req.method === 'POST' && url.pathname === '/add') {
          let body;
          try {
            body = JSON.parse((await readBody(req, 100_000)).toString('utf8'));
          } catch (e) {
            return sendJson(res, 400, { error: `неверный JSON: ${e}` });
          }
          if (!PLACE_RE.test(body.place ?? '')) return sendJson(res, 400, { error: 'неверный id места' });
          if (!ID_RE.test(body.session ?? '')) return sendJson(res, 400, { error: 'неверный id сессии' });
          const tags = Object.entries(body.tags ?? {})
            .filter(([k, v]) => /^[a-z_]{1,20}$/.test(k) && /^[\p{L}\p{N}_-]{1,20}$/u.test(String(v)))
            .map(([k, v]) => `${k}=${v}`).join(',');
          const args = ['-m', 'pipeline.library', 'add', body.place, resolve(dataDir, 'sessions', body.session)];
          if (body.name) args.push('--name', clean(body.name, 40));
          if (body.label) args.push('--label', clean(body.label));
          if (tags) args.push('--tags', tags);
          if (body.spot) args.push('--spot', clean(body.spot, 120));
          const lines = [];
          const code = await new Promise((done) => {
            const child = spawn(python, args, { cwd: cvDir, env: { ...process.env, PYTHONIOENCODING: 'utf-8', PYTHONUNBUFFERED: '1' } });
            const onData = (buf) => lines.push(...buf.toString('utf8').split(/\r?\n/).filter((l) => l.trim()));
            child.stdout.on('data', onData);
            child.stderr.on('data', onData);
            child.on('close', done);
            child.on('error', (e) => { lines.push(String(e)); done(-1); });
          });
          server.config.logger.info(`[library] ${body.place} ← ${body.session}: ${code === 0 ? 'добавлено' : 'ошибка'}`);
          return sendJson(res, code === 0 ? 200 : 500, { ok: code === 0, lines: lines.slice(-20) });
        }
        sendJson(res, 405, { error: 'GET /api/library или POST /api/library/add' });
      });
    },
  };
}

/**
 * AR-режим «Нейросеть» (nn/lightnet/serve.py): планшет присылает кадр 192×120 и позу камеры, получает свет.
 *   POST /api/nn/predict   JSON { img: base64 RGB, w, h, heading, pitch, roll } → { sh9, dir, E, ms } (мир ARCore, единицы кадра)
 *   GET  /api/nn/status    — запущена ли модель
 * Процесс с моделью стартует при первом запросе (~5 с: загрузка на видеокарту) и живёт вместе с dev-сервером.
 */
export function nnApi(nnDir) {
  const python = process.env.PYTHON || (process.platform === 'win32' ? 'python' : 'python3');
  let child = null;
  let ready = null; // Promise — модель загружена
  let info = null;
  let buf = '';
  let seq = 0;
  const pending = new Map();
  const start = (logger) => {
    child = spawn(python, ['-m', 'lightnet.serve', '--run', 'runs/mnv3_soft'], {
      cwd: nnDir, env: { ...process.env, PYTHONIOENCODING: 'utf-8', PYTHONUNBUFFERED: '1' },
    });
    ready = new Promise((resolve, reject) => {
      child.stdout.on('data', (d) => {
        buf += d.toString('utf8');
        let i;
        while ((i = buf.indexOf('\n')) >= 0) {
          const line = buf.slice(0, i);
          buf = buf.slice(i + 1);
          if (!line.trim()) continue;
          let msg;
          try {
            msg = JSON.parse(line);
          } catch {
            continue;
          }
          if (msg.ready) {
            info = msg;
            logger.info(`[nn] модель загружена: ${msg.backbone}, ${msg.run}, ${msg.device}`);
            resolve(msg);
          } else if (pending.has(msg.id)) {
            pending.get(msg.id)(msg);
            pending.delete(msg.id);
          }
        }
      });
      child.stderr.on('data', () => {}); // предупреждения библиотек — не наше дело
      child.on('exit', (code) => {
        logger.info(`[nn] процесс модели завершился (${code})`);
        for (const r of pending.values()) r({ error: 'процесс модели завершился' });
        pending.clear();
        child = null;
        ready = null;
        info = null;
        reject(new Error('процесс модели завершился'));
      });
    });
    ready.catch(() => {});
  };
  return {
    name: 'nn-api',
    configureServer(server) {
      server.middlewares.use('/api/nn', async (req, res) => {
        const url = new URL(req.url, 'http://local');
        if (req.method === 'GET' && url.pathname === '/status') return sendJson(res, 200, { running: !!child, ready: !!info, info });
        if (req.method !== 'POST' || url.pathname !== '/predict') return sendJson(res, 405, { error: 'POST /api/nn/predict' });
        let body;
        try {
          body = JSON.parse((await readBody(req, 2_000_000)).toString('utf8'));
        } catch (e) {
          return sendJson(res, 400, { error: `неверный JSON: ${e}` });
        }
        if (!child) start(server.config.logger);
        try {
          await ready;
        } catch (e) {
          return sendJson(res, 500, { error: String(e) });
        }
        const id = ++seq;
        const answer = await new Promise((resolve) => {
          pending.set(id, resolve);
          child.stdin.write(JSON.stringify({ ...body, id }) + '\n');
          setTimeout(() => {
            if (pending.has(id)) {
              pending.delete(id);
              resolve({ error: 'модель не ответила за 5 с' });
            }
          }, 5000);
        });
        sendJson(res, answer.error ? 500 : 200, answer);
      });
    },
  };
}
