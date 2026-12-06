// Очередь отправки кадров на dev-сервер (data/sessions/<id>/). Кадры уходят по одному по мере съёмки,
// поэтому на планшете ничего не копится, а при сбое уже отправленное сохраняется.

export class Uploader {
  constructor() {
    this.id = null;
    this.queue = [];
    this.busy = false;
    this.sent = 0;
    this.failed = 0;
    this.bytes = 0;
    this.lastError = null;
  }

  get pending() {
    return this.queue.length + (this.busy ? 1 : 0);
  }

  async start(id, meta) {
    this.id = id;
    const res = await fetch(`/api/session/start?id=${encodeURIComponent(id)}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(meta),
    });
    if (!res.ok) throw new Error(`сервер не принял сессию: ${(await res.json().catch(() => ({}))).error ?? res.status}`);
    return res.json();
  }

  enqueue(n, blob) {
    this.queue.push({ n, blob });
    this.#pump();
  }

  async #pump() {
    if (this.busy) return;
    this.busy = true;
    while (this.queue.length) {
      const job = this.queue.shift();
      try {
        const res = await fetch(`/api/session/frame?id=${encodeURIComponent(this.id)}&n=${job.n}`, {
          method: 'POST',
          headers: { 'Content-Type': 'image/jpeg' },
          body: job.blob,
        });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        this.sent++;
        this.bytes += job.blob.size;
      } catch (e) {
        this.failed++;
        this.lastError = e.message;
      }
    }
    this.busy = false;
  }

  /** Дождаться отправки всех кадров (до timeoutMs) и отправить описание сессии. */
  async finish(session, timeoutMs = 60000) {
    const t0 = performance.now();
    while (this.pending > 0 && performance.now() - t0 < timeoutMs) {
      await new Promise((r) => setTimeout(r, 100));
    }
    session.upload = { sent: this.sent, failed: this.failed, bytes: this.bytes, lastError: this.lastError };
    const res = await fetch(`/api/session/finish?id=${encodeURIComponent(this.id)}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(session),
    });
    if (!res.ok) throw new Error(`сервер не принял session.json: HTTP ${res.status}`);
    return res.json();
  }
}
