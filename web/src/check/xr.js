// Тест WebXR AR: какие функции доступны и сходятся ли позы, проекция и кадр камеры.
import {
  fovDeg,
  intrinsicsFromProjection,
  projectWithIntrinsics,
  projectWithMatrix,
  transformPoint,
} from '../geometry.js';
import { createCameraReader } from '../xr/camera-reader.js';
import { errStr, round } from './ui.js';

const BASE_FEATURES = ['local-floor', 'hit-test', 'camera-access', 'light-estimation', 'plane-detection', 'anchors', 'dom-overlay'];
const THUMB_W = 320;
const SNAPSHOT_EVERY_MS = 300;
const PLANES_EVERY_MS = 500;
const LIVE_EVERY_MS = 250;

const r3 = (v) => v.map((x) => round(x, 3));

function drawCross(ctx, [x, y], size, color) {
  ctx.strokeStyle = color;
  ctx.lineWidth = Math.max(2, size / 6);
  ctx.beginPath();
  ctx.moveTo(x - size, y);
  ctx.lineTo(x + size, y);
  ctx.moveTo(x, y - size);
  ctx.lineTo(x, y + size);
  ctx.stroke();
  ctx.beginPath();
  ctx.arc(x, y, size * 0.6, 0, Math.PI * 2);
  ctx.stroke();
}

function summarizePlanes(frame, refSpace) {
  let horizontal = 0;
  let vertical = 0;
  const horizontalY = [];
  for (const plane of frame.detectedPlanes) {
    if (plane.orientation === 'horizontal') {
      horizontal++;
      const p = frame.getPose(plane.planeSpace, refSpace);
      if (p) horizontalY.push(round(p.transform.position.y, 2));
    } else {
      vertical++;
    }
  }
  horizontalY.sort((a, b) => a - b);
  return { count: frame.detectedPlanes.size, horizontal, vertical, horizontalY };
}

/**
 * Запускает AR-сессию. Должна вызываться прямо из обработчика нажатия (нужна активация пользователем).
 * Возвращает промис, который разрешается после завершения сессии: { result, snapshot }.
 */
export async function runXrTest({ overlay, onLive, realDistance = 1 }) {
  const out = { startedAt: new Date().toISOString(), requestErrors: [] };
  if (!navigator.xr) {
    out.error = 'navigator.xr отсутствует';
    return { result: out };
  }

  const configs = [
    {
      name: 'с глубиной',
      init: {
        optionalFeatures: [...BASE_FEATURES, 'depth-sensing'],
        depthSensing: {
          usagePreference: ['cpu-optimized', 'gpu-optimized'],
          dataFormatPreference: ['luminance-alpha', 'float32'],
        },
        domOverlay: { root: overlay.root },
      },
    },
    { name: 'без глубины', init: { optionalFeatures: BASE_FEATURES, domOverlay: { root: overlay.root } } },
  ];

  let session = null;
  for (const c of configs) {
    try {
      session = await navigator.xr.requestSession('immersive-ar', c.init);
      out.requestConfig = c.name;
      break;
    } catch (e) {
      out.requestErrors.push(`${c.name}: ${errStr(e)}`);
    }
  }
  if (!session) {
    out.error = 'не удалось запустить AR-сессию';
    return { result: out };
  }

  overlay.root.classList.add('active');
  const st = {
    frames: 0,
    framesWithoutPose: 0,
    cameraFrames: 0,
    snapshots: 0,
    blackSnapshots: 0,
    hitFrames: 0,
    lightFrames: 0,
    depthFrames: 0,
    planesMax: 0,
    reflectionChanges: 0,
    projectionMaxDiffPx: 0,
    glErrors: [],
  };
  const live = {};
  let t0 = null;
  let tLast = null;
  let lastHit = null;
  let marker = null;
  let flipY = true;
  let lastSnapshot = -1e9;
  let lastPlanes = -1e9;
  let lastLive = -1e9;
  let markerChecks = [];

  // Линейка: точки на полу парами А→Б (начало рулетки → отметка). Сброс очищает экран, но не журнал пар.
  const ruler = {
    realDistance,
    points: [], // текущие точки на экране
    pairs: [], // журнал измеренных пар
    floorYs: [], // высоты всех отмеченных точек пола
    heightSamples: [], // высота камеры над полом во времени
  };
  let lastHeightSample = -1e9;
  const floorY = () => (ruler.floorYs.length ? ruler.floorYs.reduce((s, y) => s + y, 0) / ruler.floorYs.length : null);

  try {
    const canvas = document.createElement('canvas');
    const gl = canvas.getContext('webgl2', { xrCompatible: true, alpha: true, antialias: false });
    if (!gl) throw new Error('WebGL2 недоступен');
    const layer = new XRWebGLLayer(session, gl);
    session.updateRenderState({ baseLayer: layer });

    out.enabledFeatures = session.enabledFeatures ? Array.from(session.enabledFeatures) : 'session.enabledFeatures не поддерживается';
    out.domOverlay = session.domOverlayState?.type ?? null;
    out.environmentBlendMode = session.environmentBlendMode ?? null;
    // depthUsage может что-то вернуть, даже если глубина не включилась, — верим только enabledFeatures.
    const depthEnabled = Array.isArray(out.enabledFeatures) && out.enabledFeatures.includes('depth-sensing');
    try {
      out.depth = depthEnabled
        ? { enabled: true, usage: session.depthUsage, format: session.depthDataFormat }
        : { enabled: false };
    } catch (e) {
      out.depth = { enabled: false, note: errStr(e) };
    }

    let refSpace;
    try {
      refSpace = await session.requestReferenceSpace('local-floor');
      out.referenceSpace = 'local-floor';
    } catch {
      refSpace = await session.requestReferenceSpace('local');
      out.referenceSpace = 'local';
    }
    const viewerSpace = await session.requestReferenceSpace('viewer');

    let hitSource = null;
    try {
      hitSource = await session.requestHitTestSource({ space: viewerSpace });
    } catch (e) {
      out.hitTestError = errStr(e);
    }

    let glBinding = null;
    try {
      glBinding = new XRWebGLBinding(session, gl);
    } catch (e) {
      out.glBindingError = errStr(e);
    }

    let lightProbe = null;
    out.reflectionCubeMap = false;
    try {
      lightProbe = await session.requestLightProbe({ reflectionFormat: session.preferredReflectionFormat ?? 'srgba8' });
      out.preferredReflectionFormat = session.preferredReflectionFormat ?? null;
      lightProbe.addEventListener('reflectionchange', () => {
        st.reflectionChanges++;
        try {
          if (glBinding?.getReflectionCubeMap(lightProbe)) out.reflectionCubeMap = true;
        } catch (e) {
          out.reflectionCubeMapError = errStr(e);
        }
      });
    } catch (e) {
      out.lightProbeError = errStr(e);
    }

    const blit = glBinding ? createCameraReader(gl) : null;
    const thumb = overlay.thumb;
    const thumbCtx = thumb.getContext('2d');
    let thumbImage = null;
    const marks = overlay.marks;
    const marksCtx = marks.getContext('2d');

    overlay.root.addEventListener('beforexrselect', (e) => e.preventDefault());
    overlay.btnMark.onclick = () => {
      if (lastHit) {
        marker = lastHit.slice();
        out.marker = { point: r3(marker), setAtFrame: st.frames };
        markerChecks = [];

        ruler.points.push(marker);
        ruler.floorYs.push(marker[1]);
        if (ruler.points.length % 2 === 0) {
          const a = ruler.points[ruler.points.length - 2];
          const b = marker;
          const dx = b[0] - a[0];
          const dy = b[1] - a[1];
          const dz = b[2] - a[2];
          const distance = Math.hypot(dx, dy, dz);
          ruler.pairs.push({
            n: ruler.pairs.length + 1,
            a: r3(a),
            b: r3(b),
            distance: round(distance, 3),
            horizontal: round(Math.hypot(dx, dz), 3),
            dy: round(dy, 3),
            ratio: round(distance / ruler.realDistance, 3),
          });
        }
      } else {
        overlay.btnMark.textContent = 'Нет точки — наведите на пол';
        setTimeout(() => (overlay.btnMark.textContent = 'Запомнить точку'), 1500);
      }
    };
    overlay.btnFlip.onclick = () => {
      flipY = !flipY;
    };
    if (overlay.btnReset) {
      overlay.btnReset.onclick = () => {
        ruler.points.length = 0;
        marker = null;
      };
    }
    overlay.btnEnd.onclick = () => session.end();

    if (!session.domOverlayState) {
      // Без dom-overlay кнопок не видно — завершаем сами через 30 с.
      setTimeout(() => session.end().catch(() => {}), 30000);
    }

    const onFrame = (t, frame) => {
      session.requestAnimationFrame(onFrame);
      t0 ??= t;
      tLast = t;
      gl.bindFramebuffer(gl.FRAMEBUFFER, layer.framebuffer);
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

      const pose = frame.getViewerPose(refSpace);
      if (!pose) {
        st.framesWithoutPose++;
        return;
      }
      st.frames++;
      live.emulatedPosition = pose.emulatedPosition;
      live.position = r3([pose.transform.position.x, pose.transform.position.y, pose.transform.position.z]);

      // высота камеры над полом (пол — средняя высота отмеченных точек)
      const fy = floorY();
      live.heightAboveFloor = fy == null ? null : pose.transform.position.y - fy;
      if (fy != null && t - lastHeightSample > 250 && ruler.heightSamples.length < 4000) {
        lastHeightSample = t;
        ruler.heightSamples.push(live.heightAboveFloor);
      }
      const view = pose.views[0];
      const vp = layer.getViewport(view);
      live.viewport = { width: vp.width, height: vp.height };

      // hit-test: точка на поверхности под центром экрана
      if (hitSource) {
        const hits = frame.getHitTestResults(hitSource);
        const p = hits.length ? hits[0].getPose(refSpace) : null;
        if (p) {
          st.hitFrames++;
          const q = p.transform.position;
          lastHit = [q.x, q.y, q.z];
        } else {
          lastHit = null;
        }
        overlay.reticle?.classList.toggle('hit', !!lastHit);
      }

      // оценка света ARCore
      if (lightProbe) {
        const est = frame.getLightEstimate(lightProbe);
        if (est) {
          st.lightFrames++;
          const d = est.primaryLightDirection;
          const i = est.primaryLightIntensity;
          live.light = {
            direction: r3([d.x, d.y, d.z]),
            intensity: r3([i.x, i.y, i.z]),
            sh: Array.from(est.sphericalHarmonicsCoefficients).map((x) => round(x, 4)),
          };
        }
      }

      // плоскости
      if (frame.detectedPlanes && t - lastPlanes > PLANES_EVERY_MS) {
        lastPlanes = t;
        live.planes = summarizePlanes(frame, refSpace);
        st.planesMax = Math.max(st.planesMax, live.planes.count);
      }

      // глубина
      if (out.depth?.enabled) {
        try {
          const info =
            out.depth.usage === 'cpu-optimized' ? frame.getDepthInformation(view) : glBinding?.getDepthInformation(view);
          if (info) {
            st.depthFrames++;
            live.depth = { width: info.width, height: info.height };
            if (info.getDepthInMeters) live.depth.centerMeters = round(info.getDepthInMeters(0.5, 0.5), 3);
          }
        } catch (e) {
          live.depthError = errStr(e);
        }
      }

      // кадр камеры
      if (view.camera && glBinding) {
        st.cameraFrames++;
        const cw = view.camera.width;
        const ch = view.camera.height;
        const K = intrinsicsFromProjection(view.projectionMatrix, cw, ch);
        live.camera = { width: cw, height: ch };
        live.K = { fx: round(K.fx, 1), fy: round(K.fy, 1), cx: round(K.cx, 1), cy: round(K.cy, 1) };
        live.fov = fovDeg(K);

        if (t - lastSnapshot > SNAPSHOT_EVERY_MS) {
          lastSnapshot = t;
          try {
            const tex = glBinding.getCameraImage(view.camera);
            const th = Math.max(1, Math.round((THUMB_W * ch) / cw));
            const img = blit.read(tex, THUMB_W, th);
            const err = gl.getError();
            if (err && st.glErrors.length < 5) st.glErrors.push(err);
            gl.bindFramebuffer(gl.FRAMEBUFFER, layer.framebuffer);

            if (!thumbImage || thumb.width !== img.w || thumb.height !== img.h) {
              thumb.width = img.w;
              thumb.height = img.h;
              thumbImage = thumbCtx.createImageData(img.w, img.h);
            }
            const rowBytes = img.w * 4;
            let sum = 0;
            for (let y = 0; y < img.h; y++) {
              const src = flipY ? img.h - 1 - y : y;
              thumbImage.data.set(img.pixels.subarray(src * rowBytes, (src + 1) * rowBytes), y * rowBytes);
            }
            for (let i = 0; i < img.pixels.length; i += 64) sum += img.pixels[i + 1];
            const mean = sum / (img.pixels.length / 64);
            st.snapshots++;
            if (mean < 2) st.blackSnapshots++;
            live.thumbMeanGreen = round(mean, 1);
            thumbCtx.putImageData(thumbImage, 0, 0);

            if (marker) {
              const Xc = transformPoint(view.transform.inverse.matrix, marker);
              const a = projectWithIntrinsics(K, Xc);
              const b = projectWithMatrix(view.projectionMatrix, Xc, cw, ch);
              if (a && b) {
                st.projectionMaxDiffPx = Math.max(st.projectionMaxDiffPx, Math.hypot(a[0] - b[0], a[1] - b[1]));
                drawCross(thumbCtx, [(a[0] * img.w) / cw, (a[1] * img.h) / ch], 10, '#ff3030');
                if (markerChecks.length < 200) {
                  markerChecks.push({ frame: st.frames, cameraPos: live.position, imagePx: r3(a) });
                }
              }
            }
          } catch (e) {
            out.cameraError = errStr(e);
          }
        }
      }

      // крестик на экране
      const dpr = window.devicePixelRatio || 1;
      const mw = Math.round(marks.clientWidth * dpr);
      const mh = Math.round(marks.clientHeight * dpr);
      if (marks.width !== mw || marks.height !== mh) {
        marks.width = mw;
        marks.height = mh;
      }
      marksCtx.clearRect(0, 0, mw, mh);
      const inv = view.transform.inverse.matrix;
      const toScreen = (P) => projectWithMatrix(view.projectionMatrix, transformPoint(inv, P), mw, mh);
      // линейка: отрезки А→Б с подписью длины и точки с буквами
      marksCtx.font = `${Math.round(15 * dpr)}px system-ui, sans-serif`;
      marksCtx.lineWidth = 3 * dpr;
      for (let i = 0; i < ruler.points.length; i++) {
        const p = toScreen(ruler.points[i]);
        if (!p) continue;
        const isB = i % 2 === 1;
        if (isB) {
          const a = toScreen(ruler.points[i - 1]);
          if (a) {
            marksCtx.strokeStyle = '#ffd54a';
            marksCtx.beginPath();
            marksCtx.moveTo(a[0], a[1]);
            marksCtx.lineTo(p[0], p[1]);
            marksCtx.stroke();
            const d = Math.hypot(...ruler.points[i].map((v, k) => v - ruler.points[i - 1][k]));
            marksCtx.fillStyle = '#ffd54a';
            marksCtx.fillText(`${d.toFixed(3)} м`, (a[0] + p[0]) / 2 + 8 * dpr, (a[1] + p[1]) / 2 - 8 * dpr);
          }
        }
        marksCtx.fillStyle = '#ffd54a';
        marksCtx.beginPath();
        marksCtx.arc(p[0], p[1], 5 * dpr, 0, Math.PI * 2);
        marksCtx.fill();
        marksCtx.fillText(`${isB ? 'Б' : 'А'}${Math.floor(i / 2) + 1}`, p[0] + 8 * dpr, p[1] + 18 * dpr);
      }
      if (marker) {
        const p = toScreen(marker);
        if (p) drawCross(marksCtx, p, 18 * dpr, '#ff3030');
      }

      if (t - lastLive > LIVE_EVERY_MS) {
        lastLive = t;
        const secs = (tLast - t0) / 1000;
        onLive?.(liveText(live, st, secs, marker, flipY, ruler, floorY()));
      }
    };
    session.requestAnimationFrame(onFrame);
  } catch (e) {
    out.error = errStr(e);
    session.end().catch(() => {});
  }

  await new Promise((resolve) => session.addEventListener('end', resolve, { once: true }));
  overlay.root.classList.remove('active');

  const seconds = t0 != null ? (tLast - t0) / 1000 : 0;
  out.stats = { ...st, seconds: round(seconds, 1), fps: seconds > 0 ? round(st.frames / seconds, 1) : null };
  out.stats.projectionMaxDiffPx = round(st.projectionMaxDiffPx, 4);
  out.camera = live.camera
    ? {
        ...live.camera,
        viewport: live.viewport,
        intrinsics: live.K,
        fovDeg: { h: round(live.fov.h, 1), v: round(live.fov.v, 1) },
        flipYChosen: flipY,
        lastThumbMeanGreen: live.thumbMeanGreen,
      }
    : null;
  out.light = live.light ?? null;
  out.planes = live.planes ?? null;
  out.depthSample = live.depth ?? null;
  if (live.depthError) out.depthError = live.depthError;
  if (out.marker) out.marker.checks = markerChecks;
  out.ruler = summarizeRuler(ruler, floorY());

  let snapshot = null;
  try {
    if (overlay.thumb.width > 0 && st.snapshots > 0) snapshot = overlay.thumb.toDataURL('image/jpeg', 0.9);
  } catch {
    // ignore
  }
  return { result: out, snapshot };
}

function median(xs) {
  if (!xs.length) return null;
  const s = [...xs].sort((a, b) => a - b);
  return s[s.length >> 1];
}

function summarizeRuler(ruler, fy) {
  const ratios = ruler.pairs.map((p) => p.ratio);
  const h = ruler.heightSamples;
  return {
    realDistance: ruler.realDistance,
    pairs: ruler.pairs,
    meanRatio: ratios.length ? round(ratios.reduce((s, r) => s + r, 0) / ratios.length, 3) : null,
    floorY: fy == null ? null : round(fy, 3),
    floorPointsY: ruler.floorYs.map((y) => round(y, 3)),
    cameraHeightAboveFloor: h.length
      ? { min: round(Math.min(...h), 3), median: round(median(h), 3), max: round(Math.max(...h), 3), samples: h.length }
      : null,
  };
}

function liveText(live, st, secs, marker, flipY, ruler, fy) {
  const lines = [];
  lines.push(`Время ${secs.toFixed(0)} с · ${secs > 0 ? (st.frames / secs).toFixed(0) : '—'} к/с · поза ${live.emulatedPosition ? 'приблизительная' : 'ок'}`);
  if (live.camera) {
    lines.push(`Кадр камеры ${live.camera.width}×${live.camera.height} · обзор ${live.fov.h.toFixed(1)}°×${live.fov.v.toFixed(1)}°`);
    lines.push(`fx ${live.K.fx} fy ${live.K.fy} cx ${live.K.cx} cy ${live.K.cy}`);
    if (st.blackSnapshots) lines.push(`! чёрных миниатюр: ${st.blackSnapshots} из ${st.snapshots}`);
  } else {
    lines.push('Кадров камеры нет (camera-access не включён?)');
  }
  lines.push(`Миниатюра: ${flipY ? 'перевёрнута по вертикали' : 'как есть'}`);
  lines.push(`Hit-test: ${st.hitFrames ? 'есть' : 'нет'}`);
  if (live.light) lines.push(`Свет ARCore: направление ${live.light.direction.join(', ')} · RGB ${live.light.intensity.join(', ')}`);
  else lines.push('Свет ARCore: нет данных');
  if (live.planes) {
    lines.push(`Плоскости: ${live.planes.count} (гориз. ${live.planes.horizontal}, y = ${live.planes.horizontalY.join(', ') || '—'}; верт. ${live.planes.vertical})`);
  }
  if (live.depth) lines.push(`Глубина: ${live.depth.width}×${live.depth.height}${live.depth.centerMeters != null ? `, в центре ${live.depth.centerMeters} м` : ''}`);
  if (marker) lines.push(`Точка: ${marker.map((x) => x.toFixed(2)).join(', ')}`);
  if (fy != null) {
    lines.push(`Пол в local-floor: y = ${fy.toFixed(3)} м · камера над полом: ${live.heightAboveFloor.toFixed(2)} м`);
  }
  const next = ruler.points.length % 2 === 0 ? 'А (начало рулетки)' : 'Б (отметка рулетки)';
  lines.push(`Линейка: следующая точка — ${next}; по рулетке ${ruler.realDistance} м`);
  for (const p of ruler.pairs.slice(-3)) {
    lines.push(`  пара ${p.n}: ${p.distance.toFixed(3)} м → ×${p.ratio.toFixed(3)} к рулетке`);
  }
  return lines.join('\n');
}
