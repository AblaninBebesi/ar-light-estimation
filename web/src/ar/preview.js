// Предпросмотр на ПК: болванки, освещённые найденным светом, на фоне снятой HDR-панорамы.
// Тот же Viewer, что и в AR, — заодно проверка соглашений: жёлтый маркер должен оказаться на лампе
// на фоне, а отражение в зеркальном шаре — совпасть с комнатой вокруг.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { Viewer, loadResults, mainDirectionOf } from './viewer.js';
import { NnCompare } from './nn-compare.js';

const $ = (id) => document.getElementById(id);
const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
renderer.setPixelRatio(window.devicePixelRatio);
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.toneMapping = THREE.LinearToneMapping;
renderer.outputColorSpace = THREE.SRGBColorSpace;
document.body.appendChild(renderer.domElement);

let scene, camera, controls, viewer, baseExposure = 1, spotTarget = null, center = null, sideView = null;

let library = { places: [] };
// сравнение «нейросеть — измерение — ARCore» (nn/): те же кресла в той же точке, три освещения рядом
const cmp = new NnCompare(renderer);
let compareOn = false;
let current = null; // { id, res, placement }
/** Место и вариант библиотеки, к которым относится сессия (или null). */
function placeOf(id) {
  for (const place of library.places) {
    const variant = place.variants.find((v) => v.session === id);
    if (variant) return { place, variant };
  }
  return null;
}

async function open(id) {
  const res = await loadResults(`/data/sessions/${encodeURIComponent(id)}/out`);
  const pv = placeOf(id);
  scene = new THREE.Scene();
  scene.background = res.fullTex; // снятая комната вокруг
  viewer = new Viewer(renderer, scene, res);
  window.previewDebug = { viewer, scene, renderer, camera: () => camera, controls: () => controls }; // для отладки из консоли
  const L = res.lights;
  const k = L.units_per_meter;
  const c = new THREE.Vector3().fromArray(L.center_xr);
  // кресла — на полу, в 1,6 м от точки съёмки, сбоку от главного источника (чтобы он светил сбоку-сверху),
  // сиденьем к точке съёмки. У вариантов одного места — в одной и той же точке комнаты: сторону берём у опорного
  // варианта и переводим в систему этого (долгота здесь = долгота в опорном − δ, поворот на δ вокруг вертикали).
  let toMain = mainDirectionOf(L);
  if (pv && pv.place.reference && pv.place.reference !== id) {
    const refL = await fetch(`/data/sessions/${encodeURIComponent(pv.place.reference)}/out/lights.json`, { cache: 'no-store' }).then((r) => r.json());
    toMain = mainDirectionOf(refL).applyAxisAngle(new THREE.Vector3(0, 1, 0), THREE.MathUtils.degToRad(pv.variant.yaw_to_ref_deg ?? 0));
  }
  toMain.setY(0).normalize();
  const side = new THREE.Vector3(-toMain.z, 0, toMain.x);
  const spot = c.clone().addScaledVector(side, 1.6 * k).setY(L.floor_y_xr);
  const placement = { matrix: new THREE.Matrix4().makeTranslation(spot.x, spot.y, spot.z), faceTo: c.clone() };
  viewer.placeAt(placement.matrix, placement.faceTo);
  current = { id, res, placement };
  camera = new THREE.PerspectiveCamera(60, window.innerWidth / window.innerHeight, 0.01, 100);
  camera.position.copy(c);
  controls?.dispose();
  controls = new OrbitControls(camera, renderer.domElement);
  controls.target.copy(spot).add(new THREE.Vector3(0, 0.5 * k, 0));
  controls.update();
  spotTarget = controls.target.clone();
  center = c.clone();
  // ракурс «сверху-сбоку»: главный источник сбоку, камера в ~2 м от кресел и на 1,4 м выше пола — видны свет и тени
  sideView = { pos: spot.clone().addScaledVector(side, 1.7 * k).addScaledVector(toMain, -0.7 * k).add(new THREE.Vector3(0, 1.4 * k, 0)) };
  baseExposure = L.display_exposure || 1;
  applyExposure();
  $('info').textContent = [
    ...(pv ? [`${pv.place.name} — ${pv.variant.label}` + (pv.place.reference === id ? ' (опорный вариант)'
      : ` (δ к опорному ${pv.variant.yaw_to_ref_deg?.toFixed(1)}°, совпадение ${pv.variant.match ?? '—'})`)] : []),
    `Ламп: ${viewer.lamps.length}, окон: ${viewer.dirLights.length}; фон E = ${L.ambient.irradiance_up_rgb.map((x) => x.toFixed(2)).join(' / ')}`,
    ...viewer.lamps.map((l) => `лампа #${l.id}: ${l.position_m.join(', ')} м (${l.position_method}), ${l.cct_k} K, сила ${l.intensity.toFixed(3)} (${l.intensity_method})`),
    ...viewer.dirLights.map((l) => `окно #${l.id}: высота ${l.elevation_raw_deg}°${l.elevation_clamped ? ' (свет поднят до 25°)' : ''}, ${l.cct_k} K, освещённость ${l.intensity.toFixed(3)} (E/E_фон = ${l.ratio_to_ambient})`),
    `Тень даёт: ${viewer.shadowCaster ? `${viewer.shadowCaster.position_xr ? 'лампа' : 'окно'} #${viewer.shadowCaster.id}` : '—'}`,
    'Мышь: вращать вокруг болванок, колесо — приблизить.',
  ].join('\n');
  if (compareOn) await startCompare();
}

async function startCompare() {
  const ok = await cmp.load(current.id, current.res, current.placement);
  if (!ok) {
    compareOn = false;
    $('btn-nn').classList.remove('active');
    $('nn-panel').hidden = $('nn-labels').hidden = true;
    $('info').textContent += '\nНет предсказаний нейросети для этой съёмки: cd nn && python -m lightnet.export_demo --run runs/mnv3_soft';
    onResize();
    return;
  }
  $('nn-frame').max = String(cmp.preds.frames.length - 1);
  $('nn-frame').value = String(cmp.idx);
  cmp.setMarkers(viewer.markersVisible);
  applyExposure();
  showFrameInfo();
}

function showFrameInfo() {
  const f = cmp.frame;
  if (!f) return;
  $('nn-thumb').src = `/data/sessions/${encodeURIComponent(current.id)}/${f.file}`;
  const e = (x) => (x == null ? '—' : `${Math.round(x)}°`);
  $('nn-info').textContent = [
    `Кадр ${f.n} (${cmp.idx + 1} из ${cmp.preds.frames.length}) · камера: курс ${f.heading_deg}°, наклон ${f.pitch_deg}°`,
    `Ошибка направления на главный источник (эталон — измерение): нейросеть ${e(f.dir_err_model_deg)}, ARCore ${e(f.dir_err_arcore_deg)}`,
    `Модель: ${cmp.preds.backbone}, запуск ${cmp.preds.run}, эпоха ${cmp.preds.epoch}. Стрелки ← → — соседние кадры.`,
  ].join('\n');
}

$('btn-nn').onclick = async () => {
  compareOn = !compareOn;
  $('btn-nn').classList.toggle('active', compareOn);
  $('nn-panel').hidden = $('nn-labels').hidden = !compareOn;
  onResize();
  if (compareOn) {
    frameChairs();
    await startCompare();
  }
};

/** Сравнение: колонки узкие — отходим от кресел, пока обе болванки не поместятся по ширине колонки. */
function frameChairs() {
  const k = viewer.k;
  const back = center.clone().sub(spotTarget).setY(0).normalize();
  const aspect = window.innerWidth / 3 / window.innerHeight;
  const hfov = 2 * Math.atan(Math.tan(THREE.MathUtils.degToRad(camera.fov) / 2) * aspect);
  const halfWidth = 1.05 * k; // центры кресел ±0,5 м, ширина кресла 0,85 м
  const d = Math.max(halfWidth / Math.tan(hfov / 2), 1.6 * k);
  camera.position.copy(spotTarget).addScaledVector(back, d).add(new THREE.Vector3(0, 0.3 * k, 0));
  controls.target.copy(spotTarget);
  controls.update();
}
const stepFrame = (d) => {
  if (!compareOn) return;
  cmp.setFrame(cmp.idx + d);
  $('nn-frame').value = String(cmp.idx);
  showFrameInfo();
};
$('nn-frame').oninput = () => {
  cmp.setFrame(parseInt($('nn-frame').value, 10));
  showFrameInfo();
};
$('nn-prev').onclick = () => stepFrame(-1);
$('nn-next').onclick = () => stepFrame(1);
window.addEventListener('keydown', (ev) => {
  if (ev.key === 'ArrowLeft') stepFrame(-1);
  if (ev.key === 'ArrowRight') stepFrame(1);
});

function applyExposure() {
  const ev = parseFloat($('exp').value);
  $('exp-val').textContent = `${ev >= 0 ? '+' : ''}${ev.toFixed(1)} EV`;
  if (viewer) viewer.setExposure(Math.log2(baseExposure) + ev);
  if (viewer && viewer.mode !== 'ours') renderer.toneMappingExposure = baseExposure * 2 ** ev;
  if (compareOn) cmp.setExposure(Math.log2(baseExposure) + ev);
}

$('exp').oninput = applyExposure;
for (const b of document.querySelectorAll('[data-mode]')) {
  b.onclick = () => {
    viewer?.setMode(b.dataset.mode);
    document.querySelectorAll('[data-mode]').forEach((x) => x.classList.toggle('active', x === b));
    applyExposure();
  };
}
$('btn-markers').onclick = () => {
  viewer.markersVisible = !viewer.markersVisible;
  $('btn-markers').classList.toggle('active', viewer.markersVisible);
  viewer.applyMode();
  if (compareOn) cmp.setMarkers(viewer.markersVisible);
};
// из точки съёмки — на главный источник: маркер должен закрыть лампу или окно на фоне
$('btn-look').onclick = () => {
  if (!viewer) return;
  camera.position.copy(center);
  controls.target.copy(center).addScaledVector(mainDirection(center), 2.5 * viewer.k);
  controls.update();
};

/** Направление из точки съёмки на главный источник этого варианта (для «Смотреть на источник»). */
function mainDirection() {
  return mainDirectionOf(viewer.res.lights);
}
$('btn-side').onclick = () => {
  if (!sideView) return;
  camera.position.copy(sideView.pos);
  controls.target.copy(spotTarget);
  controls.update();
};
$('btn-back').onclick = () => {
  if (!spotTarget) return;
  camera.position.copy(center);
  controls.target.copy(spotTarget);
  controls.update();
};
function onResize() {
  renderer.setSize(window.innerWidth, window.innerHeight);
  if (camera) {
    camera.aspect = (compareOn ? window.innerWidth / 3 : window.innerWidth) / window.innerHeight;
    camera.updateProjectionMatrix();
  }
}
window.addEventListener('resize', onResize);

// выбор: место → вариант освещения (библиотека, data/library.json), отдельно — съёмки вне библиотеки
const sessions = (await fetch('/api/sessions').then((r) => r.json())).filter((s) => s.viewer);
library = await fetch('/api/library', { cache: 'no-store' }).then((r) => r.json()).catch(() => ({ places: [] }));
const opt = (value, text) => Object.assign(document.createElement('option'), { value, textContent: text });
const groups = library.places.map((p) => {
  const g = Object.assign(document.createElement('optgroup'), { label: p.name });
  g.append(...p.variants.filter((v) => sessions.some((s) => s.id === v.session))
    .map((v) => opt(v.session, v.label + (v.reliable === false ? ' (совмещение ненадёжно)' : ''))));
  return g;
});
const loose = sessions.filter((s) => !placeOf(s.id));
if (loose.length) {
  const g = Object.assign(document.createElement('optgroup'), { label: 'Вне библиотеки' });
  g.append(...loose.map((s) => opt(s.id, s.id)));
  groups.push(g);
}
$('session').replaceChildren(...groups);
$('session').onchange = () => open($('session').value);
const want = new URLSearchParams(location.search).get('id');
if (want && sessions.some((s) => s.id === want)) $('session').value = want;
if (sessions.length) await open($('session').value);
else $('info').textContent = 'Нет обработанных сессий: python -m pipeline.run ../data/sessions/<id>';

renderer.setAnimationLoop(() => {
  if (!scene || !camera) return;
  if (!compareOn || !cmp.items.length) {
    renderer.setScissorTest(false);
    renderer.setViewport(0, 0, window.innerWidth, window.innerHeight);
    renderer.render(scene, camera);
    return;
  }
  // три колонки: нейросеть | измерено | ARCore — одна камера, одни кресла, разный свет
  const w = window.innerWidth / 3, h = window.innerHeight;
  renderer.setScissorTest(true);
  [cmp.scene('model'), scene, cmp.scene('arcore')].forEach((sc, i) => {
    renderer.setViewport(i * w, 0, w, h);
    renderer.setScissor(i * w, 0, w, h);
    renderer.render(sc, camera);
  });
  renderer.setScissorTest(false);
});
