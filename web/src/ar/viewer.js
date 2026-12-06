// Этап 6: болванки в AR, освещённые найденным светом (lights.json этапа 5).
// Координаты: свет посчитан в системе мира этой же AR-сессии (local-floor), единицы — как у ARCore,
// яркость — в единицах HDR-панорамы; экспозицию рендера подстраиваем под камеру (exposure.js).
// Курс панорамы может разойтись с текущим курсом ARCore (дрейф, сброс отслеживания) — весь «наш» свет и маркеры
// лежат в группе aligned, которую setYaw поворачивает вокруг вертикали через точку съёмки.
import * as THREE from 'three';
import { HDRLoader } from 'three/addons/loaders/HDRLoader.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { XREstimatedLight } from 'three/addons/webxr/XREstimatedLight.js';

const LUMA = [0.2126, 0.7152, 0.0722];
const UP = new THREE.Vector3(0, 1, 0);

// Поворот 9 гармоник вокруг вертикали: проекция повёрнутой функции на базис по точкам «решётки Фибоначчи».
const SH_N = 512;
const SH_DIRS = Array.from({ length: SH_N }, (_, i) => {
  const z = 1 - (2 * i + 1) / SH_N;
  const r = Math.sqrt(1 - z * z);
  const phi = i * Math.PI * (3 - Math.sqrt(5));
  return new THREE.Vector3(r * Math.cos(phi), z, r * Math.sin(phi));
});
const SH_BASIS = SH_DIRS.map((d) => {
  const b = new Array(9).fill(0);
  THREE.SphericalHarmonics3.getBasisAt(d, b);
  return b;
});
function rotateShY(sh, angle, out) {
  const c = new THREE.Vector3(); // getAt пишет RGB в Vector3 (как и коэффициенты), не в Color
  const v = new THREE.Vector3();
  for (const co of out.coefficients) co.set(0, 0, 0);
  for (let i = 0; i < SH_N; i++) {
    sh.getAt(v.copy(SH_DIRS[i]).applyAxisAngle(UP, -angle), c); // f'(d) = f(R⁻¹d)
    for (let k = 0; k < 9; k++) out.coefficients[k].addScaledVector(c, (SH_BASIS[i][k] * 4 * Math.PI) / SH_N);
  }
  return out;
}
const luma = (c) => c[0] * LUMA[0] + c[1] * LUMA[1] + c[2] * LUMA[2];

export async function loadResults(base) {
  const [lights, envTex, fullTex, radiance, meta] = await Promise.all([
    fetch(`${base}/lights.json`, { cache: 'no-store' }).then((r) => r.json()),
    new HDRLoader().setDataType(THREE.HalfFloatType).loadAsync(`${base}/viewer/env.hdr`),
    new HDRLoader().setDataType(THREE.HalfFloatType).loadAsync(`${base}/viewer/full.hdr`),
    fetch(`${base}/viewer/radiance_256.bin`, { cache: 'no-store' }).then((r) => r.arrayBuffer()).then((b) => new Float32Array(b)),
    fetch(`${base}/viewer/viewer.json`, { cache: 'no-store' }).then((r) => r.json()).catch(() => ({})),
  ]);
  const chair = await loadChair();
  envTex.mapping = THREE.EquirectangularReflectionMapping;
  fullTex.mapping = THREE.EquirectangularReflectionMapping;
  // курс ARCore к концу съёмки относительно панорамы (cv/pipeline/run.py) — начальная поправка для AR-просмотра
  const arcoreYawDeg = meta.arcore_yaw_offset?.deg ?? 0;
  // где стоял снимающий к концу съёмки — в текущей системе ARCore (по умолчанию — центр съёмки)
  const liveCenterXr = meta.arcore_yaw_offset?.center_live_xr ?? lights.center_xr;
  return { lights, envTex, fullTex, radiance, arcoreYawDeg, liveCenterXr, chair };
}

/** Кресло ArmChair_01 (Poly Haven, CC0; см. public/models/ArmChair_01/README.md): размеры в метрах, ноль — на полу. */
let chairPromise = null;
export function loadChair() {
  chairPromise ??= new GLTFLoader().loadAsync(`${import.meta.env.BASE_URL}models/ArmChair_01/ArmChair_01_1k.gltf`).then((g) => {
    let mesh = null;
    g.scene.traverse((o) => { if (o.isMesh && !mesh) mesh = o; });
    // верх подушки сиденья (лучом сверху у переднего края спинки) — туда ставится зеркальный шар
    const ray = new THREE.Raycaster();
    let seat = { y: 0.45, z: 0.05 };
    for (const z of [0.1, 0.05, 0]) {
      ray.set(new THREE.Vector3(0, 3, z), new THREE.Vector3(0, -1, 0));
      const hit = ray.intersectObject(mesh, false)[0];
      if (hit && hit.point.y > 0.25 && hit.point.y < 0.7) {
        seat = { y: hit.point.y, z };
        break;
      }
    }
    return { geometry: mesh.geometry, material: mesh.material, seat };
  });
  return chairPromise;
}

/**
 * Маска ворса: ткань в атласе светлая (яркость 0,55–0,66), резное дерево тёмное (0,1–0,33). Ворс (sheen) — только
 * на ткани и с её цветом, слегка высветленным: у велюра блик по краям светлее основы.
 */
function sheenMaskTexture(map) {
  const img = map.image;
  const w = Math.min(512, img.width), h = Math.min(512, img.height);
  const cv = document.createElement('canvas');
  cv.width = w;
  cv.height = h;
  const ctx = cv.getContext('2d');
  ctx.drawImage(img, 0, 0, w, h);
  const data = ctx.getImageData(0, 0, w, h);
  const px = data.data;
  for (let i = 0; i < px.length; i += 4) {
    const lum = (0.2126 * px[i] + 0.7152 * px[i + 1] + 0.0722 * px[i + 2]) / 255;
    const t = Math.min(1, Math.max(0, (lum - 0.38) / 0.1));
    const m = t * t * (3 - 2 * t);
    for (let c = 0; c < 3; c++) px[i + c] = Math.round(m * (0.5 * px[i + c] + 0.5 * 255));
  }
  ctx.putImageData(data, 0, 0);
  const tex = new THREE.CanvasTexture(cv);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.flipY = map.flipY; // у glTF — false
  tex.channel = map.channel;
  return tex;
}

/**
 * Главный источник — самый сильный в точке съёмки (освещённость: лампа — I/d², окно — его E). Он даёт тень
 * (тень одна: каждая дорогая), к нему же предпросмотр ставит кресла сбоку.
 */
/**
 * Свет из одного предсказания (нейросеть по кадру): фон — 9 гармоник, главный источник — направленный свет.
 * Формат — как lights.json, чтобы его рисовал тот же Viewer. center — где камера (для маркера), floorY — пол.
 */
export function simpleLights(sh9, dir, E, center, floorY, k) {
  const Ey = luma(E) || 1e-6;
  const up = [0, 1, 2].map((c) => 0.886227 * sh9[0][c] + 1.023328 * sh9[1][c] - 0.247708 * sh9[6][c] - 0.429043 * sh9[8][c]);
  return {
    units_per_meter: k, center_xr: center, floor_y_xr: floorY, display_exposure: 1,
    ambient: { sh9_rgb: sh9, irradiance_up_rgb: up },
    lights: [{ id: 1, type: 'window', direction: [...dir], direction_raw: [...dir], intensity: Ey, intensity_rgb: [...E],
      color: E.map((x) => x / Ey), shadow_softness: 0.5, cct_k: null, elevation_raw_deg: null }],
  };
}

/**
 * Окружение для зеркальных поверхностей из предсказанного света: фон — излучение из гармоник, главный источник —
 * яркое пятно радиусом 12° с той же освещённостью (E = L·π·sin²r). Размыто, но согласовано со светом.
 * Equirect в соглашении three.js (u = atan2(z, x)/2π + ½, строка 0 — низ), half float — фильтруется на любом GPU.
 */
export function envFromSimpleLight(sh9, dir, E, W = 64, H = 32) {
  const sh = new THREE.SphericalHarmonics3().fromArray(sh9.flat());
  const d0 = new THREE.Vector3().fromArray(dir).normalize();
  const r = THREE.MathUtils.degToRad(12);
  const cosR = Math.cos(r);
  const Lsun = E.map((x) => x / (Math.PI * Math.sin(r) ** 2));
  const data = new Uint16Array(W * H * 4);
  const v = new THREE.Vector3();
  const c = new THREE.Vector3();
  for (let j = 0; j < H; j++) {
    const lat = ((j + 0.5) / H - 0.5) * Math.PI;
    for (let i = 0; i < W; i++) {
      const phi = ((i + 0.5) / W - 0.5) * 2 * Math.PI;
      v.set(Math.cos(lat) * Math.cos(phi), Math.sin(lat), Math.cos(lat) * Math.sin(phi));
      sh.getAt(v, c);
      const sun = v.dot(d0) > cosR;
      const o = 4 * (j * W + i);
      [c.x, c.y, c.z].forEach((x, ch) => {
        data[o + ch] = THREE.DataUtils.toHalfFloat(Math.max(0, x) + (sun ? Lsun[ch] : 0));
      });
      data[o + 3] = THREE.DataUtils.toHalfFloat(1);
    }
  }
  const tex = new THREE.DataTexture(data, W, H, THREE.RGBAFormat, THREE.HalfFloatType);
  tex.mapping = THREE.EquirectangularReflectionMapping;
  tex.magFilter = tex.minFilter = THREE.LinearFilter;
  tex.needsUpdate = true;
  return tex;
}

export function mainLight(lightsJson) {
  const all = lightsJson.lights.filter((l) => !l.ignored && l.intensity);
  const c = lightsJson.center_xr;
  const strength = (l) => (l.position_xr ? l.intensity / l.position_xr.reduce((s, x, i) => s + (x - c[i]) ** 2, 0) : l.intensity);
  return [...all].sort((a, b) => strength(b) - strength(a))[0] ?? null;
}

/** Направление (единичный вектор) из точки съёмки на главный источник: лампа — на её точку, окно — «сырое» направление. */
export function mainDirectionOf(lightsJson) {
  const m = mainLight(lightsJson);
  if (!m) return new THREE.Vector3(0, 0, -1);
  if (m.position_xr) return new THREE.Vector3().fromArray(m.position_xr).sub(new THREE.Vector3().fromArray(lightsJson.center_xr)).normalize();
  return new THREE.Vector3().fromArray(m.direction_raw ?? m.direction).normalize();
}

export class Viewer {
  constructor(renderer, scene, results) {
    this.renderer = renderer;
    this.scene = scene;
    this.res = results;
    this.k = results.lights.units_per_meter ?? 1;
    this.mode = 'ours';
    this.placed = [];
    this.markersVisible = true;
    this.exposureLog2 = 0;
    this.yawDeg = 0;
    this.aimPoint = null;

    this.pending = false; // библиотека: пока не привязались к месту, показываем свет «по умолчанию»
    this.aligned = new THREE.Group(); // система панорамы внутри мира ARCore (поворот — setAlignment)
    scene.add(this.aligned);
    renderer.shadowMap.type = THREE.PCFShadowMap;
    this.setLights(results);

    // --- свет «по умолчанию» ---
    this.defaults = new THREE.Group();
    this.defaults.add(new THREE.HemisphereLight(0xffffff, 0x777777, 1.2));
    const dir = new THREE.DirectionalLight(0xffffff, 2.0);
    dir.position.set(0.5, 3, 0.3);
    dir.castShadow = true;
    dir.shadow.mapSize.set(1024, 1024);
    dir.shadow.camera.left = dir.shadow.camera.bottom = -2;
    dir.shadow.camera.right = dir.shadow.camera.top = 2;
    this.defaults.add(dir, dir.target);
    this.defaults.visible = false;
    scene.add(this.defaults);

    // --- свет ARCore (оценка самого ARCore, для сравнения) ---
    this.arcore = null;
    try {
      this.arcore = new XREstimatedLight(renderer);
      this.arcore.visible = false;
      this.arcore.addEventListener('estimationstart', () => {
        scene.add(this.arcore);
        if (this.arcore.directionalLight) this.arcore.directionalLight.castShadow = true;
      });
    } catch {
      this.arcore = null;
    }

    // --- болванки: одно и то же кресло (Poly Haven ArmChair_01, CC0) — велюровое и хромированное ---
    // Велюр: текстуры модели + ворс (sheen) только на ткани — светлый блик на скользящих углах, по нему видно,
    // откуда свет. Хром: зеркальный металл с отражением снятой панорамы (с лампами) — проверка, что комната
    // «отражается» правильно; нормали модели ослаблены до 0,15 — резьба читается, а переплетение ткани не мнёт хром.
    const src = results.chair.material;
    const velour = new THREE.MeshPhysicalMaterial({
      map: src.map, normalMap: src.normalMap, normalScale: src.normalScale.clone(),
      roughnessMap: src.roughnessMap, metalnessMap: src.metalnessMap, roughness: src.roughness, metalness: src.metalness,
      side: THREE.DoubleSide, sheen: 1, sheenRoughness: 0.45, sheenColor: 0xffffff, sheenColorMap: sheenMaskTexture(src.map),
    });
    const chrome = new THREE.MeshStandardMaterial({
      color: 0xffffff, metalness: 1, roughness: 0.05, envMap: this.reflection, side: THREE.DoubleSide,
      normalMap: src.normalMap, normalScale: src.normalScale.clone().multiplyScalar(0.15), // сильнее — хром «мнётся» по переплетению ткани
    });
    chrome.userData.mirror = true;
    // идеальное зеркало — гладкий хромированный шар на сиденье хромированного кресла: на нём отражение комнаты
    // читается без искажений резьбы и складок, рядом — как то же отражение ложится на сложную форму
    const ball = new THREE.MeshStandardMaterial({ color: 0xffffff, metalness: 1, roughness: 0, envMap: this.reflection });
    ball.userData.mirror = true;
    const R = 0.13; // м
    const seat = results.chair.seat;
    this.templates = [
      { geo: results.chair.geometry, mat: velour, off: [-0.5, 0, 0] },
      { geo: results.chair.geometry, mat: chrome, off: [0.5, 0, 0], mirror: true },
      { geo: new THREE.SphereGeometry(R, 64, 48), mat: ball, off: [0.5, seat.y + R - 0.02, seat.z], mirror: true }, // чуть утоплен в подушку
    ];

    // прицел для установки
    this.reticle = new THREE.Mesh(
      new THREE.RingGeometry(0.06 * this.k, 0.08 * this.k, 32).rotateX(-Math.PI / 2),
      new THREE.MeshBasicMaterial({ color: 0xffffff }),
    );
    this.reticle.matrixAutoUpdate = false;
    this.reticle.visible = false;
    scene.add(this.reticle);
  }

  /**
   * Свет варианта (lights.json, панорама): лампы, окна, фон, маркеры, отражение. Можно звать повторно — библиотека
   * переключает вариант освещения на лету, поставленные кресла и привязка к миру ARCore остаются.
   */
  setLights(results) {
    const sameRoom = results.fullTex === this.reflectionSource; // та же панорама (другой свет) — отражение то же
    if (this.ours) {
      this.aligned.remove(this.ours, this.markers);
      this.ours.traverse((o) => o.shadow?.map?.dispose());
      if (!sameRoom) this.reflection?.dispose();
    }
    this.res = results;
    if (!sameRoom) {
      const pmrem = new THREE.PMREMGenerator(this.renderer);
      this.reflection = pmrem.fromEquirectangular(results.fullTex).texture; // с лампами — для зеркального шара
      this.reflectionSource = results.fullTex;
      pmrem.dispose();
    }

    // --- наш свет ---
    this.ours = new THREE.Group();
    const all = results.lights.lights.filter((l) => !l.ignored && l.intensity);
    const lamps = all.filter((l) => l.type === 'point' && l.position_xr);
    const dirLights = all.filter((l) => !l.position_xr && l.direction); // окна: направленный свет
    this.lamps = lamps;
    this.dirLights = dirLights;
    const first = !this.center;
    this.center = new THREE.Vector3().fromArray(results.lights.center_xr);
    if (first) this.liveCenter = this.center.clone(); // куда точка съёмки попала в текущей системе ARCore (setAlignment)
    const colorOf = (l) => {
      const y = luma(l.color) || 1;
      return new THREE.Color(l.color[0] / y, l.color[1] / y, l.color[2] / y);
    };
    // освещённость в точке съёмки — чтобы выбрать, кто даёт тень (тень одна: каждая дорогая)
    this.shadowCaster = mainLight(results.lights);
    // Мягкость тени — от углового размера источника: тангенс половины угла («радиус» на единицу расстояния).
    // Лампочка — почти точка, окно с занавеской — десятки градусов. Размытие краёв — shadow.radius у PCFShadowMap
    // (у PCFSoftShadowMap оно не настраивается, а VSM с ShadowMaterial теней не давал).
    const softness = (l) => (l.position_xr
      ? (l.shadow_radius_xr ?? 0.03) / Math.max(this.center.distanceTo(new THREE.Vector3().fromArray(l.position_xr)), 0.1)
      : (l.shadow_softness ?? 0.1));
    this.shadowSoftness = this.shadowCaster ? softness(this.shadowCaster) : 0;
    const softShadow = (shadow) => {
      shadow.radius = 1 + 3 * Math.min(this.shadowSoftness, 1); // PCF: радиус размытия в текселях карты теней
    };

    for (const l of lamps) {
      const light = new THREE.PointLight(colorOf(l), l.intensity, 0, 2); // затухание 1/d² — как в нашей модели
      light.position.fromArray(l.position_xr);
      if (l === this.shadowCaster) {
        light.castShadow = true;
        light.shadow.mapSize.set(1024, 1024);
        light.shadow.camera.near = 0.05;
        light.shadow.camera.far = 15 * this.k;
        light.shadow.bias = -0.002;
        softShadow(light.shadow);
      }
      this.ours.add(light);
    }
    this.dirObjects = [];
    for (const l of dirLights) {
      // DirectionalLight: освещённость = intensity · cos θ — ровно освещённость окна в точке съёмки (этап 5)
      const light = new THREE.DirectionalLight(colorOf(l), l.intensity);
      light.userData.dir = new THREE.Vector3().fromArray(l.direction).normalize();
      if (l === this.shadowCaster) {
        light.castShadow = true;
        light.shadow.mapSize.set(2048, 2048);
        const s = 2.6 * this.k; // кресла и их длинные тени от окна
        Object.assign(light.shadow.camera, { left: -s, right: s, top: s, bottom: -s, near: 0.05, far: 8 * this.k });
        light.shadow.camera.updateProjectionMatrix();
        light.shadow.bias = -0.0015;
        light.shadow.normalBias = 0.02;
        softShadow(light.shadow);
      }
      this.aimDirectional(light, this.center.clone().setY(results.lights.floor_y_xr));
      this.ours.add(light, light.target);
      this.dirObjects.push(light);
    }
    this.sh0 = new THREE.SphericalHarmonics3().fromArray(results.lights.ambient.sh9_rgb.flat());
    this.probe = new THREE.LightProbe(this.sh0.clone(), 1); // гармоники объекту не подчиняются — поворачиваем сами
    this.ours.add(this.probe);
    this.aligned.add(this.ours);

    // Маркеры — главная проверка: жёлтые — на местах найденных ламп («сидит» ли маркер на настоящей лампе),
    // бирюзовые — направление на окно из точки съёмки (за 2,5 м), должны оказаться в проёме окна.
    this.markers = new THREE.Group();
    const marker = (pos, color, size) => {
      const m = new THREE.Mesh(new THREE.SphereGeometry(0.04 * size * this.k, 16, 12), new THREE.MeshBasicMaterial({ color }));
      m.position.copy(pos);
      const ring = new THREE.Mesh(new THREE.TorusGeometry(0.09 * size * this.k, 0.008 * size * this.k, 8, 32), new THREE.MeshBasicMaterial({ color }));
      ring.rotation.x = Math.PI / 2;
      m.add(ring);
      this.markers.add(m);
    };
    for (const l of lamps) marker(new THREE.Vector3().fromArray(l.position_xr), 0xffd400, 1);
    for (const l of dirLights) {
      const raw = new THREE.Vector3().fromArray(l.direction_raw ?? l.direction).normalize();
      marker(this.center.clone().addScaledVector(raw, 2.5 * this.k), 0x22e0ff, 1.5);
    }
    this.aligned.add(this.markers);
    // уже поставленные кресла: тень окна — вокруг них, темнота тени — по новому свету; фон — с текущим поворотом
    if (this.aimPoint) for (const light of this.dirObjects) this.aimDirectional(light, this.aimPoint);
    for (const g of this.placed) {
      const opacity = this.shadowOpacity(g.position);
      g.traverse((o) => { if (o.material?.isShadowMaterial) o.userData.oursOpacity = opacity; });
    }
    rotateShY(this.sh0, THREE.MathUtils.degToRad(this.yawDeg), this.probe.sh);
    if (this.defaults) this.applyMode(); // при первом вызове (из конструктора) остальное ещё не создано

  }

  /** Направленный свет «смотрит» на точку target (в мире): источник — на 3·k в сторону окна (для теневой камеры). */
  aimDirectional(light, target) {
    this.aligned.updateMatrixWorld(true);
    const local = this.aligned.worldToLocal(target.clone()); // свет — в системе панорамы
    light.target.position.copy(local);
    light.position.copy(local).addScaledVector(light.userData.dir, 3 * this.k);
    light.target.updateMatrixWorld();
  }

  /**
   * Поправка курса ψ (градусы): долгота в панораме = долгота в мире ARCore + ψ. Поворачиваем систему панорамы
   * на ψ вокруг вертикали через точку съёмки: свет, маркеры, фоновые гармоники и отражение в зеркальном шаре.
   */
  setYaw(deg) {
    if (deg == null || Math.abs(deg - this.yawDeg) < 0.05) return;
    this.setAlignment(deg, this.liveCenter);
  }

  /**
   * Полная привязка системы панорамы к текущему миру ARCore: поворот ψ вокруг вертикали через точку съёмки
   * и перенос точки съёмки в liveCenter (p_мир = R(ψ)·(p − центр) + liveCenter). Перенос нужен, когда ARCore
   * молча сдвинул систему координат (балкон 2026-11-28_18-31: на 4,3 м за время обработки).
   */
  setAlignment(deg, liveCenter) {
    this.yawDeg = deg;
    this.liveCenter.copy(liveCenter);
    const a = THREE.MathUtils.degToRad(deg);
    this.aligned.rotation.y = a;
    this.aligned.position.copy(this.liveCenter).sub(this.center.clone().applyAxisAngle(UP, a));
    this.aligned.updateMatrixWorld(true);
    rotateShY(this.sh0, a, this.probe.sh);
    if (this.aimPoint) for (const light of this.dirObjects) this.aimDirectional(light, this.aimPoint);
    this.applyMode();
  }

  /**
   * Темнота тени на полу в точке p — доля прямого света источника, дающего тень, в освещённости пола. Мягкость
   * большого источника (окна) передаёт размытие карты теней (shadow.radius), а не прозрачность: иначе полутень
   * учитывалась бы дважды и тень от окна почти пропадала.
   */
  shadowOpacity(p) {
    const { direct, amb } = this.floorIrradiance(p);
    return Math.min(0.85, Math.max(0.15, direct / (direct + amb || 1)));
  }

  /** Освещённость пола в точке q: от источника, дающего тень (прямой свет), и от всего остального. */
  floorIrradiance(qWorld) {
    this.aligned.updateMatrixWorld(true);
    const q = this.aligned.worldToLocal(qWorld.clone()); // высота при повороте вокруг вертикали не меняется
    let amb = luma(this.res.lights.ambient.irradiance_up_rgb);
    let direct = 0;
    const lights = [...this.lamps, ...this.dirLights];
    for (const l of lights) {
      let E;
      if (l.position_xr) {
        const v = [l.position_xr[0] - q.x, l.position_xr[1] - q.y, l.position_xr[2] - q.z];
        E = (l.intensity * Math.max(0, v[1])) / Math.hypot(...v) ** 3;
      } else {
        E = l.intensity * Math.max(0, l.direction[1]);
      }
      if (l === this.shadowCaster) direct += E;
      else amb += E; // свет других источников тень не «закрывает»
    }
    return { direct, amb };
  }

  /** Поставить болванки в точку matrix; faceTo — откуда смотрят (кресла повернутся к зрителю сиденьем). */
  placeAt(matrix, faceTo = null) {
    const group = new THREE.Group();
    const p = new THREE.Vector3().setFromMatrixPosition(matrix);
    group.position.copy(p);
    if (faceTo) group.rotation.y = Math.atan2(faceTo.x - p.x, faceTo.z - p.z); // перед кресла — +z модели
    this.aimPoint = p.clone();
    for (const light of this.dirObjects) this.aimDirectional(light, p); // тень окна — вокруг последних болванок
    for (const t of this.templates) {
      const mesh = new THREE.Mesh(t.geo, t.mat);
      mesh.position.set(t.off[0] * this.k, t.off[1] * this.k, t.off[2] * this.k);
      mesh.scale.setScalar(this.k); // модель в метрах, мир — в единицах ARCore
      mesh.castShadow = true;
      mesh.receiveShadow = !t.mirror;
      group.add(mesh);
    }
    // невидимый пол, на котором видны только тени
    const opacity = this.shadowOpacity(p);
    // кресла высотой ~1 м при свете окна с 25° отбрасывают тени длиной больше 2 м — пол с запасом
    const floor = new THREE.Mesh(new THREE.PlaneGeometry(7 * this.k, 7 * this.k).rotateX(-Math.PI / 2),
      new THREE.ShadowMaterial({ opacity }));
    floor.receiveShadow = true;
    floor.position.y = 0.002;
    floor.userData.oursOpacity = floor.material.opacity;
    group.add(floor);
    this.scene.add(group);
    this.placed.push(group);
    this.applyMode();
    return { opacity };
  }

  clear() {
    for (const g of this.placed) this.scene.remove(g);
    this.placed = [];
  }

  setMode(mode) {
    this.mode = mode;
    this.applyMode();
  }

  /**
   * Нейросеть: тот же один направленный источник и фон — новые значения 2–3 раза в секунду, без пересборки
   * (новые карты теней на каждое предсказание — лишняя нагрузка на планшет). center — где камера.
   */
  updateSimpleLight(sh9, dir, E, center) {
    const light = this.dirObjects[0];
    const L = this.res.lights;
    if (!light || !L.lights[0]) return;
    const d = new THREE.Vector3().fromArray(dir).normalize();
    const Ey = luma(E) || 1e-6;
    light.color.setRGB(E[0] / Ey, E[1] / Ey, E[2] / Ey);
    light.intensity = Ey;
    light.userData.dir.copy(d);
    Object.assign(L.lights[0], { direction: d.toArray(), direction_raw: d.toArray(), intensity: Ey, intensity_rgb: [...E] });
    L.ambient.sh9_rgb = sh9;
    L.ambient.irradiance_up_rgb = [0, 1, 2].map((c) => 0.886227 * sh9[0][c] + 1.023328 * sh9[1][c] - 0.247708 * sh9[6][c] - 0.429043 * sh9[8][c]);
    this.sh0.fromArray(sh9.flat());
    rotateShY(this.sh0, THREE.MathUtils.degToRad(this.yawDeg), this.probe.sh);
    if (center) {
      this.center.copy(center);
      this.liveCenter.copy(center);
      this.setAlignment(this.yawDeg, this.liveCenter);
    }
    this.aimDirectional(light, this.aimPoint ?? this.center.clone().setY(L.floor_y_xr));
    this.markers.children[0]?.position.copy(this.center).addScaledVector(d, 2.5 * this.k);
    for (const g of this.placed) {
      const opacity = this.shadowOpacity(g.position);
      g.traverse((o) => { if (o.material?.isShadowMaterial) o.userData.oursOpacity = opacity; });
    }
    this.applyMode();
  }

  /** Новое окружение для зеркальных поверхностей (нейросеть: из предсказанного света). */
  setReflectionFrom(tex) {
    const pmrem = new THREE.PMREMGenerator(this.renderer);
    const old = this.reflection;
    this.reflection = pmrem.fromEquirectangular(tex).texture;
    this.reflectionSource = tex;
    pmrem.dispose();
    this.applyMode();
    old?.dispose();
  }

  /** Библиотека: пока свет не привязан к месту, наш свет и маркеры прячем — кресла освещены «по умолчанию». */
  setPending(on) {
    this.pending = on;
    this.applyMode();
  }

  applyMode() {
    const m = this.pending ? 'default' : this.mode;
    this.ours.visible = m === 'ours';
    this.defaults.visible = m === 'default';
    if (this.arcore) this.arcore.visible = m === 'arcore';
    this.scene.environment = m === 'arcore' && this.arcore?.environment ? this.arcore.environment : null;
    this.markers.visible = this.markersVisible && m === 'ours';
    for (const g of this.placed) {
      g.traverse((o) => {
        if (o.material?.isShadowMaterial) o.material.opacity = m === 'ours' ? o.userData.oursOpacity : 0.5;
        if (o.material?.userData.mirror) {
          const arcoreEnv = m === 'arcore' && this.arcore?.environment;
          o.material.envMap = arcoreEnv ? this.arcore.environment : this.reflection;
          o.material.envMapRotation.set(0, arcoreEnv ? 0 : THREE.MathUtils.degToRad(this.yawDeg), 0); // панорама — вместе со светом
        }
      });
    }
    this.renderer.toneMappingExposure = m === 'ours' ? 2 ** this.exposureLog2 : 1;
  }

  setExposure(log2Gain) {
    if (log2Gain == null) return;
    this.exposureLog2 = log2Gain;
    if (this.mode === 'ours' && !this.pending) this.renderer.toneMappingExposure = 2 ** log2Gain;
  }

  updateReticle(hitPose) {
    if (hitPose) {
      this.reticle.visible = true;
      this.reticle.matrix.fromArray(hitPose.transform.matrix);
    } else {
      this.reticle.visible = false;
    }
  }
}
