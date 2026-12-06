import { errStr, round, sleep } from './ui.js';

function sampleSensor(make, ms) {
  return new Promise((resolve) => {
    let sensor;
    try {
      sensor = make();
    } catch (e) {
      resolve({ error: errStr(e) });
      return;
    }
    let readings = 0;
    let last = null;
    let error = null;
    sensor.addEventListener('reading', () => {
      readings++;
      last = Array.from(sensor.quaternion ?? []).map((x) => round(x, 4));
    });
    sensor.addEventListener('error', (e) => {
      error = errStr(e.error);
    });
    sensor.start();
    setTimeout(() => {
      sensor.stop();
      resolve({ readings, hz: round(readings / (ms / 1000), 1), lastQuaternion: last, error });
    }, ms);
  });
}

async function permission(name) {
  try {
    return (await navigator.permissions.query({ name })).state;
  } catch (e) {
    return `ошибка: ${errStr(e)}`;
  }
}

export async function runSensorTest() {
  const out = {};
  out.permissions = {
    accelerometer: await permission('accelerometer'),
    gyroscope: await permission('gyroscope'),
    magnetometer: await permission('magnetometer'),
  };
  const ms = 1500;

  if ('RelativeOrientationSensor' in window) {
    out.relativeOrientation = await sampleSensor(
      () => new RelativeOrientationSensor({ frequency: 60, referenceFrame: 'device' }),
      ms,
    );
  } else {
    out.relativeOrientation = { error: 'нет RelativeOrientationSensor' };
  }

  if ('AbsoluteOrientationSensor' in window) {
    out.absoluteOrientation = await sampleSensor(
      () => new AbsoluteOrientationSensor({ frequency: 60, referenceFrame: 'device' }),
      ms,
    );
  } else {
    out.absoluteOrientation = { error: 'нет AbsoluteOrientationSensor' };
  }

  // Запасной вариант — событие deviceorientation.
  let events = 0;
  let last = null;
  const onEvent = (e) => {
    events++;
    last = { alpha: round(e.alpha, 2), beta: round(e.beta, 2), gamma: round(e.gamma, 2) };
  };
  window.addEventListener('deviceorientation', onEvent);
  await sleep(ms);
  window.removeEventListener('deviceorientation', onEvent);
  out.deviceOrientationEvent = { events, hz: round(events / (ms / 1000), 1), last };
  return out;
}
