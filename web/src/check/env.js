import { errStr } from './ui.js';

export async function checkEnvironment() {
  const r = {};
  r.userAgent = navigator.userAgent;
  r.userAgentData = navigator.userAgentData
    ? {
        mobile: navigator.userAgentData.mobile,
        platform: navigator.userAgentData.platform,
        brands: navigator.userAgentData.brands?.map((b) => `${b.brand} ${b.version}`),
      }
    : null;
  r.secureContext = window.isSecureContext;
  r.screen = {
    width: screen.width,
    height: screen.height,
    devicePixelRatio: window.devicePixelRatio,
    orientation: screen.orientation?.type ?? null,
  };
  r.hardwareConcurrency = navigator.hardwareConcurrency ?? null;
  r.deviceMemoryGb = navigator.deviceMemory ?? null;

  // WebGL2: нужен для чтения кадров камеры и накопления панорамы на GPU.
  try {
    const canvas = document.createElement('canvas');
    const gl = canvas.getContext('webgl2');
    if (gl) {
      const dbg = gl.getExtension('WEBGL_debug_renderer_info');
      r.webgl2 = {
        ok: true,
        vendor: dbg ? gl.getParameter(dbg.UNMASKED_VENDOR_WEBGL) : gl.getParameter(gl.VENDOR),
        renderer: dbg ? gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER),
        maxTextureSize: gl.getParameter(gl.MAX_TEXTURE_SIZE),
        colorBufferFloat: !!gl.getExtension('EXT_color_buffer_float'),
        colorBufferHalfFloat: !!gl.getExtension('EXT_color_buffer_half_float'),
        floatBlend: !!gl.getExtension('EXT_float_blend'),
        textureFloatLinear: !!gl.getExtension('OES_texture_float_linear'),
      };
      gl.getExtension('WEBGL_lose_context')?.loseContext();
    } else {
      r.webgl2 = { ok: false };
    }
  } catch (e) {
    r.webgl2 = { ok: false, error: errStr(e) };
  }

  r.webgpu = { available: !!navigator.gpu };
  if (navigator.gpu) {
    try {
      const adapter = await navigator.gpu.requestAdapter();
      r.webgpu.adapter = adapter
        ? { vendor: adapter.info?.vendor, architecture: adapter.info?.architecture, description: adapter.info?.description }
        : null;
    } catch (e) {
      r.webgpu.error = errStr(e);
    }
  }

  r.webxr = { available: !!navigator.xr };
  if (navigator.xr) {
    for (const mode of ['immersive-ar', 'immersive-vr']) {
      try {
        r.webxr[mode] = await navigator.xr.isSessionSupported(mode);
      } catch (e) {
        r.webxr[mode] = errStr(e);
      }
    }
  }

  r.getUserMedia = !!navigator.mediaDevices?.getUserMedia;
  r.imageCapture = 'ImageCapture' in window;
  r.requestVideoFrameCallback = 'requestVideoFrameCallback' in HTMLVideoElement.prototype;
  r.sensorsApi = {
    RelativeOrientationSensor: 'RelativeOrientationSensor' in window,
    AbsoluteOrientationSensor: 'AbsoluteOrientationSensor' in window,
    Gyroscope: 'Gyroscope' in window,
    Accelerometer: 'Accelerometer' in window,
    DeviceOrientationEvent: 'DeviceOrientationEvent' in window,
  };
  return r;
}
