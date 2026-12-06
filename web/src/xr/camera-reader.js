// Чтение кадра камеры WebXR (camera-access) в обычные пиксели.
// Текстуру кадра нельзя читать напрямую: рисуем её шейдером в свою текстуру нужного размера
// и читаем readPixels. Строки после readPixels идут снизу вверх — rowsToImageData переворачивает
// их (проверено на Galaxy Tab A8: так изображение получается правильным).

function compile(gl, type, src) {
  const s = gl.createShader(type);
  gl.shaderSource(s, src);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
  return s;
}

export function createCameraReader(gl) {
  const prog = gl.createProgram();
  gl.attachShader(prog, compile(gl, gl.VERTEX_SHADER, `#version 300 es
    in vec2 p; out vec2 uv;
    void main() { uv = p * 0.5 + 0.5; gl_Position = vec4(p, 0.0, 1.0); }`));
  gl.attachShader(prog, compile(gl, gl.FRAGMENT_SHADER, `#version 300 es
    precision mediump float;
    in vec2 uv; uniform sampler2D tex; out vec4 color;
    void main() { color = texture(tex, uv); }`));
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));

  const vao = gl.createVertexArray();
  gl.bindVertexArray(vao);
  const buf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, buf);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
  const loc = gl.getAttribLocation(prog, 'p');
  gl.enableVertexAttribArray(loc);
  gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
  gl.bindVertexArray(null);
  const texLoc = gl.getUniformLocation(prog, 'tex');

  let fbo = null;
  let target = null;
  let w = 0;
  let h = 0;
  let pixels = null;

  return {
    /**
     * Нарисовать текстуру кадра в tw×th и прочитать пиксели (RGBA, строки снизу вверх).
     * Возвращаемый буфер переиспользуется — копируйте данные до следующего вызова.
     * После вызова привяжите обратно framebuffer слоя XR.
     */
    read(srcTex, tw, th) {
      if (tw !== w || th !== h) {
        if (target) gl.deleteTexture(target);
        if (fbo) gl.deleteFramebuffer(fbo);
        target = gl.createTexture();
        gl.bindTexture(gl.TEXTURE_2D, target);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, tw, th, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
        fbo = gl.createFramebuffer();
        gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, target, 0);
        w = tw;
        h = th;
        pixels = new Uint8Array(w * h * 4);
      }
      gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
      gl.viewport(0, 0, w, h);
      gl.disable(gl.DEPTH_TEST);
      gl.disable(gl.BLEND);
      gl.useProgram(prog);
      gl.bindVertexArray(vao);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, srcTex);
      // Без этого текстура без mip-уровней может читаться как чёрная.
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.uniform1i(texLoc, 0);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
      gl.bindVertexArray(null);
      gl.bindTexture(gl.TEXTURE_2D, null);
      return { pixels, w, h };
    },
  };
}

/** Скопировать строки из буфера readPixels в ImageData (по умолчанию — с переворотом по вертикали). */
export function rowsToImageData({ pixels, w, h }, target = null, flipY = true) {
  const img = target && target.width === w && target.height === h ? target : new ImageData(w, h);
  const rowBytes = w * 4;
  for (let y = 0; y < h; y++) {
    const src = flipY ? h - 1 - y : y;
    img.data.set(pixels.subarray(src * rowBytes, (src + 1) * rowBytes), y * rowBytes);
  }
  return img;
}
