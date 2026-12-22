/* ReView-pix in the browser: the six-parameter warp, 7x7 start grid, three starts and
   200 Adam steps of the released code (review/pixel.py), on 76x76 grayscale means. */
(function (root) {
  const N = 76, SENSOR = 84, LOW = 168, STEPS = 200, LR = 0.005, RIDGE = 0.05;
  const GRID = [-24, -16, -8, 0, 8, 16, 24];
  const mul = (a, b) => { const c = new Array(9); for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) c[3 * i + j] = a[3 * i] * b[j] + a[3 * i + 1] * b[3 + j] + a[3 * i + 2] * b[6 + j]; return c; };
  const inv = m => {
    const [a, b, c, d, e, f, g, h, i] = m, A = e * i - f * h, B = f * g - d * i, C = d * h - e * g, D = a * A + b * B + c * C;
    return [A, c * h - b * i, b * f - c * e, B, a * i - c * g, c * d - a * f, C, b * g - a * h, a * e - b * d].map(v => v / D);
  };
  const norm = m => m.map(v => v / m[8]);
  /* K (R(w) + u n^T) K^-1 with n along the viewing axis; t = [wx, wy, wz, ux, uy, uz]. */
  function homography(t, f) {
    const th = Math.hypot(t[0], t[1], t[2]) + 1e-8, x = t[0] / th, y = t[1] / th, z = t[2] / th;
    const s = Math.sin(th), k = 1 - Math.cos(th);
    const R = [1 - k * (y * y + z * z), -s * z + k * x * y, s * y + k * x * z,
      s * z + k * x * y, 1 - k * (x * x + z * z), -s * x + k * y * z,
      -s * y + k * x * z, s * x + k * y * z, 1 - k * (x * x + y * y)];
    R[2] += t[3]; R[5] += t[4]; R[8] += t[5];
    return norm([R[0], R[1], R[2] * f, R[3], R[4], R[5] * f, R[6] / f, R[7] / f, R[8]]);
  }
  function sampler(img, n, scale) {
    /* bilinear lookup, border padding; coordinates in crop units, image covers +-1/scale. */
    return (x, y, out) => {
      let u = ((x * scale + 1) * n - 1) / 2, v = ((y * scale + 1) * n - 1) / 2, du = 1, dv = 1;
      if (u <= 0) { u = 0; du = 0; } else if (u >= n - 1) { u = n - 1; du = 0; }
      if (v <= 0) { v = 0; dv = 0; } else if (v >= n - 1) { v = n - 1; dv = 0; }
      const i = Math.min(u | 0, n - 2), j = Math.min(v | 0, n - 2), a = u - i, b = v - j, o = j * n + i;
      const p = img[o], q = img[o + 1], r = img[o + n], s = img[o + n + 1], k = scale * n / 2;
      out[0] = (p * (1 - a) + q * a) * (1 - b) + (r * (1 - a) + s * a) * b;
      out[1] = du * k * ((q - p) * (1 - b) + (s - r) * b);
      out[2] = dv * k * ((r - p) * (1 - a) + (s - q) * a);
    };
  }
  /* What the displaced 84 px sensor records: the nominal scene sampled through the bump B. */
  function sense(low, B) {
    const look = sampler(low, LOW, N / SENSOR / 2), o = [0, 0, 0], im = new Float64Array(SENSOR * SENSOR);
    for (let j = 0; j < SENSOR; j++) for (let i = 0; i < SENSOR; i++) {
      const x = ((2 * i + 1) / SENSOR - 1) * SENSOR / N, y = ((2 * j + 1) / SENSOR - 1) * SENSOR / N;
      const w = B[6] * x + B[7] * y + B[8];
      look((B[0] * x + B[1] * y + B[2]) / w, (B[3] * x + B[4] * y + B[5]) / w, o); im[j * SENSOR + i] = o[0];
    }
    return im;
  }
  function objective(source, target, f) {
    const M = N * N, S = new Float64Array(M); let m = 0, es = 0;
    for (let i = 0; i < M; i++) m += source[i] / M;
    for (let i = 0; i < M; i++) { S[i] = source[i] - m; es += S[i] * S[i]; }
    const look = sampler(target, SENSOR, N / SENSOR), o = [0, 0, 0];
    const T = new Float64Array(M), gx = new Float64Array(M), gy = new Float64Array(M);
    return (t, grad) => {
      const H = homography(t, f); let mt = 0;
      for (let j = 0, i = 0; j < N; j++) for (let c = 0; c < N; c++, i++) {
        const x = (2 * c + 1) / N - 1, y = (2 * j + 1) / N - 1, w = H[6] * x + H[7] * y + 1;
        look((H[0] * x + H[1] * y + H[2]) / w, (H[3] * x + H[4] * y + H[5]) / w, o);
        T[i] = o[0]; gx[i] = o[1]; gy[i] = o[2]; mt += o[0] / M;
      }
      let st = 0, et = 0;
      for (let i = 0; i < M; i++) { T[i] -= mt; st += S[i] * T[i]; et += T[i] * T[i]; }
      const den = Math.sqrt(es * et + 1e-8), corr = st / den;
      let ridge = 0; for (let i = 0; i < 9; i++) ridge += (H[i] - (i % 4 ? 0 : 1)) ** 2;
      const loss = 1 - corr + RIDGE * ridge; if (!grad) return loss;
      const g = new Float64Array(9), a = 1 / den, b = st * es / den ** 3;
      for (let j = 0, i = 0; j < N; j++) for (let c = 0; c < N; c++, i++) {
        const x = (2 * c + 1) / N - 1, y = (2 * j + 1) / N - 1, w = H[6] * x + H[7] * y + 1;
        const px = (H[0] * x + H[1] * y + H[2]) / w, py = (H[3] * x + H[4] * y + H[5]) / w;
        const d = -(a * S[i] - b * T[i]) / w, dx = d * gx[i], dy = d * gy[i], dz = -(dx * px + dy * py);
        g[0] += dx * x; g[1] += dx * y; g[2] += dx; g[3] += dy * x; g[4] += dy * y; g[5] += dy; g[6] += dz * x; g[7] += dz * y;
      }
      for (let i = 0; i < 8; i++) g[i] += 2 * RIDGE * (H[i] - (i % 4 ? 0 : 1));
      for (let k = 0; k < 6; k++) {
        const e = 1e-5, p = t.slice(), q = t.slice(); p[k] += e; q[k] -= e;
        const A = homography(p, f), B = homography(q, f); let s = 0;
        for (let i = 0; i < 8; i++) s += g[i] * (A[i] - B[i]) / (2 * e); grad[k] = s;
      }
      return loss;
    };
  }
  function fit(source, target, f) {
    const L = objective(source, target, f), grid = [];
    const start = (dx, dy) => [0, 0, 0, 2 * dx / (N * f), 2 * dy / (N * f), 0];
    for (const dx of GRID) for (const dy of GRID) grid.push([L(start(dx, dy)), dx, dy]);
    const best = grid.filter(r => r[1] || r[2]).sort((a, b) => a[0] - b[0] || a[1] - b[1] || a[2] - b[2]).slice(0, 2);
    let win = null;
    for (const [, dx, dy] of [[0, 0, 0], ...best]) {
      const t = start(dx, dy), m = new Array(6).fill(0), v = new Array(6).fill(0), g = new Array(6).fill(0), path = [], loss = [];
      for (let s = 1; s <= STEPS; s++) {
        loss.push(L(t, g)); path.push(homography(t, f));
        for (let k = 0; k < 6; k++) {
          m[k] = .9 * m[k] + .1 * g[k]; v[k] = .999 * v[k] + .001 * g[k] * g[k];
          t[k] -= LR * (m[k] / (1 - .9 ** s)) / (Math.sqrt(v[k] / (1 - .999 ** s)) + 1e-8);
        }
      }
      loss.push(L(t)); path.push(homography(t, f));
      if (!win || loss[STEPS] < win.loss[STEPS]) win = { theta: t, H: path[STEPS], path, loss, before: grid[24][0], start: [dx, dy] };
    }
    return win;
  }
  /* RMS displacement in 76 px pixels between a homography and the identity. */
  function offset(H) {
    let s = 0;
    for (let j = 0; j < N; j++) for (let c = 0; c < N; c++) {
      const x = (2 * c + 1) / N - 1, y = (2 * j + 1) / N - 1, w = H[6] * x + H[7] * y + H[8];
      s += ((H[0] * x + H[1] * y + H[2]) / w - x) ** 2 + ((H[3] * x + H[4] * y + H[5]) / w - y) ** 2;
    }
    return Math.sqrt(s) / N * N / 2;
  }
  const api = { homography, mul, inv, norm, sense, fit, offset, objective };
  if (typeof module !== 'undefined') module.exports = api; else root.ReView = api;
})(this);
