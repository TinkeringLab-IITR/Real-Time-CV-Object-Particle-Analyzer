// Browser pipeline: a step-by-step port of the NumPy specification in
// notebooks/11_onnx_browser_pipeline.ipynb (section 2). Pure functions, no DOM.

import type { DenoiseConfig, Geometry, Particle } from './types'

// ---------- grayscale ----------

/** RGBA -> gray with round(0.299 R + 0.587 G + 0.114 B); gray inputs (R = G = B) are unchanged. */
export function toGray(rgba: Uint8ClampedArray, w: number, h: number): Uint8Array {
  const g = new Uint8Array(w * h)
  for (let i = 0, j = 0; i < g.length; i++, j += 4) {
    g[i] = Math.round(0.299 * rgba[j] + 0.587 * rgba[j + 1] + 0.114 * rgba[j + 2])
  }
  return g
}

// ---------- denoise (notebook 08) ----------

/** Gaussian noise sigma (Immerkær 1996): mean |Laplacian-difference| over interior pixels. */
export function estimateNoise(g: Uint8Array, w: number, h: number): number {
  let sum = 0
  for (let y = 1; y < h - 1; y++) {
    const a = (y - 1) * w, b = y * w, c = (y + 1) * w
    for (let x = 1; x < w - 1; x++) {
      const v = g[a + x - 1] - 2 * g[a + x] + g[a + x + 1]
        - 2 * g[b + x - 1] + 4 * g[b + x] - 2 * g[b + x + 1]
        + g[c + x - 1] - 2 * g[c + x] + g[c + x + 1]
      sum += v < 0 ? -v : v
    }
  }
  return (Math.sqrt(Math.PI / 2) * sum) / ((w - 2) * (h - 2)) / 6
}

const reflect101 = (i: number, n: number) => (i < 0 ? -i : i >= n ? 2 * n - 2 - i : i)

/** Separable Gaussian blur, kernel size and border as OpenCV's GaussianBlur for 8-bit images. */
export function gaussianBlur(g: Uint8Array, w: number, h: number, sigma: number): Uint8Array {
  const k = (Math.round(sigma * 3 * 2 + 1) | 1)
  const r = (k - 1) / 2
  const ker = new Float32Array(k)
  let s = 0
  for (let i = 0; i < k; i++) { ker[i] = Math.exp(-((i - r) ** 2) / (2 * sigma * sigma)); s += ker[i] }
  for (let i = 0; i < k; i++) ker[i] /= s
  const tmp = new Float32Array(w * h)
  for (let y = 0; y < h; y++) {
    const row = y * w
    for (let x = 0; x < w; x++) {
      let v = 0
      for (let i = 0; i < k; i++) v += ker[i] * g[row + reflect101(x + i - r, w)]
      tmp[row + x] = v
    }
  }
  const out = new Uint8Array(w * h)
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let v = 0
      for (let i = 0; i < k; i++) v += ker[i] * tmp[reflect101(y + i - r, h) * w + x]
      out[y * w + x] = Math.min(255, Math.max(0, Math.round(v)))
    }
  }
  return out
}

/** Smooth only frames clearly noisier than the training images. */
export function denoise(g: Uint8Array, w: number, h: number, cfg: DenoiseConfig) {
  const noise = estimateNoise(g, w, h)
  if (cfg.method === 'none' || noise <= cfg.factor * cfg.ref_noise + cfg.offset) {
    return { gray: g, noise, applied: false }
  }
  const sigma = Math.min(cfg.sigma_per_noise * noise, cfg.max_sigma)
  return { gray: gaussianBlur(g, w, h, sigma), noise, applied: true }
}

// ---------- letterbox ----------

/** Ultralytics-style letterbox: long side -> L, pad to multiples of 32 with grey 114, as a (1,3,H,W) tensor. */
export function letterbox(g: Uint8Array, w: number, h: number, L: number) {
  const r = L / Math.max(w, h)
  const nw = Math.round(w * r), nh = Math.round(h * r)
  const W = nw + ((L - nw) % 32), H = nh + ((L - nh) % 32)
  const left = Math.round((W - nw) / 2 - 0.1), top = Math.round((H - nh) / 2 - 0.1)
  const plane = new Float32Array(W * H).fill(114 / 255)
  // bilinear resize, pixel-centre aligned (as cv2.INTER_LINEAR), rounded to 8-bit like the Python reference
  const sx = w / nw, sy = h / nh
  const xs0 = new Int32Array(nw), xs1 = new Int32Array(nw), fx = new Float32Array(nw)
  for (let x = 0; x < nw; x++) {
    let f = (x + 0.5) * sx - 0.5
    if (f < 0) f = 0
    let x0 = Math.floor(f)
    if (x0 >= w - 1) { x0 = w - 1; f = x0 }
    xs0[x] = x0; xs1[x] = Math.min(x0 + 1, w - 1); fx[x] = f - x0
  }
  for (let y = 0; y < nh; y++) {
    let f = (y + 0.5) * sy - 0.5
    if (f < 0) f = 0
    let y0 = Math.floor(f)
    if (y0 >= h - 1) { y0 = h - 1; f = y0 }
    const y1 = Math.min(y0 + 1, h - 1), fy = f - y0
    const a = y0 * w, b = y1 * w, o = (top + y) * W + left
    for (let x = 0; x < nw; x++) {
      const t = g[a + xs0[x]] * (1 - fx[x]) + g[a + xs1[x]] * fx[x]
      const u = g[b + xs0[x]] * (1 - fx[x]) + g[b + xs1[x]] * fx[x]
      plane[o + x] = Math.round(t * (1 - fy) + u * fy) / 255
    }
  }
  const data = new Float32Array(3 * W * H)
  data.set(plane, 0); data.set(plane, W * H); data.set(plane, 2 * W * H)
  const geom: Geometry = { rx: nw / w, ry: nh / h, left, top, W, H }
  return { data, geom }
}

// ---------- detections ----------

/** Greedy NMS over boxes (x1, y1, x2, y2), highest score first. Returns kept indices. */
export function nms(boxes: Float32Array, scores: Float32Array, iou: number, maxDet: number): number[] {
  const n = scores.length
  const order = Array.from({ length: n }, (_, i) => i).sort((a, b) => scores[b] - scores[a])
  const area = new Float32Array(n)
  for (let i = 0; i < n; i++) area[i] = (boxes[4 * i + 2] - boxes[4 * i]) * (boxes[4 * i + 3] - boxes[4 * i + 1])
  const removed = new Uint8Array(n)
  const keep: number[] = []
  for (let oi = 0; oi < n && keep.length < maxDet; oi++) {
    const i = order[oi]
    if (removed[i]) continue
    keep.push(i)
    for (let oj = oi + 1; oj < n; oj++) {
      const j = order[oj]
      if (removed[j]) continue
      const xx1 = Math.max(boxes[4 * i], boxes[4 * j]), yy1 = Math.max(boxes[4 * i + 1], boxes[4 * j + 1])
      const xx2 = Math.min(boxes[4 * i + 2], boxes[4 * j + 2]), yy2 = Math.min(boxes[4 * i + 3], boxes[4 * j + 3])
      const inter = Math.max(0, xx2 - xx1) * Math.max(0, yy2 - yy1)
      if (inter / (area[i] + area[j] - inter + 1e-9) > iou) removed[j] = 1
    }
  }
  return keep
}

export interface DecodeParams { conf: number; iou: number; maxDet: number }

/**
 * Model outputs -> label image at the original resolution (0 = background, k = k-th instance by score)
 * and the score of each label. out0: (37, N) row-major; protos: (32, ph, pw).
 */
export function decode(out0: Float32Array, N: number, protos: Float32Array, ph: number, pw: number,
  geom: Geometry, w: number, h: number, p: DecodeParams) {
  const labels = new Uint16Array(w * h)
  const scoresOut: number[] = []
  const cand: number[] = []
  for (let i = 0; i < N; i++) if (out0[4 * N + i] >= p.conf) cand.push(i)
  if (!cand.length) return { labels, scores: scoresOut }

  const nc = cand.length
  const boxes = new Float32Array(4 * nc), sc = new Float32Array(nc)
  for (let k = 0; k < nc; k++) {
    const i = cand[k]
    const cx = out0[i], cy = out0[N + i], bw = out0[2 * N + i], bh = out0[3 * N + i]
    boxes[4 * k] = cx - bw / 2; boxes[4 * k + 1] = cy - bh / 2
    boxes[4 * k + 2] = cx + bw / 2; boxes[4 * k + 3] = cy + bh / 2
    sc[k] = out0[4 * N + i]
  }
  const keep = nms(boxes, sc, p.iou, p.maxDet)
  const sx = pw / geom.W, sy = ph / geom.H
  const plane = ph * pw
  const coef = new Float32Array(32)
  let label = 0

  for (const k of keep) {
    const x1 = boxes[4 * k], y1 = boxes[4 * k + 1], x2 = boxes[4 * k + 2], y2 = boxes[4 * k + 3]
    for (let c = 0; c < 32; c++) coef[c] = out0[(5 + c) * N + cand[k]]
    // original pixels whose centres can fall inside the box
    const ox0 = Math.max(Math.floor((x1 - geom.left) / geom.rx - 0.5), 0)
    const ox1 = Math.min(Math.ceil((x2 - geom.left + 0.5) / geom.rx), w)
    const oy0 = Math.max(Math.floor((y1 - geom.top) / geom.ry - 0.5), 0)
    const oy1 = Math.min(Math.ceil((y2 - geom.top + 0.5) / geom.ry), h)
    if (ox1 <= ox0 || oy1 <= oy0) continue
    const bw = ox1 - ox0, bh = oy1 - oy0
    // per-column / per-row input coordinates, inside test and proto coordinates
    const inX = new Uint8Array(bw), pxs = new Float32Array(bw)
    const inY = new Uint8Array(bh), pys = new Float32Array(bh)
    let pxMin = Infinity, pxMax = -Infinity, pyMin = Infinity, pyMax = -Infinity
    for (let x = 0; x < bw; x++) {
      const xi = (ox0 + x + 0.5) * geom.rx + geom.left - 0.5
      inX[x] = xi >= x1 && xi < x2 ? 1 : 0
      pxs[x] = (xi + 0.5) * sx - 0.5
      pxMin = Math.min(pxMin, pxs[x]); pxMax = Math.max(pxMax, pxs[x])
    }
    for (let y = 0; y < bh; y++) {
      const yi = (oy0 + y + 0.5) * geom.ry + geom.top - 0.5
      inY[y] = yi >= y1 && yi < y2 ? 1 : 0
      pys[y] = (yi + 0.5) * sy - 0.5
      pyMin = Math.min(pyMin, pys[y]); pyMax = Math.max(pyMax, pys[y])
    }
    // mask logits on the proto patch covering the box
    const px0 = Math.max(Math.floor(pxMin), 0), py0 = Math.max(Math.floor(pyMin), 0)
    const px1 = Math.min(Math.floor(pxMax) + 2, pw), py1 = Math.min(Math.floor(pyMax) + 2, ph)
    const PW = px1 - px0, PH = py1 - py0
    if (PW <= 0 || PH <= 0) continue
    const patch = new Float32Array(PW * PH)
    for (let c = 0; c < 32; c++) {
      const cc = coef[c], base = c * plane
      for (let y = 0; y < PH; y++) {
        const src = base + (py0 + y) * pw + px0, dst = y * PW
        for (let x = 0; x < PW; x++) patch[dst + x] += cc * protos[src + x]
      }
    }
    // bilinear sampling (clamped in full proto coordinates) -> logit > 0 inside the box
    const cx0 = new Int32Array(bw), cx1 = new Int32Array(bw), cfx = new Float32Array(bw)
    for (let x = 0; x < bw; x++) {
      const xa = Math.min(Math.max(pxs[x], 0), pw - 1) - px0
      const x0 = Math.floor(xa)
      cx0[x] = x0; cx1[x] = Math.min(x0 + 1, PW - 1); cfx[x] = xa - x0
    }
    const next = label + 1
    let any = false
    for (let y = 0; y < bh; y++) {
      if (!inY[y]) continue
      const ya = Math.min(Math.max(pys[y], 0), ph - 1) - py0
      const y0 = Math.floor(ya), y1i = Math.min(y0 + 1, PH - 1), fy = ya - y0
      const ra = y0 * PW, rb = y1i * PW, orow = (oy0 + y) * w + ox0
      for (let x = 0; x < bw; x++) {
        if (!inX[x]) continue
        const f = cfx[x]
        const v = (patch[ra + cx0[x]] * (1 - f) + patch[ra + cx1[x]] * f) * (1 - fy)
          + (patch[rb + cx0[x]] * (1 - f) + patch[rb + cx1[x]] * f) * fy
        if (v > 0) {
          any = true
          if (labels[orow + x] === 0) labels[orow + x] = next
        }
      }
    }
    if (!any) continue
    label = next
    scoresOut.push(sc[k])
  }
  return { labels, scores: scoresOut }
}

/** One row per label: area (pixel count), equal-area diameter, aspect ratio; edge-cut and tiny objects flagged. */
export function measure(labels: Uint16Array, scores: number[], w: number, h: number, margin: number, minArea: number): Particle[] {
  const n = scores.length
  const cnt = new Float64Array(n + 1), sx = new Float64Array(n + 1), sy = new Float64Array(n + 1)
  const x0 = new Int32Array(n + 1).fill(w), y0 = new Int32Array(n + 1).fill(h)
  const x1 = new Int32Array(n + 1).fill(-1), y1 = new Int32Array(n + 1).fill(-1)
  for (let y = 0; y < h; y++) {
    const row = y * w
    for (let x = 0; x < w; x++) {
      const l = labels[row + x]
      if (!l) continue
      cnt[l]++; sx[l] += x; sy[l] += y
      if (x < x0[l]) x0[l] = x
      if (x > x1[l]) x1[l] = x
      if (y < y0[l]) y0[l] = y
      if (y > y1[l]) y1[l] = y
    }
  }
  const out: Particle[] = []
  for (let l = 1; l <= n; l++) {
    if (cnt[l] === 0) continue
    const bw = x1[l] - x0[l] + 1, bh = y1[l] - y0[l] + 1
    const edge = x0[l] <= margin || y0[l] <= margin || x1[l] >= w - 1 - margin || y1[l] >= h - 1 - margin
    out.push({
      label: l, score: scores[l - 1], area_px: cnt[l],
      eq_diam_px: 2 * Math.sqrt(cnt[l] / Math.PI),
      aspect_ratio: Math.max(bw, bh) / Math.min(bw, bh),
      cx: sx[l] / cnt[l], cy: sy[l] / cnt[l],
      bbox: [x0[l], y0[l], x1[l], y1[l]],
      status: cnt[l] < minArea ? 'small' : edge ? 'edge' : 'ok',
    })
  }
  return out
}
