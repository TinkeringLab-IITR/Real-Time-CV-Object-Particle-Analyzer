function regions(rgba, w, h, polarity = 'auto', minArea = 25, ratio = 1) {
  const n = w * h,
    levels = new Uint8Array(n),
    counts = new Uint32Array(256),
    labels = new Int32Array(n)
  let total = 0
  for (let i = 0; i < n; i++) {
    const j = 4 * i,
      alpha = rgba[j + 3] / 255
    const v = Math.round(
      (rgba[j] * 0.299 + rgba[j + 1] * 0.587 + rgba[j + 2] * 0.114) * alpha + 255 * (1 - alpha),
    )
    levels[i] = v
    counts[v]++
    total += v
  }
  let score = -1,
    cut = 0,
    left = 0,
    sum = 0
  for (let k = 0; k < 255; k++) {
    left += counts[k]
    sum += counts[k] * k
    if (!left || left === n) continue
    const s = (n * sum - left * total) ** 2 / (left * (n - left))
    if (s > score) {
      score = s
      cut = k
    }
  }
  let dark = 0,
    edge = 0
  for (let i = 0; i < n; i++) {
    if (i < w || i >= n - w || i % w === 0 || i % w === w - 1) {
      dark += +(levels[i] <= cut)
      edge++
    }
  }
  const tone = polarity === 'auto' ? (dark > edge / 2 ? 'light' : 'dark') : polarity
  const list = []
  if (score < 0) return { labels, list, cut: null, tone }
  for (let i = 0; i < n; i++) if (levels[i] <= cut === (tone === 'dark')) labels[i] = -1
  const queue = new Int32Array(n)
  for (let i = 0; i < n; i++) {
    if (labels[i] !== -1) continue
    let head = 0,
      tail = 1,
      sx = 0,
      sy = 0,
      border = false
    queue[0] = i
    labels[i] = 0
    while (head < tail) {
      const a = queue[head++],
        x = a % w,
        y = Math.floor(a / w)
      sx += x
      sy += y
      if (!x || !y || x === w - 1 || y === h - 1) border = true
      for (let yy = Math.max(y - 1, 0); yy <= Math.min(y + 1, h - 1); yy++) {
        for (let xx = Math.max(x - 1, 0); xx <= Math.min(x + 1, w - 1); xx++) {
          const j = yy * w + xx
          if (labels[j] === -1) {
            labels[j] = 0
            queue[tail++] = j
          }
        }
      }
    }
    const area = tail * ratio ** 2
    if (area < minArea) continue
    const id = list.length + 1
    if (id > 50000)
      throw Error('Too many regions to review. Raise the minimum area or use a cleaner image.')
    for (let j = 0; j < tail; j++) labels[queue[j]] = id
    list.push({
      id,
      x: (sx / tail) * ratio,
      y: (sy / tail) * ratio,
      d: 2 * Math.sqrt(area / Math.PI),
      area,
      border,
    })
  }
  return { labels, list, cut, tone }
}
function quantile(sorted, p) {
  if (!sorted.length) return null
  const i = p * (sorted.length - 1),
    a = Math.floor(i)
  return sorted[a] + (i - a) * (sorted[Math.ceil(i)] - sorted[a])
}
export { regions, quantile }
export const methods = { otsu: 'Otsu', water: 'Watershed', yolo: 'YOLOv8s-seg' }
export function smooth(pix, w, h, r) {
  if (!r) return pix
  const temp = new Float32Array(w * h),
    out = new Uint8ClampedArray(pix.length)
  for (let y = 0; y < h; y++) {
    let a = 0
    for (let x = -r; x < w; x++) {
      const i = y * w + x
      if (x + r < w)
        a += pix[(i + r) * 4] * 0.299 + pix[(i + r) * 4 + 1] * 0.587 + pix[(i + r) * 4 + 2] * 0.114
      if (x > r)
        a -=
          pix[(i - r - 1) * 4] * 0.299 +
          pix[(i - r - 1) * 4 + 1] * 0.587 +
          pix[(i - r - 1) * 4 + 2] * 0.114
      if (x >= 0) temp[i] = a / (Math.min(w - 1, x + r) - Math.max(0, x - r) + 1)
    }
  }
  for (let x = 0; x < w; x++) {
    let a = 0
    for (let y = -r; y < h; y++) {
      const i = y * w + x
      if (y + r < h) a += temp[i + w * r]
      if (y > r) a -= temp[i - w * (r + 1)]
      if (y >= 0) {
        const q = a / (Math.min(h - 1, y + r) - Math.max(0, y - r) + 1)
        out.fill(q, 4 * i, 4 * i + 3)
        out[i * 4 + 3] = 255
      }
    }
  }
  return out
}
export function watershed(base, w, h, level = 0.72) {
  const f = base.labels,
    n = w * h,
    d = new Int32Array(n),
    peak = new Int32Array(base.list.length + 1)
  for (let i = 0; i < n; i++) {
    if (!f[i]) continue
    d[i] =
      i < w || i % w === 0 || i % w === w - 1
        ? 3
        : Math.min(d[i - 1] + 3, d[i - w] + 3, d[i - w - 1] + 4, d[i - w + 1] + 4)
  }
  let high = 0
  for (let i = n - 1; i >= 0; i--) {
    if (!f[i]) continue
    d[i] =
      i >= n - w || i % w === 0 || i % w === w - 1
        ? 3
        : Math.min(d[i], d[i + 1] + 3, d[i + w] + 3, d[i + w - 1] + 4, d[i + w + 1] + 4)
    high = Math.max(high, d[i])
    peak[f[i]] = Math.max(peak[f[i]], d[i])
  }
  const dirs = [-w, -1, 1, w, -w - 1, -w + 1, w - 1, w + 1]
  const seeds = new Int32Array(n),
    q = new Int32Array(n),
    buckets = Array.from({ length: high + 1 }, () => [])
  let id = 0
  for (let i = 0; i < n; i++) {
    if (!f[i] || seeds[i] || d[i] < peak[f[i]] * level) continue
    seeds[i] = ++id
    q[0] = i
    for (let j = 0, size = 1; j < size; j++) {
      const p = q[j]
      for (const k of dirs) {
        const v = p + k
        if (f[v] !== f[p] || seeds[v] || Math.abs((p % w) - (v % w)) > 1) continue
        if (d[v] >= peak[f[v]] * level) {
          q[size++] = v
          seeds[v] = id
        } else buckets[d[v]].push(p)
      }
    }
  }
  for (let b = high; b >= 0; b--) {
    const bucket = buckets[b]
    for (let j = 0; j < bucket.length; j++) {
      const p = bucket[j]
      for (const k of dirs) {
        const v = p + k
        if (f[v] !== f[p] || seeds[v] || Math.abs((p % w) - (v % w)) > 1) continue
        seeds[v] = seeds[p]
        buckets[Math.min(b, d[v])].push(v)
      }
    }
  }
  return seeds
}
export function measure(labels, w, h, W, H, min, objects) {
  const n = labels.length,
    rx = W / w,
    ry = H / h,
    items = new Map(),
    newLabels = new Int32Array(n)
  function add(id, k) {
    let p = items.get(id)
    if (!p) {
      p = { original: id, count: 0, sx: 0, sy: 0, x0: w, x1: 0, y0: h, y1: 0, edges: 0, diag: 0 }
      items.set(id, p)
    }
    const x = k % w,
      y = Math.floor(k / w)
    p.count++
    p.sx += x
    p.sy += y
    p.x0 = Math.min(p.x0, x)
    p.x1 = Math.max(p.x1, x)
    p.y0 = Math.min(p.y0, y)
    p.y1 = Math.max(p.y1, y)
    p.edges +=
      +(x === 0 || labels[k - 1] !== id) +
      (x === w - 1 || labels[k + 1] !== id) +
      (labels[k + w] !== id) +
      (labels[k - w] !== id)
    p.diag +=
      +(x === 0 || labels[k - w - 1] !== id) +
      (x === w - 1 || labels[k - w + 1] !== id) +
      (x === 0 || labels[k + w - 1] !== id) +
      (x === w - 1 || labels[k + w + 1] !== id)
  }
  function each(runs, fn) {
    for (let j = 0; j < runs.length; j += 2)
      for (let k = runs[j], last = k + runs[j + 1]; k < last; k++) fn(k)
  }
  if (objects) {
    for (const [i, obj] of objects.entries()) {
      each(obj.runs, (k) => (labels[k] = i + 1))
      each(obj.runs, (k) => add(i + 1, k))
      each(obj.runs, (k) => (labels[k] = 0))
    }
  } else for (let k = 0; k < n; k++) if (labels[k]) add(labels[k], k)
  const list = []
  for (const p of items.values()) {
    p.area = p.count * rx * ry
    if (p.area < min) continue
    if (list.length >= 50000)
      throw Error('Raise minimum area to keep the field below 50,000 regions.')
    p.id = list.length + 1
    p.x = p.sx / p.count + 0.5
    p.y = p.sy / p.count + 0.5
    p.d = 2 * Math.sqrt(p.area / Math.PI)
    p.perim = (Math.PI / 8) * (p.edges + p.diag / Math.SQRT2) * Math.sqrt(rx * ry)
    p.circ = (4 * Math.PI * p.area) / p.perim ** 2
    p.border = !p.x0 || !p.y0 || p.x1 === w - 1 || p.y1 === h - 1
    if (objects) {
      p.conf = objects[p.original - 1].confidence
      p.runs = objects[p.original - 1].runs
    }
    list.push(p)
  }
  if (objects) {
    for (const p of [...list].reverse()) each(p.runs, (k) => (newLabels[k] = p.id))
  } else for (let k = 0; k < n; k++) if (labels[k]) newLabels[k] = items.get(labels[k]).id || 0
  return { labels: newLabels, list }
}
export function metrics(list) {
  const values = list.map((p) => p.d).sort((a, b) => a - b)
  return {
    count: values.length,
    d10: quantile(values, 0.1),
    d50: quantile(values, 0.5),
    d90: quantile(values, 0.9),
  }
}
export function interval(list) {
  if (list.length < 10 || list.length >= 2000) return null
  let seed = 1729
  const draws = [],
    n = list.length
  for (let i = 0; i < 500; i++) {
    const take = () => {
      seed = (Math.imul(1664525, seed) + 1013904223) >>> 0
      return seed / 4294967296
    }

    const sample = Array.from({ length: n }, () => list[Math.floor(take() * n)].d).sort(
      (a, b) => a - b,
    )
    draws.push(quantile(sample, 0.5))
  }
  draws.sort((a, b) => a - b)
  return [quantile(draws, 0.025), quantile(draws, 0.975)]
}
