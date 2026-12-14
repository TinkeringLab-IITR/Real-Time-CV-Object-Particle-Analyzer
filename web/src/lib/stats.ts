import type { SessionParticle } from './types'

/** Linear-interpolated percentile (as numpy's default). `sorted` must be ascending. */
export function percentile(sorted: number[], q: number): number {
  if (!sorted.length) return NaN
  const pos = (sorted.length - 1) * q
  const lo = Math.floor(pos), hi = Math.ceil(pos)
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo)
}

export interface Summary {
  n: number
  mean: number
  sd: number
  cv: number
  d10: number
  d50: number
  d90: number
  span: number
  meanAR: number
}

/**
 * Miles–Lantuéjoul weight for the border rule: beads within `margin` px of the frame border are not measured,
 * and a large bead touches the border more often than a small one. Each measured bead is weighted by
 * 1 / (share of frame positions where its bounding box fits). Checked on simulated mixes in notebook 12.
 */
export function edgeWeight(bbox: [number, number, number, number], w: number, h: number, margin: number): number {
  const fx = w - 2 * margin - 1 - (bbox[2] - bbox[0] + 1), fy = h - 2 * margin - 1 - (bbox[3] - bbox[1] + 1)
  return fx > 0 && fy > 0 ? (w * h) / (fx * fy) : 1
}

/** Weighted percentile; equals `percentile` (numpy's default) when all weights are equal. */
function weightedPercentile(v: number[], wt: number[], q: number): number {
  const n = v.length
  if (!n) return NaN
  if (n === 1) return v[0]
  const o = v.map((_, i) => i).sort((a, b) => v[a] - v[b])
  const total = wt.reduce((a, b) => a + b, 0)
  const first = wt[o[0]] / 2, span = total - first - wt[o[n - 1]] / 2
  let cum = 0, prevPos = 0, prevVal = v[o[0]]
  for (let k = 0; k < n; k++) {
    const i = o[k]
    const pos = (cum + wt[i] / 2 - first) / span          // position of this value on 0..1
    if (pos >= q) return k === 0 ? v[i] : prevVal + ((v[i] - prevVal) * (q - prevPos)) / (pos - prevPos || 1)
    cum += wt[i]; prevPos = pos; prevVal = v[i]
  }
  return v[o[n - 1]]
}

/** Number-based size statistics of equal-area diameters (µm); `wt` = per-particle weights (all 1 = uncorrected). */
export function summarise(d: number[], ar: number[], wt?: number[]): Summary {
  const n = d.length
  if (!n) return { n: 0, mean: NaN, sd: NaN, cv: NaN, d10: NaN, d50: NaN, d90: NaN, span: NaN, meanAR: NaN }
  const w = wt ?? d.map(() => 1)
  const total = w.reduce((a, b) => a + b, 0)
  const mean = d.reduce((a, b, i) => a + b * w[i], 0) / total
  const sd = n > 1 ? Math.sqrt((d.reduce((a, b, i) => a + w[i] * (b - mean) ** 2, 0) / total) * (n / (n - 1))) : 0
  const d10 = weightedPercentile(d, w, 0.1), d50 = weightedPercentile(d, w, 0.5), d90 = weightedPercentile(d, w, 0.9)
  return { n, mean, sd, cv: (100 * sd) / mean, d10, d50, d90, span: (d90 - d10) / d50, meanAR: ar.reduce((a, b, i) => a + b * w[i], 0) / total }
}

/** `count` = measured beads in the bin; `value` = the same after weighting, rescaled so the bins still sum to n. */
export interface Bin { lo: number; hi: number; count: number; value: number; frac: number; cum: number }

export function histogram(d: number[], binWidth: number, maxUm: number, wt?: number[]): Bin[] {
  const top = Math.max(maxUm, d.length ? Math.max(...d) + binWidth : maxUm)
  const nb = Math.ceil(top / binWidth)
  const counts = new Array(nb).fill(0), sums = new Array(nb).fill(0)
  let total = 0
  d.forEach((v, i) => { const b = Math.min(nb - 1, Math.floor(v / binWidth)), w = wt ? wt[i] : 1; counts[b]++; sums[b] += w; total += w })
  total = total || 1
  let cum = 0
  return counts.map((c, i) => {
    cum += sums[i]
    return { lo: i * binWidth, hi: (i + 1) * binWidth, count: c, value: (sums[i] / total) * d.length, frac: sums[i] / total, cum: cum / total }
  })
}

const csvCell = (v: string | number) => (typeof v === 'number' ? (Number.isInteger(v) ? String(v) : v.toFixed(4)) : `"${v.replace(/"/g, '""')}"`)
const toCsv = (rows: (string | number)[][]) => rows.map((r) => r.map(csvCell).join(',')).join('\n') + '\n'

export function particlesCsv(ps: SessionParticle[], umPerPx: number, model: string): string {
  const head = ['frame', 'source', 'particle', 'cx_px', 'cy_px', 'area_px', 'area_um2', 'eq_diameter_um', 'aspect_ratio', 'confidence', 'edge_weight', 'model', 'um_per_px']
  return toCsv([head, ...ps.map((p) => [p.frame, p.source, p.label, p.cx, p.cy, p.area_px, p.area_px * umPerPx ** 2,
    p.eq_diam_px * umPerPx, p.aspect_ratio, p.score, p.weight, model, umPerPx])])
}

export function psdCsv(bins: Bin[], s: Summary, corrected: boolean): string {
  const rows: (string | number)[][] = [['bin_low_um', 'bin_high_um', 'measured_count', 'number_fraction', 'cumulative_fraction'],
    ...bins.map((b) => [b.lo, b.hi, b.count, b.frac, b.cum])]
  rows.push([], ['statistic', 'value'], ['edge_correction', corrected ? 'Miles-Lantuejoul' : 'none'], ['particles', s.n], ['mean_um', s.mean], ['sd_um', s.sd], ['cv_percent', s.cv],
    ['D10_um', s.d10], ['D50_um', s.d50], ['D90_um', s.d90], ['span', s.span], ['mean_aspect_ratio', s.meanAR])
  return toCsv(rows)
}

export function download(name: string, text: string) {
  const a = document.createElement('a')
  a.href = URL.createObjectURL(new Blob([text], { type: 'text/csv' }))
  a.download = name
  a.click()
  setTimeout(() => URL.revokeObjectURL(a.href), 1000)
}
