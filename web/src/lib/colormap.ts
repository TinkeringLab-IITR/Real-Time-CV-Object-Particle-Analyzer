// Perceptually ordered colour scale for particle diameters (small = cool, large = warm).
const STOPS: [number, number, number][] = [
  [56, 189, 248],  // sky
  [45, 212, 191],  // teal
  [163, 230, 53],  // lime
  [250, 204, 21],  // amber
  [249, 115, 22],  // orange
  [244, 63, 94],   // rose
]

export function sizeColor(t: number): [number, number, number] {
  const x = Math.min(1, Math.max(0, t)) * (STOPS.length - 1)
  const i = Math.min(STOPS.length - 2, Math.floor(x)), f = x - i
  const a = STOPS[i], b = STOPS[i + 1]
  return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f]
}

export const sizeColorCss = (t: number) => {
  const [r, g, b] = sizeColor(t)
  return `rgb(${r | 0} ${g | 0} ${b | 0})`
}

export const gradientCss = () =>
  `linear-gradient(90deg, ${STOPS.map((s, i) => `rgb(${s.join(' ')}) ${(100 * i) / (STOPS.length - 1)}%`).join(', ')})`
