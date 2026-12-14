// Perceptually ordered colour scale for particle diameters (small = cool, large = warm).
// Dark enough at both ends to read on the light page and on the grey microscope image.
const STOPS: [number, number, number][] = [
  [29, 63, 196],   // cobalt
  [104, 58, 190],  // violet
  [170, 48, 140],  // magenta
  [214, 78, 62],   // vermilion
  [222, 140, 22],  // ochre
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
