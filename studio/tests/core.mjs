import assert from 'node:assert/strict'
import { regions, quantile } from '../src/lab.js'
function test(width, height, fg, invert = false, area = 1, ratio = 1) {
  const pixels = new Uint8ClampedArray(width * height * 4)
  for (let y = 0; y < height; y++)
    for (let x = 0; x < width; x++) {
      const k = +Boolean(fg(x, y)) === +invert ? 255 : 0
      pixels.set([k, k, k, 255], 4 * (y * width + x))
    }
  return regions(pixels, width, height, 'auto', area, ratio)
}
for (const inverse of [false, true]) {
  const discs = [
    [126, 140, 40],
    [372, 166, 60],
    [690, 144, 80],
    [251, 382, 100],
    [588, 400, 120],
  ]
  const { list, tone } = test(
    900,
    580,
    (x, y) => discs.some(([u, v, r]) => (x - u) ** 2 + (y - v) ** 2 <= r * r),
    inverse,
  )
  assert.equal(list.length, 5)
  assert.equal(tone, inverse ? 'light' : 'dark')
  const ds = list.map((p) => p.d).sort((a, b) => a - b)
  ds.forEach((d, i) => assert(Math.abs(d - 2 * discs[i][2]) < 0.2))
  assert(Math.abs(quantile(ds, 0.5) - 160) < 0.2)
  assert(Math.abs(quantile(ds.slice(1), 0.5) - 180) < 0.2)
}
assert.equal(test(16, 12, () => false).list.length, 0)
assert.equal(test(16, 12, (x, y) => x === y && x < 4).list.length, 1)
assert.equal(test(16, 12, (x, y) => x === y && x < 4).list[0].border, true)
assert.equal(test(16, 12, (x, y) => x === y && x < 4, false, 5).list.length, 0)
assert.equal(test(16, 12, (x, y) => x === y && x < 4, false, 1, 2).list[0].area, 16)
assert.equal(
  test(9, 9, (x, y) => Math.max(Math.abs(x - 4), Math.abs(y - 4)) === 2).list[0].area,
  16,
)
assert.equal(quantile([], 0.5), null)
assert.equal(quantile([1, 2, 3, 4], 0.5), 2.5)
console.log(
  'PASS: dark and light discs, D50 change, empty mask, edge, connectivity, filtering, scale, holes and quantiles',
)
import { measure, watershed, interval, metrics, smooth } from '../src/lab.js'
const input = test(
  200,
  90,
  (x, y) => (x - 56) ** 2 + (y - 45) ** 2 < 35 ** 2 || (x - 117) ** 2 + (y - 45) ** 2 < 35 ** 2,
)
const split = measure(watershed(input, 200, 90), 200, 90, 200, 90, 1)
assert.equal(input.list.length, 1)
assert.equal(split.list.length, 2)
assert.equal(split.list[0].area + split.list[1].area, input.list[0].area)
assert.equal(metrics([]).d50, null)
assert.deepEqual(interval(Array(25).fill({ d: 17 })), [17, 17])
assert.equal(interval([{ d: 1 }]), null)
const overlap = measure(new Int32Array(16), 4, 4, 8, 8, 1, [
  { runs: [0, 7], confidence: 0.88 },
  { runs: [4, 12], confidence: 0.68 },
])
assert.deepEqual(
  overlap.list.map((p) => p.area),
  [28, 48],
)
assert.equal(overlap.labels[5], 1)
const gray = smooth(new Uint8ClampedArray(400).fill(128), 10, 10, 3)
assert.equal(gray[0], 128)
assert.equal(gray[4 * 56], 128)
console.log('PASS: watershed, overlapping masks, scaling, interval and smoothing')
