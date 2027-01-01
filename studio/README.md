# ParticleLens Studio

Browser dashboard for ParticleLens. This folder currently holds the measurement engine. The interface follows in later commits.

`src/lab.js` turns an image into particle measurements in plain JavaScript:

- `smooth` applies a box blur to reduce noise.
- `regions` finds the Otsu threshold and groups connected pixels.
- `watershed` splits touching particles using a distance transform.
- `measure` returns area, equivalent diameter, Crofton perimeter and circularity for each mask.
- `metrics` returns the count, D10, D50 and D90.
- `interval` returns a 95% bootstrap interval for D50.

Run the tests from this folder. They need Node.js and no other packages.

```powershell
node tests/core.mjs
```
