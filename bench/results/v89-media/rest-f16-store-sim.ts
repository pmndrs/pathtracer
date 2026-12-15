// V905 (issue #27): CPU simulation of an exponential history (alpha 0.02, cap 50) stored in binary16 every frame, rounded to nearest even (rtne) or truncated toward zero (rtz:
// what textureStore to rgba16float does on Apple / Metal, see --page f16-store-check). rtz reads about -1.1% at frame 64 and -1.5% at frame 128 on every noise model, rtne ~0.
// Run: node bench/results/v89-media/rest-f16-store-sim.ts
// f16 rounding of an EMA history (alpha 0.02, cap 50) on a constant-mean noisy input
let MODE='rtne';
function f16(x: number): number {
  if (x === 0 || !isFinite(x)) return x;
  const s = Math.sign(x), a = Math.abs(x);
  if (a >= 65520) return s * Infinity;
  let e = Math.floor(Math.log2(a));
  if (e < -14) e = -14;
  const q = Math.pow(2, e - 10);
  const r = a / q;
  let n = Math.floor(r); const fr = r - n;
  if (MODE==='rtne' && (fr > 0.5 || (fr === 0.5 && (n & 1)))) n++;
  return s * n * q;
}
let seed = 12345;
const rnd = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return (seed + 0.5) / 4294967296; };
const gauss = () => Math.sqrt(-2 * Math.log(rnd())) * Math.cos(2 * Math.PI * rnd());
function run(name: string, gen: () => number, mean: number, mode: 'f32' | 'f16', frames = 128, trials = 4000) {
  const sums = new Map<number, number>();
  const marks = [1, 4, 16, 64, 128];
  let rawSum = 0;
  for (let t = 0; t < trials; t++) {
    let h = 0, n = 0;
    for (let f = 1; f <= frames; f++) {
      const c = f16(gen());               // kernel output is rgba16float
      rawSum += c;
      n = Math.min(n + 1, 50);
      const b = 1 / n;
      let nh = f === 1 ? c : h * (1 - b) + c * b;
      if (mode === 'f16') nh = f16(nh);
      h = nh;
      if (marks.includes(f)) sums.set(f, (sums.get(f) ?? 0) + h);
    }
  }
  const rawMean = rawSum / (trials * frames);
  console.log(name, mode, marks.map((f) => `f${f} ${(100 * ((sums.get(f) as number) / trials / rawMean - 1)).toFixed(2)}%`).join('  '));
}
for (const m of ['rtne','rtz']) { MODE=m; console.log('--',m); for (const [name, gen, mean] of [
  ['gauss sd0.5 m1', () => Math.max(0, 1 + 0.5 * gauss()), 1],
  ['gauss sd2 m1', () => Math.max(0, 1 + 2 * gauss()), 1],
  ['exp m0.2', () => -0.2 * Math.log(rnd()), 0.2],
  ['sparse 5% x20 m1', () => (rnd() < 0.05 ? 20 : 0), 1],
  ['exp m0.01', () => -0.01 * Math.log(rnd()), 0.01],
] as const) { run(name, gen, mean, 'f16'); } }
