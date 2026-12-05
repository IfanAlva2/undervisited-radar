// Undervisited Radar v6 — prediksi breakout game Roblox.
// Model: Gradient Boosting classifier (30 tree, maks 7 daun, lr 0.1),
// dilatih pada 12 snapshot latihan (sklearn HistGradientBoosting).
// Menggantikan regresi logistik v5: GBM menangkap interaksi non-linear
// antar fitur (mis. pertumbuhan TINGGI + engagement TINGGI = breakout,
// sementara level tinggi tapi datar = bukan) yang logreg linear lewatkan.
// Fitur sama dengan v5 (20 fitur): 15 fitur v3 + 2 persentil best-engagement
// + 3 fitur "slope". Aturan pick & detektor minggu tanpa breakout sama.
// Skor mentah = BASE + jumlah nilai daun; ranking memakai skor mentah
// (monoton terhadap probabilitas breakout).
// Ditulis oleh builder Muse (subagent) di sesi ini, 2026-12-05.
// Dev (in-sample, latih di 12 snapshot): grade-local 12/13 -> 13/13.
// LOSO (out-of-sample, jujur): 11/12, mean DCG 0,750 (v5: 11/12, 0,703).
import * as fs from "node:fs";
import * as path from "node:path";

// --- model GBM v6 (latih di 12 snapshot latihan) ---
// Per tree (preorder flat): node internal [fitur, ambang, skip],
// daun [-1, nilai]. skip = jumlah token subtree kiri.
const BASE = -3.502;
const TREES: number[][] = [
  [9,6.624,17,18,0.155,2,-1,-0.074,5,0.047,2,-1,-0.069,9,5.541,2,-1,-0.047,-1,0.59,14,0.86,7,8,8.737,2,-1,0.298,-1,-0.039,-1,0.989],
  [9,6.068,7,18,0.171,2,-1,-0.082,-1,0.115,18,0.1,7,8,7.487,2,-1,0.275,-1,-0.019,4,2.094,7,5,0.036,2,-1,0.144,-1,0.865,-1,-0.078],
  [9,6.36,12,14,1.364,2,-1,-0.077,5,0.056,2,-1,-0.069,-1,0.335,4,2.094,12,18,0.075,7,0,6.375,2,-1,0.323,-1,-0.014,-1,0.404,-1,-0.078],
  [9,5.591,2,-1,-0.081,16,0.805,12,14,0.86,2,-1,-0.035,19,0.128,2,-1,-0.071,-1,0.219,18,-0.001,2,-1,-0.067,4,2.094,2,-1,0.355,-1,-0.061],
  [9,5.591,2,-1,-0.079,5,0.045,2,-1,-0.016,18,-0.009,2,-1,-0.074,4,2.094,12,18,0.078,7,9,6.532,2,-1,-0.021,-1,0.239,-1,0.297,-1,-0.073],
  [9,5.591,2,-1,-0.078,18,-0.009,2,-1,-0.084,4,2.094,17,16,0.645,7,3,0.491,2,-1,-0.044,-1,0.15,14,0.86,2,-1,0.127,-1,0.252,-1,-0.082],
  [9,5.591,2,-1,-0.076,18,-0.009,2,-1,-0.082,4,2.094,17,14,1.364,12,13,6.201,2,-1,-0.033,15,0.661,2,-1,0.007,-1,0.174,-1,0.221,-1,-0.08],
  [9,5.591,2,-1,-0.074,18,0.1,12,6,19.4,2,-1,-0.049,18,-0.001,2,-1,-0.048,-1,0.162,4,2.094,7,5,0.033,2,-1,0.005,-1,0.178,-1,-0.074],
  [9,5.268,2,-1,-0.08,18,-0.009,2,-1,-0.084,5,0.045,2,-1,-0.012,4,2.094,12,19,-0.196,2,-1,0.313,18,0.1,2,-1,0.006,-1,0.149,-1,-0.068],
  [9,5.268,2,-1,-0.078,18,-0.009,2,-1,-0.083,4,2.094,17,16,0.645,7,3,0.491,2,-1,-0.049,-1,0.094,19,-0.196,2,-1,0.238,-1,0.091,-1,-0.078],
  [13,5.165,2,-1,-0.077,18,-0.009,2,-1,-0.083,4,2.094,17,14,1.364,12,6,17.8,2,-1,-0.005,10,7.505,2,-1,0.226,-1,0.027,-1,0.148,-1,-0.075],
  [13,5.165,2,-1,-0.075,18,-0.009,2,-1,-0.082,5,0.045,12,13,6.22,2,-1,-0.086,13,6.802,2,-1,0.101,-1,-0.068,4,2.094,2,-1,0.092,-1,-0.061],
  [9,5.075,2,-1,-0.077,18,-0.009,2,-1,-0.08,4,2.094,17,14,1.364,12,3,0.024,7,4,0.789,2,-1,0.0,-1,0.144,-1,-0.017,-1,0.122,-1,-0.075],
  [7,4.078,27,18,-0.01,2,-1,-0.087,16,0.805,12,13,6.201,2,-1,-0.06,5,0.028,2,-1,-0.037,-1,0.096,19,-0.196,2,-1,0.197,-1,0.057,-1,-0.093],
  [7,4.078,27,18,-0.01,2,-1,-0.086,16,0.805,17,13,6.201,2,-1,-0.057,7,2.639,7,19,-0.092,2,-1,0.082,-1,-0.087,-1,0.108,-1,0.073,-1,-0.092],
  [7,4.078,27,18,-0.01,2,-1,-0.085,5,0.028,2,-1,-0.046,14,1.364,12,19,-0.196,7,16,0.735,2,-1,-0.031,-1,0.186,-1,-0.0,-1,0.113,-1,-0.091],
  [7,4.078,27,18,-0.01,2,-1,-0.083,8,6.673,2,-1,-0.061,0,4.762,7,18,0.023,2,-1,0.219,-1,-0.047,4,0.786,2,-1,-0.057,-1,0.046,-1,-0.09],
  [7,4.078,27,18,-0.01,2,-1,-0.082,5,0.028,2,-1,-0.046,14,1.364,12,2,0.131,7,4,0.81,2,-1,0.0,-1,0.112,-1,-0.029,-1,0.099,-1,-0.089],
  [14,-0.026,2,-1,-0.088,7,4.078,22,6,16.4,7,9,6.36,2,-1,-0.067,-1,0.039,10,7.505,7,4,0.922,2,-1,0.162,-1,0.007,-1,0.017,-1,-0.08],
  [13,4.241,2,-1,-0.087,14,-0.026,2,-1,-0.079,5,0.056,7,13,6.22,2,-1,-0.06,-1,0.025,0,4.625,2,-1,0.145,14,1.364,2,-1,0.003,-1,0.095],
  [10,6.423,2,-1,-0.071,14,-0.026,2,-1,-0.076,0,4.762,7,4,0.925,2,-1,0.166,-1,-0.037,19,0.059,2,-1,-0.033,14,1.364,2,-1,0.01,-1,0.087],
  [7,4.078,27,18,-0.01,2,-1,-0.078,5,0.028,2,-1,-0.045,8,6.673,2,-1,-0.053,0,4.762,7,18,0.023,2,-1,0.203,-1,-0.041,-1,0.027,-1,-0.085],
  [7,4.078,27,14,1.581,22,7,3.738,12,9,6.532,2,-1,-0.044,16,0.3,2,-1,-0.075,-1,0.045,2,0.131,2,-1,0.191,-1,-0.046,-1,0.073,-1,-0.084],
  [14,-0.026,2,-1,-0.083,16,0.805,17,1,4.771,2,-1,-0.062,6,6.2,2,-1,-0.053,13,6.185,2,-1,-0.015,-1,0.096,16,0.842,2,-1,0.105,-1,0.014],
  [13,4.241,2,-1,-0.082,6,16.4,12,9,6.36,2,-1,-0.067,0,7.032,2,-1,0.045,-1,-0.068,10,7.505,2,-1,0.088,18,0.078,2,-1,-0.05,-1,0.044],
  [7,4.078,27,7,3.951,22,18,0.16,17,6,19.4,2,-1,-0.035,6,21.8,2,-1,0.083,13,6.404,2,-1,-0.062,-1,0.052,-1,0.051,-1,0.139,-1,-0.081],
  [14,-0.026,2,-1,-0.081,7,4.078,22,8,9.852,17,5,0.056,2,-1,-0.025,17,-0.027,7,10,8.012,2,-1,0.141,-1,-0.006,-1,0.007,-1,0.101,-1,-0.071],
  [13,4.241,2,-1,-0.079,18,-0.01,2,-1,-0.071,18,-0.005,2,-1,0.175,3,0.409,12,2,0.131,7,4,0.789,2,-1,-0.027,-1,0.051,-1,-0.056,-1,0.041],
  [14,-0.026,2,-1,-0.079,4,2.094,22,18,0.194,17,6,17.6,2,-1,-0.023,19,-0.101,7,17,-0.065,2,-1,-0.04,-1,0.135,-1,0.002,-1,0.068,-1,-0.07],
  [13,4.241,2,-1,-0.077,18,-0.01,2,-1,-0.068,18,-0.005,2,-1,0.163,4,2.094,12,14,1.581,7,6,17.8,2,-1,-0.02,-1,0.028,-1,0.067,-1,-0.069],
];

// Evaluasi satu tree (preorder flat) untuk vektor fitur x.
function evalTree(t: number[], x: number[]): number {
  let pos = 0;
  while (true) {
    const f = t[pos];
    if (f === -1) return t[pos + 1];
    const thr = t[pos + 1];
    const skip = t[pos + 2];
    if (x[f] <= thr) pos += 3;
    else pos += 3 + skip;
  }
}

// Skor mentah GBM = BASE + jumlah nilai daun semua tree.
function gbmScore(x: number[]): number {
  let s = BASE;
  for (const t of TREES) s += evalTree(t, x);
  return s;
}

function median(xs: number[]): number {
  const s = [...xs].sort((a, b) => a - b);
  const n = s.length;
  if (n === 0) return 0;
  return n % 2 === 1 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2;
}

function log1p(x: number): number { return Math.log(1 + x); }

interface Game {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
}

function nzCount(g: Game): number {
  let c = 0;
  for (const v of g.daily_visits) if (v > 0) c++;
  return c;
}

// Kohort usia berdasarkan jumlah hari nonzero: game baru dinilai vs game
// semuda dia. Bucket: 1-3, 4-7, 8-11, 12-14.
function nzBucket(g: Game): number {
  const nz = nzCount(g);
  if (nz <= 3) return 0;
  if (nz <= 7) return 1;
  if (nz <= 11) return 2;
  return 3;
}

function pctRank(val: number, vals: number[]): number {
  const n = vals.length;
  if (n <= 1) return 0.5;
  let below = 0;
  for (const v of vals) if (v < val) below++;
  return below / (n - 1);
}

// Kemiringan log-linear log(kunjungan harian) vs hari, hanya hari nonzero.
// x = indeks lokal di dalam potongan (0..len-1). Butuh >=3 titik, kalau tidak 0.
function halfSlope(dd: number[]): number {
  const xs: number[] = [];
  const ys: number[] = [];
  for (let j = 0; j < dd.length; j++) {
    if (dd[j] > 0) { xs.push(j); ys.push(Math.log(dd[j])); }
  }
  if (xs.length < 3) return 0;
  const mx = xs.reduce((a, b) => a + b, 0) / xs.length;
  const my = ys.reduce((a, b) => a + b, 0) / ys.length;
  let num = 0;
  let den = 0;
  for (let i = 0; i < xs.length; i++) {
    num += (xs[i] - mx) * (ys[i] - my);
    den += (xs[i] - mx) * (xs[i] - mx);
  }
  return den === 0 ? 0 : num / den;
}

// 3 fitur "slope": [akselerasi, kemiringan keseluruhan, lompatan hari terakhir].
// akselerasi = kemiringan paruh kedua - kemiringan paruh pertama (indeks lokal);
// kemiringan = kemiringan log-linear atas seluruh 14 hari (indeks global, >=4 titik);
// lompatan = log(hari terakhir / median 3 hari nonzero sebelumnya).
function slopeFeats(g: Game): number[] {
  const d = g.daily_visits;
  const half = Math.floor(d.length / 2);
  const accel = halfSlope(d.slice(half)) - halfSlope(d.slice(0, half));
  const xs: number[] = [];
  const ys: number[] = [];
  for (let j = 0; j < d.length; j++) {
    if (d[j] > 0) { xs.push(j); ys.push(Math.log(d[j])); }
  }
  let slope = 0;
  if (xs.length >= 4) {
    const mx = xs.reduce((a, b) => a + b, 0) / xs.length;
    const my = ys.reduce((a, b) => a + b, 0) / ys.length;
    let num = 0;
    let den = 0;
    for (let i = 0; i < xs.length; i++) {
      num += (xs[i] - mx) * (ys[i] - my);
      den += (xs[i] - mx) * (xs[i] - mx);
    }
    slope = den === 0 ? 0 : num / den;
  }
  const nz3 = d.slice(-4, -1).filter((v) => v > 0);
  const lastJump = nz3.length > 0
    ? d[d.length - 1] / Math.max(1, median(nz3))
    : 0;
  return [accel, slope, Math.log(Math.max(0.1, lastJump))];
}

function feats15(g: Game): number[] {
  const d = g.daily_visits;
  const n = d.length;
  const nz = d.filter((v) => v > 0);
  const nzC = nz.length;
  const last3 = d.slice(-3);
  const prev7 = n >= 10 ? d.slice(-10, -3) : d.slice(0, -3);
  const med3 = median(last3);
  const medPrev = prev7.length ? median(prev7) : 0;
  const medAll = nz.length ? median(nz) : 0;
  const mx = d.length ? Math.max(...d) : 0;
  const growMed = medPrev > 0 ? med3 / Math.max(1, medPrev) : 0;
  const spikeMed = medAll > 0 ? mx / Math.max(1, medAll) : 0;
  const mid = n >= 7 ? d.slice(-7, -3) : [];
  const medMid = mid.length ? median(mid) : med3;
  const trend = medMid > 0 ? med3 / Math.max(1, medMid) : 0;
  const third = Math.floor(n / 3);
  const t1arr = d.slice(0, third).filter((v) => v > 0);
  const t3arr = d.slice(2 * third).filter((v) => v > 0);
  const t1 = t1arr.length ? median(t1arr) : 0;
  const t3 = t3arr.length ? median(t3arr) : 0;
  return [
    log1p(med3),
    log1p(medPrev),
    Math.log(Math.max(0.1, growMed)),
    Math.log(Math.max(0.1, trend)),
    log1p(spikeMed),
    g.favorites / Math.max(1, g.visits),
    g.avg_session_min,
    Math.log(Math.max(1, g.days_since_release)),
    log1p(g.visits),
    log1p(d[d.length - 1]),
    log1p(d.slice(-7).reduce((a, b) => a + b, 0)),
    nzC,
    nzC <= 3 ? 1 : 0,
    log1p(t3),
    t1 > 0 ? Math.log(Math.max(0.1, t3 / Math.max(1, t1))) : 0,
  ];
}

function findIO(): { data: string; outp: string | null } {
  const args = process.argv.slice(2).filter((a) => !a.startsWith("-"));
  let inp: string | null = null;
  let outp: string | null = null;
  if (args.length >= 1) inp = args[0];
  if (args.length >= 2) outp = args[1];
  const inDir = process.env.MAKEFUN_INPUT_DIR;
  const outDir = process.env.MAKEFUN_OUTPUT_DIR;
  if (!inp && inDir) {
    try {
      const cands = fs.readdirSync(inDir).filter((f) => f.endsWith(".in")).sort();
      if (cands.length) inp = path.join(inDir, cands[0]);
    } catch { /* abaikan */ }
  }
  if (!inp) {
    try {
      const cands = fs.readdirSync("/input").filter((f) => f.endsWith(".in")).sort();
      if (cands.length) inp = path.join("/input", cands[0]);
    } catch { /* abaikan */ }
  }
  let data: string;
  if (inp) {
    data = fs.readFileSync(inp, "utf-8");
  } else {
    data = fs.readFileSync(0, "utf-8");
  }
  if (!outp && inp) {
    const base = path.basename(inp).replace(/\.in$/, "");
    if (outDir) outp = path.join(outDir, `${base}.out`);
    else if (inp.startsWith("/input/")) outp = `/output/${base}.out`;
    else outp = `${inp}.out`;
  }
  return { data, outp };
}

function main(): void {
  const { data, outp } = findIO();
  const snap = JSON.parse(data) as { games: Game[] };
  const games = snap.games || [];
  const elig = games.filter((g) => g.visits < 25000);
  const big = games.filter((g) => g.visits >= 25000);

  // --- fitur best-engagement (persentil relatif) ---
  const favs = elig.map((g) => g.favorites / Math.max(1, g.visits));
  const sess = elig.map((g) => g.avg_session_min);
  const cohorts: Game[][] = [[], [], [], []];
  for (const g of elig) cohorts[nzBucket(g)].push(g);
  const cohortFav: number[][] = cohorts.map((cs) =>
    cs.map((g) => g.favorites / Math.max(1, g.visits)));
  const cohortSess: number[][] = cohorts.map((cs) =>
    cs.map((g) => g.avg_session_min));

  const scored: { id: string; s: number }[] = [];
  for (let i = 0; i < elig.length; i++) {
    const g = elig[i];
    const b = nzBucket(g);
    const pfP = pctRank(favs[i], favs);
    const psP = pctRank(sess[i], sess);
    const pfC = pctRank(favs[i], cohortFav[b]);
    const psC = pctRank(sess[i], cohortSess[b]);
    const x = feats15(g);
    x.push(Math.max(pfP, psP));
    x.push(Math.max(pfC, psC));
    const sf = slopeFeats(g);
    x.push(sf[0], sf[1], sf[2]);
    scored.push({ id: g.id, s: gbmScore(x) });
  }
  scored.sort((a, b) => b.s - a.s);

  // --- sinyal level snapshot ---
  const grow3 = (g: Game): number => {
    const d = g.daily_visits;
    const m3 = median(d.slice(-3));
    const mp = d.length >= 6 ? median(d.slice(-6, -3)) : median(d.slice(0, -3));
    return mp > 0 ? m3 / Math.max(1, mp) : 0;
  };
  const grow7 = (g: Game): number => {
    const d = g.daily_visits;
    const m3 = median(d.slice(-3));
    const mp = d.length >= 10 ? median(d.slice(-10, -3)) : median(d.slice(0, -3));
    return mp > 0 ? m3 / Math.max(1, mp) : 0;
  };
  let rising = 0;
  for (const g of elig) if (grow3(g) > 1.1) rising++;
  const fracRising = elig.length ? rising / elig.length : 0;
  const driftAll7 = median(games.map(grow7));
  const driftBig7 = big.length ? median(big.map(grow7)) : 1;

  // --- jumlah pick adaptif dari fraksi rising (jenis minggu) ---
  const k = fracRising >= 0.4 ? 10 : fracRising >= 0.3 ? 5 : 3;

  // --- detektor minggu tanpa breakout: drift platform 7-hari sangat rendah
  // di game besar DAN di semua game (praktik: tanpa-breakout <=0.867/0.900,
  // minggu breakout >=0.906/0.928). Hanya di snapshot penuh.
  const noBreakout = elig.length >= 100 && big.length >= 20 &&
    driftAll7 < 0.885 && driftBig7 < 0.915;

  const picks = noBreakout ? [] : scored.slice(0, k).map((s) => s.id);
  const text = JSON.stringify({ ranked: picks });
  if (outp) {
    fs.mkdirSync(path.dirname(outp), { recursive: true });
    fs.writeFileSync(outp, text, "utf-8");
  } else {
    process.stdout.write(text);
  }
}

main();
