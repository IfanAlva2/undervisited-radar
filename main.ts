// Undervisited Radar v4 — prediksi breakout game Roblox.
// Model: regresi logistik (17 fitur) dilatih pada 12 snapshot latihan, L2=1.0.
// 15 fitur v3 (median-robust) + 2 fitur "best engagement" relatif:
//   max(persentil favorites-ratio, persentil durasi sesi) vs platform dan vs
//   kohort seusia (berdasarkan jumlah hari nonzero). Nilai absolut menipu
//   lintas snapshot dan lintas umur; posisi relatif yang sebanding.
// Aturan: pick adaptif by fraksi rising (viral->10, normal->5, quiet->3);
// detektor minggu tanpa breakout dari drift platform 7-hari (game besar +
// semua game) — daftar kosong adalah satu-satunya cara lolos minggu itu.
// Ditulis oleh builder Muse (subagent) di sesi ini, 2026-12-04.
import * as fs from "node:fs";
import * as path from "node:path";

// --- bobot model v4 (latih di 12 snapshot latihan, L2=1.0) ---
const W = [-2.584603122440798, -0.22888141062226686, -0.3421579096707282,
  0.9714060455501712, -0.550280303983172, -1.8690659359717836,
  0.3232279498554622, -0.055442394000975836, -0.5558907706518715,
  0.14558688638012007, 1.9353070502035188, -0.35382641875039783,
  -0.004534164760066358, -0.43616295724981646, 0.4255682640301416,
  1.3002515727562582, 0.15900549536499828, 0.4947598929953414];
const MU = [4.568440973111975, 3.6741187245630065, -0.25540973993597177,
  -0.2450330855270839, 1.1426636707562439, 0.052467210006016916,
  13.898709677419369, 3.5727746340272803, 8.06029058782559,
  4.727516067341359, 6.543975194096593, 11.931612903225806,
  0.09548387096774194, 4.6772726249569345, 0.12865645578266457,
  0.587535829881541, 0.5899543056809614];
const SD = [1.663156703764628, 2.0619948932690595, 1.052651118722227,
  0.9707385297611241, 0.6470061687959574, 0.02984697592663667,
  7.748135708201991, 1.5817431165028097, 1.3149902108839395,
  1.5710085796189377, 1.539383481049632, 4.027759935096761,
  0.29388212252623386, 1.5050503990324617, 0.6313828383430294,
  0.2890900824747326, 0.2932393362420086];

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

  const scored: { id: string; z: number }[] = [];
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
    let z = W[0];
    for (let j = 0; j < x.length; j++) {
      z += W[j + 1] * ((x[j] - MU[j]) / SD[j]);
    }
    scored.push({ id: g.id, z });
  }
  scored.sort((a, b) => b.z - a.z);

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
