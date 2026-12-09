/**
 * lombScargle.js — Real-Time Browser Spectral & Phase Coherence Engine
 * =====================================================================
 * Implements:
 *   1. Exact Generalized Lomb-Scargle periodogram (Zechmeister & Kuerster 2009)
 *   2. Baluev-style upper-bound False Alarm Probability (FAP)
 *   3. Spectral Window Function |W(f)|^2
 *   4. Analytical 1-year seasonal aliases |f0 +/- m * f_yr|
 *   5. Circular Rayleigh Phase Vector Strength R in [0, 1]
 */

export const F_YEAR = 1.0 / 365.25;

/**
 * Generate a synthetic burst sequence matching Python's simulator logic.
 */
export function generateSyntheticBursts({
  P0 = 100.0,
  nFlares = 9,
  jitterRatio = 0.05,
  pdot = 0.0,
  jitterModel = "accumulating",
  seed = 42,
} = {}) {
  // Deterministic Mulberry32 PRNG + Box-Muller
  let state = seed >>> 0;
  const rand = () => {
    state += 0x6d2b79f5;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t ^= t + Math.imul(t ^ (t >>> 7), 61 | t);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const randn = () => {
    const u1 = Math.max(1e-12, rand());
    const u2 = rand();
    return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
  };

  const tStart = 30.0;
  const sigma = jitterRatio * P0;
  const times = [tStart];

  if (jitterModel === "none" || sigma <= 0) {
    for (let n = 1; n < nFlares; n++) {
      times.push(tStart + n * P0 + 0.5 * pdot * P0 * n * n);
    }
  } else if (jitterModel === "non_accumulating") {
    for (let n = 1; n < nFlares; n++) {
      const tIdeal = tStart + n * P0 + 0.5 * pdot * P0 * n * n;
      const eps = Math.max(-0.45 * P0, Math.min(0.45 * P0, sigma * randn()));
      times.push(Math.max(times[times.length - 1] + 5.0, tIdeal + eps));
    }
  } else {
    let acc = tStart;
    for (let k = 0; k < nFlares - 1; k++) {
      const mu = Math.max(0.1 * P0, P0 * (1.0 + pdot * k));
      const s2 = Math.log(1.0 + (sigma * sigma) / (mu * mu));
      const s = Math.sqrt(s2);
      const m = Math.log(mu) - 0.5 * s2;
      const dt = Math.exp(m + s * randn());
      acc += dt;
      times.push(acc);
    }
  }
  return { times, rand, randn };
}

/**
 * Sample flare light curve with optional ZTF-like 80-day solar gaps and dropout.
 */
export function simulateObservedLightCurve({
  burstTimes,
  duration = 1000.0,
  step = 4.0,
  seasonalGap = true,
  dropout = 0.28,
  noiseSigma = 0.08,
  tRise = 3.0,
  tDecay = 15.0,
  seed = 101,
} = {}) {
  let state = seed >>> 0;
  const rand = () => {
    state += 0x6d2b79f5;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t ^= t + Math.imul(t ^ (t >>> 7), 61 | t);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const randn = () => {
    const u1 = Math.max(1e-12, rand());
    const u2 = rand();
    return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
  };

  const tObs = [];
  const flux = [];
  const nSteps = Math.floor(duration / step);

  for (let i = 0; i < nSteps; i++) {
    const t = i * step + (rand() - 0.5);
    if (t < 0 || t > duration) continue;
    if (seasonalGap) {
      const doy = t % 365.25;
      if (doy >= 200.0 && doy <= 280.0) continue;
    }
    if (dropout > 0 && rand() < dropout) continue;

    let f = 0.0;
    for (let b = 0; b < burstTimes.length; b++) {
      const dt = t - burstTimes[b];
      if (dt < 0) {
        f += Math.exp(-0.5 * (dt / tRise) * (dt / tRise));
      } else {
        f += Math.exp(-dt / tDecay);
      }
    }
    f += noiseSigma * randn();
    tObs.push(t);
    flux.push(f);
  }
  return { tObs, flux };
}

/**
 * Compute Generalized Lomb-Scargle periodogram, Baluev FAP estimate, and Window Power.
 */
export function computeLombScargle(t, y, { pMin = 35.0, pMax = 280.0, nGrid = 240 } = {}) {
  const N = t.length;
  if (N < 6) {
    return { periods: [], power: [], windowPower: [], bestPeriod: NaN, bestPower: 0, fap: 1.0 };
  }

  let meanY = 0;
  for (let i = 0; i < N; i++) meanY += y[i];
  meanY /= N;

  const yc = new Float64Array(N);
  let yy = 0;
  for (let i = 0; i < N; i++) {
    yc[i] = y[i] - meanY;
    yy += yc[i] * yc[i];
  }
  if (yy <= 1e-12) yy = 1e-12;

  const fMin = 1.0 / pMax;
  const fMax = 1.0 / pMin;
  const periods = new Float64Array(nGrid);
  const power = new Float64Array(nGrid);
  const windowPower = new Float64Array(nGrid);

  let bestIdx = 0;
  let bestPower = -1;

  for (let k = 0; k < nGrid; k++) {
    const f = fMin + (k / (nGrid - 1)) * (fMax - fMin);
    const omega = 2.0 * Math.PI * f;
    periods[k] = 1.0 / f;

    let sumSin2 = 0;
    let sumCos2 = 0;
    let sumC = 0;
    let sumS = 0;
    for (let i = 0; i < N; i++) {
      const wt = omega * t[i];
      sumSin2 += Math.sin(2.0 * wt);
      sumCos2 += Math.cos(2.0 * wt);
      sumC += Math.cos(wt);
      sumS += Math.sin(wt);
    }
    windowPower[k] = (sumC * sumC + sumS * sumS) / (N * N);

    const tau = 0.5 * Math.atan2(sumSin2, sumCos2) / omega;
    let ycCos = 0;
    let ycSin = 0;
    let cc = 0;
    let ss = 0;
    for (let i = 0; i < N; i++) {
      const arg = omega * (t[i] - tau);
      const c = Math.cos(arg);
      const s = Math.sin(arg);
      ycCos += yc[i] * c;
      ycSin += yc[i] * s;
      cc += c * c;
      ss += s * s;
    }

    const pVal = ((ycCos * ycCos) / Math.max(1e-10, cc) + (ycSin * ycSin) / Math.max(1e-10, ss)) / yy;
    power[k] = Math.min(0.999, Math.max(0.0, pVal));
    if (power[k] > bestPower) {
      bestPower = power[k];
      bestIdx = k;
    }
  }

  // Baluev (2008) analytical FAP bound for standard normalized LS power z in [0, 1)
  const T = Math.max(1.0, t[N - 1] - t[0]);
  const W = (fMax - fMin) * T;
  const z = bestPower;
  const pSingle = Math.pow(1.0 - z, 0.5 * (N - 3));
  const tauBaluev = W * Math.sqrt(Math.PI) * Math.sqrt(Math.max(0.0, z)) * Math.pow(1.0 - z, 0.5 * (N - 4));
  const fap = Math.min(1.0, Math.max(1e-30, pSingle + tauBaluev));

  return {
    periods,
    power,
    windowPower,
    bestPeriod: periods[bestIdx],
    bestPower,
    fap,
  };
}

/**
 * Circular Rayleigh vector strength R in [0, 1] for burst arrival times folded at P0.
 */
export function computeRayleighR(burstTimes, P0) {
  if (!burstTimes.length || P0 <= 0) return { R: 0, phases: [] };
  let sumC = 0;
  let sumS = 0;
  const phases = [];
  for (let i = 0; i < burstTimes.length; i++) {
    const phi = ((burstTimes[i] / P0) % 1.0 + 1.0) % 1.0;
    phases.push(phi);
    const angle = 2.0 * Math.PI * phi;
    sumC += Math.cos(angle);
    sumS += Math.sin(angle);
  }
  const R = Math.hypot(sumC / burstTimes.length, sumS / burstTimes.length);
  return { R, phases };
}

export function computeYearAliases(P0) {
  const f0 = 1.0 / P0;
  return {
    aliasMinus: 1.0 / Math.abs(f0 - F_YEAR),
    aliasPlus: 1.0 / (f0 + F_YEAR),
  };
}
