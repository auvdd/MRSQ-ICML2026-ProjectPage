/* MRS.Q (ICML 2026) Interactive Academic Project Page Controller */
(function () {
  "use strict";

  const DATA = window.MRSQ_DATA || null;

  function setupHiDPICanvas(canvas, logicalW, logicalH) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    if (canvas.width !== logicalW * dpr || canvas.height !== logicalH * dpr) {
      canvas.width = logicalW * dpr;
      canvas.height = logicalH * dpr;
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, W: logicalW, H: logicalH };
  }

  // Deterministic PRNG for reproducible interactive critic ensembles
  function mulberry32(seed) {
    let t = seed >>> 0;
    return function () {
      t += 0x6D2B79F5;
      let r = Math.imul(t ^ (t >>> 15), 1 | t);
      r ^= r + Math.imul(r ^ (r >>> 7), 61 | r);
      return ((r ^ (r >>> 14)) >>> 0) / 4294967296;
    };
  }

  function randn(rng) {
    const u1 = Math.max(rng(), 1e-9);
    const u2 = rng();
    return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
  }

  // =========================================================================
  // LAB 1: Absorbing N-Chain Search Failure Simulator (Section 4.1)
  // =========================================================================
  function initNChainLab() {
    const canvas = document.getElementById("nchainCanvas");
    if (!canvas) return;

    const elN = document.getElementById("ncHorizon");
    const elA = document.getElementById("ncActions");
    const elM = document.getElementById("ncSamples");
    const elG = document.getElementById("ncGuidance");

    let particles = [];
    let animId = null;
    let empSuccess = null;

    function stepProb(A, guidance) {
      // Uniform random picks a_0 with prob 1/A; policy guidance interpolates toward a_0
      const base = 1.0 / A;
      return base + guidance * (0.85 - base);
    }

    function exactSuccessProb(n, A, m, guidance) {
      const p1 = stepProb(A, guidance);
      const seqP = Math.pow(p1, n);
      // Avoid precision underflow for tiny seqP: 1 - (1 - seqP)^m ≈ 1 - exp(-m * seqP) when seqP < 1e-7
      let pFind;
      if (seqP < 1e-7) {
        pFind = -Math.expm1(-m * seqP);
      } else {
        pFind = 1.0 - Math.pow(1.0 - seqP, m);
      }
      return { pFind, seqP, p1 };
    }

    function formatProb(p) {
      if (p >= 0.01) return (p * 100).toFixed(2) + "%";
      if (p <= 0) return "< 10⁻¹²";
      const exp = Math.floor(Math.log10(p));
      const mant = p / Math.pow(10, exp);
      return mant.toFixed(2) + " × 10^(" + exp + ")";
    }

    function launchParticles() {
      const n = parseInt(elN.value, 10);
      const A = parseInt(elA.value, 10);
      const m = parseInt(elM.value, 10);
      const g = parseFloat(elG.value);
      const p1 = stepProb(A, g);

      // Run exact Monte Carlo trial of m trajectories for empirical readout,
      // and animate 140 representative particles visually!
      let hits = 0;
      for (let i = 0; i < m; i++) {
        let ok = true;
        for (let t = 0; t < n; t++) {
          if (Math.random() > p1) { ok = false; break; }
        }
        if (ok) hits++;
      }
      empSuccess = { hits, m };

      particles = [];
      const visCount = Math.min(m, 140);
      for (let i = 0; i < visCount; i++) {
        let failStep = n + 1; // succeeds all n steps
        for (let t = 1; t <= n; t++) {
          if (Math.random() > p1) { failStep = t; break; }
        }
        // Guarantee at least 1 visual gold particle if exact trial had a hit!
        if (i === 0 && hits > 0) failStep = n + 1;
        particles.push({
          progress: -Math.random() * 1.4,
          speed: 0.045 + Math.random() * 0.025,
          failStep,
          jitterY: (Math.random() - 0.5) * 14,
        });
      }

      if (animId) cancelAnimationFrame(animId);
      function tick() {
        let active = false;
        for (const pt of particles) {
          if (pt.progress < n + 0.6) {
            pt.progress += pt.speed * Math.max(1, n / 4);
            active = true;
          }
        }
        draw();
        if (active) animId = requestAnimationFrame(tick);
      }
      tick();
    }

    function draw() {
      const n = parseInt(elN.value, 10);
      const A = parseInt(elA.value, 10);
      const m = parseInt(elM.value, 10);
      const g = parseFloat(elG.value);

      document.getElementById("ncValN").textContent = n;
      document.getElementById("ncValA").textContent = A;
      document.getElementById("ncValM").textContent = m;
      document.getElementById("ncValG").textContent = Math.round(g * 100) + "%";

      const { pFind, seqP } = exactSuccessProb(n, A, m, g);
      document.getElementById("ncExactProb").textContent = formatProb(pFind);
      document.getElementById("ncExactProb").style.color = pFind > 0.5 ? "#16a34a" : (pFind > 0.05 ? "#d97706" : "#dc2626");
      document.getElementById("ncSingleSeqProb").textContent = formatProb(seqP);
      document.getElementById("ncEmpRate").textContent = empSuccess
        ? `${empSuccess.hits} / ${empSuccess.m} (${empSuccess.hits > 0 ? "Found nonzero-value path" : "All dropped to s_absorb!"})`
        : "Click Launch to simulate";

      const { ctx, W, H } = setupHiDPICanvas(canvas, 980, 320);
      ctx.fillStyle = "#0f172a";
      ctx.fillRect(0, 0, W, H);

      // Left Panel (0..540): Absorbing N-Chain Topology & Particle Stream
      ctx.fillStyle = "#1e293b";
      ctx.strokeStyle = "#334155";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.roundRect(14, 14, 530, H - 28, 10);
      ctx.fill();
      ctx.stroke();

      ctx.fillStyle = "#e2e8f0";
      ctx.font = "bold 13px 'Inter', 'Segoe UI', sans-serif";
      ctx.fillText(`Absorbing N-Chain Transition Topology (Horizon n = ${n}, Actions A = ${A})`, 28, 38);

      const xStart = 52;
      const xEnd = 502;
      const yChain = 112;
      const yAbsorb = 244;
      const xAbsorb = 278;
      const nodeXs = [];
      for (let i = 0; i <= n; i++) {
        nodeXs.push(xStart + (i / n) * (xEnd - xStart));
      }

      // Edges to absorbing sink & along chain
      for (let i = 0; i < n; i++) {
        ctx.strokeStyle = "rgba(239, 68, 68, 0.25)";
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.moveTo(nodeXs[i], yChain + 16);
        ctx.lineTo(xAbsorb, yAbsorb - 22);
        ctx.stroke();

        ctx.strokeStyle = "#38bdf8";
        ctx.lineWidth = 2.2;
        ctx.beginPath();
        ctx.moveTo(nodeXs[i] + 15, yChain);
        ctx.lineTo(nodeXs[i + 1] - 15, yChain);
        ctx.stroke();
      }

      // Absorbing node
      ctx.fillStyle = "#450a0a";
      ctx.strokeStyle = "#ef4444";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.roundRect(xAbsorb - 78, yAbsorb - 22, 156, 42, 21);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = "#fca5a5";
      ctx.font = "bold 12px 'Inter', 'Segoe UI', sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(`Absorbing Trap s_absorb (V = 0)`, xAbsorb, yAbsorb + 4);

      // Chain nodes
      const nodeR = n <= 6 ? 16 : 12;
      for (let i = 0; i <= n; i++) {
        const isGoal = i === n;
        ctx.fillStyle = isGoal ? "#14532d" : "#0f172a";
        ctx.strokeStyle = isGoal ? "#4ade80" : "#38bdf8";
        ctx.lineWidth = 2.2;
        ctx.beginPath();
        ctx.arc(nodeXs[i], yChain, nodeR, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();

        ctx.fillStyle = isGoal ? "#86efac" : "#e2e8f0";
        ctx.font = "bold 11px 'JetBrains Mono', monospace";
        ctx.fillText(isGoal ? "V>0" : `s${i}`, nodeXs[i], yChain + 4);
      }

      // Draw animated rollout particles
      for (const pt of particles) {
        if (pt.progress < 0) continue;
        let px, py, col;
        if (pt.progress < pt.failStep - 1) {
          const idx0 = Math.floor(pt.progress);
          const frac = pt.progress - idx0;
          px = nodeXs[idx0] + frac * (nodeXs[Math.min(idx0 + 1, n)] - nodeXs[idx0]);
          py = yChain + pt.jitterY * 0.45;
          col = "#38bdf8";
        } else if (pt.failStep <= n) {
          const dropFrac = Math.min(1, pt.progress - (pt.failStep - 1));
          const originX = nodeXs[pt.failStep - 1];
          px = originX + dropFrac * (xAbsorb + pt.jitterY * 2.2 - originX);
          py = yChain + dropFrac * (yAbsorb - 10 - yChain);
          col = "rgba(248, 113, 113, 0.78)";
        } else {
          px = nodeXs[n];
          py = yChain + pt.jitterY * 0.35;
          col = "#facc15";
        }
        ctx.fillStyle = col;
        ctx.beginPath();
        ctx.arc(px, py, pt.failStep > n ? 4.8 : 3.3, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.textAlign = "left";

      // Right Panel (558..966): Analytical Decay Curve across Horizon h = 1..10
      const rx = 558, ry = 14, rw = 408, rh = H - 28;
      ctx.fillStyle = "#1e293b";
      ctx.strokeStyle = "#334155";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.roundRect(rx, ry, rw, rh, 10);
      ctx.fill();
      ctx.stroke();

      ctx.fillStyle = "#e2e8f0";
      ctx.font = "bold 12.5px 'Inter', 'Segoe UI', sans-serif";
      ctx.fillText("Exact Discovery Prob P(h) = 1 - (1 - p^h)^m (log scale)", rx + 16, ry + 24);

      const gx0 = rx + 54, gx1 = rx + rw - 22, gy0 = ry + 48, gy1 = ry + rh - 36;
      const logMin = -9, logMax = 0;

      // Grid lines
      ctx.font = "11px 'JetBrains Mono', monospace";
      for (const lg of [0, -2, -4, -6, -8]) {
        const yy = gy0 + ((logMax - lg) / (logMax - logMin)) * (gy1 - gy0);
        ctx.strokeStyle = "#334155";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(gx0, yy);
        ctx.lineTo(gx1, yy);
        ctx.stroke();
        ctx.fillStyle = "#94a3b8";
        ctx.textAlign = "right";
        ctx.fillText(lg === 0 ? "1.0" : `10^${lg}`, gx0 - 6, yy + 4);
      }

      // Highlight short horizon H=3 green zone
      const xH3 = gx0 + ((3 - 1) / 9) * (gx1 - gx0);
      ctx.fillStyle = "rgba(34, 197, 94, 0.10)";
      ctx.fillRect(gx0, gy0, xH3 - gx0 + 8, gy1 - gy0);
      ctx.fillStyle = "#86efac";
      ctx.textAlign = "left";
      ctx.font = "11px 'Inter', 'Segoe UI', sans-serif";
      ctx.fillText("Short-Horizon Safe Window (H≤3)", gx0 + 6, gy1 - 10);

      // Plot curve
      ctx.strokeStyle = "#38bdf8";
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      for (let h = 1; h <= 10; h++) {
        const p = Math.max(exactSuccessProb(h, A, m, g).pFind, 1e-9);
        const lg = Math.max(logMin, Math.log10(p));
        const xx = gx0 + ((h - 1) / 9) * (gx1 - gx0);
        const yy = gy0 + ((logMax - lg) / (logMax - logMin)) * (gy1 - gy0);
        if (h === 1) ctx.moveTo(xx, yy);
        else ctx.lineTo(xx, yy);
      }
      ctx.stroke();

      for (let h = 1; h <= 10; h++) {
        const p = Math.max(exactSuccessProb(h, A, m, g).pFind, 1e-9);
        const lg = Math.max(logMin, Math.log10(p));
        const xx = gx0 + ((h - 1) / 9) * (gx1 - gx0);
        const yy = gy0 + ((logMax - lg) / (logMax - logMin)) * (gy1 - gy0);

        ctx.fillStyle = h === n ? "#facc15" : "#38bdf8";
        ctx.beginPath();
        ctx.arc(xx, yy, h === n ? 6 : 3.5, 0, Math.PI * 2);
        ctx.fill();

        ctx.fillStyle = "#94a3b8";
        ctx.textAlign = "center";
        ctx.font = "11px 'JetBrains Mono', monospace";
        ctx.fillText(String(h), xx, gy1 + 18);
      }
      ctx.textAlign = "left";
    }

    [elN, elA, elM, elG].forEach((el) => el.addEventListener("input", () => { empSuccess = null; draw(); }));
    document.getElementById("ncLaunchBtn").addEventListener("click", launchParticles);
    document.getElementById("ncPresetN3").addEventListener("click", () => {
      elN.value = 3; elA.value = 10; elM.value = 1000; elG.value = 0; launchParticles();
    });
    document.getElementById("ncPresetN10").addEventListener("click", () => {
      elN.value = 10; elA.value = 10; elM.value = 1000; elG.value = 0; launchParticles();
    });

    draw();
    setTimeout(launchParticles, 300);
  }

  // =========================================================================
  // LAB 2: MPPI Search x K-Critic Pessimistic Value Surface Sandbox
  // =========================================================================
  function initMPPILab() {
    const canvas = document.getElementById("mppiCanvas");
    if (!canvas) return;

    const elK = document.getElementById("mpK");
    const elAgg = document.getElementById("mpAgg");
    const elN = document.getElementById("mpSamples");
    const elNoise = document.getElementById("mpNoise");

    const G = 161;
    const aGrid = Array.from({ length: G }, (_, i) => -1.0 + (2.0 * i) / (G - 1));
    const piAction = -0.12;
    const cliffStart = 0.42;

    let criticSeed = 2026;
    let baseHeads20 = [];
    let mppiIter = 0;
    let mppiMu = 0.0;
    let mppiStd = 0.85;
    let lastCandidates = [];
    let lastElites = [];
    let playTimer = null;

    // Ground-truth return Q*(a): smooth optimum at a = +0.16 (true return 54.2),
    // sharp early-termination cliff for a > 0.42 dropping to ~11!
    const trueQ = aGrid.map((a) => {
      const smooth = 51.0 + 13.5 * a - 26.0 * Math.pow(a - 0.14, 2);
      const cliffDrop = 43.0 / (1.0 + Math.exp(-15.0 * (a - cliffStart)));
      return smooth - cliffDrop;
    });

    function buildCriticHeads() {
      const rng = mulberry32(criticSeed);
      baseHeads20 = [];
      for (let k = 0; k < 20; k++) {
        const ph1 = rng() * Math.PI * 2;
        const ph2 = rng() * Math.PI * 2;
        const ph3 = rng() * Math.PI * 2;
        const f1 = 3.1 + rng() * 2.1;
        const f2 = 6.2 + rng() * 2.8;
        // Zero-mean epistemic uncertainty across heads, while ensuring realistic OOD variance in unseen cliff zone
        const signAlt = k % 2 === 0 ? 1.0 : (k < 2 ? 0.85 : -1.05);
        const cliffEpistemic = signAlt * (14.0 + rng() * 14.0);
        const arr = aGrid.map((a, idx) => {
          const distFromPi = Math.abs(a - piAction);
          const oodEnvelope = Math.max(0.04, Math.pow(Math.min(distFromPi / 0.72, 1.35), 1.65));
          const cliffGate = 1.0 / (1.0 + Math.exp(-14.0 * (a - cliffStart)));
          // Off-policy Critics never observed the OOD cliff crash during in-distribution policy training
          const unseenCliffBlindness = cliffGate * 29.0;
          const wave = 8.0 * Math.sin(f1 * a + ph1) + 5.5 * Math.cos(f2 * a + ph2) + 3.2 * Math.sin(10.5 * a + ph3);
          const cliffBump = cliffEpistemic * Math.exp(-Math.pow((a - 0.68) / 0.24, 2));
          return { baseTrue: trueQ[idx] + unseenCliffBlindness, rawErr: oodEnvelope * wave + cliffBump };
        });
        baseHeads20.push(arr);
      }
    }

    function getEvaluatedSurface() {
      const K = parseInt(elK.value, 10);
      const agg = elAgg.value;
      const noiseScale = parseFloat(elNoise.value);

      const heads = baseHeads20.slice(0, K).map((hArr) =>
        hArr.map((pt) => pt.baseTrue + noiseScale * pt.rawErr)
      );

      const aggCurve = aGrid.map((_, idx) => {
        if (agg === "min") {
          let m = Infinity;
          for (let k = 0; k < K; k++) if (heads[k][idx] < m) m = heads[k][idx];
          return m;
        } else if (agg === "pair_min") {
          const k1 = 0;
          const k2 = Math.min(1, K - 1);
          return Math.min(heads[k1][idx], heads[k2][idx]);
        } else {
          let s = 0;
          for (let k = 0; k < K; k++) s += heads[k][idx];
          return s / K;
        }
      });

      return { heads, aggCurve, K, agg, noiseScale };
    }

    function interp1D(x, ys) {
      const u = Math.max(0, Math.min(1, (x + 1.0) / 2.0)) * (G - 1);
      const i0 = Math.min(G - 2, Math.floor(u));
      const f = u - i0;
      return (1 - f) * ys[i0] + f * ys[i0 + 1];
    }

    function resetMPPI() {
      mppiIter = 0;
      mppiMu = 0.0;
      mppiStd = 0.82;
      lastCandidates = [];
      lastElites = [];
      // Run initial 1st iteration immediately so user always sees active search
      stepMPPI();
    }

    function stepMPPI() {
      if (mppiIter >= 6) {
        mppiIter = 0;
        mppiMu = 0.0;
        mppiStd = 0.82;
      }
      mppiIter++;
      const N = parseInt(elN.value, 10);
      const { aggCurve } = getEvaluatedSurface();
      const rng = mulberry32(criticSeed * 31 + mppiIter * 97 + N);

      const nPi = Math.max(4, Math.round(N * (24 / 512)));
      const cands = [];
      for (let i = 0; i < N; i++) {
        let a;
        if (i < nPi) {
          a = Math.max(-1, Math.min(1, piAction + 0.1 * randn(rng)));
        } else {
          a = Math.max(-1, Math.min(1, mppiMu + mppiStd * randn(rng)));
        }
        cands.push({ a, v: interp1D(a, aggCurve) });
      }

      cands.sort((p, q) => q.v - p.v);
      const kElite = Math.max(6, Math.round(N * (64 / 512)));
      const elites = cands.slice(0, kElite);
      const vmax = elites[0].v;
      const tau = 0.5;
      let wSum = 0;
      const ws = elites.map((e) => {
        const w = Math.exp(tau * (e.v - vmax));
        wSum += w;
        return w;
      });

      let newMu = 0;
      for (let i = 0; i < elites.length; i++) newMu += (ws[i] / wSum) * elites[i].a;
      let newVar = 0;
      for (let i = 0; i < elites.length; i++) newVar += (ws[i] / wSum) * Math.pow(elites[i].a - newMu, 2);
      mppiMu = newMu;
      mppiStd = Math.max(0.05, Math.min(1.5, Math.sqrt(newVar)));
      lastCandidates = cands.slice(0, 90);
      lastElites = elites.slice(0, 18);
      draw();
    }

    function runFull6Iters() {
      mppiIter = 0;
      mppiMu = 0.0;
      mppiStd = 0.82;
      for (let i = 0; i < 6; i++) stepMPPI();
    }

    function draw() {
      const { heads, aggCurve, K, noiseScale } = getEvaluatedSurface();
      const N = parseInt(elN.value, 10);

      document.getElementById("mpValK").textContent = K;
      document.getElementById("mpValN").textContent = N;
      document.getElementById("mpValNoise").textContent = noiseScale.toFixed(2) + "×";

      const chosenA = mppiMu;
      const estV = interp1D(chosenA, aggCurve);
      const trueV = interp1D(chosenA, trueQ);
      const bias = estV - trueV;
      const fell = chosenA > cliffStart;

      document.getElementById("mpIterReadout").textContent = `${mppiIter} / 6`;
      document.getElementById("mpChosenAct").textContent = (chosenA >= 0 ? "+" : "") + chosenA.toFixed(3);
      document.getElementById("mpEstVal").textContent = estV.toFixed(1);
      document.getElementById("mpTrueVal").textContent = trueV.toFixed(1);
      const biasEl = document.getElementById("mpOverBias");
      biasEl.textContent = (bias >= 0 ? "+" : "") + bias.toFixed(1);
      biasEl.style.color = bias > 8 ? "#dc2626" : (bias > 2 ? "#d97706" : "#2563eb");

      const badge = document.getElementById("mpSafetyBadge");
      if (fell) {
        badge.textContent = "Cliff Fall! (OOD Trap)";
        badge.style.color = "#dc2626";
      } else if (trueV >= 49.0) {
        badge.textContent = "Locked Safe Optimum";
        badge.style.color = "#16a34a";
      } else {
        badge.textContent = "Conservative Suboptimal";
        badge.style.color = "#d97706";
      }

      const { ctx, W, H } = setupHiDPICanvas(canvas, 1040, 400);
      ctx.fillStyle = "#0f172a";
      ctx.fillRect(0, 0, W, H);

      const px0 = 64, px1 = W - 28, py0 = 36, py1 = H - 46;
      const yMin = -18, yMax = 92;
      const xToPx = (a) => px0 + ((a + 1.0) / 2.0) * (px1 - px0);
      const yToPx = (v) => py0 + ((yMax - v) / (yMax - yMin)) * (py1 - py0);

      // Policy in-distribution band
      const xPiL = xToPx(piAction - 0.16), xPiR = xToPx(piAction + 0.16);
      ctx.fillStyle = "rgba(250, 204, 21, 0.12)";
      ctx.fillRect(xPiL, py0, xPiR - xPiL, py1 - py0);

      // Cliff danger zone (a > 0.42)
      const xCliff = xToPx(cliffStart);
      ctx.fillStyle = "rgba(239, 68, 68, 0.13)";
      ctx.fillRect(xCliff, py0, px1 - xCliff, py1 - py0);

      // Grid
      ctx.font = "11px 'JetBrains Mono', monospace";
      for (const yv of [0, 20, 40, 60, 80]) {
        const yy = yToPx(yv);
        ctx.strokeStyle = "#1e293b";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(px0, yy);
        ctx.lineTo(px1, yy);
        ctx.stroke();
        ctx.fillStyle = "#94a3b8";
        ctx.textAlign = "right";
        ctx.fillText(String(yv), px0 - 8, yy + 4);
      }
      for (const av of [-1.0, -0.5, 0.0, 0.5, 1.0]) {
        const xx = xToPx(av);
        ctx.fillStyle = "#94a3b8";
        ctx.textAlign = "center";
        ctx.fillText(av.toFixed(1), xx, py1 + 20);
      }

      // Labels for zones
      ctx.font = "bold 12px 'Inter', 'Segoe UI', sans-serif";
      ctx.fillStyle = "#fde047";
      ctx.textAlign = "center";
      ctx.fillText("Policy Support supp(π_θ)", (xPiL + xPiR) / 2, py0 + 18);
      ctx.fillStyle = "#fca5a5";
      ctx.fillText("Balance-Cliff Termination Zone (a > 0.42 → True Return Plunges)", (xCliff + px1) / 2, py0 + 18);

      // MPPI Gaussian proposal bell shaded at bottom
      ctx.fillStyle = fell ? "rgba(239, 68, 68, 0.24)" : "rgba(59, 130, 246, 0.25)";
      ctx.beginPath();
      ctx.moveTo(px0, py1);
      for (let i = 0; i < G; i++) {
        const dens = Math.exp(-0.5 * Math.pow((aGrid[i] - mppiMu) / Math.max(mppiStd, 0.04), 2));
        ctx.lineTo(xToPx(aGrid[i]), py1 - dens * 78);
      }
      ctx.lineTo(px1, py1);
      ctx.closePath();
      ctx.fill();

      // Individual K critic curves
      for (let k = 0; k < K; k++) {
        ctx.strokeStyle = "rgba(148, 163, 184, 0.30)";
        ctx.lineWidth = 1.1;
        ctx.beginPath();
        for (let i = 0; i < G; i++) {
          const xx = xToPx(aGrid[i]), yy = yToPx(heads[k][i]);
          if (i === 0) ctx.moveTo(xx, yy);
          else ctx.lineTo(xx, yy);
        }
        ctx.stroke();
      }

      // Ground-truth Q*(a)
      ctx.strokeStyle = "#f8fafc";
      ctx.lineWidth = 2.4;
      ctx.setLineDash([6, 4]);
      ctx.beginPath();
      for (let i = 0; i < G; i++) {
        const xx = xToPx(aGrid[i]), yy = yToPx(trueQ[i]);
        if (i === 0) ctx.moveTo(xx, yy);
        else ctx.lineTo(xx, yy);
      }
      ctx.stroke();
      ctx.setLineDash([]);

      // Aggregated Search Evaluation Curve
      ctx.strokeStyle = fell ? "#ef4444" : "#38bdf8";
      ctx.lineWidth = 3.2;
      ctx.beginPath();
      for (let i = 0; i < G; i++) {
        const xx = xToPx(aGrid[i]), yy = yToPx(aggCurve[i]);
        if (i === 0) ctx.moveTo(xx, yy);
        else ctx.lineTo(xx, yy);
      }
      ctx.stroke();

      // Candidate & Elite scatter points
      for (const c of lastCandidates) {
        ctx.fillStyle = "rgba(148, 163, 184, 0.45)";
        ctx.beginPath();
        ctx.arc(xToPx(c.a), yToPx(c.v), 2.5, 0, Math.PI * 2);
        ctx.fill();
      }
      for (const e of lastElites) {
        ctx.fillStyle = "#facc15";
        ctx.beginPath();
        ctx.arc(xToPx(e.a), yToPx(e.v), 4.0, 0, Math.PI * 2);
        ctx.fill();
      }

      // Vertical bias line at chosen MPPI mean action
      const cx = xToPx(chosenA);
      const cyEst = yToPx(estV);
      const cyTrue = yToPx(trueV);
      ctx.strokeStyle = fell ? "#f87171" : "#38bdf8";
      ctx.lineWidth = 2;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(cx, cyEst);
      ctx.lineTo(cx, cyTrue);
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.fillStyle = fell ? "#ef4444" : "#2563eb";
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(cx, cyEst, 6.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      ctx.fillStyle = "#22c55e";
      ctx.beginPath();
      ctx.arc(cx, cyTrue, 5.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      // Legend overlay
      ctx.textAlign = "left";
      ctx.font = "11.5px 'Inter', 'Segoe UI', sans-serif";
      ctx.fillStyle = "#f8fafc";
      ctx.fillText("── Dashed: True Return Q*(s,a)   ━━ Solid: Search Surface V̂(s,a)   ● Gold: MPPI Top-k Elites   ● Green: Selected Action True Q*", px0, H - 10);
    }

    buildCriticHeads();
    runFull6Iters();

    [elK, elAgg, elN, elNoise].forEach((el) => el.addEventListener("input", runFull6Iters));
    document.getElementById("mpStepBtn").addEventListener("click", () => {
      if (playTimer) { clearInterval(playTimer); playTimer = null; }
      stepMPPI();
    });
    document.getElementById("mpPlayBtn").addEventListener("click", () => {
      if (playTimer) { clearInterval(playTimer); playTimer = null; }
      mppiIter = 0; mppiMu = 0.0; mppiStd = 0.82;
      stepMPPI();
      playTimer = setInterval(() => {
        if (mppiIter >= 6) {
          clearInterval(playTimer);
          playTimer = null;
        } else {
          stepMPPI();
        }
      }, 460);
    });
    document.getElementById("mpReseedBtn").addEventListener("click", () => {
      criticSeed += 17;
      buildCriticHeads();
      runFull6Iters();
    });

    document.getElementById("mpPresetNaive").addEventListener("click", () => {
      elK.value = 2; elAgg.value = "min"; elN.value = 512; elNoise.value = 1.35; runFull6Iters();
    });
    document.getElementById("mpPresetTdmpc2").addEventListener("click", () => {
      elK.value = 5; elAgg.value = "mean"; elN.value = 512; elNoise.value = 1.35; runFull6Iters();
    });
    document.getElementById("mpPresetMrsq").addEventListener("click", () => {
      elK.value = 10; elAgg.value = "min"; elN.value = 512; elNoise.value = 1.35; runFull6Iters();
    });
  }

  // =========================================================================
  // LAB 3: Official 61-Task x 10-Seed Explorer & Tables
  // =========================================================================
  function initBenchmarkExplorer() {
    if (!DATA) return;
    const domSel = document.getElementById("bmDomainSelect");
    const taskSel = document.getElementById("bmTaskSelect");
    const curveCanvas = document.getElementById("bmCurveCanvas");
    if (!domSel || !taskSel || !curveCanvas) return;

    const official = DATA.official_analysis;

    function populateTasks() {
      const domKey = domSel.value;
      const curves = official[domKey] || {};
      const names = Object.keys(curves);
      taskSel.innerHTML = "";
      names.forEach((nm) => {
        const opt = document.createElement("option");
        opt.value = nm;
        opt.textContent = `${nm}  (Final: ${curves[nm].final_mean})`;
        taskSel.appendChild(opt);
      });
      drawTaskCurve();
    }

    function drawTaskCurve() {
      const domKey = domSel.value;
      const taskName = taskSel.value;
      const entry = (official[domKey] || {})[taskName];
      if (!entry) return;

      document.getElementById("bmStatSeeds").textContent = `${entry.num_seeds} Seeds × 1M Steps`;
      document.getElementById("bmStatFinal").textContent = `${entry.final_mean} ± ${entry.final_std}`;
      document.getElementById("bmStatRange").textContent = `[${entry.final_min_seed}, ${entry.final_max_seed}]`;

      const { ctx, W, H } = setupHiDPICanvas(curveCanvas, 980, 330);
      ctx.fillStyle = "#0f172a";
      ctx.fillRect(0, 0, W, H);

      const steps = entry.steps_k;
      const mean = entry.mean;
      const ci = entry.ci95;
      let yMin = Infinity, yMax = -Infinity;
      for (let i = 0; i < mean.length; i++) {
        yMin = Math.min(yMin, mean[i] - ci[i]);
        yMax = Math.max(yMax, mean[i] + ci[i]);
      }
      // Check Gym per-task baselines if available
      const shortGym = taskName.replace("Gym-", "");
      const gymTbl = official.aggregate_benchmarks.gym_tasks;
      const gIdx = gymTbl.tasks.indexOf(shortGym);
      if (domKey === "gym_curves" && gIdx >= 0) {
        ["MR.Q", "MR.Q+MPC", "TD-MPC2", "SimbaV2"].forEach((alg) => {
          yMin = Math.min(yMin, gymTbl[alg][gIdx]);
          yMax = Math.max(yMax, gymTbl[alg][gIdx]);
        });
      }
      const pad = Math.max((yMax - yMin) * 0.12, 10);
      yMin = Math.min(0, yMin - pad * 0.3);
      yMax = yMax + pad;

      const px0 = 74, px1 = W - 34, py0 = 36, py1 = H - 44;
      const xMax = steps[steps.length - 1] || 1000;
      const xToPx = (s) => px0 + (s / xMax) * (px1 - px0);
      const yToPx = (v) => py0 + ((yMax - v) / (yMax - yMin)) * (py1 - py0);

      // Grid
      ctx.font = "11px 'JetBrains Mono', monospace";
      for (let g = 0; g <= 4; g++) {
        const yv = yMin + (g / 4) * (yMax - yMin);
        const yy = yToPx(yv);
        ctx.strokeStyle = "#1e293b";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(px0, yy);
        ctx.lineTo(px1, yy);
        ctx.stroke();
        ctx.fillStyle = "#94a3b8";
        ctx.textAlign = "right";
        ctx.fillText(yv.toFixed(0), px0 - 8, yy + 4);
      }
      for (let xk = 0; xk <= 1000; xk += 200) {
        const xx = xToPx(xk);
        ctx.fillStyle = "#94a3b8";
        ctx.textAlign = "center";
        ctx.fillText(`${xk}k`, xx, py1 + 20);
      }

      // Optional Gym baseline reference lines
      if (domKey === "gym_curves" && gIdx >= 0) {
        const refs = [
          { nm: "MR.Q (No Search)", val: gymTbl["MR.Q"][gIdx], col: "#f59e0b" },
          { nm: "MR.Q+MPC (Naive)", val: gymTbl["MR.Q+MPC"][gIdx], col: "#ef4444" },
          { nm: "TD-MPC2", val: gymTbl["TD-MPC2"][gIdx], col: "#a855f7" },
          { nm: "SimbaV2", val: gymTbl["SimbaV2"][gIdx], col: "#06b6d4" },
        ];
        refs.forEach((rf, rIdx) => {
          const yy = yToPx(rf.val);
          ctx.strokeStyle = rf.col;
          ctx.lineWidth = 1.5;
          ctx.setLineDash([5, 4]);
          ctx.beginPath();
          ctx.moveTo(px0, yy);
          ctx.lineTo(px1, yy);
          ctx.stroke();
          ctx.setLineDash([]);
          ctx.fillStyle = rf.col;
          ctx.textAlign = "right";
          ctx.font = "bold 11px 'Inter', 'Segoe UI', sans-serif";
          ctx.fillText(`${rf.nm}: ${rf.val}`, px1 - 8 - (rIdx % 2) * 195, yy - 5);
        });
      }

      // 95% CI ribbon
      ctx.fillStyle = "rgba(56, 189, 248, 0.22)";
      ctx.beginPath();
      for (let i = 0; i < steps.length; i++) {
        const xx = xToPx(steps[i]), yy = yToPx(mean[i] + ci[i]);
        if (i === 0) ctx.moveTo(xx, yy);
        else ctx.lineTo(xx, yy);
      }
      for (let i = steps.length - 1; i >= 0; i--) {
        ctx.lineTo(xToPx(steps[i]), yToPx(mean[i] - ci[i]));
      }
      ctx.closePath();
      ctx.fill();

      // Mean curve
      ctx.strokeStyle = "#38bdf8";
      ctx.lineWidth = 2.8;
      ctx.beginPath();
      for (let i = 0; i < steps.length; i++) {
        const xx = xToPx(steps[i]), yy = yToPx(mean[i]);
        if (i === 0) ctx.moveTo(xx, yy);
        else ctx.lineTo(xx, yy);
      }
      ctx.stroke();

      ctx.textAlign = "left";
      ctx.fillStyle = "#f8fafc";
      ctx.font = "bold 13px 'Inter', 'Segoe UI', sans-serif";
      ctx.fillText(`Official 10-Seed Learning Curve: ${taskName} (MRS.Q Mean ± 95% CI)`, px0, 22);
    }

    domSel.addEventListener("change", populateTasks);
    taskSel.addEventListener("change", drawTaskCurve);
    populateTasks();

    // Populate Aggregate Table & Ablation Table
    const aggBody = document.getElementById("aggBenchmarkTableBody");
    if (aggBody) {
      const algs = official.aggregate_benchmarks.algorithms;
      const bestPerCol = [0, 1, 2, 3].map((c) => Math.max(...algs.map((a) => a.scores[c])));
      aggBody.innerHTML = algs.map((a) => {
        const isOurs = a.name.includes("MRS.Q");
        const cells = a.scores.map((sc, c) => {
          const ci = a.ci[c];
          const valStr = sc === bestPerCol[c] ? `<span class="badge-best">${sc.toFixed(2)}</span>` : sc.toFixed(2);
          return `<td>${valStr} <span style="color:#64748b;font-size:0.78rem;">[${ci[0].toFixed(2)}, ${ci[1].toFixed(2)}]</span></td>`;
        }).join("");
        return `<tr class="${isOurs ? "highlight-row" : ""}">
          <td><strong>${a.name}</strong></td>
          <td>${a.mpc ? '<span class="badge-pos">✓ Yes</span>' : '<span style="color:#64748b;">× No</span>'}</td>
          ${cells}
        </tr>`;
      }).join("");
    }

    const ablBody = document.getElementById("ablationTableBody");
    if (ablBody) {
      ablBody.innerHTML = official.aggregate_benchmarks.ablations_delta.map((row) => {
        const cells = row.deltas.map((d) => {
          const cls = d <= -0.15 ? "badge-neg" : (d > 0.01 ? "badge-pos" : "");
          const str = (d >= 0 ? "+" : "") + d.toFixed(2);
          return `<td>${cls ? `<span class="${cls}">${str}</span>` : str}</td>`;
        }).join("");
        return `<tr><td><strong>${row.variant}</strong></td>${cells}</tr>`;
      }).join("");
    }
  }

  // Lightbox & BibTeX Copy
  function initUIHelpers() {
    const lb = document.getElementById("lightbox");
    const lbImg = document.getElementById("lightboxImg");
    if (lb && lbImg) {
      document.querySelectorAll(".zoomable").forEach((img) => {
        img.addEventListener("click", () => {
          lbImg.src = img.src;
          lb.classList.add("open");
        });
      });
      lb.addEventListener("click", () => lb.classList.remove("open"));
    }

    const copyBtn = document.getElementById("copyBibBtn");
    if (copyBtn) {
      copyBtn.addEventListener("click", () => {
        const bib = document.getElementById("bibtexText").textContent;
        navigator.clipboard.writeText(bib).then(() => {
          const old = copyBtn.textContent;
          copyBtn.textContent = "✓ Copied BibTeX";
          setTimeout(() => { copyBtn.textContent = old; }, 2000);
        });
      });
    }
  }

  window.addEventListener("DOMContentLoaded", () => {
    initNChainLab();
    initMPPILab();
    initBenchmarkExplorer();
    initUIHelpers();
    window.addEventListener("resize", () => {
      // Redraw responsive canvases cleanly
      const ev = new Event("input");
      const nc = document.getElementById("ncHorizon");
      const mp = document.getElementById("mpK");
      if (nc) nc.dispatchEvent(ev);
      if (mp) mp.dispatchEvent(ev);
    });
  });
})();
