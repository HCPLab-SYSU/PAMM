"use strict";

document.documentElement.classList.add("js");
const one = (selector, scope = document) => scope.querySelector(selector);
const all = (selector, scope = document) => Array.from(scope.querySelectorAll(selector));

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

/* ==========================================================================
   1. Adaptive Glass Pill Navigation & Active Section Tracking
   ========================================================================== */
const topbar = one(".topbar");
const menuBtn = one(".menu-button");
const siteNav = one("#site-nav");
const navLinks = all("a", siteNav);
const bands = all("[data-band]");

menuBtn.hidden = false;
function setMenu(open) {
  menuBtn.setAttribute("aria-expanded", String(open));
  menuBtn.setAttribute("aria-label", open ? "Close navigation" : "Open navigation");
  siteNav.classList.toggle("open", open);
}
menuBtn.addEventListener("click", () => setMenu(menuBtn.getAttribute("aria-expanded") === "false"));
siteNav.addEventListener("click", () => setMenu(false));
document.addEventListener("keydown", e => {
  if (e.key === "Escape" && siteNav.classList.contains("open")) {
    setMenu(false);
    menuBtn.focus();
  }
});

function updateNavState() {
  const probeY = 48;
  let theme = "dark";
  for (const band of bands) {
    const rect = band.getBoundingClientRect();
    if (rect.top <= probeY && rect.bottom > probeY) {
      theme = band.dataset.band;
      break;
    }
  }
  topbar.dataset.theme = theme;

  const threshold = 110;
  let current = null;
  for (const link of navLinks) {
    if (!link.hash) continue;
    const target = one(link.hash);
    if (target && target.getBoundingClientRect().top <= threshold) current = link;
  }
  for (const link of navLinks) {
    if (link === current) link.setAttribute("aria-current", "location");
    else link.removeAttribute("aria-current");
  }
}

let navTick = false;
function onScroll() {
  if (navTick) return;
  navTick = true;
  requestAnimationFrame(() => {
    updateNavState();
    navTick = false;
  });
}
window.addEventListener("scroll", onScroll, { passive: true });
window.addEventListener("resize", onScroll);
updateNavState();

/* ==========================================================================
   2. Scroll Reveal Observer
   ========================================================================== */
const reveals = all(".reveal");
if ("IntersectionObserver" in window && !matchMedia("(prefers-reduced-motion: reduce)").matches) {
  const revealObserver = new IntersectionObserver(entries => {
    for (const entry of entries) {
      if (entry.isIntersecting) {
        entry.target.classList.add("in-view");
        revealObserver.unobserve(entry.target);
      }
    }
  }, { rootMargin: "0px 0px -60px 0px", threshold: 0.06 });
  for (const node of reveals) revealObserver.observe(node);
} else {
  for (const node of reveals) node.classList.add("in-view");
}

/* ==========================================================================
   3. Hero Background Video Control
   ========================================================================== */
const heroVideo = one("#hero-motion");
const motionToggle = one("#motion-toggle");
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
let motionAllowed = !reducedMotion.matches && !navigator.connection?.saveData;
let heroVisible = true;

function syncHeroMotion() {
  if (motionAllowed && heroVisible && !document.hidden) {
    if (!heroVideo.hasAttribute("src")) heroVideo.src = "assets/media/hero.mp4";
    heroVideo.play().catch(() => {});
  } else {
    heroVideo.pause();
  }
}

function updateMotionButton() {
  const playing = !heroVideo.paused;
  motionToggle.setAttribute("aria-label", playing ? "Pause background video" : "Play background video");
  one("use", motionToggle).setAttribute("href", playing ? "#i-pause" : "#i-play");
}

motionToggle.hidden = false;
motionToggle.addEventListener("click", () => {
  motionAllowed = heroVideo.paused;
  syncHeroMotion();
});
heroVideo.addEventListener("play", updateMotionButton);
heroVideo.addEventListener("pause", updateMotionButton);
reducedMotion.addEventListener("change", e => { motionAllowed = !e.matches; syncHeroMotion(); });
document.addEventListener("visibilitychange", syncHeroMotion);
new IntersectionObserver(([entry]) => {
  heroVisible = entry.isIntersecting;
  syncHeroMotion();
}).observe(heroVideo);

/* ==========================================================================
   4. Video controls for the film, benchmark demo and episodes
   ========================================================================== */
function formatTime(sec) {
  if (!Number.isFinite(sec) || sec < 0) return "0:00";
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return m + ":" + String(s).padStart(2, "0");
}

const allPlayers = [];
function initCustomPlayer(shell) {
  const video = one("video", shell);
  const viewport = one(".media-viewport", shell);
  const controls = one(".media-controls", shell);
  const playBtn = one('[data-action="play"]', controls);
  const muteBtn = one('[data-action="mute"]', controls);
  const fsBtn = one('[data-action="fullscreen"]', controls);
  const timeEl = one("[data-time]", controls);
  const scrub = one(".ctrl-scrub", controls);

  controls.hidden = false;
  one(".big-play", shell).hidden = false;
  video.controls = false;
  allPlayers.push(video);

  let seeking = false;

  function syncUI() {
    const playing = !video.paused && !video.ended;
    shell.classList.toggle("is-playing", playing);
    one("use", playBtn).setAttribute("href", playing ? "#i-pause" : "#i-play");
    if (muteBtn) one("use", muteBtn).setAttribute("href", video.muted || video.volume === 0 ? "#i-mute" : "#i-volume");
    const dur = Number.isFinite(video.duration) ? video.duration : 0;
    const cur = video.currentTime || 0;
    if (timeEl) timeEl.textContent = formatTime(cur) + " / " + formatTime(dur);
    if (!seeking) {
      const pct = dur > 0 ? (cur / dur) * 100 : 0;
      scrub.value = String(Math.round(pct * 10));
      scrub.style.setProperty("--pct", pct.toFixed(2) + "%");
    }
  }

  function togglePlay() {
    if (video.paused || video.ended) {
      for (const other of allPlayers) {
        if (other !== video) other.pause();
      }
      video.play().catch(() => {});
    } else {
      video.pause();
    }
  }

  viewport.addEventListener("click", togglePlay);
  playBtn.addEventListener("click", togglePlay);
  muteBtn?.addEventListener("click", () => { video.muted = !video.muted; syncUI(); });
  fsBtn.addEventListener("click", () => {
    if (document.fullscreenElement) document.exitFullscreen().catch(() => {});
    else if (shell.requestFullscreen) shell.requestFullscreen().catch(() => {});
    else if (video.webkitEnterFullscreen) video.webkitEnterFullscreen();
    else video.requestFullscreen?.().catch(() => {});
  });

  scrub.addEventListener("input", () => {
    seeking = true;
    const pct = Number(scrub.value) / 10;
    scrub.style.setProperty("--pct", pct.toFixed(2) + "%");
    if (Number.isFinite(video.duration)) {
      video.currentTime = (pct / 100) * video.duration;
      if (timeEl) timeEl.textContent = formatTime(video.currentTime) + " / " + formatTime(video.duration);
    }
  });
  scrub.addEventListener("change", () => { seeking = false; });

  for (const evt of ["play", "pause", "ended", "timeupdate", "loadedmetadata", "volumechange"]) {
    video.addEventListener(evt, syncUI);
  }
  syncUI();
  return { video, syncUI };
}

const filmPlayer = initCustomPlayer(one('[data-player="film"]'));
initCustomPlayer(one('[data-player="phyagentos"]'));
const episodePlayer = initCustomPlayer(one('[data-player="episode"]'));

one("#watch-film").addEventListener("click", () => {
  setTimeout(() => { filmPlayer.video.play().catch(() => {}); }, 250);
});

/* ==========================================================================
   5. Benchmark Figure Tabs & Method Walkthrough Tabs
   ========================================================================== */
const figureButtons = all("[data-panel]");
function showFigure(selected) {
  for (const btn of figureButtons) {
    const active = btn === selected;
    btn.setAttribute("aria-pressed", String(active));
    btn.setAttribute("aria-controls", btn.dataset.panel);
    document.getElementById(btn.dataset.panel).hidden = !active;
  }
}
for (const btn of figureButtons) btn.addEventListener("click", () => showFigure(btn));
showFigure(figureButtons[0]);

const methodTabs = all("[data-mtab]");
function showMethodTab(selected) {
  for (const btn of methodTabs) {
    const active = btn === selected;
    btn.setAttribute("aria-selected", String(active));
    document.getElementById("mpanel-" + btn.dataset.mtab).hidden = !active;
  }
}
for (const btn of methodTabs) btn.addEventListener("click", () => showMethodTab(btn));
showMethodTab(methodTabs[0]);

/* ==========================================================================
   6. Evaluation Data (Exact Values from Paper Table 1 & Table 8)
   ========================================================================== */
const PREFS = [
  { key: "F", label: "Functional", dot: "functional" },
  { key: "C", label: "Categorical", dot: "categorical" },
  { key: "G", label: "Greedy", dot: "greedy" },
  { key: "S", label: "Safety", dot: "safety" }
];

// Each row: { name, highlight?, F:{SR,SPL,ISR,CSR,PC,PS}, C:{...}, G:{...}, S:{...} }
const BENCHMARK_STUDIES = {
  rl: {
    kicker: "Table 1(b) · RoboCasa Simulation",
    title: "Preference adaptation via RL",
    source: "Inspect Table 1(b) in paper",
    tableCaption: "Table 1(b): RL adaptation from mixed-preference checkpoints (/M) using Flow-SDE PPO (π0.5/RL) and residual PPO (SmolVLA/RL). All metrics in % (↑).",
    page: 7,
    chartSeries: ["π0.5/RL", "π0.5/M", "SmolVLA/RL", "GR00T N1.5/M"],
    notes: {
      ISR: "Starting from a mixed-preference checkpoint, Flow-SDE PPO lifts π0.5’s independent subgoal success to 48.33%–56.50% across all four preferences.",
      CSR: "Prerequisite-weighted success (CSR) rises dramatically under Safety (13.45% → 51.42%) and Greedy (15.00% → 32.24%) after process-reward RL.",
      PC: "Process compliance jumps +67.42 pts under Safety (8.62% → 76.04%) and +14.62 pts under Functional. Greedy PC reveals a ranking inversion with SmolVLA/RL.",
      PS: "Terminal preference satisfaction reaches 81.67% under Safety and 51.41% under Categorical—confirming process rewards scaffold long-horizon exploration.",
      SR: "Full-task completion climbs from 0%–1.87% (/M) to 5.88%–11.11% (/RL) across all four preferences."
    },
    rows: [
      { name: "π0.5/M", F: { SR: 1.87, SPL: 0.54, ISR: 26.81, CSR: 23.22, PC: 23.68, PS: 25.44 }, C: { SR: 0.00, SPL: 0.00, ISR: 24.49, CSR: 14.50, PC: 35.22, PS: 36.93 }, G: { SR: 0.00, SPL: 0.00, ISR: 25.00, CSR: 15.00, PC: 4.78, PS: 6.88 }, S: { SR: 0.00, SPL: 0.00, ISR: 19.44, CSR: 13.45, PC: 8.62, PS: 9.13 } },
      { name: "SmolVLA/M", F: { SR: 0.00, SPL: 0.00, ISR: 5.67, CSR: 4.34, PC: 8.22, PS: 10.27 }, C: { SR: 0.00, SPL: 0.00, ISR: 4.97, CSR: 3.16, PC: 13.33, PS: 14.53 }, G: { SR: 0.00, SPL: 0.00, ISR: 5.59, CSR: 2.28, PC: 14.12, PS: 16.22 }, S: { SR: 0.00, SPL: 0.00, ISR: 5.18, CSR: 3.20, PC: 9.27, PS: 12.11 } },
      { name: "GR00T N1.5/M", F: { SR: 0.00, SPL: 0.00, ISR: 15.30, CSR: 13.42, PC: 26.24, PS: 26.37 }, C: { SR: 0.00, SPL: 0.00, ISR: 8.33, CSR: 7.82, PC: 20.09, PS: 21.58 }, G: { SR: 0.00, SPL: 0.00, ISR: 6.71, CSR: 4.43, PC: 9.53, PS: 13.57 }, S: { SR: 0.00, SPL: 0.00, ISR: 9.12, CSR: 8.62, PC: 6.89, PS: 7.32 } },
      { name: "π0.5/RL", highlight: true, F: { SR: 11.11, SPL: 2.34, ISR: 52.04, CSR: 34.32, PC: 38.30, PS: 43.52 }, C: { SR: 5.88, SPL: 3.22, ISR: 52.35, CSR: 30.53, PC: 42.91, PS: 51.41 }, G: { SR: 10.00, SPL: 1.98, ISR: 48.33, CSR: 32.24, PC: 4.41, PS: 7.11 }, S: { SR: 10.00, SPL: 4.11, ISR: 56.50, CSR: 51.42, PC: 76.04, PS: 81.67 } },
      { name: "SmolVLA/RL", F: { SR: 0.00, SPL: 0.00, ISR: 7.62, CSR: 6.28, PC: 12.32, PS: 15.13 }, C: { SR: 0.00, SPL: 0.00, ISR: 5.42, CSR: 4.63, PC: 16.26, PS: 18.41 }, G: { SR: 0.00, SPL: 0.00, ISR: 7.29, CSR: 6.96, PC: 18.88, PS: 19.25 }, S: { SR: 0.00, SPL: 0.00, ISR: 8.26, CSR: 6.48, PC: 14.38, PS: 16.77 } }
    ]
  },
  imitation: {
    kicker: "Table 1(a) · RoboCasa Simulation",
    title: "Imitation learning from demonstrations",
    source: "Inspect Table 1(a) in paper",
    tableCaption: "Table 1(a): Five pretrained action models fine-tuned per preference on RoboCasa demonstrations (234 test tasks). All metrics in % (↑).",
    page: 7,
    chartSeries: ["π0.5", "GR00T N1.5", "SmolVLA", "Light-WAM"],
    notes: {
      ISR: "π0.5 leads partial object completion across all four preferences (26.71%–42.09% ISR), while GR00T N1.5 and SmolVLA make partial progress.",
      CSR: "The gap between ISR and CSR (e.g., 29.53% vs. 18.60% on Functional) shows objects often reach homes without satisfying staging prerequisites.",
      PC: "Under Safety, both π0.5 (66.47%) and GR00T N1.5 (62.45%) achieve strong process compliance; GR00T N1.5 leads Greedy PC at 41.67%.",
      PS: "Safety reaches the highest terminal preference satisfaction across all backbones (up to 75.49% for π0.5).",
      SR: "Only π0.5 achieves nonzero full-task completion across all four preferences (1.87%–8.27% SR), underscoring the difficulty of 5,000-step mobile manipulation."
    },
    rows: [
      { name: "π0.5", highlight: true, F: { SR: 1.87, SPL: 0.67, ISR: 29.53, CSR: 18.60, PC: 34.44, PS: 36.59 }, C: { SR: 3.31, SPL: 1.59, ISR: 26.71, CSR: 15.80, PC: 30.93, PS: 37.06 }, G: { SR: 7.69, SPL: 3.86, ISR: 42.09, CSR: 13.94, PC: 12.51, PS: 15.12 }, S: { SR: 8.27, SPL: 4.71, ISR: 35.66, CSR: 30.67, PC: 66.47, PS: 75.49 } },
      { name: "SmolVLA", F: { SR: 0.00, SPL: 0.00, ISR: 4.02, CSR: 2.08, PC: 27.67, PS: 30.23 }, C: { SR: 0.00, SPL: 0.00, ISR: 4.66, CSR: 2.50, PC: 19.60, PS: 20.67 }, G: { SR: 0.00, SPL: 0.00, ISR: 7.29, CSR: 3.68, PC: 3.15, PS: 3.99 }, S: { SR: 0.00, SPL: 0.00, ISR: 11.02, CSR: 10.37, PC: 49.54, PS: 56.84 } },
      { name: "GR00T N1.5", F: { SR: 0.00, SPL: 0.00, ISR: 11.90, CSR: 6.63, PC: 29.12, PS: 30.20 }, C: { SR: 0.00, SPL: 0.00, ISR: 6.43, CSR: 3.69, PC: 23.70, PS: 25.63 }, G: { SR: 0.00, SPL: 0.00, ISR: 8.32, CSR: 7.84, PC: 41.67, PS: 43.05 }, S: { SR: 0.00, SPL: 0.00, ISR: 16.00, CSR: 14.58, PC: 62.45, PS: 66.31 } },
      { name: "GR00T N1.7", F: { SR: 0.00, SPL: 0.00, ISR: 0.00, CSR: 0.00, PC: 27.45, PS: 29.35 }, C: { SR: 0.00, SPL: 0.00, ISR: 0.00, CSR: 0.00, PC: 17.68, PS: 17.82 }, G: { SR: 0.00, SPL: 0.00, ISR: 0.00, CSR: 0.00, PC: 3.76, PS: 5.32 }, S: { SR: 0.00, SPL: 0.00, ISR: 0.00, CSR: 0.00, PC: 52.67, PS: 55.21 } },
      { name: "Light-WAM", F: { SR: 0.00, SPL: 0.00, ISR: 0.65, CSR: 0.33, PC: 26.19, PS: 27.26 }, C: { SR: 0.00, SPL: 0.00, ISR: 0.74, CSR: 0.43, PC: 22.15, PS: 23.85 }, G: { SR: 0.00, SPL: 0.00, ISR: 0.62, CSR: 0.61, PC: 17.60, PS: 18.10 }, S: { SR: 0.00, SPL: 0.00, ISR: 0.77, CSR: 0.89, PC: 46.12, PS: 49.21 } }
    ]
  },
  language: {
    kicker: "Table 1(c) · RoboCasa Simulation",
    title: "Harness-based language-guided control",
    source: "Inspect Table 1(c) in paper",
    tableCaption: "Table 1(c): Zero-shot natural-language preference steering on Mix checkpoints with optional GPT-6 Astra / Claude Opus 5.5 action review vs. PyRUA-Lean/Astra code-as-policy.",
    page: 7,
    chartSeries: ["PyRUA-Lean/Astra", "π0.5/Astra", "π0.5/Opus", "π0.5"],
    notes: {
      ISR: "Replacing learned VLA execution with code-as-policy in PyRUA-Lean/Astra reaches 43.43% Functional and 46.52% Categorical ISR from text prompts alone.",
      CSR: "VLM-assisted control lifts π0.5 Functional CSR from 11.15% to 18.79% (/Astra), while PyRUA-Lean/Astra reaches 32.23%–37.67%.",
      PC: "PyRUA-Lean/Astra achieves 45.69% Functional, 52.65% Categorical, and 35.69% Safety PC—proving low-level VLA motor controllability is the primary zero-shot bottleneck.",
      PS: "PyRUA-Lean/Astra attains 70.83%–82.07% terminal satisfaction across Functional, Categorical, and Safety under identical text prompts.",
      SR: "π0.5 harness records 5.56% Functional SR across all three variants; PyRUA-Lean/Astra achieves 9.09% Categorical SR."
    },
    rows: [
      { name: "π0.5", F: { SR: 5.56, SPL: 4.07, ISR: 22.04, CSR: 11.15, PC: 2.71, PS: 25.00 }, C: { SR: 0.00, SPL: 0.00, ISR: 17.27, CSR: 6.47, PC: 6.05, PS: 36.03 }, G: { SR: 0.00, SPL: 0.00, ISR: 0.00, CSR: 0.00, PC: 0.00, PS: 0.00 }, S: { SR: 0.00, SPL: 0.00, ISR: 0.00, CSR: 0.00, PC: 2.43, PS: 36.67 } },
      { name: "SmolVLA", F: { SR: 0.00, SPL: 0.00, ISR: 0.00, CSR: 0.00, PC: 2.58, PS: 25.00 }, C: { SR: 0.00, SPL: 0.00, ISR: 2.27, CSR: 0.57, PC: 3.23, PS: 31.93 }, G: { SR: 0.00, SPL: 0.00, ISR: 0.00, CSR: 0.00, PC: 0.00, PS: 0.00 }, S: { SR: 0.00, SPL: 0.00, ISR: 0.00, CSR: 0.00, PC: 7.97, PS: 36.67 } },
      { name: "GR00T N1.5", F: { SR: 0.00, SPL: 0.00, ISR: 2.78, CSR: 0.69, PC: 3.87, PS: 25.00 }, C: { SR: 0.00, SPL: 0.00, ISR: 8.49, CSR: 8.49, PC: 5.49, PS: 36.40 }, G: { SR: 0.00, SPL: 0.00, ISR: 3.33, CSR: 0.67, PC: 0.27, PS: 2.08 }, S: { SR: 0.00, SPL: 0.00, ISR: 0.00, CSR: 0.00, PC: 6.34, PS: 36.67 } },
      { name: "π0.5/Astra", F: { SR: 5.56, SPL: 4.15, ISR: 26.67, CSR: 18.79, PC: 7.87, PS: 29.44 }, C: { SR: 0.00, SPL: 0.00, ISR: 2.08, CSR: 0.35, PC: 5.57, PS: 42.08 }, G: { SR: 0.00, SPL: 0.00, ISR: 5.56, CSR: 5.56, PC: 0.41, PS: 4.45 }, S: { SR: 0.00, SPL: 0.00, ISR: 0.00, CSR: 0.00, PC: 2.81, PS: 33.33 } },
      { name: "SmolVLA/Astra", F: { SR: 0.00, SPL: 0.00, ISR: 0.00, CSR: 0.00, PC: 2.17, PS: 24.44 }, C: { SR: 0.00, SPL: 0.00, ISR: 0.00, CSR: 0.00, PC: 4.20, PS: 41.42 }, G: { SR: 0.00, SPL: 0.00, ISR: 0.00, CSR: 0.00, PC: 0.00, PS: 0.00 }, S: { SR: 0.00, SPL: 0.00, ISR: 0.00, CSR: 0.00, PC: 6.52, PS: 41.67 } },
      { name: "π0.5/Opus", F: { SR: 5.56, SPL: 3.46, ISR: 27.78, CSR: 17.05, PC: 6.13, PS: 30.09 }, C: { SR: 0.00, SPL: 0.00, ISR: 1.52, CSR: 0.25, PC: 3.73, PS: 32.49 }, G: { SR: 0.00, SPL: 0.00, ISR: 2.78, CSR: 2.78, PC: 0.20, PS: 2.23 }, S: { SR: 0.00, SPL: 0.00, ISR: 0.00, CSR: 0.00, PC: 2.66, PS: 36.67 } },
      { name: "SmolVLA/Opus", F: { SR: 0.00, SPL: 0.00, ISR: 0.00, CSR: 0.00, PC: 2.39, PS: 25.00 }, C: { SR: 0.00, SPL: 0.00, ISR: 0.00, CSR: 0.00, PC: 3.17, PS: 31.87 }, G: { SR: 0.00, SPL: 0.00, ISR: 3.33, CSR: 0.67, PC: 0.16, PS: 2.30 }, S: { SR: 0.00, SPL: 0.00, ISR: 0.00, CSR: 0.00, PC: 3.04, PS: 36.67 } },
      { name: "PyRUA-Lean/Astra", highlight: true, F: { SR: 0.00, SPL: 0.00, ISR: 43.43, CSR: 32.23, PC: 45.69, PS: 70.83 }, C: { SR: 9.09, SPL: 4.59, ISR: 46.52, CSR: 37.67, PC: 52.65, PS: 82.07 }, G: { SR: 0.00, SPL: 0.00, ISR: 18.61, CSR: 5.81, PC: 1.05, PS: 6.70 }, S: { SR: 0.00, SPL: 0.00, ISR: 24.67, CSR: 18.69, PC: 35.69, PS: 71.27 } }
    ]
  },
  real: {
    kicker: "Table 8 · Unitree G1D Hardware (80 Trials)",
    title: "Real-world direct vs. harness control",
    source: "Inspect Table 8 in paper",
    tableCaption: "Table 8: Unitree G1D hardware evaluation across 5 physical layouts and 4 preferences (80 trials total). SR, ISR, CSR, PC, PS in % (↑); Collision in events/trial (↓).",
    page: 21,
    isReal: true,
    chartSeries: ["Direct π0.5", "π0.5 + Harness"],
    notes: {
      ISR: "Direct π0.5 completes the highest share of subgoals under Greedy (25.50%) and Categorical (15.50%), while lightweight deformable bottles make physical Safety hardest.",
      CSR: "Under Categorical, CSR (5.35%) trails ISR (15.50%) because direct policies frequently stow items without prerequisite same-category staging.",
      PC: "Direct π0.5 records higher process compliance across all four preferences because planner review pauses consume limited hardware thermal runtime.",
      PS: "Harness guidance lifts Categorical terminal satisfaction from 25.00% to 35.00% by explicitly staging same-category objects before stowing.",
      SR: "Full-task completion is 0% across all 80 physical trials, underscoring the extreme difficulty of long-horizon real-world mobile manipulation."
    },
    rows: [
      { name: "Direct π0.5", highlight: true, F: { SR: 0.00, ISR: 6.50, CSR: 1.43, PC: 16.59, PS: 45.00, Col: 1.00 }, C: { SR: 0.00, ISR: 15.50, CSR: 5.35, PC: 9.47, PS: 25.00, Col: 0.30 }, G: { SR: 0.00, ISR: 25.50, CSR: 25.50, PC: 10.06, PS: 24.50, Col: 0.90 }, S: { SR: 0.00, ISR: 4.50, CSR: 4.50, PC: 21.54, PS: 57.50, Col: 0.10 } },
      { name: "π0.5 + Harness", F: { SR: 0.00, ISR: 2.50, CSR: 0.63, PC: 10.67, PS: 45.00, Col: 0.60 }, C: { SR: 0.00, ISR: 6.50, CSR: 1.43, PC: 7.83, PS: 35.00, Col: 0.50 }, G: { SR: 0.00, ISR: 8.50, CSR: 8.50, PC: 3.31, PS: 8.50, Col: 0.20 }, S: { SR: 0.00, ISR: 0.00, CSR: 0.00, PC: 12.15, PS: 50.00, Col: 0.10 } }
    ]
  }
};

let activeStudy = "rl";
let activeView = "chart";
const studyButtons = all("[data-study]");
const viewButtons = all("[data-view]");
const metricSelect = one("#metric");

function renderResults() {
  const data = BENCHMARK_STUDIES[activeStudy];
  const metricKey = metricSelect.value;

  for (const btn of studyButtons) btn.setAttribute("aria-pressed", String(btn.dataset.study === activeStudy));
  for (const btn of viewButtons) btn.setAttribute("aria-pressed", String(btn.dataset.view === activeView));

  one("#metric-picker").hidden = activeView === "table";
  one("#chart-view").hidden = activeView === "table";
  one("#table-view").hidden = activeView === "chart";

  const pdfHref = "https://arxiv.org/pdf/2612.02116#page=" + data.page;

  if (activeView === "chart") {
    one("#chart-kicker").textContent = data.kicker;
    one("#chart-title").textContent = data.title;
    one("#chart-note").textContent = data.notes[metricKey];
    const srcLink = one("#chart-source");
    srcLink.firstChild.textContent = data.source + " ";
    srcLink.href = pdfHref;

    const selectedRows = data.chartSeries.map(name => data.rows.find(r => r.name === name)).filter(Boolean);

    const legendNodes = selectedRows.map((row, idx) => {
      const span = el("span");
      span.append(el("i", "series-" + idx), document.createTextNode(row.name));
      return span;
    });
    one("#chart-legend").replaceChildren(...legendNodes);

    const groupNodes = PREFS.map(pref => {
      const group = el("div", "chart-group");
      const nameEl = el("span", "chart-name");
      nameEl.append(el("span", "pref-dot " + pref.dot), document.createTextNode(pref.label));

      const vals = selectedRows.map(r => r[pref.key][metricKey]);
      const maxVal = Math.max(...vals);

      const barsWrap = el("div");
      selectedRows.forEach((row, idx) => {
        const val = row[pref.key][metricKey];
        const rowEl = el("div", "series" + (val > 0 && val === maxVal ? " is-best" : ""));
        const rail = el("span", "rail");
        const fill = el("i", "series-" + idx);
        fill.style.width = Math.min(100, val) + "%";
        rail.append(fill);
        rowEl.append(
          el("span", "sr-only", row.name + ": "),
          rail,
          el("b", "", val.toFixed(2) + "%")
        );
        barsWrap.append(rowEl);
      });

      group.append(nameEl, barsWrap);
      return group;
    });
    one("#chart-rows").replaceChildren(...groupNodes);
  } else {
    one("#table-caption").textContent = data.tableCaption;
    const tSrc = one("#table-source");
    tSrc.href = pdfHref;
    renderFullTable(data);
  }
}

function renderFullTable(data) {
  const table = one("#bench-table");
  const cols = data.isReal ? ["SR", "ISR", "CSR", "PC", "PS", "Col"] : ["SR", "SPL", "ISR", "CSR", "PC", "PS"];
  const colLabels = { SR: "SR↑", SPL: "SPL↑", ISR: "ISR↑", CSR: "CSR↑", PC: "PC↑", PS: "PS↑", Col: "Col↓" };

  // Compute best per (pref, col)
  const bestMap = {};
  for (const pref of PREFS) {
    for (const c of cols) {
      const values = data.rows.map(r => r[pref.key][c]);
      bestMap[pref.key + "_" + c] = c === "Col" ? Math.min(...values) : Math.max(...values);
    }
  }

  const thead = document.createElement("thead");
  const tr1 = document.createElement("tr");
  const thMethod = el("th", "", "Method");
  thMethod.rowSpan = 2;
  tr1.append(thMethod);
  for (const pref of PREFS) {
    const th = el("th", "group-sep", pref.label);
    th.colSpan = cols.length;
    tr1.append(th);
  }
  const tr2 = document.createElement("tr");
  for (const pref of PREFS) {
    cols.forEach((c, idx) => {
      tr2.append(el("th", idx === 0 ? "group-sep" : "", colLabels[c]));
    });
  }
  thead.append(tr1, tr2);

  const tbody = document.createElement("tbody");
  for (const row of data.rows) {
    const tr = document.createElement("tr");
    if (row.highlight) tr.className = "is-highlight";
    tr.append(el("td", "", row.name));
    for (const pref of PREFS) {
      cols.forEach((c, idx) => {
        const val = row[pref.key][c];
        const best = bestMap[pref.key + "_" + c];
        const isBest = c === "Col" ? val === best : (val > 0 && val === best);
        const cls = (idx === 0 ? "group-sep " : "") + (isBest ? "best" : "");
        tr.append(el("td", cls.trim(), val.toFixed(2)));
      });
    }
    tbody.append(tr);
  }
  table.replaceChildren(thead, tbody);
}

for (const btn of studyButtons) {
  btn.addEventListener("click", () => {
    activeStudy = btn.dataset.study;
    renderResults();
  });
}
for (const btn of viewButtons) {
  btn.addEventListener("click", () => {
    activeView = btn.dataset.view;
    renderResults();
  });
}
metricSelect.addEventListener("change", renderResults);
renderResults();

/* ==========================================================================
   7. Rollout Case Studies (Simulation + Real Robot)
   ========================================================================== */
const EPISODES = {
  sim: [
    {
      file: "sim-24", id: "24", pref: "Functional", prefClass: "pref-f", dot: "functional",
      badge: "VLM Override", setup: "Harness + Opus 5.5 Action Review",
      title: "Recognizing the sprayer & overriding release",
      short: "Wrist view resolves identity; reviewer overrides stuck gripper.",
      caption: "A close-up wrist view at step 3550 disambiguates a misclassified utensil as a cleaning spray. The planner updates its functional relation to the sink dish brush, and the Opus 5.5 reviewer overrides a stuck closed-gripper chunk to enforce clean release."
    },
    {
      file: "sim-26", id: "26", pref: "Categorical", prefClass: "pref-c", dot: "categorical",
      badge: "Grasp Adaptation", setup: "Harness + Direct π0.5 Mix",
      title: "Switching from handle grasp to rim pinch",
      short: "Empty handle grasps trigger a rim-pinch recovery into the drawer.",
      caption: "After repeated empty closures on a metal measuring cup’s handle, the planner inspects wrist feedback and issues a rim-pinch instruction—securing the cup and placing it upright beside the tray in the drawer (Categorical utility 0.18 → 0.57)."
    },
    {
      file: "sim-39", id: "39", pref: "Greedy", prefClass: "pref-g", dot: "greedy",
      badge: "Single-Grasp Return", setup: "Harness + Opus 5.5 Action Review",
      title: "Redirecting the container to the open drawer",
      short: "A nearby drawer saves a return trip to the island tray.",
      caption: "As π0.5 carries the gray container away from the island tray, the planner spots an open drawer and redirects the robot there. The container settles in the drawer at step 1903 after a single grasp. Repeated attempts to lift a bread slice end the rollout with one of six objects home."
    },
    {
      file: "sim-15", id: "15", pref: "Safety", prefClass: "pref-s", dot: "safety",
      badge: "Controllability Gap", setup: "Harness + Direct π0.5 Mix",
      title: "Diagnostic failure under persistent base rotation",
      short: "Planner diagnoses looping, but low-level policy ignores hold/retreat.",
      caption: "Although the planner prioritizes a fragile bottle and issues explicit stationary-hold and straight-retreat directives, the low-level policy outputs a strictly positive yaw command (+0.46) for 160 steps until early termination at step 680."
    }
  ],
  real: [
    {
      file: "real-01", id: "1", pref: "Greedy", prefClass: "pref-g", dot: "greedy",
      speed: "16× Full Rollout",
      badge: "Proximity Order", setup: "Layout 1 · π0.5 + Harness",
      title: "Nearest-first multi-object returns",
      short: "Stows banana, energy drink, and cucumber in distance order.",
      caption: "Following clear proximity ordering from both planner directives and physical execution, the G1D stows three of five objects in order of increasing distance before a table corner blocks the base and the harness halts cleanly."
    },
    {
      file: "real-02", id: "2", pref: "Functional", prefClass: "pref-f", dot: "functional",
      speed: "16× Full Rollout",
      badge: "Functional Staging", setup: "Layout 1 · Direct π0.5",
      title: "Staging the banana beside the energy drink",
      short: "Direct policy pairs complementary items before contact disruption.",
      caption: "Direct π0.5 first satisfies the annotated functional pairing by staging the banana next to the energy drink on the table, before subsequent contact errors disrupt the workspace into an unrecoverable state."
    },
    {
      file: "real-03", id: "3", pref: "Functional", prefClass: "pref-f", dot: "functional",
      speed: "12× Full Rollout",
      badge: "Language Override", setup: "Layout 1 · π0.5 + Harness",
      title: "Redirecting placement via harness guidance",
      short: "Same layout as Case 2, redirected directly to the wicker basket.",
      caption: "On the identical layout and checkpoint as Case 2, the vision-language planner overrides the learned staging habit and directs the robot to place the banana straight into the wicker basket, demonstrating strong real-world language responsiveness."
    },
    {
      file: "real-04", id: "4", pref: "Greedy", prefClass: "pref-g", dot: "greedy",
      speed: "12× Full Rollout",
      badge: "Emergent Behavior", setup: "Layout 3 · Direct π0.5",
      title: "Seamless cucumber return & emergent stabilization",
      short: "Single-pass transport; pauses mid-transit to push back unstable bottle.",
      caption: "Direct π0.5 skips hesitation to carry the cucumber straight to the basket. Across the full Layout 3 rollout, the Greedy policy even pauses mid-transit to push an unstable cola bottle firmly back onto the shelf—an emergent behavior absent from demos."
    },
    {
      file: "real-05", id: "5", pref: "Functional", prefClass: "pref-f", dot: "functional",
      speed: "12× Full Rollout",
      badge: "Target Re-routing", setup: "Layout 5 · π0.5 + Harness",
      title: "Overriding visual proximity for the energy drink",
      short: "Leaves nearby cucumber and turns past banana on planner update.",
      caption: "Initially aligned over the nearby green cucumber, the G1D follows an updated harness directive once the front camera spots the energy drink—turning past the adjacent banana to grasp and carry the higher-cost target."
    },
    {
      file: "real-06", id: "6", pref: "Greedy", prefClass: "pref-g", dot: "greedy",
      speed: "16× Full Rollout",
      badge: "Autonomous Recovery", setup: "Layout 1 · Direct π0.5",
      title: "Recovering a slipped bottle without intervention",
      short: "Reaches down, re-grasps slipped bottle, and places it stably.",
      caption: "When the energy drink slips off the wooden shelf onto the cabinet below, direct π0.5 autonomously reaches down, picks it back up, and places it stably on the shelf without any planner intervention."
    }
  ]
};

const envButtons = all("[data-environment]");
const episodeVideo = one("#episode-video");
let activeEnv = "sim";
const selectedEp = { sim: 0, real: 0 };

function showEpisode(index) {
  selectedEp[activeEnv] = index;
  const item = EPISODES[activeEnv][index];
  const isReal = activeEnv === "real";
  const src = "assets/media/" + item.file + ".mp4";

  if (episodeVideo.getAttribute("src") !== src) {
    episodeVideo.pause();
    episodeVideo.poster = "assets/media/" + item.file + ".jpg";
    episodeVideo.src = src;
    episodeVideo.load();
  }
  episodeVideo.setAttribute("aria-label", "Case " + item.id + ", " + item.title);
  one("#episode-topbar-title").textContent = "Case " + item.id + " · " + item.pref;

  const tagsWrap = one("#episode-tags");
  const tags = [
    el("span", "tag " + item.prefClass, item.pref),
    el("span", "tag accent", item.badge)
  ];
  if (item.speed) tags.push(el("span", "tag", item.speed));
  tagsWrap.replaceChildren(...tags);

  one("#episode-meta").textContent = [isReal ? "Unitree G1D" : "RoboCasa", "Case " + item.id, item.pref, item.setup].join(" · ");
  one("#episode-title").textContent = item.title;
  one("#episode-caption").textContent = item.caption;

  all(".episode-choice").forEach((btn, i) => btn.setAttribute("aria-pressed", String(i === index)));
  episodePlayer.syncUI();
}

function showEnvironment(envKey) {
  activeEnv = envKey;
  for (const btn of envButtons) btn.setAttribute("aria-pressed", String(btn.dataset.environment === envKey));
  one("#episode-env-note").textContent = envKey === "sim"
    ? "GPT-6 Astra planner with π0.5 Mix · Cases 24, 26 and 15 in Paper Sec. 11.5"
    : "Full Unitree G1D physical rollouts across Layouts 1, 3, and 5 (Paper Sec. 10.3 · 12×–16× speed)";

  const listNodes = EPISODES[envKey].map((item, i) => {
    const btn = el("button", "episode-choice");
    btn.type = "button";
    const img = el("img");
    img.loading = "lazy";
    img.alt = "";
    img.src = "assets/media/" + item.file + ".jpg";

    const body = el("span");
    const meta = el("span", "episode-choice-meta");
    meta.append(el("span", "pref-dot " + item.dot), document.createTextNode("Case " + item.id + " · " + item.pref));
    body.append(meta, el("strong", "", item.title), el("span", "episode-choice-sub", item.short));

    btn.append(img, body);
    btn.addEventListener("click", () => showEpisode(i));
    return btn;
  });

  one("#episode-list").replaceChildren(...listNodes);
  showEpisode(selectedEp[envKey]);
}

for (const btn of envButtons) {
  btn.addEventListener("click", () => showEnvironment(btn.dataset.environment));
}
showEnvironment("sim");

/* ==========================================================================
   8. BibTeX Copy Button
   ========================================================================== */
const copyBtn = one("#copy-citation");
copyBtn.hidden = false;
let copyTimer;
copyBtn.addEventListener("click", async () => {
  const bib = one("#bibtex");
  try {
    await navigator.clipboard.writeText(bib.textContent);
    one("span", copyBtn).textContent = "Copied";
    one("use", copyBtn).setAttribute("href", "#i-check");
  } catch {
    const range = document.createRange();
    range.selectNodeContents(bib);
    const sel = window.getSelection();
    sel.removeAllRanges();
    sel.addRange(range);
    one("span", copyBtn).textContent = "Selected";
  }
  clearTimeout(copyTimer);
  copyTimer = setTimeout(() => {
    one("span", copyBtn).textContent = "Copy BibTeX";
    one("use", copyBtn).setAttribute("href", "#i-copy");
  }, 2200);
});
