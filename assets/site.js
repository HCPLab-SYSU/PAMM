"use strict";

document.documentElement.classList.add("js");
const one = (selector, scope = document) => scope.querySelector(selector);
const all = (selector, scope = document) => Array.from(scope.querySelectorAll(selector));

const menu = one(".menu-button");
const nav = one("#site-nav");
menu.hidden = false;
function setMenu(open) {
  menu.setAttribute("aria-expanded", String(open));
  menu.setAttribute("aria-label", open ? "Close navigation" : "Open navigation");
  nav.classList.toggle("open", open);
}
menu.addEventListener("click", () => setMenu(menu.getAttribute("aria-expanded") === "false"));
nav.addEventListener("click", () => setMenu(false));
document.addEventListener("keydown", event => {
  if (event.key === "Escape" && nav.classList.contains("open")) {
    setMenu(false);
    menu.focus();
  }
});

const navLinks = all("a", nav);
function updateSection() {
  const threshold = one(".topbar").offsetHeight + Math.min(180, innerHeight * .25);
  let current;
  for (const link of navLinks) {
    if (one(link.hash).getBoundingClientRect().top <= threshold) current = link;
  }
  for (const link of navLinks) {
    if (link === current) link.setAttribute("aria-current", "location");
    else link.removeAttribute("aria-current");
  }
}
let scheduled = false;
function scheduleNavUpdate() {
  if (scheduled) return;
  scheduled = true;
  requestAnimationFrame(() => { updateSection(); scheduled = false; });
}
window.addEventListener("scroll", scheduleNavUpdate, {passive:true});
window.addEventListener("resize", scheduleNavUpdate);
updateSection();

const hero = one("#hero-motion");
const motionButton = one("#motion-toggle");
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
let motionAllowed = !reducedMotion.matches && !navigator.connection?.saveData;
let heroVisible = true;
function syncMotion() {
  if (motionAllowed && heroVisible && !document.hidden) {
    if (!hero.hasAttribute("src")) hero.src = "assets/media/hero.mp4";
    hero.play().catch(() => {});
  } else hero.pause();
}
function updateMotionButton() {
  const playing = !hero.paused;
  motionButton.setAttribute("aria-label", playing ? "Pause background video" : "Play background video");
  one("use", motionButton).setAttribute("href", playing ? "#i-pause" : "#i-play");
}
motionButton.hidden = false;
motionButton.addEventListener("click", () => {
  motionAllowed = hero.paused;
  syncMotion();
});
hero.addEventListener("play", updateMotionButton);
hero.addEventListener("pause", updateMotionButton);
reducedMotion.addEventListener("change", event => { motionAllowed = !event.matches; syncMotion(); });
document.addEventListener("visibilitychange", syncMotion);
new IntersectionObserver(([entry]) => {
  heroVisible = entry.isIntersecting;
  syncMotion();
}).observe(hero);

const film = one("#film-player");
const episodeVideo = one("#episode-video");
one("#watch-film").addEventListener("click", () => { film.play().catch(() => {}); });
film.addEventListener("play", () => episodeVideo.pause());
episodeVideo.addEventListener("play", () => film.pause());

const figureButtons = all("[data-panel]");
function showFigure(selected) {
  for (const button of figureButtons) {
    const active = button === selected;
    button.setAttribute("aria-pressed", String(active));
    button.setAttribute("aria-controls", button.dataset.panel);
    document.getElementById(button.dataset.panel).hidden = !active;
  }
}
for (const button of figureButtons) button.addEventListener("click", () => showFigure(button));
showFigure(figureButtons[0]);

// Columns follow the preference order in Tables 1 and 8 of the paper.
const preferences = ["Functional", "Categorical", "Greedy", "Safety"];
const studies = {
  sim: {
    title:"Learning from preference rewards",
    series:["π0.5 Mix", "π0.5 RL"],
    source:"Paper · Table 1(b)", page:7,
    metrics:{
      ISR:[[26.81,24.49,25.00,19.44], [52.04,52.35,48.33,56.50]],
      PC:[[23.68,35.22,4.78,8.62], [38.30,42.91,4.41,76.04]],
      PS:[[25.44,36.93,6.88,9.13], [43.52,51.41,7.11,81.67]],
      SR:[[1.87,0,0,0], [11.11,5.88,10,10]]
    },
    notes:{
      ISR:"Starting from a mixed-preference checkpoint, reinforcement learning raises π0.5’s independent subgoal success across all four preferences.",
      PC:"Reinforcement learning raises compliance most under Safety, from 8.62% to 76.04%. Greedy compliance stays near 4%.",
      PS:"Under Safety, the adapted policy reaches 81.67% terminal preference satisfaction. Under Greedy, the same metric reaches 7.11%.",
      SR:"The adapted π0.5 policies complete 5.88% to 11.11% of tasks, depending on the target preference."
    }
  },
  imitation: {
    title:"Learning from demonstrations",
    series:["GR00T N1.5", "π0.5"],
    source:"Paper · Table 1(a)", page:7,
    metrics:{
      ISR:[[11.90,6.43,8.32,16.00], [29.53,26.71,42.09,35.66]],
      PC:[[29.12,23.70,41.67,62.45], [34.44,30.93,12.51,66.47]],
      PS:[[30.20,25.63,43.05,66.31], [36.59,37.06,15.12,75.49]],
      SR:[[0,0,0,0], [1.87,3.31,7.69,8.27]]
    },
    notes:{
      ISR:"Each policy learns from demonstrations of a single preference. Under Greedy, π0.5 completes 42.09% of individual subgoals and GR00T N1.5 completes 8.32%.",
      PC:"GR00T N1.5 reaches 41.67% Greedy compliance. Under Safety, both policies reach more than 60% compliance.",
      PS:"Both policies reach their highest terminal preference satisfaction under Safety, at 66.31% for GR00T N1.5 and 75.49% for π0.5.",
      SR:"Among the five imitation policies in Table 1(a), π0.5 completes full tasks under all four preferences, with its highest success rate under Safety."
    }
  },
  language: {
    title:"Acting on a language instruction",
    series:["π0.5 / Astra", "PyRUA-Lean / Astra"],
    source:"Paper · Table 1(c)", page:7,
    metrics:{
      ISR:[[26.67,2.08,5.56,0], [43.43,46.52,18.61,24.67]],
      PC:[[7.87,5.57,0.41,2.81], [45.69,52.65,1.05,35.69]],
      PS:[[29.44,42.08,4.45,33.33], [70.83,82.07,6.70,71.27]],
      SR:[[5.56,0,0,0], [0,9.09,0,0]]
    },
    notes:{
      ISR:"The harness sends language instructions to a learned action policy. PyRUA-Lean generates control code from observations and preference prompts, reaching 46.52% independent subgoal success under Categorical.",
      PC:"PyRUA-Lean reaches 52.65% process compliance under Categorical. Both approaches score near 1% or below under Greedy.",
      PS:"PyRUA-Lean reaches 82.07% terminal satisfaction under Categorical. The π0.5 harness reaches 42.08% on the same preference metric.",
      SR:"The π0.5 harness records full-task success under Functional. PyRUA-Lean records full-task success under Categorical."
    }
  },
  real: {
    title:"Direct and harness-guided control",
    series:["Direct π0.5","π0.5 + Harness"],
    source:"Paper · Table 8", page:21,
    metrics:{
      ISR:[[6.50,15.50,25.50,4.50], [2.50,6.50,8.50,0]],
      PC:[[16.59,9.47,10.06,21.54], [10.67,7.83,3.31,12.15]],
      PS:[[45.00,25.00,24.50,57.50], [45.00,35.00,8.50,50.00]],
      SR:[[0,0,0,0], [0,0,0,0]]
    },
    notes:{
      ISR:"Across five G1D layouts, direct π0.5 completes the largest share of subgoals under Greedy. Both control modes use the same low-level policy. Each layout carries equal weight.",
      PC:"Direct π0.5 records higher process compliance in all four preference groups. Planning pauses consume part of the harness’s available hardware runtime.",
      PS:"Harness guidance raises Categorical satisfaction from 25% to 35%. Both control modes reach 45% under Functional. Each layout carries equal weight.",
      SR:"Full-task success is 0% across the 80 hardware trials. Individual object returns and intermediate placements still contribute to the subgoal and preference metrics."
    }
  }
};
const studyButtons = all("[data-study]");
const metric = one("#metric");
let study = "sim";
function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}
function renderChart() {
  one("#study-picker").hidden = study === "real";
  const data = studies[study === "real" ? "real" : one("#sim-study").value];
  const values = data.metrics[metric.value];
  one("#chart-title").textContent = data.title;
  one("#chart-note").textContent = data.notes[metric.value];
  const source = one("#chart-source");
  source.textContent = data.source;
  source.href = "https://arxiv.org/pdf/2612.02116#page=" + data.page;
  const colors = ["series-a","series-b"];
  const legend = data.series.map((name, i) => {
    const item = element("span");
    item.append(element("i", colors[i]), document.createTextNode(name));
    return item;
  });
  one("#chart-legend").replaceChildren(...legend);
  const groups = preferences.map((preference, j) => {
    const group = element("div","chart-group");
    const rows = element("div");
    data.series.forEach((name, i) => {
      const percent = values[i][j];
      const row = element("div","series");
      const track = element("span","rail");
      const bar = element("i",colors[i]);
      bar.style.width = percent + "%";
      track.append(bar);
      const number = element("b","",percent.toFixed(2) + "%");
      const prefix = element("span","sr-only",name + ": ");
      row.append(prefix,track,number);
      rows.append(row);
    });
    group.append(element("span","chart-name",preference), rows);
    return group;
  });
  one("#chart-rows").replaceChildren(...groups);
  for (const button of studyButtons) button.setAttribute("aria-pressed", String(button.dataset.study === study));
}
for (const button of studyButtons) button.addEventListener("click", () => {
  study = button.dataset.study;
  renderChart();
});
metric.addEventListener("change", renderChart);
one("#sim-study").addEventListener("change", renderChart);
renderChart();

const episodes = {
  sim:[
    {file:"sim-24",id:"24",preference:"Functional",title:"Recognizing the sprayer",caption:"A wrist-camera view reveals a spray head. The planner redirects the bottle to the sink, and the action reviewer opens the gripper beside the dish brush."},
    {file:"sim-26",id:"26",preference:"Categorical",title:"Changing the grasp",caption:"Repeated empty grasps at the cup handle prompt a change of grip. The robot pinches the rim and carries the cup to the drawer beside the tray."},
    {file:"sim-15",id:"15",preference:"Safety",title:"A stalled recovery",caption:"The planner prioritizes a fragile bottle and asks the base to hold still, then retreat. The base keeps rotating until the episode ends at step 680."}
  ],
  real:[
    {file:"real-01",id:"1",preference:"Greedy",title:"The nearest return",setup:"Layout 1 · π0.5 + Harness",caption:"The G1D moves the nearby banana to its basket. This is the first of three object returns before a table corner blocks the base."},
    {file:"real-02",id:"2",preference:"Functional",title:"Staging the banana",setup:"Layout 1 · Direct π0.5",caption:"The robot stages the banana beside the energy drink on the table, bringing the pair together before storage."},
    {file:"real-03",id:"3",preference:"Functional",title:"A different destination",setup:"Layout 1 · π0.5 + Harness",caption:"From the same layout as Case 2, harness guidance sends the banana straight to the basket."},
    {file:"real-04",id:"4",preference:"Greedy",title:"Carrying the cucumber",setup:"Layout 3 · Direct π0.5",caption:"The robot carries the cucumber to the basket. The room camera shows the base position as the onboard camera follows the gripper."},
    {file:"real-05",id:"5",preference:"Functional",title:"Selecting the energy drink",setup:"Layout 5 · π0.5 + Harness",caption:"Harness guidance redirects the G1D past the nearby produce to grasp the energy drink and carry it toward the shelf."},
    {file:"real-06",id:"6",preference:"Greedy",title:"Handling a slipped bottle",setup:"Layout 1 · Direct π0.5",caption:"The energy drink slips during shelving. The full rollout includes a second pickup and a stable placement on the shelf."}
  ]
};
const environmentButtons = all("[data-environment]");
const mediaPath = "assets/media/";
let environment = "sim";
const selectedEpisodes = {sim:0,real:0};
function showEpisode(index) {
  selectedEpisodes[environment] = index;
  const item = episodes[environment][index];
  const robot = environment === "real";
  const src = mediaPath + item.file + ".mp4";
  if (episodeVideo.getAttribute("src") !== src) {
    episodeVideo.pause();
    episodeVideo.poster = mediaPath + item.file + ".jpg";
    episodeVideo.src = src;
    episodeVideo.load();
  }
  episodeVideo.setAttribute("aria-label", "Case " + item.id + ", " + item.title);
  one("#episode-meta").textContent = [robot ? "Unitree G1D" : "RoboCasa","Case " + item.id,item.preference, item.setup,robot ? "Excerpt · 2× speed" : ""].filter(Boolean).join(" · ");
  one("#episode-title").textContent = item.title;
  one("#episode-caption").textContent = item.caption;
  all(".episode-choice").forEach((button,i) => button.setAttribute("aria-pressed", String(i === index)));
}
function showEnvironment(key) {
  environment = key;
  for (const button of environmentButtons) button.setAttribute("aria-pressed", String(button.dataset.environment === key));
  const choices = episodes[key].map((item,i) => {
    const button = element("button","episode-choice");
    button.type = "button";
    const thumb = element("img");
    thumb.loading = "lazy";
    thumb.alt = "";
    thumb.src = mediaPath + item.file + ".jpg";
    const text = element("span");
    text.append(element("small","","Case " + item.id + " · " + item.preference),element("strong","",item.title));
    button.append(thumb,text);
    button.addEventListener("click", () => showEpisode(i));
    return button;
  });
  one("#episode-list").replaceChildren(...choices);
  showEpisode(selectedEpisodes[key]);
}
for (const button of environmentButtons) button.addEventListener("click", () => showEnvironment(button.dataset.environment));
showEnvironment("sim");

const copyButton = one("#copy-citation");
copyButton.hidden = false;
let copyTimer;
copyButton.addEventListener("click", async () => {
  const bib = one("#bibtex");
  try {
    await navigator.clipboard.writeText(bib.textContent);
    one("span",copyButton).textContent = "Copied";
  } catch {
    const range = document.createRange();
    range.selectNodeContents(bib);
    const selection = window.getSelection();
    selection.removeAllRanges();
    selection.addRange(range);
    one("span",copyButton).textContent = "Citation selected";
  }
  clearTimeout(copyTimer);
  copyTimer = setTimeout(() => { one("span",copyButton).textContent = "Copy BibTeX"; },2200);
});
