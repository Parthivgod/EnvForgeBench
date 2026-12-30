"use strict";

const cases = window.ENVFORGE_DEMO;
const byId = id => document.getElementById(id);
const board = byId("board");
const play = byId("play");
const step = byId("step");
const reset = byId("reset");
const dialog = document.querySelector("dialog");
const agent = document.createElement("i");
agent.className = "agent";

let current;
let cursor = 0;
let timer;

function pause() {
  clearInterval(timer);
  timer = undefined;
  play.textContent = cursor && cursor === current.steps.length ? "↻ Replay" : "▶ Play";
}

function showStep(index) {
  cursor = index;
  const move = current.steps[index - 1];
  const [x, y] = move ? move.position : current.path[0] || startPosition();
  const width = current.board[0].length;
  board.children[y * width + x].append(agent);
  const status = move?.terminated ? "Goal reached" : move?.truncated ? "Limit reached" : "";
  const progress = current.steps.length ? `Step ${index} / ${current.steps.length}` : "No route";
  byId("progress").textContent = status || progress;
  board.setAttribute("aria-label", [
    current.board.join(" / "),
    "S start, G goal, # wall, dot open",
    `Agent at (${x}, ${y}). ${progress}. ${status}`
  ].join(". "));
  reset.disabled = index === 0;
  step.disabled = index === current.steps.length;
  if (step.disabled) pause();
}

function startPosition() {
  const y = current.board.findIndex(row => row.includes("S"));
  return [current.board[y].indexOf("S"), y];
}

function renderGrid() {
  const width = current.board[0].length;
  board.style.gridTemplateColumns = `repeat(${width}, 1fr)`;
  byId("dimensions").textContent = `${width} × ${current.board.length}`;
  byId("route-key").hidden = !current.path.length;
  board.replaceChildren();
  const path = new Set(current.path.map(([x, y]) => y * width + x));
  for (const symbol of current.board.join("")) {
    const cell = document.createElement("div");
    cell.className = "cell";
    if (symbol === "#") cell.classList.add("wall");
    if (path.has(board.children.length)) cell.classList.add("on-path");
    if (symbol === "G" || (symbol === "." && cell.classList.contains("on-path"))) {
      const marker = document.createElement("i");
      marker.className = symbol === "G" ? "goal" : "route";
      cell.append(marker);
    }
    board.append(cell);
  }
  play.disabled = !current.steps.length;
  showStep(0);
}

function renderReport() {
  const { shortest, limit, passed, checks, brief } = current;
  const verdict = byId("verdict");
  verdict.textContent = passed ? "All checks passed" : "Validation failed";
  verdict.className = passed ? "pass" : "fail";
  document.querySelector(".finding").classList.toggle("failure", !passed);
  byId("result").textContent = shortest === null ? "No route to the goal"
    : shortest > limit ? `${shortest} moves needed, ${limit} allowed`
    : `Goal reachable in ${shortest} moves`;
  byId("brief").textContent = brief;
  const list = byId("checks");
  list.replaceChildren();
  for (const check of checks) {
    const details = document.createElement("details");
    const summary = document.createElement("summary");
    const icon = document.createElement("span");
    const outcome = document.createElement("span");
    const explanation = document.createElement("p");
    icon.className = "icon " + (check.passed ? "pass" : "fail");
    icon.setAttribute("aria-hidden", "true");
    icon.textContent = check.passed ? "✓" : "×";
    outcome.className = check.passed ? "pass" : "fail";
    outcome.textContent = check.passed ? "Pass" : "Fail";
    const label = check.name === "Reward" ? "Reward (heuristic diagnostic)" : check.name;
    summary.append(icon, label, outcome);
    explanation.textContent = check.name === "Step budget"
      ? "This extra demo check compares the shortest path with the episode limit. " + check.detail
      : check.detail;
    details.append(summary, explanation);
    list.append(details);
  }
}

function select(example, button) {
  current = example;
  cursor = 0;
  pause();
  for (const option of byId("cases").children) {
    option.setAttribute("aria-pressed", option === button);
  }
  renderGrid();
  renderReport();
}

for (const example of cases) {
  const button = document.createElement("button");
  button.textContent = example.title;
  button.onclick = () => select(example, button);
  byId("cases").append(button);
}
select(cases[0], byId("cases").firstElementChild);

play.onclick = () => {
  if (timer) {
    pause();
    return;
  }
  if (cursor === current.steps.length) showStep(0);
  play.textContent = "Ⅱ Pause";
  timer = setInterval(() => showStep(cursor + 1), 420);
};
step.onclick = () => {
  pause();
  showStep(cursor + 1);
};
reset.onclick = () => {
  pause();
  showStep(0);
};
byId("inspect").onclick = () => {
  pause();
  dialog.querySelector("pre").textContent = JSON.stringify(current.spec, null, 2);
  dialog.showModal();
};
