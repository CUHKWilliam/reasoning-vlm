// Interactive Simulation Studio for ReasoningVLM
// Tab 1: Real SimplerEnv multi-turn rollouts (Input RGB + Prompt -> <think> + ACTION -> Execution MP4)
// Tab 2: Animated Multi-Agent GRPO cycle (Parallel reasoning -> Scoring -> Advantage -> Policy Update & Sync)

const CONTRACT_PROMPT = `Scene information:
object:coke_can. 3D positions (x,y,z):[0.440,0.040,0.060].
  dimensions (length, width, height): [0.065,0.065,0.120].
  Longitudinal axis: [0.000,0.000,-1.000]. Normal: [1.000,0.000,0.000]. Binormal: [0.000,1.000,0.000].
Robot gripper. 3D coordinate (x,y,z): [0.280,0.020,0.280].
  Longitudinal axis: [0.000,0.000,-1.000]. Binormal: [0.000,1.000,0.000].

moving forward: +x direction | moving up: +z direction | moving left: +y coordinate
The task: pick coke can.
Output a standalone line starting strictly with \`ACTION:\` in shape of 10:
  ACTION: np.array([x, y, z, long_x, long_y, long_z, binorm_x, binorm_y, binorm_z, open_or_close])
<think>Your thinking process here</think><answer>Your answer here</answer>`;

// ==================== TAB 1: REAL SIMPLERENV WORKBENCH ====================
let manifest = null;
let activeTaskIdx = 0;
let activeTurnIdx = 0;
let turnTimers = [];
let episodePlaying = false;

function clearTurnTimers() {
  for (const t of turnTimers) clearTimeout(t);
  turnTimers = [];
}

function setWorkbenchPhase(phase) {
  const order = ["input", "plan", "exec", "done"];
  const idx = order.indexOf(phase);
  document.querySelectorAll("#sim-phases .phase-pill").forEach((el) => {
    const pIdx = order.indexOf(el.dataset.phase);
    el.classList.toggle("active", pIdx === idx);
    el.classList.toggle("done", pIdx < idx);
  });
  const vp = document.querySelector(".sim-viewport");
  if (vp) {
    vp.classList.remove("state-input", "state-plan", "state-exec", "state-done");
    vp.classList.add(`state-${phase}`);
  }
}

function fmtArr(arr) {
  return "[" + arr.map((v) => Number(v).toFixed(3)).join(", ") + "]";
}

function renderTurnUI(autoPlaySequence = true) {
  if (!manifest || !manifest.tasks.length) return;
  clearTurnTimers();

  const task = manifest.tasks[activeTaskIdx];
  const turn = task.turns[activeTurnIdx];
  const basePath = `assets/simpler/${task.id}`;

  // Turn selector pills
  const turnsNav = document.getElementById("sim-turns");
  turnsNav.innerHTML = "";
  task.turns.forEach((t, i) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.textContent = t.label;
    btn.setAttribute("aria-pressed", String(i === activeTurnIdx));
    btn.addEventListener("click", () => {
      episodePlaying = false;
      updatePlayEpisodeBtn();
      activeTurnIdx = i;
      renderTurnUI(true);
    });
    turnsNav.appendChild(btn);
  });

  // Single seamless SimplerEnv viewport (no video player chrome)
  const inputImg = document.getElementById("sim-input-img");
  const video = document.getElementById("sim-exec-video");
  const hudEnv = document.getElementById("sim-hud-env");
  const hudState = document.getElementById("sim-hud-state");
  const overlay = document.getElementById("sim-viewport-overlay");
  const overlayText = document.getElementById("sim-overlay-text");

  inputImg.src = `${basePath}/${turn.input_image}`;
  video.pause();
  video.classList.remove("visible");
  video.src = `${basePath}/${turn.exec_video}`;
  video.load();
  if (hudEnv) hudEnv.textContent = `${task.env_name} · Turn ${activeTurnIdx + 1}/${task.turns.length}`;

  document.getElementById("sim-turn-badge").textContent = `${turn.label} · ${task.env_name}`;
  document.getElementById("sim-prompt").textContent = turn.input_prompt;

  const gripState = turn.action[9] === 1 ? "1 (CLOSE)" : "0 (OPEN)";
  document.getElementById("sim-telemetry").innerHTML = `
    <div class="telemetry-pill"><span>Turn</span><strong>${activeTurnIdx + 1} / ${task.turns.length}</strong></div>
    <div class="telemetry-pill"><span>Gripper</span><strong>${gripState}</strong></div>
    <div class="telemetry-pill"><span>Substeps</span><strong>${turn.substeps} steps</strong></div>
    <div class="telemetry-pill"><span>Reward</span><strong>${Number(turn.reward).toFixed(2)}${turn.done ? " ✓" : ""}</strong></div>
  `;

  document.getElementById("sim-breakdown").innerHTML = `
    <div class="action-kv"><span>Target XYZ (m)</span><code>${fmtArr(turn.action.slice(0, 3))}</code></div>
    <div class="action-kv"><span>Longitudinal Axis</span><code>${fmtArr(turn.action.slice(3, 6))}</code></div>
    <div class="action-kv"><span>Binormal Axis</span><code>${fmtArr(turn.action.slice(6, 9))}</code></div>
    <div class="action-kv"><span>Gripper Command</span><code>${gripState}</code></div>
  `;

  const ctrlText =
    `first_delta_action = [${turn.first_delta_action.map((v) => Number(v).toFixed(3)).join(", ")}]\n` +
    `physics_substeps   = ${turn.substeps} | achieved=${turn.achieved} | done=${turn.done}\n` +
    `feedback           = ${turn.feedback}`;

  if (!autoPlaySequence) {
    setWorkbenchPhase("done");
    if (hudState) { hudState.textContent = turn.done ? "SUCCESS" : "READY"; hudState.className = "hud-state"; }
    if (overlay) overlay.hidden = true;
    inputImg.src = `${basePath}/${turn.after_image}`;
    document.getElementById("sim-think").textContent = turn.think;
    document.getElementById("sim-action").textContent = turn.action_line;
    document.getElementById("sim-controller").textContent = ctrlText;
    document.getElementById("sim-status").textContent =
      `${task.title} · Turn ${activeTurnIdx + 1}/${task.turns.length} · ${turn.done ? "SUCCESS (reward=1.00)" : `reward=${Number(turn.reward).toFixed(2)}`}`;
    return;
  }

  // Seamless closed-loop run: 1. Observe -> 2. Stream <think> + ACTION -> 3. Robot moves in-place -> 4. Feedback
  setWorkbenchPhase("input");
  if (hudState) { hudState.textContent = "OBSERVING"; hudState.className = "hud-state"; }
  if (overlay) { overlay.hidden = false; overlayText.textContent = "Reading RGB + 3D object frames…"; }
  document.getElementById("sim-think").textContent = "Reading RGB observation + 3D geometric prompt…";
  document.getElementById("sim-action").textContent = "Waiting for <think> reasoning…";
  document.getElementById("sim-controller").textContent = "Controller idle — awaiting planned 10-DoF target…";
  document.getElementById("sim-status").textContent =
    `[Phase 1/3 · Observe] Feeding SimplerEnv RGB + 3D scene state for Turn ${activeTurnIdx + 1}…`;

  turnTimers.push(setTimeout(() => {
    setWorkbenchPhase("plan");
    if (hudState) { hudState.textContent = "VLM PLANNING"; hudState.className = "hud-state planning"; }
    if (overlay) { overlay.hidden = false; overlayText.textContent = "Generating <think> & 10-DoF ACTION…"; }
    // Live token-streaming reveal for <think>
    const fullThink = turn.think;
    const thinkEl = document.getElementById("sim-think");
    const chunks = 12;
    for (let k = 1; k <= chunks; k++) {
      turnTimers.push(setTimeout(() => {
        const cut = Math.ceil((fullThink.length * k) / chunks);
        thinkEl.textContent = fullThink.slice(0, cut) + (k < chunks ? " ▍" : "");
      }, k * 65));
    }
    turnTimers.push(setTimeout(() => {
      document.getElementById("sim-action").textContent = turn.action_line;
    }, chunks * 65 + 40));
    document.getElementById("sim-status").textContent =
      `[Phase 2/3 · Planning] VLM generating geometric CoT <think> and 10-DoF ACTION target…`;
  }, 550));

  turnTimers.push(setTimeout(() => {
    setWorkbenchPhase("exec");
    if (hudState) { hudState.textContent = `EXECUTING · 0/${turn.substeps}`; hudState.className = "hud-state executing"; }
    if (overlay) overlay.hidden = true;
    document.getElementById("sim-controller").textContent = ctrlText;
    document.getElementById("sim-status").textContent =
      `[Phase 3/3 · SimplerEnv Execution] Robot tracking planned 10-DoF pose (${turn.substeps} physics steps)…`;
    video.classList.add("visible");
    video.currentTime = 0;
    video.ontimeupdate = () => {
      if (hudState && video.duration > 0) {
        const curStep = Math.min(turn.substeps, Math.max(1, Math.round((video.currentTime / video.duration) * turn.substeps)));
        hudState.textContent = `EXECUTING · ${curStep}/${turn.substeps}`;
      }
    };
    const playPromise = video.play();
    if (playPromise && playPromise.catch) playPromise.catch(() => {});
  }, 1550));

  video.onended = () => {
    inputImg.src = `${basePath}/${turn.after_image}`;
    video.classList.remove("visible");
    setWorkbenchPhase("done");
    if (hudState) {
      hudState.textContent = turn.done ? "TASK SUCCEEDED ✓" : `TURN ${activeTurnIdx + 1} COMPLETE`;
      hudState.className = "hud-state executing";
    }
    document.getElementById("sim-status").textContent =
      `[Done] Turn ${activeTurnIdx + 1}/${task.turns.length} complete · ${turn.done ? "TASK SUCCEEDED (reward = 1.00)" : `reward = ${Number(turn.reward).toFixed(2)}`}`;
    if (episodePlaying) {
      if (activeTurnIdx + 1 < task.turns.length) {
        turnTimers.push(setTimeout(() => {
          activeTurnIdx += 1;
          renderTurnUI(true);
        }, 700));
      } else {
        episodePlaying = false;
        updatePlayEpisodeBtn();
      }
    }
  };
}

function updatePlayEpisodeBtn() {
  const btn = document.getElementById("sim-play-episode");
  if (btn) btn.textContent = episodePlaying ? "Stop episode" : "Run full episode";
}

async function initWorkbench() {
  try {
    const resp = await fetch("assets/simpler/simpler_rollouts.json");
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    manifest = await resp.json();
  } catch (err) {
    document.getElementById("sim-status").textContent = `Failed to load SimplerEnv rollouts: ${err.message}`;
    return;
  }

  const select = document.getElementById("sim-task");
  select.innerHTML = "";
  manifest.tasks.forEach((t, idx) => {
    const opt = document.createElement("option");
    opt.value = String(idx);
    opt.textContent = `${t.title}${t.succeeded ? " ✓" : ""}`;
    select.appendChild(opt);
  });

  select.addEventListener("change", (e) => {
    episodePlaying = false;
    updatePlayEpisodeBtn();
    activeTaskIdx = Number(e.target.value);
    activeTurnIdx = 0;
    renderTurnUI(true);
  });

  document.getElementById("sim-play-episode").addEventListener("click", () => {
    if (episodePlaying) {
      episodePlaying = false;
      clearTurnTimers();
      document.getElementById("sim-exec-video").pause();
      updatePlayEpisodeBtn();
      return;
    }
    episodePlaying = true;
    updatePlayEpisodeBtn();
    activeTurnIdx = 0;
    renderTurnUI(true);
  });

  document.getElementById("sim-play-turn").addEventListener("click", () => {
    episodePlaying = false;
    updatePlayEpisodeBtn();
    renderTurnUI(true);
  });

  document.getElementById("sim-next").addEventListener("click", () => {
    episodePlaying = false;
    updatePlayEpisodeBtn();
    const task = manifest.tasks[activeTaskIdx];
    activeTurnIdx = (activeTurnIdx + 1) % task.turns.length;
    renderTurnUI(true);
  });

  document.getElementById("sim-reset").addEventListener("click", () => {
    episodePlaying = false;
    updatePlayEpisodeBtn();
    activeTurnIdx = 0;
    renderTurnUI(false);
  });

  renderTurnUI(false);
}

// ==================== TAB 2: ANIMATED MULTI-AGENT GRPO DEMO ====================
const GRPO_ITERS = [
  {
    iter: 1,
    agents: [
      {
        id: "Agent 1",
        think: "<think>Can is at [0.44, 0.04, 0.06]. Approach from z=0.18, descend to 0.075, close(1), lift to 0.30.</think>",
        action: "ACTION: [0.440, 0.040, 0.075, 0,0,-1, 0,1,0, 1]",
        outcome: "Grasp & lift succeeded",
        reward: 1.00,
        probBefore: 0.24,
        probAfter: 0.41
      },
      {
        id: "Agent 2",
        think: "<think>Align over can at [0.44, 0.05, 0.16], descend slightly off-center, close fingers...</think>",
        action: "ACTION: [0.440, 0.055, 0.085, 0,0,-1, 0,1,0, 1]",
        outcome: "Partial grasp, slipped on lift",
        reward: 0.45,
        probBefore: 0.26,
        probAfter: 0.31
      },
      {
        id: "Agent 3",
        think: "<think>Approach sideways along +y with binormal [1,0,0] directly at z=0.05...</think>",
        action: "ACTION: [0.440, 0.040, 0.050, 0,0,-1, 1,0,0, 0]",
        outcome: "Knocked can over (collision)",
        reward: 0.05,
        probBefore: 0.27,
        probAfter: 0.21
      },
      {
        id: "Agent 4",
        think: "<think>Let me reconsider all 24 possible rotation matrices step by step... [9920 tokens]</think>",
        action: "ACTION: (truncated > 9800 tokens)",
        outcome: "Length penalty (-2.0)",
        reward: -2.00,
        probBefore: 0.23,
        probAfter: 0.07
      }
    ]
  },
  {
    iter: 2,
    agents: [
      {
        id: "Agent 1",
        think: "<think>Top-down pre-grasp [0.44, 0.04, 0.18], descend cleanly, standalone close(1), lift z=0.30.</think>",
        action: "ACTION: [0.440, 0.040, 0.300, 0,0,-1, 0,1,0, 1]",
        outcome: "Clean 4-turn success",
        reward: 1.00,
        probBefore: 0.41,
        probAfter: 0.50
      },
      {
        id: "Agent 2",
        think: "<think>Turn 2 feedback showed +1cm y-offset; correct to y=0.040, close(1), lift to 0.29.</think>",
        action: "ACTION: [0.440, 0.040, 0.290, 0,0,-1, 0,1,0, 1]",
        outcome: "Self-corrected & succeeded",
        reward: 1.00,
        probBefore: 0.31,
        probAfter: 0.37
      },
      {
        id: "Agent 3",
        think: "<think>Pre-grasp z=0.17, descend to 0.078, close(1), lift to 0.19 (slightly short).</think>",
        action: "ACTION: [0.440, 0.040, 0.190, 0,0,-1, 0,1,0, 1]",
        outcome: "Lifted but below threshold",
        reward: 0.62,
        probBefore: 0.21,
        probAfter: 0.11
      },
      {
        id: "Agent 4",
        think: "<think>Descend to z=0.06 with gripper already closing early...</think>",
        action: "ACTION: [0.430, 0.045, 0.060, 0,0,-1, 0,1,0, 1]",
        outcome: "Early close missed can",
        reward: 0.10,
        probBefore: 0.07,
        probAfter: 0.02
      }
    ]
  }
];

let grpoPhase = 0; // 0: parallel reasoning, 1: rollout & scoring, 2: advantage, 3: update & weight sync
let grpoIterIdx = 0;
let grpoRunning = true;
let grpoTimer = null;

function renderGrpoFrame() {
  const iterData = GRPO_ITERS[grpoIterIdx];
  const agents = iterData.agents;
  const meanR = agents.reduce((s, a) => s + a.reward, 0) / agents.length;

  document.getElementById("grpo-iter-num").textContent = String(iterData.iter);

  // Highlight active phase pill
  document.querySelectorAll("#grpo-phases .phase-pill").forEach((el) => {
    const p = Number(el.dataset.gphase);
    el.classList.toggle("active", p === grpoPhase);
    el.classList.toggle("done", p < grpoPhase);
  });

  const statusTexts = [
    `[Iter ${iterData.iter} · Phase 1/4] 4 parallel vLLM workers generate <think> + 10-DoF ACTION simultaneously from the same SimplerEnv scene…`,
    `[Iter ${iterData.iter} · Phase 2/4] Each agent executes its planned ACTION in SimplerEnv physics and receives environment reward rᵢ…`,
    `[Iter ${iterData.iter} · Phase 3/4] Group baseline μ = ${meanR.toFixed(2)} computed → Positive Aᵢ reinforced, negative Aᵢ suppressed…`,
    `[Iter ${iterData.iter} · Phase 4/4] DeepSpeed ZeRO-3 applies masked GRPO gradient on assistant tokens & syncs updated weights Δθ to vLLM workers!`
  ];
  document.getElementById("grpo-anim-status").textContent = statusTexts[grpoPhase];

  // Render 4 parallel agent cards
  const grid = document.getElementById("grpo-agents-grid");
  grid.innerHTML = "";
  agents.forEach((a) => {
    const adv = a.reward - meanR;
    const isPos = adv >= 0;
    const card = document.createElement("div");
    let cls = "agent-card";
    if (grpoPhase === 0) cls += " state-thinking";
    else if (grpoPhase >= 2) cls += isPos ? " state-positive" : " state-negative";
    card.className = cls;

    const pillText =
      grpoPhase === 0 ? "Reasoning…" :
      grpoPhase === 1 ? `r = ${a.reward.toFixed(2)}` :
      `A = ${adv >= 0 ? "+" : ""}${adv.toFixed(2)}`;
    const pillCls =
      grpoPhase >= 2 ? (isPos ? "agent-pill pos" : "agent-pill neg") : "agent-pill";

    const progWidth =
      grpoPhase === 0 ? "40%" :
      grpoPhase === 1 ? "100%" :
      "100%";
    const progColor =
      grpoPhase === 0 ? "var(--sky)" :
      a.reward >= 0.85 ? "var(--accent)" :
      a.reward >= 0.2 ? "var(--amber)" : "var(--coral)";

    const prob = grpoPhase === 3 ? a.probAfter : a.probBefore;
    card.innerHTML = `
      <div class="agent-head">
        <span class="agent-name">${a.id}</span>
        <span class="${pillCls}">${pillText}</span>
      </div>
      <div class="agent-think">${a.think}</div>
      <div class="agent-act">${a.action}</div>
      <div class="agent-prog-wrap"><div class="agent-prog-bar" style="width:${progWidth};background:${progColor}"></div></div>
      <div class="agent-score-row">
        <span>${grpoPhase === 0 ? "Sampling tokens…" : a.outcome}</span>
        <strong>π=${(prob * 100).toFixed(0)}%</strong>
      </div>
    `;
    grid.appendChild(card);
  });

  // Render advantage & probability chart
  const chart = document.getElementById("grpo-adv-chart");
  chart.innerHTML = "";
  agents.forEach((a) => {
    const adv = a.reward - meanR;
    const magPct = Math.min(48, Math.abs(adv) * 22);
    const barCls = adv >= 0 ? "adv-fill pos" : "adv-fill neg";
    const showAdv = grpoPhase >= 2;
    const row = document.createElement("div");
    row.className = "adv-row";
    row.innerHTML = `
      <strong>${a.id}</strong>
      <div class="adv-bar-bg">
        <div class="adv-zero"></div>
        <div class="${barCls}" style="width:${showAdv ? magPct : 0}%"></div>
      </div>
      <div class="adv-val">${showAdv ? `r=${a.reward.toFixed(2)} | A=${adv >= 0 ? "+" : ""}${adv.toFixed(2)}` : `r=${grpoPhase >= 1 ? a.reward.toFixed(2) : "…"}`}</div>
    `;
    chart.appendChild(row);
  });

  document.getElementById("grpo-mean-note").textContent =
    grpoPhase >= 2
      ? `Group mean μ = ${meanR.toFixed(2)} · Policy shifts probability mass toward positive-advantage trajectories (${grpoPhase === 3 ? "weights updated & synced to vLLM" : "computing gradients"}).`
      : `Sampling G=4 parallel rollouts from the same prompt before computing group baseline μ.`;

  // Mask visualization + sync animation
  document.getElementById("grpo-mask-viz").innerHTML = `
    <span class="mask-chip masked">system (mask=0)</span>
    <span class="mask-chip masked">user: RGB₀+3D (mask=0)</span>
    <span class="mask-chip train">assistant: Turn 1 (mask=1)</span>
    <span class="mask-chip masked">user: RGB₁+feedback (mask=0)</span>
    <span class="mask-chip train">assistant: Turn 2 (mask=1)</span>
  `;

  const trainerNode = document.getElementById("sync-trainer");
  const vllmNode = document.getElementById("sync-vllm");
  const packet = document.getElementById("sync-packet");
  trainerNode.classList.toggle("glow", grpoPhase === 2 || grpoPhase === 3);
  vllmNode.classList.toggle("glow", grpoPhase === 0 || grpoPhase === 3);
  packet.classList.toggle("sending", grpoPhase === 3);

  document.getElementById("grpo-formula").textContent =
    `advantages = rewards - rewards.view(-1, G).mean(dim=1, keepdim=True)\n` +
    `per_token_loss = -torch.exp(logps - logps.detach()) * local_advantages\n` +
    `loss = ((per_token_loss * completion_mask).sum(dim=1) / 1e5).sum()`;
}

function advanceGrpoPhase() {
  grpoPhase = (grpoPhase + 1) % 4;
  if (grpoPhase === 0) {
    grpoIterIdx = (grpoIterIdx + 1) % GRPO_ITERS.length;
  }
  renderGrpoFrame();
}

function startGrpoLoop() {
  if (grpoTimer) clearInterval(grpoTimer);
  grpoRunning = true;
  document.getElementById("grpo-play").textContent = "Pause";
  grpoTimer = setInterval(advanceGrpoPhase, 2600);
}

function stopGrpoLoop() {
  if (grpoTimer) clearInterval(grpoTimer);
  grpoTimer = null;
  grpoRunning = false;
  document.getElementById("grpo-play").textContent = "Play";
}

function initTabsAndGrpo() {
  const tabs = document.querySelectorAll('[role="tab"]');
  const panels = document.querySelectorAll("[data-panel]");
  tabs.forEach((tab) => {
    tab.addEventListener("click", () => {
      const target = tab.dataset.tab;
      tabs.forEach((t) => t.setAttribute("aria-selected", String(t === tab)));
      panels.forEach((p) => { p.hidden = p.dataset.panel !== target; });
      if (target === "grpo" && grpoRunning && !grpoTimer) startGrpoLoop();
    });
  });

  document.getElementById("grpo-play").addEventListener("click", () => {
    if (grpoRunning) stopGrpoLoop();
    else startGrpoLoop();
  });
  document.getElementById("grpo-step").addEventListener("click", () => {
    stopGrpoLoop();
    advanceGrpoPhase();
  });
  document.getElementById("grpo-replay").addEventListener("click", () => {
    grpoPhase = 0;
    grpoIterIdx = 0;
    renderGrpoFrame();
    startGrpoLoop();
  });

  document.getElementById("contract-prompt").textContent = CONTRACT_PROMPT;
  renderGrpoFrame();
  startGrpoLoop();
}

document.addEventListener("DOMContentLoaded", () => {
  initTabsAndGrpo();
  initWorkbench();
});
