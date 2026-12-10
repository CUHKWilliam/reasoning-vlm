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

  const playTurnBtn = document.getElementById("sim-play-turn");
  if (playTurnBtn) playTurnBtn.addEventListener("click", () => {
    episodePlaying = false;
    updatePlayEpisodeBtn();
    renderTurnUI(true);
  });

  const nextBtn = document.getElementById("sim-next");
  if (nextBtn) nextBtn.addEventListener("click", () => {
    episodePlaying = false;
    updatePlayEpisodeBtn();
    const task = manifest.tasks[activeTaskIdx];
    activeTurnIdx = (activeTurnIdx + 1) % task.turns.length;
    renderTurnUI(true);
  });

  const resetBtn = document.getElementById("sim-reset");
  if (resetBtn) resetBtn.addEventListener("click", () => {
    episodePlaying = false;
    updatePlayEpisodeBtn();
    activeTurnIdx = 0;
    renderTurnUI(false);
  });

  renderTurnUI(false);
}

// ==================== MULTI-AGENT GRPO DEMO (WITH REAL SIMPLERENV EXECUTION) ====================
const GRPO_ITERS = [
  {
    iter: 1,
    agents: [
      {
        id: "Agent 1",
        think: "<think>Can lies along [0,1,0] (0.123m > 0.10m opening). Set binormal=[1,0,0] perpendicular to can axis, descend, close(1), lift +0.16m.</think>",
        action: "ACTION: [0.414, -0.311, 1.152, 0,0,-1, 1,0,0, 1]",
        outcome: "✓ Lifted coke can (done=True)",
        tagCls: "ok",
        reward: 1.00,
        probBefore: 0.24,
        probAfter: 0.43,
        startImg: "assets/simpler/pick_coke/turn1_input.jpg",
        execVideo: "assets/simpler/pick_coke/turn4_exec.mp4",
        endImg: "assets/simpler/pick_coke/turn4_after.jpg"
      },
      {
        id: "Agent 2",
        think: "<think>Binormal=[1,0,0] across narrow 0.067m diameter, descend and close fingers around can, but stop before lifting.</think>",
        action: "ACTION: [0.414, -0.311, 1.017, 0,0,-1, 1,0,0, 1]",
        outcome: "△ Grasped can, not lifted yet",
        tagCls: "mid",
        reward: 0.65,
        probBefore: 0.26,
        probAfter: 0.32,
        startImg: "assets/simpler/pick_coke/turn1_input.jpg",
        execVideo: "assets/simpler/pick_coke/turn3_exec.mp4",
        endImg: "assets/simpler/pick_coke/turn3_after.jpg"
      },
      {
        id: "Agent 3",
        think: "<think>Use binormal=[0,1,0] parallel to can longitudinal axis (0.123m > 0.10m max opening) — fingers cannot straddle length.</think>",
        action: "ACTION: [0.414, -0.311, 1.017, 0,0,-1, 0,1,0, 0]",
        outcome: "△ Misaligned binormal / open",
        tagCls: "mid",
        reward: 0.25,
        probBefore: 0.27,
        probAfter: 0.17,
        startImg: "assets/simpler/pick_coke/turn1_input.jpg",
        execVideo: "assets/simpler/pick_coke/turn2_exec.mp4",
        endImg: "assets/simpler/pick_coke/turn2_after.jpg"
      },
      {
        id: "Agent 4",
        think: "<think>Hover high above can and hesitate without descending... [truncated / timeout]</think>",
        action: "ACTION: [0.414, -0.311, 1.122, 0,0,-1, 1,0,0, 0]",
        outcome: "✗ Stayed hovering / missed",
        tagCls: "fail",
        reward: -0.40,
        probBefore: 0.23,
        probAfter: 0.08,
        startImg: "assets/simpler/pick_coke/turn1_input.jpg",
        execVideo: "assets/simpler/pick_coke/turn1_exec.mp4",
        endImg: "assets/simpler/pick_coke/turn1_after.jpg"
      }
    ]
  },
  {
    iter: 2,
    agents: [
      {
        id: "Agent 1",
        think: "<think>Move 7up can near blue plastic bottle: lift & transport to target proximity.</think>",
        action: "ACTION: [0.431, 0.088, 1.018, 0,0,-1, 0,1,0, 1]",
        outcome: "✓ Moved near bottle (done=True)",
        tagCls: "ok",
        reward: 1.00,
        probBefore: 0.43,
        probAfter: 0.52,
        startImg: "assets/simpler/move_near/turn1_input.jpg",
        execVideo: "assets/simpler/move_near/turn3_exec.mp4",
        endImg: "assets/simpler/move_near/turn3_after.jpg"
      },
      {
        id: "Agent 2",
        think: "<think>Pick coke can: top-down align, close(1), lift +16cm cleanly after Iter 1 update.</think>",
        action: "ACTION: [0.414, -0.311, 1.152, 0,0,-1, 0,1,0, 1]",
        outcome: "✓ Self-corrected & lifted",
        tagCls: "ok",
        reward: 1.00,
        probBefore: 0.32,
        probAfter: 0.36,
        startImg: "assets/simpler/pick_coke/turn1_input.jpg",
        execVideo: "assets/simpler/pick_coke/turn4_exec.mp4",
        endImg: "assets/simpler/pick_coke/turn4_after.jpg"
      },
      {
        id: "Agent 3",
        think: "<think>Close on 7up can at [0.22, 0.21, 0.99], hold firm before transport turn.</think>",
        action: "ACTION: [0.220, 0.210, 0.990, 0,0,-1, 0,1,0, 1]",
        outcome: "△ Grasped can, transport pending",
        tagCls: "mid",
        reward: 0.55,
        probBefore: 0.17,
        probAfter: 0.10,
        startImg: "assets/simpler/move_near/turn1_input.jpg",
        execVideo: "assets/simpler/move_near/turn2_exec.mp4",
        endImg: "assets/simpler/move_near/turn2_after.jpg"
      },
      {
        id: "Agent 4",
        think: "<think>Pull drawer handle along -x, but fingers slipped off handle lip.</think>",
        action: "ACTION: [0.379, 0.173, 0.539, 1,0,0, 0,0,1, 1]",
        outcome: "✗ Handle slipped (done=False)",
        tagCls: "fail",
        reward: 0.05,
        probBefore: 0.08,
        probAfter: 0.02,
        startImg: "assets/simpler/open_drawer/turn1_input.jpg",
        execVideo: "assets/simpler/open_drawer/turn4_exec.mp4",
        endImg: "assets/simpler/open_drawer/turn4_after.jpg"
      }
    ]
  }
];

let grpoPhase = 0; // 0: parallel reasoning, 1: rollout & scoring, 2: advantage, 3: update & weight sync
let grpoIterIdx = 0;
let grpoRunning = true;
let grpoTimer = null;
let grpoUseRealPreSft = false;
let realPreSftIters = null;

function summarizeRealAgent(a, nextIterAgent) {
  const t0 = (a.turns && a.turns[0]) || { completion: "", actions: [] };
  const rawComp = t0.completion || "";
  const thinkMatch = rawComp.match(/<think>([\s\S]*?)<\/think>/);
  const thinkSnippet = (thinkMatch ? thinkMatch[1] : rawComp).replace(/\s+/g, " ").trim().slice(0, 125);
  const rawActLine = (rawComp.split("\n").map((s) => s.trim()).find((s) => s.includes("ACTION:")) || "(no ACTION: line emitted)").slice(0, 72);
  const totalParsed = (a.turns || []).reduce((n, t) => n + (t.actions ? t.actions.length : 0), 0);
  let outcome = "✗ No valid 10-DoF ACTION";
  let tagCls = "fail";
  if (a.done) {
    outcome = "✓ Task succeeded (done=True)";
    tagCls = "ok";
  } else if (totalParsed > 0) {
    outcome = `△ ${totalParsed} valid 10D act (${a.physics_frames} steps, no lift)`;
    tagCls = "mid";
  } else if (rawActLine.includes("ACTION:")) {
    outcome = "✗ Malformed ACTION (wrong dim)";
    tagCls = "fail";
  }
  return {
    id: a.id,
    think: `<think>${thinkSnippet}…</think>`,
    action: rawActLine,
    outcome,
    tagCls,
    reward: Number(a.reward || 0),
    probBefore: Number(a.group_rel_prob || 0.25),
    probAfter: nextIterAgent ? Number(nextIterAgent.group_rel_prob || a.group_rel_prob || 0.25) : Number(a.group_rel_prob || 0.25),
    startImg: `assets/grpo_real/${a.start_img}`,
    execVideo: `assets/grpo_real/${a.exec_video}`,
    endImg: `assets/grpo_real/${a.end_img}`
  };
}

function getActiveGrpoIters() {
  if (grpoUseRealPreSft && realPreSftIters && realPreSftIters.length) return realPreSftIters;
  return GRPO_ITERS;
}

function renderGrpoFrame() {
  const activeIters = getActiveGrpoIters();
  const iterData = activeIters[grpoIterIdx % activeIters.length];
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
    `[Iter ${iterData.iter} · Phase 2/4] All 4 agents execute their planned ACTION in SimplerEnv physics right now — watch each robot's outcome & score rᵢ!`,
    `[Iter ${iterData.iter} · Phase 3/4] Group baseline μ = ${meanR.toFixed(2)} computed from the 4 visual outcomes → Positive Aᵢ reinforced, negative Aᵢ suppressed…`,
    `[Iter ${iterData.iter} · Phase 4/4] DeepSpeed ZeRO-3 applies masked GRPO gradient on assistant tokens & syncs updated weights Δθ to vLLM workers!`
  ];
  document.getElementById("grpo-anim-status").textContent = statusTexts[grpoPhase];

  // Render 4 parallel agent cards WITH real SimplerEnv visual execution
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

    let simMediaHtml = "";
    if (grpoPhase === 0) {
      simMediaHtml = `
        <div class="agent-sim-box">
          <img src="${a.startImg}" alt="${a.id} initial SimplerEnv scene">
          <div class="agent-sim-tag think"><span>SimplerEnv Input</span><span>PLANNING…</span></div>
        </div>`;
    } else if (grpoPhase === 1) {
      simMediaHtml = `
        <div class="agent-sim-box">
          <video src="${a.execVideo}" poster="${a.startImg}" autoplay muted loop playsinline></video>
          <div class="agent-sim-tag ${a.tagCls}"><span>${a.outcome}</span><span>r=${a.reward.toFixed(2)}</span></div>
        </div>`;
    } else {
      const shiftTxt = grpoPhase === 3
        ? `π ${(a.probBefore * 100).toFixed(0)}%→${(a.probAfter * 100).toFixed(0)}% ${isPos ? "↑" : "↓"}`
        : `r=${a.reward.toFixed(2)} | A=${adv >= 0 ? "+" : ""}${adv.toFixed(2)}`;
      simMediaHtml = `
        <div class="agent-sim-box">
          <img src="${a.endImg}" alt="${a.id} post-execution SimplerEnv result">
          <div class="agent-sim-tag ${a.tagCls}"><span>${a.outcome}</span><span>${shiftTxt}</span></div>
        </div>`;
    }

    const prob = grpoPhase === 3 ? a.probAfter : a.probBefore;
    card.innerHTML = `
      <div class="agent-head">
        <span class="agent-name">${a.id}</span>
        <span class="${pillCls}">${pillText}</span>
      </div>
      ${simMediaHtml}
      <div class="agent-think">${a.think}</div>
      <div class="agent-act">${a.action}</div>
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
    grpoUseRealPreSft
      ? `Real Pre-SFT Qwen2.5-VL-7B-Instruct (Fuyao Job 53484691): 0/4 zero-shot trajectories solved the 4-step sparse-reward grasp → μ = 0.00, Aᵢ = 0.00, grad_norm = 0.00. This empirically confirms why Stage-2 SFT warm-start is required before online GRPO!`
      : grpoPhase >= 2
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
  const activeIters = getActiveGrpoIters();
  grpoPhase = (grpoPhase + 1) % 4;
  if (grpoPhase === 0) {
    grpoIterIdx = (grpoIterIdx + 1) % activeIters.length;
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

  const modeBtn = document.getElementById("grpo-mode-toggle");
  if (modeBtn) {
    fetch("assets/grpo_real/grpo_real_rollouts.json")
      .then((r) => (r.ok ? r.json() : null))
      .then((data) => {
        if (!data || !Array.isArray(data.iters)) return;
        realPreSftIters = data.iters.map((it, idx) => {
          const nextIt = data.iters[(idx + 1) % data.iters.length];
          return {
            iter: it.iter,
            agents: it.agents.map((a, bi) => summarizeRealAgent(a, nextIt ? nextIt.agents[bi] : null))
          };
        });
      })
      .catch(() => {});

    modeBtn.addEventListener("click", () => {
      grpoUseRealPreSft = !grpoUseRealPreSft;
      grpoPhase = 0;
      grpoIterIdx = 0;
      const heading = document.getElementById("grpo-mode-heading");
      const sub = document.getElementById("grpo-mode-sub");
      if (grpoUseRealPreSft) {
        modeBtn.textContent = "Switch to Post-SFT Mechanism Demo";
        if (heading) heading.innerHTML = "Real Zero-Shot Pre-SFT GRPO Rollout (<code>Qwen2.5-VL-7B-Instruct · Fuyao Job 53484691</code>)";
        if (sub) sub.textContent = "100% raw vLLM + SimplerEnv + DeepSpeed ZeRO-3 outputs without SFT warm-start: shows malformed 6D/11D ACTIONs, partial 10D moves, and sparse-reward Aᵢ = 0 collapse.";
      } else {
        modeBtn.textContent = "View Real Pre-SFT Trace (Job 53484691)";
        if (heading) heading.innerHTML = "Online Multi-Agent GRPO Cycle (<code>G = 4</code> · Post-SFT Mechanism Demo)";
        if (sub) sub.textContent = "Uses real SimplerEnv clips to illustrate non-zero group advantages · switch to Real Pre-SFT Trace to inspect raw Qwen2.5-VL-7B rollouts from Fuyao Job 53484691.";
      }
      renderGrpoFrame();
      startGrpoLoop();
    });
  }

  document.getElementById("contract-prompt").textContent = CONTRACT_PROMPT;
  renderGrpoFrame();
  startGrpoLoop();
}

document.addEventListener("DOMContentLoaded", () => {
  initTabsAndGrpo();
  initWorkbench();
});
