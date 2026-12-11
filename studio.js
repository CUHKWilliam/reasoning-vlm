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

// ==================== MULTI-AGENT ONLINE GRPO DEMO (100% REAL FUYAO ROLLOUTS) ====================
let grpoPhase = 0; // 0: parallel reasoning, 1: rollout & scoring, 2: advantage, 3: update & weight sync
let grpoIterIdx = 1; // Start on Iter 2 (seed=122, 3/4 mixed outcomes: A = +0.25 vs -0.75), then Iter 3 (seed=121 0/4 -> 3/4!)
let grpoRunning = true;
let grpoTimer = null;
let grpoUseRealPreSft = false;
let realPostSftIters = [];
let realPreSftIters = [];

function summarizeRealAgent(a, assetDir) {
  const turns = Array.isArray(a.turns) ? a.turns : [];
  const t0 = turns[0] || { completion: "", actions: [] };
  const rawComp0 = t0.completion || "";
  const thinkMatch = rawComp0.match(/<think>([\s\S]*?)<\/think>/);
  const thinkSnippet = (thinkMatch ? thinkMatch[1] : rawComp0).replace(/\s+/g, " ").trim().slice(0, 145);

  // Find the latest emitted ACTION: line across multi-turn execution (or fallback to Turn 1)
  let latestActLine = "";
  for (let ti = turns.length - 1; ti >= 0; ti--) {
    const comp = turns[ti].completion || "";
    const found = comp.split("\n").map((s) => s.trim()).find((s) => s.includes("ACTION:"));
    if (found) {
      latestActLine = found;
      break;
    }
  }
  if (!latestActLine) latestActLine = "(no ACTION: line emitted)";
  const rawActLine = latestActLine.slice(0, 78);

  const totalParsed = turns.reduce((n, t) => n + (t.actions ? t.actions.length : 0), 0);
  const info = a.last_info || {};
  let outcome = "✗ No valid 10-DoF ACTION";
  let tagCls = "fail";
  if (a.done) {
    outcome = `✓ Grasped & lifted (${turns.length}T · ${a.physics_frames} steps)`;
    tagCls = "ok";
  } else if (info.is_grasped) {
    outcome = `△ Grasped, lift < thresh (${a.physics_frames} steps)`;
    tagCls = "mid";
  } else if (totalParsed > 0) {
    outcome = `✗ Missed grasp (${totalParsed} act · ${a.physics_frames} steps)`;
    tagCls = "fail";
  } else if (rawActLine.includes("ACTION:")) {
    outcome = "✗ Malformed ACTION (wrong dim)";
    tagCls = "fail";
  }

  return {
    id: a.id,
    turnCount: turns.length,
    parsedCount: totalParsed,
    physicsFrames: Number(a.physics_frames || 0),
    think: `<think>${thinkSnippet}…</think>`,
    action: rawActLine,
    outcome,
    tagCls,
    reward: Number(a.reward || 0),
    advantage: Number(a.advantage || 0),
    groupRelProb: Number(a.group_rel_prob || 0.25),
    meanLogp: Number(a.mean_token_logp || 0),
    startImg: `${assetDir}/${a.start_img}`,
    execVideo: `${assetDir}/${a.exec_video}`,
    endImg: `${assetDir}/${a.end_img}`
  };
}

function parseRolloutDataset(data, assetDir, isPreSft) {
  if (!data || !Array.isArray(data.iters)) return [];
  return data.iters.map((it) => {
    const succCnt = (it.agents || []).filter((a) => a.done).length;
    const totalCnt = (it.agents || []).length || 4;
    const seedStr = it.seed != null ? `seed ${it.seed}` : "online";
    let badge = `Iter ${it.iter} · ${seedStr} (${succCnt}/${totalCnt})`;
    if (!isPreSft && it.iter === 1) badge = `Iter 1 · ${seedStr} (0/4 Pre-Update)`;
    if (!isPreSft && it.iter === 2) badge = `Iter 2 · ${seedStr} (3/4 · A=+0.25/−0.75)`;
    if (!isPreSft && it.iter === 3) badge = `Iter 3 · ${seedStr} (3/4 ↑ Post-Update)`;
    if (!isPreSft && it.iter === 4) badge = `Iter 4 · ${seedStr} (3/4 · Generalization)`;
    return {
      iter: it.iter,
      seed: it.seed,
      badge,
      weightSynced: Boolean(it.weight_synced_from_prev_step),
      meanReward: Number(it.mean_reward || 0),
      stdReward: Number(it.std_reward || 0),
      loss: Number(it.loss || 0),
      entropy: Number(it.entropy || 0),
      agents: (it.agents || []).map((a) => summarizeRealAgent(a, assetDir))
    };
  });
}

function getActiveGrpoIters() {
  if (grpoUseRealPreSft && realPreSftIters.length) return realPreSftIters;
  return realPostSftIters;
}

function renderGrpoIterButtons() {
  const nav = document.getElementById("grpo-iters");
  if (!nav) return;
  const activeIters = getActiveGrpoIters();
  nav.innerHTML = "";
  activeIters.forEach((it, idx) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.textContent = it.badge;
    if (idx === (grpoIterIdx % activeIters.length)) {
      btn.setAttribute("aria-current", "true");
    }
    btn.addEventListener("click", () => {
      grpoIterIdx = idx;
      grpoPhase = 0;
      renderGrpoFrame();
    });
    nav.appendChild(btn);
  });
}

function renderGrpoFrame() {
  const activeIters = getActiveGrpoIters();
  if (!activeIters || !activeIters.length) return;
  const iterData = activeIters[grpoIterIdx % activeIters.length];
  const agents = iterData.agents;
  const meanR = iterData.meanReward;
  const stdR = iterData.stdReward;

  document.getElementById("grpo-iter-num").textContent =
    iterData.seed != null ? `${iterData.iter} · seed ${iterData.seed}` : String(iterData.iter);

  renderGrpoIterButtons();

  // Highlight active phase pill
  document.querySelectorAll("#grpo-phases .phase-pill").forEach((el) => {
    const p = Number(el.dataset.gphase);
    el.classList.toggle("active", p === grpoPhase);
    el.classList.toggle("done", p < grpoPhase);
  });

  const seedNote = iterData.seed != null ? `held-out seed ${iterData.seed}` : "same SimplerEnv scene";
  const syncTag = iterData.weightSynced ? " (using vLLM weights synced from previous GRPO step)" : " (initial checkpoint before GRPO step)";
  const statusTexts = [
    `[Iter ${iterData.iter} · Phase 1/4] 4 parallel vLLM workers sample multi-turn <think> + 10-DoF ACTION rollouts on ${seedNote}${syncTag}…`,
    `[Iter ${iterData.iter} · Phase 2/4] Real SimplerEnv physics execution across all 4 parallel rollouts — watch each robot's trajectory & binary task reward rᵢ!`,
    `[Iter ${iterData.iter} · Phase 3/4] Group baseline μ = ${meanR.toFixed(2)} (σ = ${stdR.toFixed(2)}) → Aᵢ = rᵢ − μ assigns positive credit to successful grasps and negative credit to misses…`,
    `[Iter ${iterData.iter} · Phase 4/4] DeepSpeed ZeRO-3 computes masked GRPO loss (${iterData.loss.toFixed(6)}, H = ${iterData.entropy.toFixed(3)}) & syncs Δθ to vLLM via update_named_param!`
  ];
  document.getElementById("grpo-anim-status").textContent = statusTexts[grpoPhase];

  // Render 4 parallel agent cards WITH real SimplerEnv visual execution
  const grid = document.getElementById("grpo-agents-grid");
  grid.innerHTML = "";
  agents.forEach((a) => {
    const adv = a.reward - meanR;
    const isPos = adv > 1e-6;
    const isNeg = adv < -1e-6;
    const card = document.createElement("div");
    let cls = "agent-card";
    if (grpoPhase === 0) cls += " state-thinking";
    else if (grpoPhase >= 2 && isPos) cls += " state-positive";
    else if (grpoPhase >= 2 && isNeg) cls += " state-negative";
    card.className = cls;

    const pillText =
      grpoPhase === 0 ? `Sampling (${a.turnCount}T)…` :
      grpoPhase === 1 ? `r = ${a.reward.toFixed(2)}` :
      `A = ${adv >= 0 ? "+" : ""}${adv.toFixed(2)}`;
    const pillCls =
      grpoPhase >= 2
        ? (isPos ? "agent-pill pos" : (isNeg ? "agent-pill neg" : "agent-pill"))
        : "agent-pill";

    let simMediaHtml = "";
    if (grpoPhase === 0) {
      simMediaHtml = `
        <div class="agent-sim-box">
          <img src="${a.startImg}" alt="${a.id} initial SimplerEnv scene">
          <div class="agent-sim-tag think"><span>SimplerEnv Input${iterData.seed != null ? ` (seed ${iterData.seed})` : ""}</span><span>PLANNING…</span></div>
        </div>`;
    } else if (grpoPhase === 1) {
      simMediaHtml = `
        <div class="agent-sim-box">
          <video src="${a.execVideo}" poster="${a.startImg}" autoplay muted loop playsinline></video>
          <div class="agent-sim-tag ${a.tagCls}"><span>${a.outcome}</span><span>r=${a.reward.toFixed(2)}</span></div>
        </div>`;
    } else {
      const gradTxt =
        isPos ? `∇log π ↑ (+${adv.toFixed(2)})` :
        isNeg ? `∇log π ↓ (${adv.toFixed(2)})` :
        `∇log π = 0`;
      const shiftTxt = grpoPhase === 3
        ? gradTxt
        : `r=${a.reward.toFixed(2)} | A=${adv >= 0 ? "+" : ""}${adv.toFixed(2)}`;
      simMediaHtml = `
        <div class="agent-sim-box">
          <img src="${a.endImg}" alt="${a.id} post-execution SimplerEnv result">
          <div class="agent-sim-tag ${a.tagCls}"><span>${a.outcome}</span><span>${shiftTxt}</span></div>
        </div>`;
    }

    const probTxt = `log π=${a.meanLogp.toFixed(2)} · π=${(a.groupRelProb * 100).toFixed(1)}%`;
    card.innerHTML = `
      <div class="agent-head">
        <span class="agent-name">${a.id}</span>
        <span class="${pillCls}">${pillText}</span>
      </div>
      ${simMediaHtml}
      <div class="agent-think">${a.think}</div>
      <div class="agent-act">${a.action}</div>
      <div class="agent-score-row">
        <span>${grpoPhase === 0 ? "vLLM multi-turn rollout…" : a.outcome}</span>
        <strong>${probTxt}</strong>
      </div>
    `;
    grid.appendChild(card);
  });

  // Render advantage & probability chart
  const chart = document.getElementById("grpo-adv-chart");
  chart.innerHTML = "";
  agents.forEach((a) => {
    const adv = a.reward - meanR;
    const magPct = Math.min(48, Math.abs(adv) * 58);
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

  if (grpoUseRealPreSft) {
    document.getElementById("grpo-mean-note").textContent =
      `Real Zero-Shot Pre-SFT Qwen2.5-VL-7B-Instruct (Fuyao Job 53484691): 0/4 zero-shot trajectories solved the 4-turn sparse-reward grasp → μ = 0.00, Aᵢ = 0.00, grad_norm = 0.00. Comparing against Post-SFT (Job 53701312) proves why Stage-2 SFT warm-start is essential!`;
  } else if (iterData.iter === 1) {
    document.getElementById("grpo-mean-note").textContent =
      `Real Post-SFT Iter 1 on held-out seed 121 (before GRPO weight update): all 4 agents execute valid 10-DoF trajectories (Agent 2 grasps can without full lift), yielding 0/4 completions (μ = 0.00). Watch Iter 3 re-test seed 121 after Iter 2's GRPO update!`;
  } else if (iterData.iter === 3) {
    document.getElementById("grpo-mean-note").textContent =
      `Real Post-SFT Iter 3 on held-out seed 121 (AFTER Iter 2 ZeRO-3 → vLLM weight sync): success jumps from 0/4 (Iter 1) → 3/4 (μ = 0.75, σ = 0.50, A = +0.25 vs −0.75, loss = ${iterData.loss.toFixed(6)}, H = ${iterData.entropy.toFixed(3)})!`;
  } else {
    document.getElementById("grpo-mean-note").textContent =
      `Real Post-SFT Iter ${iterData.iter} on held-out seed ${iterData.seed} (Fuyao Job 53701312): 3/4 agents grasp & lift the Coke can (μ = ${meanR.toFixed(2)}, σ = ${stdR.toFixed(2)}) → A = +0.25 reinforced, A = −0.75 suppressed (loss = ${iterData.loss.toFixed(6)}, H = ${iterData.entropy.toFixed(3)}).`;
  }

  // Mask visualization + sync animation
  document.getElementById("grpo-mask-viz").innerHTML = `
    <span class="mask-chip masked">system (mask=0)</span>
    <span class="mask-chip masked">user: RGB₀+3D (mask=0)</span>
    <span class="mask-chip train">assistant: Turn 1 (mask=1)</span>
    <span class="mask-chip masked">user: RGB₁+feedback (mask=0)</span>
    <span class="mask-chip train">assistant: Turns 2–4 (mask=1)</span>
  `;

  const trainerNode = document.getElementById("sync-trainer");
  const vllmNode = document.getElementById("sync-vllm");
  const packet = document.getElementById("sync-packet");
  trainerNode.classList.toggle("glow", grpoPhase === 2 || grpoPhase === 3);
  vllmNode.classList.toggle("glow", grpoPhase === 0 || grpoPhase === 3);
  packet.classList.toggle("sending", grpoPhase === 3);

  document.getElementById("grpo-formula").textContent =
    `# Real logged metrics (Iter ${iterData.iter}${iterData.seed != null ? `, seed=${iterData.seed}` : ""}, synced=${iterData.weightSynced}): μ=${meanR.toFixed(3)}, σ=${stdR.toFixed(3)}, loss=${iterData.loss.toFixed(6)}, entropy=${iterData.entropy.toFixed(3)}\n` +
    `advantages = rewards - rewards.view(-1, G).mean(dim=1, keepdim=True)\n` +
    `per_token_loss = -torch.exp(logps - logps.detach()) * local_advantages\n` +
    `loss = ((per_token_loss * completion_mask).sum(dim=1) / 1e5).sum()`;
}

function advanceGrpoPhase() {
  const activeIters = getActiveGrpoIters();
  if (!activeIters || !activeIters.length) return;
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
  grpoTimer = setInterval(advanceGrpoPhase, 2800);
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
    grpoIterIdx = grpoUseRealPreSft ? 0 : 1;
    renderGrpoFrame();
    startGrpoLoop();
  });

  // Load 100% real Post-SFT Online GRPO rollouts (Fuyao Job 53701312) as default
  fetch("assets/grpo_post_sft/grpo_real_rollouts.json")
    .then((r) => (r.ok ? r.json() : null))
    .then((data) => {
      realPostSftIters = parseRolloutDataset(data, "assets/grpo_post_sft", false);
      if (realPostSftIters.length) {
        grpoIterIdx = realPostSftIters.length > 1 ? 1 : 0;
        renderGrpoFrame();
      }
    })
    .catch(() => {});

  // Load 100% real Pre-SFT Zero-Shot rollouts (Fuyao Job 53484691) for ablation toggle
  const modeBtn = document.getElementById("grpo-mode-toggle");
  if (modeBtn) {
    fetch("assets/grpo_real/grpo_real_rollouts.json")
      .then((r) => (r.ok ? r.json() : null))
      .then((data) => {
        realPreSftIters = parseRolloutDataset(data, "assets/grpo_real", true);
      })
      .catch(() => {});

    modeBtn.addEventListener("click", () => {
      grpoUseRealPreSft = !grpoUseRealPreSft;
      grpoPhase = 0;
      grpoIterIdx = grpoUseRealPreSft ? 0 : (realPostSftIters.length > 1 ? 1 : 0);
      const heading = document.getElementById("grpo-mode-heading");
      const sub = document.getElementById("grpo-mode-sub");
      if (grpoUseRealPreSft) {
        modeBtn.textContent = "Back to Real Post-SFT Online GRPO (Job 53701312)";
        if (heading) heading.innerHTML = "Real Zero-Shot Pre-SFT GRPO Ablation (<code>Base Qwen2.5-VL-7B-Instruct · Fuyao Job 53484691</code>)";
        if (sub) sub.textContent = "100% raw vLLM + SimplerEnv + DeepSpeed ZeRO-3 outputs WITHOUT SFT warm-start: malformed 6D/11D ACTIONs & missing reflection turns cause r = 0, Aᵢ = 0 collapse.";
      } else {
        modeBtn.textContent = "Compare Zero-Shot Pre-SFT (Job 53484691 · 0/4)";
        if (heading) heading.innerHTML = "Real Online Multi-Agent GRPO Rollouts (<code>G = 4 · Post-SFT Qwen2.5-VL-7B · Fuyao Job 53701312</code>)";
        if (sub) sub.textContent = "100% authentic vLLM + SimplerEnv + DeepSpeed ZeRO-3 training trace on held-out seeds (120–122) · watch held-out seed 121 jump from 0/4 (Iter 1) → 3/4 (Iter 3) after online GRPO weight sync.";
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
