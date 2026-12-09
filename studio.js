// Interactive Simulation Studio for ReasoningVLM (SFT + Multi-Step Online GRPO)

const TASKS = {
  move_near: {
    title: "google_robot_move_near_v0",
    instruction: "move blue plastic bottle near coke can",
    objects: [
      { id: "bottle", label: "blue_plastic_bottle", pos: [0.46, 0.12, 0.08], size: [0.06, 0.06, 0.16], color: "#ff8e7a", movable: true },
      { id: "coke", label: "coke_can", pos: [0.48, -0.14, 0.06], size: [0.065, 0.065, 0.12], color: "#c79cff", movable: false },
      { id: "pepsi", label: "pepsi_can", pos: [0.34, -0.02, 0.06], size: [0.065, 0.065, 0.12], color: "#6e8b80", movable: false }
    ],
    initGripper: [0.28, 0.02, 0.28],
    turns: [
      {
        label: "Turn 1 · Pre-grasp approach",
        think:
          "<think>\n" +
          "The blue plastic bottle is at [0.460, 0.120, 0.080] with height 0.160m and width 0.060m (< 0.10m max gripper opening).\n" +
          "The coke can is at [0.480, -0.140, 0.060]. A pepsi can sits between them at [0.340, -0.020, 0.060], so I should approach from above.\n" +
          "Step 1: Move open gripper directly above the blue plastic bottle at z = 0.210 with longitudinal axis [0, 0, -1] (pointing down) and binormal [0, 1, 0].\n" +
          "</think>",
        action: [0.460, 0.120, 0.210, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 0],
        objPos: [0.460, 0.120, 0.080],
        reward: 0.25,
        done: false,
        steps: 14,
        feedback: "No collision or misalignment observed. Gripper is positioned 0.13m above blue_plastic_bottle. Proceed to descend and grasp."
      },
      {
        label: "Turn 2 · Descend & close gripper",
        think:
          "<think>\n" +
          "From the updated RGB and scene info, the gripper is aligned over the blue plastic bottle at [0.460, 0.120, 0.210].\n" +
          "Now descend to the bottle center height z = 0.095 and close the fingers (gripper = 1) while keeping longitudinal [0, 0, -1] and binormal [0, 1, 0].\n" +
          "</think>",
        action: [0.460, 0.120, 0.095, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 1],
        objPos: [0.460, 0.120, 0.080],
        reward: 0.58,
        done: false,
        steps: 18,
        feedback: "Grasp secured on blue_plastic_bottle. No neighboring cans disturbed. Next: lift clear of pepsi_can and transport toward coke_can."
      },
      {
        label: "Turn 3 · Lift & transport near coke can",
        think:
          "<think>\n" +
          "The bottle is rigidly attached to the closed gripper. To avoid colliding with the pepsi can at [0.340, -0.020, 0.060] and coke can at [0.480, -0.140, 0.060],\n" +
          "I will keep the gripper closed (1) and translate to [0.480, -0.055, 0.165] (0.085m left of coke_can, clear of the tabletop).\n" +
          "</think>",
        action: [0.480, -0.055, 0.165, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 1],
        objPos: [0.480, -0.055, 0.145],
        reward: 0.84,
        done: false,
        steps: 22,
        feedback: "Bottle transported safely near coke_can at y = -0.055 without knocking over obstacles. Lower and release."
      },
      {
        label: "Turn 4 · Lower & release",
        think:
          "<think>\n" +
          "The bottle is directly beside the coke can. Lower to z = 0.095 and open the gripper (0) so the bottle rests stably within 0.09m of the coke can.\n" +
          "</think>",
        action: [0.480, -0.055, 0.095, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 0],
        objPos: [0.480, -0.055, 0.080],
        reward: 1.0,
        done: true,
        steps: 12,
        feedback: "the task succeed! (SimplerEnv done=True, episode reward = 1.00)"
      }
    ]
  },

  pick_coke: {
    title: "google_robot_pick_coke_can",
    instruction: "pick coke can",
    objects: [
      { id: "coke", label: "coke_can (horizontal)", pos: [0.44, 0.04, 0.035], size: [0.12, 0.065, 0.065], color: "#ff8e7a", movable: true }
    ],
    initGripper: [0.26, -0.08, 0.25],
    turns: [
      {
        label: "Turn 1 · Align binormal ⊥ can axis",
        think:
          "<think>\n" +
          "The coke can lies horizontally at [0.440, 0.040, 0.035] with longitudinal axis [1, 0, 0] (length 0.120m > 0.10m max opening, diameter 0.065m < 0.10m).\n" +
          "To grasp across the narrow diameter, the gripper binormal axis must be perpendicular to the can's longitudinal axis → binormal = [0, 1, 0], longitudinal = [0, 0, -1].\n" +
          "Move open gripper to pre-grasp pose [0.440, 0.040, 0.150].\n" +
          "</think>",
        action: [0.440, 0.040, 0.150, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 0],
        objPos: [0.440, 0.040, 0.035],
        reward: 0.30,
        done: false,
        steps: 16,
        feedback: "Gripper aligned directly above the coke can center with binormal perpendicular to the cylinder axis."
      },
      {
        label: "Turn 2 · Descend to can center",
        think:
          "<think>\n" +
          "Keep gripper open (0) while descending vertically to z = 0.042 so the fingers straddle the can without pushing it sideways.\n" +
          "</think>",
        action: [0.440, 0.040, 0.042, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 0],
        objPos: [0.440, 0.040, 0.035],
        reward: 0.52,
        done: false,
        steps: 11,
        feedback: "Fingers straddle the coke can cleanly. Execute standalone gripper-close step."
      },
      {
        label: "Turn 3 · Close gripper (standalone step)",
        think:
          "<think>\n" +
          "Gripper opening/closing should be a standalone step. Hold position [0.440, 0.040, 0.042] and set gripper = 1.\n" +
          "</think>",
        action: [0.440, 0.040, 0.042, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 1],
        objPos: [0.440, 0.040, 0.035],
        reward: 0.74,
        done: false,
        steps: 8,
        feedback: "Coke can grasped firmly (is_grasped=True). Lift vertically along +z."
      },
      {
        label: "Turn 4 · Lift can above table",
        think:
          "<think>\n" +
          "Lift the grasped coke can vertically by +0.18m to z = 0.220 while keeping gripper closed (1).\n" +
          "</think>",
        action: [0.440, 0.040, 0.220, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 1],
        objPos: [0.440, 0.040, 0.210],
        reward: 1.0,
        done: true,
        steps: 14,
        feedback: "the task succeed! (lifted_object_significantly=True, reward = 1.00)"
      }
    ]
  },

  open_drawer: {
    title: "google_robot_open_drawer",
    instruction: "open middle drawer",
    objects: [
      { id: "handle", label: "middle_drawer_handle", pos: [0.56, 0.0, 0.22], size: [0.03, 0.14, 0.025], color: "#ff8e7a", movable: true },
      { id: "cabinet", label: "drawer_cabinet", pos: [0.64, 0.0, 0.22], size: [0.16, 0.34, 0.36], color: "#6e8b80", movable: false }
    ],
    initGripper: [0.30, 0.05, 0.28],
    turns: [
      {
        label: "Turn 1 · Approach handle horizontally",
        think:
          "<think>\n" +
          "The middle drawer handle is at [0.560, 0.000, 0.220] with its long bar along y. Unlike table-top objects, I should approach horizontally along +x.\n" +
          "Set longitudinal = [1, 0, 0] (pointing forward toward handle) and binormal = [0, 0, 1] (opening vertically to clamp the horizontal bar). Pre-grasp at x = 0.490.\n" +
          "</think>",
        action: [0.490, 0.000, 0.220, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0],
        objPos: [0.560, 0.000, 0.220],
        reward: 0.28,
        done: false,
        steps: 17,
        feedback: "Gripper is aligned 0.07m in front of middle_drawer_handle. Advance to x = 0.555 and close."
      },
      {
        label: "Turn 2 · Engage & grasp handle",
        think:
          "<think>\n" +
          "Move forward to [0.555, 0.000, 0.220] and close the gripper (1) around the horizontal drawer handle bar.\n" +
          "</think>",
        action: [0.555, 0.000, 0.220, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1],
        objPos: [0.560, 0.000, 0.220],
        reward: 0.62,
        done: false,
        steps: 10,
        feedback: "Handle grasped cleanly without cabinet collision. Pull straight back along -x."
      },
      {
        label: "Turn 3 · Pull drawer open along -x",
        think:
          "<think>\n" +
          "Keep gripper closed (1) and pull horizontally along -x from x = 0.555 to x = 0.380 while holding y = 0.000, z = 0.220.\n" +
          "</think>",
        action: [0.380, 0.000, 0.220, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1],
        objPos: [0.385, 0.000, 0.220],
        reward: 1.0,
        done: true,
        steps: 19,
        feedback: "the task succeed! (drawer joint qpos >= threshold, reward = 1.00)"
      }
    ]
  }
};

const GRPO_SNAPSHOTS = {
  early: {
    summary: "mean(r) = 0.09 · std = 0.87 · 2/8 succeeded · 1 length penalty",
    rollouts: [
      { id: "G1", reward: 1.00, note: "4-turn success (move near)" },
      { id: "G2", reward: 0.42, note: "grasped but dropped short" },
      { id: "G3", reward: 0.15, note: "misaligned binormal axis" },
      { id: "G4", reward: 1.00, note: "3-turn direct success" },
      { id: "G5", reward: -0.05, note: "knocked pepsi_can" },
      { id: "G6", reward: 0.20, note: "reached pre-grasp only" },
      { id: "G7", reward: -2.00, note: "length > 9800 tokens (-2 penalty)" },
      { id: "G8", reward: 0.00, note: "missing ACTION: line" }
    ]
  },
  mid: {
    summary: "mean(r) = 0.69 · std = 0.35 · 5/8 succeeded · 0 length penalties",
    rollouts: [
      { id: "G1", reward: 1.00, note: "4-turn success" },
      { id: "G2", reward: 1.00, note: "recovered after Turn 2 reflection" },
      { id: "G3", reward: 0.45, note: "close to goal, didn't release" },
      { id: "G4", reward: 1.00, note: "3-turn success" },
      { id: "G5", reward: 0.12, note: "minor grasp slip" },
      { id: "G6", reward: 1.00, note: "4-turn success" },
      { id: "G7", reward: 0.95, note: "placed at edge of threshold" },
      { id: "G8", reward: 0.02, note: "collision on lateral swing" }
    ]
  },
  late: {
    summary: "mean(r) = 0.92 · std = 0.19 · 7/8 succeeded · crisp 10-DoF actions",
    rollouts: [
      { id: "G1", reward: 1.00, note: "3-turn clean success" },
      { id: "G2", reward: 1.00, note: "4-turn clean success" },
      { id: "G3", reward: 1.00, note: "4-turn clean success" },
      { id: "G4", reward: 1.00, note: "3-turn clean success" },
      { id: "G5", reward: 1.00, note: "4-turn clean success" },
      { id: "G6", reward: 0.38, note: "slight z-offset miss" },
      { id: "G7", reward: 1.00, note: "3-turn clean success" },
      { id: "G8", reward: 1.00, note: "4-turn clean success" }
    ]
  }
};

const CONTRACT_PROMPT = `Scene information:
object:blue_plastic_bottle. 3D positions (x,y,z):[0.460,0.120,0.080].
  dimensions (length, width, height): [0.060,0.060,0.160].
  Longitudinal axis: [0.000,0.000,-1.000]. Normal: [1.000,0.000,0.000]. Binormal: [0.000,1.000,0.000].
object:coke_can. 3D positions (x,y,z):[0.480,-0.140,0.060]. ...
Robot gripper. 3D coordinate (x,y,z): [0.280,0.020,0.280].
  Longitudinal axis: [0.000,0.000,-1.000]. Binormal: [0.000,1.000,0.000].

moving forward: +x direction | moving up: +z direction | moving left: +y coordinate
The task: move blue plastic bottle near coke can.
Output a standalone line starting strictly with \`ACTION:\` in shape of 10:
  ACTION: np.array([x, y, z, long_x, long_y, long_z, binorm_x, binorm_y, binorm_z, open_or_close])
<think>Your thinking process here</think><answer>Your answer here</answer>`;

// State
let currentTaskKey = "move_near";
let currentTurnIdx = 0;
let playTimer = null;
let yaw = -0.68;
let pitch = 0.48;
let dragging = false;
let lastMouse = null;

function fmtArr(arr) {
  return "[" + arr.map((v) => Number(v).toFixed(3)).join(", ") + "]";
}

function project3D(p, w, h) {
  const cx = p[0] - 0.45;
  const cy = p[1] - 0.0;
  const cz = p[2] - 0.12;
  const cosY = Math.cos(yaw), sinY = Math.sin(yaw);
  const cosP = Math.cos(pitch), sinP = Math.sin(pitch);

  const rx = cx * cosY - cy * sinY;
  const ry = cx * sinY + cy * cosY;
  const rz = cz;

  const y2 = ry * cosP - rz * sinP;
  const z2 = ry * sinP + rz * cosP;

  const scale = 980 / (1.35 + y2 * 0.9);
  return { x: w * 0.5 + rx * scale, y: h * 0.56 - z2 * scale, depth: y2 };
}

function drawLine3D(ctx, a, b, w, h, color, width = 2, dash = []) {
  const pa = project3D(a, w, h);
  const pb = project3D(b, w, h);
  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.setLineDash(dash);
  ctx.beginPath();
  ctx.moveTo(pa.x, pa.y);
  ctx.lineTo(pb.x, pb.y);
  ctx.stroke();
  ctx.restore();
}

function drawBox3D(ctx, center, size, w, h, fill, stroke, label) {
  const [dx, dy, dz] = size.map((s) => s / 2);
  const [x, y, z] = center;
  const pts = [
    [x - dx, y - dy, z - dz], [x + dx, y - dy, z - dz],
    [x + dx, y + dy, z - dz], [x - dx, y + dy, z - dz],
    [x - dx, y - dy, z + dz], [x + dx, y - dy, z + dz],
    [x + dx, y + dy, z + dz], [x - dx, y + dy, z + dz]
  ].map((p) => project3D(p, w, h));

  const faces = [
    [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]
  ];
  ctx.save();
  ctx.fillStyle = fill;
  ctx.strokeStyle = stroke;
  ctx.lineWidth = 1.5;
  for (const f of faces) {
    ctx.beginPath();
    ctx.moveTo(pts[f[0]].x, pts[f[0]].y);
    for (let i = 1; i < f.length; i++) ctx.lineTo(pts[f[i]].x, pts[f[i]].y);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
  }
  const top = project3D([x, y, z + dz + 0.03], w, h);
  ctx.fillStyle = "#e8fbf1";
  ctx.font = "600 12px ui-monospace, monospace";
  ctx.textAlign = "center";
  ctx.fillText(label, top.x, top.y);
  ctx.restore();
}

function drawWorkspace() {
  const canvas = document.getElementById("workspace-canvas");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const w = canvas.width, h = canvas.height;
  const task = TASKS[currentTaskKey];
  const turn = task.turns[currentTurnIdx];

  ctx.clearRect(0, 0, w, h);

  // Tabletop grid (z = 0)
  for (let gx = 0.2; gx <= 0.72; gx += 0.065) {
    drawLine3D(ctx, [gx, -0.26, 0], [gx, 0.26, 0], w, h, "rgba(159, 224, 190, 0.14)", 1);
  }
  for (let gy = -0.26; gy <= 0.27; gy += 0.065) {
    drawLine3D(ctx, [0.2, gy, 0], [0.72, gy, 0], w, h, "rgba(159, 224, 190, 0.14)", 1);
  }

  // Coordinate frame triad at origin corner
  drawLine3D(ctx, [0.22, -0.22, 0.005], [0.30, -0.22, 0.005], w, h, "#ff8e7a", 2);
  drawLine3D(ctx, [0.22, -0.22, 0.005], [0.22, -0.14, 0.005], w, h, "#39d898", 2);
  drawLine3D(ctx, [0.22, -0.22, 0.005], [0.22, -0.22, 0.085], w, h, "#8bceff", 2);

  // Draw objects (update movable object position for current turn)
  for (const obj of task.objects) {
    const pos = obj.movable ? turn.objPos : obj.pos;
    drawBox3D(ctx, pos, obj.size, w, h, obj.color + "33", obj.color, obj.label);
  }

  // Draw tracked path up to current turn
  const waypoints = [task.initGripper, ...task.turns.slice(0, currentTurnIdx + 1).map((t) => t.action.slice(0, 3))];
  for (let i = 0; i < waypoints.length - 1; i++) {
    drawLine3D(ctx, waypoints[i], waypoints[i + 1], w, h, "#39d898", 3);
  }

  // Current gripper start of this turn
  const currPos = currentTurnIdx === 0 ? task.initGripper : task.turns[currentTurnIdx - 1].action.slice(0, 3);
  const targetPos = turn.action.slice(0, 3);
  const longAxis = turn.action.slice(3, 6);
  const binormAxis = turn.action.slice(6, 9);

  // Dashed vector from current gripper to target
  drawLine3D(ctx, currPos, targetPos, w, h, "#ffcf72", 2, [6, 4]);

  // Draw gripper marker (start)
  const pCurr = project3D(currPos, w, h);
  ctx.fillStyle = "#8bceff";
  ctx.beginPath();
  ctx.arc(pCurr.x, pCurr.y, 7, 0, Math.PI * 2);
  ctx.fill();

  // Draw 10-DoF target pose + approach/binormal axes
  const pTgt = project3D(targetPos, w, h);
  ctx.fillStyle = "#ffcf72";
  ctx.beginPath();
  ctx.arc(pTgt.x, pTgt.y, 8, 0, Math.PI * 2);
  ctx.fill();

  const scaleAxis = 0.065;
  drawLine3D(
    ctx,
    targetPos,
    [targetPos[0] + longAxis[0] * scaleAxis, targetPos[1] + longAxis[1] * scaleAxis, targetPos[2] + longAxis[2] * scaleAxis],
    w, h, "#ffcf72", 2.5
  );
  drawLine3D(
    ctx,
    [targetPos[0] - binormAxis[0] * 0.04, targetPos[1] - binormAxis[1] * 0.04, targetPos[2] - binormAxis[2] * 0.04],
    [targetPos[0] + binormAxis[0] * 0.04, targetPos[1] + binormAxis[1] * 0.04, targetPos[2] + binormAxis[2] * 0.04],
    w, h, "#39d898", 2.5
  );

  // HUD overlay
  ctx.fillStyle = "rgba(12, 33, 26, 0.85)";
  ctx.fillRect(14, 14, 340, 52);
  ctx.strokeStyle = "#3b5f51";
  ctx.strokeRect(14, 14, 340, 52);
  ctx.fillStyle = "#9fe0be";
  ctx.font = "700 12px ui-monospace, monospace";
  ctx.fillText(`ENV: ${task.title}`, 26, 35);
  ctx.fillStyle = "#ffffff";
  ctx.font = "500 12px ui-monospace, monospace";
  ctx.fillText(`CMD: "${task.instruction}"`, 26, 54);
}

function renderWorkbench() {
  const task = TASKS[currentTaskKey];
  const turn = task.turns[currentTurnIdx];
  const turnsNav = document.getElementById("sim-turns");

  turnsNav.innerHTML = "";
  task.turns.forEach((t, idx) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.textContent = t.label;
    btn.setAttribute("aria-pressed", String(idx === currentTurnIdx));
    btn.addEventListener("click", () => {
      stopAutoplay();
      currentTurnIdx = idx;
      renderWorkbench();
    });
    turnsNav.appendChild(btn);
  });

  document.getElementById("sim-status").textContent =
    `${task.title} · Turn ${currentTurnIdx + 1}/${task.turns.length} · ` +
    `${turn.done ? "SUCCESS (reward = 1.00)" : `dense_reward = ${turn.reward.toFixed(2)}`} · ${turn.steps} physics substeps`;

  document.getElementById("sim-turn-badge").textContent = turn.label;
  document.getElementById("sim-think").textContent = turn.think;
  document.getElementById("sim-feedback").textContent = turn.feedback;

  const actStr = `ACTION: np.array([${turn.action.map((v, i) => (i === 9 ? v : v.toFixed(3))).join(", ")}])`;
  document.getElementById("sim-action").textContent = actStr;

  const gripState = turn.action[9] === 1 ? "1 (CLOSE)" : "0 (OPEN)";
  document.getElementById("sim-breakdown").innerHTML = `
    <div class="action-kv"><span>Target XYZ (m)</span><code>${fmtArr(turn.action.slice(0, 3))}</code></div>
    <div class="action-kv"><span>Longitudinal Axis</span><code>${fmtArr(turn.action.slice(3, 6))}</code></div>
    <div class="action-kv"><span>Binormal Axis</span><code>${fmtArr(turn.action.slice(6, 9))}</code></div>
    <div class="action-kv"><span>Gripper Command</span><code>${gripState}</code></div>
  `;

  const prevPos = currentTurnIdx === 0 ? task.initGripper : task.turns[currentTurnIdx - 1].action.slice(0, 3);
  const delta = turn.action.slice(0, 3).map((v, i) => Math.max(-0.03, Math.min(0.03, v - prevPos[i])));
  const mappedGrip = turn.action[9] === 0 ? -1.0 : 1.0;
  document.getElementById("sim-controller").textContent =
    `calculate_delta_action(env, target):\n` +
    `  step_1 delta_action = [${delta.map((v) => v.toFixed(3)).join(", ")}, 0.000, 0.000, 0.000, ${mappedGrip.toFixed(1)}]\n` +
    `  substeps_executed   = ${turn.steps} / 50 (tolerance < 0.005)\n` +
    `  env_done            = ${turn.done}\n` +
    `  step_reward         = ${turn.reward.toFixed(3)}`;

  document.getElementById("sim-telemetry").innerHTML = `
    <div class="telemetry-pill"><span>Turn</span><strong>${currentTurnIdx + 1} / ${task.turns.length}</strong></div>
    <div class="telemetry-pill"><span>Gripper</span><strong>${gripState}</strong></div>
    <div class="telemetry-pill"><span>Substeps</span><strong>${turn.steps} / 50</strong></div>
    <div class="telemetry-pill"><span>Reward</span><strong>${turn.reward.toFixed(2)}</strong></div>
  `;

  drawWorkspace();
}

function stopAutoplay() {
  if (playTimer !== null) {
    clearInterval(playTimer);
    playTimer = null;
    const playBtn = document.getElementById("sim-play");
    if (playBtn) playBtn.textContent = "Run episode";
  }
}

function renderGRPO() {
  const key = document.getElementById("grpo-step-select").value;
  const snap = GRPO_SNAPSHOTS[key];
  const mean = snap.rollouts.reduce((a, r) => a + r.reward, 0) / snap.rollouts.length;
  document.getElementById("grpo-summary").textContent = snap.summary;

  const barsEl = document.getElementById("grpo-bars");
  barsEl.innerHTML = "";
  for (const r of snap.rollouts) {
    const adv = r.reward - mean;
    const pct = Math.max(4, Math.min(100, ((r.reward + 2.0) / 3.0) * 100));
    const cls = r.reward >= 0.85 ? "grpo-pos" : r.reward >= 0 ? "grpo-mid" : "grpo-neg";
    const row = document.createElement("div");
    row.className = "grpo-row";
    row.innerHTML = `
      <strong>${r.id}</strong>
      <div>
        <div class="grpo-track"><div class="grpo-fill ${cls}" style="width:${pct}%"></div></div>
        <small style="color:#a4c5b5">${r.note}</small>
      </div>
      <div class="grpo-meta">r=${r.reward.toFixed(2)} · A=${adv >= 0 ? "+" : ""}${adv.toFixed(2)}</div>
    `;
    barsEl.appendChild(row);
  }

  document.getElementById("grpo-mask-viz").innerHTML = `
    <span class="mask-chip masked">system (mask=0)</span>
    <span class="mask-chip masked">user: RGB₀ + 3D state (mask=0)</span>
    <span class="mask-chip train">assistant: Turn 1 &lt;think&gt;+ACTION (mask=1)</span>
    <span class="mask-chip masked">user: RGB₁ + reflection (mask=0)</span>
    <span class="mask-chip train">assistant: Turn 2 &lt;think&gt;+ACTION (mask=1)</span>
    <span class="mask-chip masked">user: task succeed! (mask=0)</span>
  `;

  document.getElementById("grpo-formula").textContent =
    `# src/open_r1/trainer/grpo_trainer_vllm.py\n` +
    `advantages = rewards - rewards.view(-1, G).mean(dim=1, keepdim=True)\n` +
    `per_token_loss = -torch.exp(logps - logps.detach()) * local_advantages\n` +
    `loss = ((per_token_loss * completion_mask).sum(dim=1) / 1e5).sum()`;
}

function initStudio() {
  // Tab switching
  const tabs = document.querySelectorAll('[role="tab"]');
  const panels = document.querySelectorAll("[data-panel]");
  tabs.forEach((tab) => {
    tab.addEventListener("click", () => {
      const target = tab.dataset.tab;
      tabs.forEach((t) => t.setAttribute("aria-selected", String(t === tab)));
      panels.forEach((p) => { p.hidden = p.dataset.panel !== target; });
      if (target === "workbench") drawWorkspace();
    });
  });

  // Task selector & controls
  document.getElementById("sim-task").addEventListener("change", (e) => {
    stopAutoplay();
    currentTaskKey = e.target.value;
    currentTurnIdx = 0;
    renderWorkbench();
  });

  document.getElementById("sim-next").addEventListener("click", () => {
    stopAutoplay();
    const task = TASKS[currentTaskKey];
    currentTurnIdx = (currentTurnIdx + 1) % task.turns.length;
    renderWorkbench();
  });

  document.getElementById("sim-reset").addEventListener("click", () => {
    stopAutoplay();
    currentTurnIdx = 0;
    renderWorkbench();
  });

  document.getElementById("sim-play").addEventListener("click", () => {
    const btn = document.getElementById("sim-play");
    if (playTimer !== null) {
      stopAutoplay();
      return;
    }
    const task = TASKS[currentTaskKey];
    currentTurnIdx = 0;
    renderWorkbench();
    btn.textContent = "Pause";
    playTimer = setInterval(() => {
      if (currentTurnIdx + 1 >= task.turns.length) {
        stopAutoplay();
        return;
      }
      currentTurnIdx += 1;
      renderWorkbench();
    }, 1500);
  });

  // 3D orbit drag
  const canvas = document.getElementById("workspace-canvas");
  canvas.addEventListener("pointerdown", (e) => {
    dragging = true;
    lastMouse = { x: e.clientX, y: e.clientY };
    canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener("pointermove", (e) => {
    if (!dragging || !lastMouse) return;
    yaw += (e.clientX - lastMouse.x) * 0.008;
    pitch = Math.max(0.12, Math.min(1.35, pitch + (e.clientY - lastMouse.y) * 0.006));
    lastMouse = { x: e.clientX, y: e.clientY };
    drawWorkspace();
  });
  canvas.addEventListener("pointerup", () => { dragging = false; lastMouse = null; });
  canvas.addEventListener("pointercancel", () => { dragging = false; lastMouse = null; });

  // GRPO & Contract tabs
  document.getElementById("grpo-step-select").addEventListener("change", renderGRPO);
  document.getElementById("contract-prompt").textContent = CONTRACT_PROMPT;

  renderWorkbench();
  renderGRPO();
}

document.addEventListener("DOMContentLoaded", initStudio);
