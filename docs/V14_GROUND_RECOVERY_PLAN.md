# ScaleBFM `v14_ground_recovery` — Zero-Regression Ground Interaction & BFM-Native Fall-to-Stand Recovery Plan (v2.1)

> **Status**: v2.1 — **`APPROVE_WITH_MINOR_NOTES` (All 7 P0 Blockers, 8 P1 Major Findings, 3 P2 Notes & Final 2 Math Notes Closed)** by Independent Zero-Memory `Gemini Neon (XHigh)` Audit  
> **Base Policy**: `v13_responsive_causal` (`model_36000.pt`, 96/96 500 Hz MuJoCo acceptance, Thor TRT FP16 `0.967 ms` / `1034 Hz`)  
> **Target Hardware**: Tiangong 3 (29-DoF, parallel ankle ±50 Nm, 91 Nm waist, `3000 W / 40 A` DC bus + 5-branch limits) + PICO 4 Ultra & 2 Ankle Trackers  
> **Compute Target**: `pro6000-1` GPU 0 (1× RTX PRO 6000 Blackwell 96 GB, CUDA Graph `EnvFullStepGraph`)  
> **ONNX / Deployment Contract**: **100% unchanged** (`ScaleBfmDeployModule`, 8-mode table, `BFM_CONTEXT_SIZE=3`, `future_idx` 6 slots, 29-DoF `kp/kd/effort/action_scale`).

---

## 1. Motivation & Real-Hardware Root Cause

Real hardware validation of `v13_responsive_causal` (`20261225_204255_thor_hw`, 71.2 s LIVE) verified rock-solid upright teleop (`STANDBY tilt 0.59°–0.77°`, `LIVE tilt p50=3.8° / p95=11.1°`, `fsm_ms p50=2.99 ms`, `power max 2214 W / 0 clips`), and clean descent into a `0.46 m` double-knee kneel (`knee=129°`, `ROB pitch=+1.4°`). Three capability boundaries were exposed:

1. **Kneel-with-Arm-Raise Balance Boundary (`t=184–186 s`)**: Raising both arms while double-knee kneeling shifted CoM forward past the narrow knee-support line (aggravated by `kinematic_z_floor_m=0.50 m`, already lowered to `0.45 m` in PR #48). Training data had very few double-knee kneel + high arm-raise / overhead reach transitions.
2. **Thin Ground-Interaction Coverage (`sys0_heft_mix`)**: In the current `16,824`-clip training mix, all-fours (`475` clips / `1.15%`) and prone/lying/crawl (`316` clips / `0.97%`) are sparse, and flat-floor L-sit (`pelvis_z ∈ [0.185, 0.27] m`, upright torso, legs extended flat) is essentially `0%`. Meanwhile, the full `319,516`-clip Tiangong 3 `memmap_bank/train` contains **`1,216` all-fours clips** and **`1,188` prone/lying/crawl-to-stand clips** (`md_ground`, `snap__gp_*`, AMASS), and offline `Kimodo-SOMA-RP-v1.2` can synthesize clean flat-floor L-sit ↔ stand and kneel-arm-raise sequences.
3. **No BFM-Native Fall-to-Stand Recovery**: Today, a fall triggers `STOP` (requiring switch to separate `SDK-A` with mismatched `kp/kd` and stance). In `v14`, we teach ScaleBFM **natively inside the same Transformer** to recover smoothly from arbitrary fallen states (supine, prone, side-lying, kneel-forward-topple, collapsed floor-sit) onto an upright standing/teleop reference under real `2700 W / 38 A / 22 A / 18 A` limits—**with ZERO regression on any `v13` capability**.

---

## 2. Hard Zero-Regression Invariants (Non-Negotiable)

Every design choice in `v14` enforces these invariants so `v13`'s upright teleop, walking, squatting, 240 N push rejection, 12 kg box carry, dual-5 kg kneel, waist anti-wobble, small hops, and 8-mode generalization **cannot degrade**:

1. **Zero Data Deletion**: 100% of `sys0_heft_mix` (`16,824` clips / `4,629,614` frames) is retained verbatim.
2. **Provably Bounded Ground/Recovery Rollout Share (`>= 76%` Upright Base Preserved)** *(closes P1-1)*:
   - New Ground & Recovery clips make up **12–14%** of the combined motion bank (`~2,300–2,700` sanitized clips added to `16,824`).
   - In `commands.py:update_adaptive_sampling()`, notice `target = (1 - alpha) * (fail_rate + 0.05) + alpha` is already `<= 1.04`. Raising `adaptive_alpha = 0.50` AND clamping `motion_sampling_prob` to **`[0.50, 1.05]`** bounds the maximum weight ratio between hardest new clip and easiest base clip to `<= 2.0×` (guaranteeing `sys0_heft_mix` keeps **`>= 76%`** of non-recovery clip traffic instead of collapsing to `53%` under a `4.16×` ratio!).
   - Exclude recovery episodes from **BOTH** `_fail_counts` (`failed_mask = m1 & terminated & (~self._is_recovery_env)`) **AND** `_visit_counts` (`visit_mask = m1 & (~want_rec)`) so upright walking clips sampled as recovery targets never have their failure rate inflated OR diluted.
3. **Exact Zero Perturbation to Normal-Env Rewards & Terminations**:
   - `RecoveryCoarseProgressReward` is strictly multiplied by `cmd.recovery_grace_alpha()` (`0.0` on all ~88% non-recovery envs).
   - Recovery-only gating of `motion_body_lin_vel`, `motion_body_ang_vel`, `waist_joint_tracking`, `symmetric_pose_balance`, `bimanual_pinch_consistency`, `torso_wobble_suppression`, and `waist_smoothness` uses `cmd.recovery_hold_alpha()` / `cmd.in_recovery_grace()`, which is **exact `0.0` / `False`** on all non-recovery envs.
   - `bad_global_body_pos` keeps exact `threshold = 0.5 m` on all non-recovery envs and after grace expiry.
   - `ArmHipClearancePenalty` (`-7.0`) uses a lowered height ramp `clamp((ref_pelvis_z - 0.24) / 0.22, 0.15, 1.0)`, keeping exact **`1.0×`** for ALL standing, walking, crouching, heavy-box carry, AND **double-knee kneeling (`ref_pelvis_z >= 0.46 m`)**, relaxing toward `0.15×` only on floor-contact poses (`< 0.35 m`, L-sit/prone) and `in_recovery_grace` *(closes P1-6)*.
   - `ParallelAnkleMotorAndSingularityPenalty` (`-0.15`), `joint_limit` (`-10.0`), `action_rate_l2`, `action_acc_l2`, `joint_acc_l2`, `normalized_torque_barrier`, `mechanical_power_cot`, and all 4 power-limit barrier rewards remain active at **100% normal semantics** (with `PowerLimitedJointPositionAction` hard `2700 W / 38 A / 22 A / 18 A` limits always enforced physically).
4. **Zero ONNX / Architecture Change**: Identical 7 observation groups, identical 8-mode table (`excluded_mode_indices=(4,)`), identical `BFM_CONTEXT_SIZE=3`, identical `ScaleBfmDeployModule` ONNX export.

---

## 3. Dataset Curation & Per-Frame Physics Sanitization (`sys0_heft_ground_v14`)

### 3.1 Composition

| Partition | Source | Target Clip Count | Share of Bank | Purpose |
| :--- | :--- | :---: | :---: | :--- |
| **Base (`sys0_heft_mix`)** | Existing `v13` bank (100% verbatim) | `16,824` | `~86.5%` | Preserve all walking, teleop, HEFT carry, kneel, jumps, 8-mode skills |
| **Cat A: All-Fours / Crawl** | `memmap_bank/train` (`1,216` scanned candidates) | `~1,000` | `~5.1%` | Hands+knees locomotion, kneel↔all-fours transitions, floor weight transfer |
| **Cat B: Prone / Supine / Getup** | `memmap_bank/train` (`1,188` scanned: `md_ground`, `snap__gp_*`, AMASS) | `~1,000` | `~5.1%` | Lie-down ↔ roll ↔ pushup ↔ kneel ↔ stand transitions |
| **Cat C1: Flat-Floor L-Sit (Mocap)** | Curated true flat-floor subset from `lsit_curated_v1` + `md_ground` (verified on Tiangong 3 geometry: `pelvis_z ∈ [0.185, 0.27] m`) | `~60–80` | `~0.4%` | Real human floor-sit ↔ stand mechanics (excluding raised-mat / 0.30+ m stool clips) |
| **Cat C2: Kimodo Synthetic Pack** | Offline `Kimodo-SOMA-RP-v1.2` → `Retarget_X` (Tiangong 3 29-DoF) | `~250–350` | `~1.6%` | (1) Flat-floor L-sit ↔ stand (`pelvis_z ∈ [0.185, 0.27] m`) with hand push-off (L/R/sym); (2) Double-knee kneel (`0.45 m`) + high bilateral/unilateral arm raises & reaches |
| **Cat D: Kneel-Arm-Raise Real Mocap** | Filtered from `memmap_bank/train` (`pelvis_z ∈ [0.38, 0.56] m`, wrist above shoulder) | `~200–300` | `~1.3%` | High-CoM kneeling balance directly targeting `20261225_204255` failure |
| **Total `sys0_heft_ground_v14`** | Combined memmap bank (`train` + strictly disjoint 10% `test_ground_v14`) | **`~19,400`** | **`100%`** | Balanced ground + recovery without diluting upright prior |

### 3.2 Mandatory Per-Frame Physics Sanitizer *(closes P0-6 & P1-8)*

Every candidate clip (real mocap or Kimodo-retargeted) MUST pass per-frame checks evaluated against Tiangong 3's exact capsule/sphere contact geometry (`tiangong_capsule_collision.py`, where flat-floor L-sit physically rests at **`pelvis_z = 0.188–0.268 m`**, never `0.11–0.14 m` underground!):
1. **Finite & Length**: Zero NaN/Inf; length `>= 75 frames` (`1.5 s` at 50 Hz).
2. **Kinematic Sanity**: `max(|joint_vel|) <= 18.0 rad/s`, `max(||root_lin_vel||) <= 4.5 m/s`, `max(||root_ang_vel||) <= 12.0 rad/s`.
3. **Per-Frame Clearance-Adjusted Floor Contact Sanity**:
   - Compute exact lowest contact surface `z_surf(t) = min_k (p_end_w(t, k)_z - r_k)` across all ~20 Tiangong 3 contact primitives (feet heel/toe, knees, pelvis/hip, torso, head, elbows, hands) at **every frame `t`**.
   - Require `>= 95%` of non-jump frames to satisfy `z_surf(t) ∈ [-0.03, +0.06] m` (eliminates raised-mat `md_ground`/`snap__gp_*` clips and Kimodo levitation!).
   - Require **zero frames** with `z_surf(t) < -0.04 m` (no underground tunneling) and max support-Z drift across the clip `<= 0.06 m`.
   - For **Flat-Floor L-Sit (`Cat C1/C2`)**: verify `min_t(pelvis_z) ∈ [0.185, 0.27] m`, both heels on floor (`ankle_z <= 0.14 m`), extended knees (`knee_pitch <= 0.35 rad`), and upright torso (`torso_tilt <= 25°`).
   - For **Kimodo Synthetic Clips**: also enforce contact-link horizontal sliding speed `<= 0.25 m/s` (rejects buttock-sliding artifacts) and zero hard limb self-interpenetration via MuJoCo FK check.
4. **Joint & Ankle Compliance**: `99.5%` of frames inside Tiangong 3 soft joint limits and parallel-ankle diamond norm `< 0.95`.
5. **Deduplication & Disjoint Hold-Out**: Deduplicate against `sys0_heft_mix`; hold out `10%` of each new category by clip/prompt ID into `test_ground_v14`.

---

## 4. BFM-Native Fall-to-Stand Recovery Curriculum (100% CUDA-Graph Safe)

All state tensors are pre-allocated on `self.device` with static shapes; **zero `.item()`, zero `.any()`, zero `.nonzero()`, zero CPU–GPU sync inside `EnvFullStepGraph`**.

### 4.1 Offline Pre-Settled Fallen Pose Bank (`fallen_init_bank.pt`) *(closes P0-6 & P1-7)*

Pre-generate **`M = 1024` physically settled Tiangong 3 fallen states** offline in the exact `Tiangong 3` MuJoCo 4.0 training scene (`use_capsule_collision=True`, `nconmax=70, njmax=420`):

| Fall Family | Share | Generation Protocol (Joint Diversity Baked BEFORE Settling!) |
| :--- | :---: | :--- |
| **1. Supine (on back)** | `22%` | Drop from `z=0.35 m`, `pitch ∈ [-105°, -75°]`, wide pre-drop randomized leg/arm joints; settle `1.5 s` (`kp=0, kd=5`) |
| **2. Prone (face down)** | `22%` | Drop from `z=0.35 m`, `pitch ∈ [+75°, +105°]`, varied elbow/knee flexion; settle `1.5 s` |
| **3. Left / Right Side-Lying** | `24%` | Drop from `z=0.35 m`, `roll ∈ ±[75°, 105°]`, staggered legs/arms; settle `1.5 s` |
| **4. Kneel Forward-Topple (Mid-Fall & Collapsed)** | `18%` | Initialize in double-knee kneel (`knee=120°–135°`, `pelvis_z=0.45 m`), pitch forward `35°–75°` with arms raised/reaching; half settled on hands+knees, half captured mid-topple (`v_pitch ∈ [0.4, 1.4] rad/s`, `pelvis_z ∈ [0.30, 0.48] m`) |
| **5. Collapsed Floor-Sit / L-Sit** | `14%` | Settle seated on pelvis/thighs (`pelvis_z ∈ [0.185, 0.27] m`) with extended or tucked legs and torso leaning `-25°..+35°` |

- **Penetration-Free Runtime Jitter Guarantee**: Because limb diversity is already baked into `M = 1024` states **before** MuJoCo settling, runtime reset joint noise is tightly capped to **`±0.02 rad`** (max `1.7 cm` tip displacement) paired with a **`+0.035 m` Z lift margin**, mathematically preventing any limb-into-floor penetration at `t = 0`.
- **Contact Solver Capacity (`env_cfgs.py`)**: Bump MuJoCo 4.0 `nconmax = 70, njmax = 420` (up from `45 / 280`, which risks silent contact dropping under dynamic rolling + pyramidal friction cones + 29 frictionloss rows) and assert `0` contact/constraint overflows in the 50-iter smoke test.

### 4.2 Singularity-Free Critic Heading & Exact CUDA-Graph State Machine (`math_utils.py`, `commands.py`) *(closes P0-4 & P1-2)*

#### A. Singularity-Free `calc_heading_quat_inv` (`math_utils.py`)
Actor observations (`_compute_union_task_obs_eager` and `ScaleBfmDeployModule`) already use full 3D `quat_inv(robot_anchor_quat_w)` and are 100% singularity-free everywhere on SO(3). However, Critic `local_body_{pos,rot,vel,ang_vel}` uses `calc_heading_quat_inv(robot_anchor_quat_w)`, whose `atan2(R[1,0], R[0,0])` flips `180°` across `pitch = ±90°`.
- **Exact Fix**: Inside `calc_heading_quat_inv`, compute `fn = hypot(R[0,0], R[1,0])` and `ln = hypot(R[1,1], -R[0,1])` (left axis rotated `-90°` in XY, satisfying `fn^2 + ln^2 = 1 + R[2,2]^2 >= 1.0` everywhere on SO(3)!). Select `use_fwd = (fn >= 0.173) & ((R[2,2] >= 0.17) | (fn >= ln))` and `yaw = where(use_fwd, atan2(R[1,0], R[0,0]), atan2(-R[0,1], R[1,1]))` — **100% bit-for-bit identical on all upright/kneel poses (`tilt <= 75°`)** AND `0.0°` heading error across supine/prone/side-lying all the way past `|pitch| ∈ [101°, 105°]` (zero Critic 3-frame history flips!).

#### B. Pre-Indexed Standing Recovery Target Pool & Curriculum Ramp
- At `BfmMotionCommand.__init__` (once on startup, zero runtime cost), scan `active_bank` (or cache-local clip frames) to build a **standing-eligibility mask / pre-indexed valid `(mid, t)` filter** satisfying ALL five criteria:
  1. `anchor_pos_z ∈ [0.78, 1.02] m` (no airborne jumps, no deep crouches)
  2. `ref_pelvis_cos_tilt >= 0.94` (`tilt <= 20°`, upright torso)
  3. `||anchor_lin_vel_w|| <= 0.40 m/s` (statically balanceable, no mid-sprint single-leg stride!)
  4. `max(ankle_l_z, ankle_r_z) <= 0.15 m` (both feet near floor, no kicks!)
  5. `(time_totals[mid] - t) >= 60` (`>= 1.2 s` clip remaining after hold release)
- **Curriculum Ramp (Anti-Critic-Shock, closes P1-7)**: Expose a mutable scalar GPU buffer `self._rec_prob_cur` ramped linearly from `0.0 -> 0.12` over the first **`400` training iterations** (`36,000 → 36,400`), allowing the freshly reset Critic (`--reset-critic-optim`) to stabilize on `Cat A/B/C/D` ground mocap before absorbing full `12%` supine/prone recovery variance!

#### C. Branchless CUDA-Graph State Machine in `BfmMotionCommand`
Pre-allocated GPU buffers:
- `_is_recovery_env: Tensor[N, bool]` — episode-level flag
- `_rec_grace_ticks: Tensor[N, long]` — counts `200 → 0` (`4.0 s`)
- `_rec_hold_ref: Tensor[N, bool]` — freezes standing target while robot is getting up
- `_rec_hold_fade_ticks: Tensor[N, long]` — counts `25 → 0` (`0.5 s`) after `_rec_hold_ref` releases for smooth reward transition (`recovery_hold_alpha = where(_rec_hold_ref, 1.0, _rec_hold_fade_ticks / 25.0)`)
- `_rec_reached_upright: Tensor[N, bool]` — episode success latch (`pelvis_z >= ref_z - 0.15` & `cos_tilt >= 0.927` before grace ends)

**Strict Ordering inside `_resample_command_masked(m1, allow_recovery: bool = True)`** (mirrored 1:1 in eager `_resample_command` for `env.reset()` and parity tests!):
1. Sample `new_mids, new_ts`, modes, anchor modes, slowmo, and update `motion_ids, time_steps, _time_phase` strictly under `m1` (`torch.where(m1, new_*, cur_*, out=cur_*)`).
2. **Wraparound Guard**: When called from clip wraparound (`_resample_command_masked(wrap_mask, allow_recovery=False)`), NEVER spawn a fallen state mid-episode (`want_rec = False`)!
3. Call `self._refresh_current_step_gpu()` so `anchor_pos_w`, `anchor_quat_w`, `anchor_lin_vel_w`, `body_pos_w` reflect the newly sampled frames.
4. Compute `want_rec` **ONLY inside resetting mask `m1`** (if `allow_recovery and not self.is_evaluating`):
   - Check the 5 standing-eligibility predicates on the refreshed step (or snap `m1 & draw_rec` directly to a sampled entry from the pre-indexed valid standing `(mid, t)` table and re-refresh those entries — guaranteeing exact `p = _rec_prob_cur` without rejection bias!).
   - **CRITICAL MASKING FIX (closes P0-4 #1)**: Update ALL recovery buffers **strictly inside `m1`** so active non-resetting recovery envs are NEVER wiped:
     ```python
     m_rec = m1 & want_rec
     torch.where(m1, want_rec, self._is_recovery_env, out=self._is_recovery_env)
     new_grace = torch.where(want_rec, torch.full_like(self._rec_grace_ticks, 200), torch.zeros_like(self._rec_grace_ticks))
     torch.where(m1, new_grace, self._rec_grace_ticks, out=self._rec_grace_ticks)
     torch.where(m1, want_rec, self._rec_hold_ref, out=self._rec_hold_ref)
     new_fade = torch.where(want_rec, torch.full_like(self._rec_hold_fade_ticks, 25), torch.zeros_like(self._rec_hold_fade_ticks))
     torch.where(m1, new_fade, self._rec_hold_fade_ticks, out=self._rec_hold_fade_ticks)
     torch.where(m1, torch.zeros_like(self._rec_reached_upright), self._rec_reached_upright, out=self._rec_reached_upright)
     ```
5. **Overwrite Mode & Anchor Mode Strictly on `m_rec`**:
   - Recovery modes: `35% Mode 7 (WB-14), 30% Mode 2 (VR-3), 15% Mode 0 (Pelvis-1), 15% Mode 6 (UpperBody-Mobile-7), 5% Mode 3 (UMI-4)` (zero Mode 1 `UMI-2`).
   - **Recovery Anchor Mode Mix *(closes P1-3)***: Never use Mode 2 (zero-dz `reference_forcing`)! Sample **`40%` Mode 0 (true global)**, **`30%` Mode 1 (`Kin-Z ±0.90 m + ±0.18 m XY lag`)**, and **`30%` Mode 1b (`Kin-Z ±0.90 m + 0.0 m XY lag`)** — matching BOTH live teleop (`±0.18 m XY`) AND hardware `RECOVER` (`0.0 m XY`)! Also widen `kin_z` clamp in `teleop_anchor_mix` to `±0.90 m` whenever `(self._rec_grace_ticks > 0) | (self.robot_anchor_pos_w[:, 2] < 0.55)` (matching `fsm_scalebfm.py` on fast L-sit/prone-to-stand live teleop as well as recovery envs).
6. **Zero Reference Velocities on Held Recovery Frames**: For `self._rec_hold_ref`, zero `_cur_joint_vel`, `_cur_body_lin_vel_w`, `_cur_body_ang_vel_w` in `_refresh_current_step_gpu()`, AND in `get_dedup_task_obs` (`target_vel_rel`, `target_ang_vel_rel`) + `body_*_vel_w_future_manual`, multiply gathered `bv` and `bav` by `(~self._rec_hold_ref).float()[:, None, None, None]` *(closes P0-4 #2)*!
7. **Fallen State Placement on `m_rec`**: Sample `b_idx` from `fallen_init_bank.pt`, random `dyaw ~ U(-pi, +pi)` around `ref_yaw`, `rec_xy = anchor_pos_w[:, :2] + U(-0.20, +0.20)`, `rec_z = bank_z[b_idx] + 0.035`, `rec_jpos = clamp(bank_jpos[b_idx] + U(-0.02, +0.02), soft_lo, soft_hi)`, rotate bank velocities by `ref_yaw + dyaw`, and blend with `torch.where(m_rec, rec_*, normal_*)`.

**Step Ordering inside `pre_forward_wraparound_masked` & `compute_masked(dt)`**:
- `pre_forward_wraparound_masked(reset_mask)`: `can_advance = (~reset_mask) & (~self._rec_hold_ref)` -> `wrap_mask = can_advance & (next_steps >= time_totals)`.
- `compute_masked(dt)`:
  - `active_tick = (dt > 0.0) & (~self._wrap_mask_buf)`
  - Check upright latch strictly on active ticks (`dt > 0`): `upright_active = active_tick & (rob_z >= ref_z - 0.15) & (rob_cos_tilt >= 0.927)` (`<= 22°`).
  - Update `_rec_reached_upright |= (self._rec_grace_ticks > 0) & upright_active`.
  - Release hold once upright OR `<= 40` ticks (`0.8 s`) remain in grace (strictly gated on `active_tick` so `dt == 0` reset ticks never alter recovery state before step 1): `self._rec_hold_ref.logical_and_(~upright_active & ((~active_tick) | (self._rec_grace_ticks > 40)))`.
  - Decrement `_rec_hold_fade_ticks` where `active_tick & (~self._rec_hold_ref)` (clamped `>= 0`).
  - Decrement `_rec_grace_ticks` where `active_tick` (clamped `>= 0`).
  - Advance `time_steps` / `_time_phase` ONLY where `active_tick & (~self._rec_hold_ref)`.
  - Inside `_get_or_build_union_obs_cache()` and `get_perturbed_actor_task_obs()`, clamp future `ts` to `self.time_steps` wherever `self._rec_hold_ref` is `True` (repeating the static standing target across all 6 Actor / 7 Critic slots with normal `time_offsets`, 100% identical to hardware `RECOVER`!).

### 4.3 Event Gating During Recovery (`events.py`, `env_cfgs.py`) *(closes P0-3)*

Gate ALL THREE disturbance events off during `cmd.in_recovery_grace()` (while keeping 100% full disturbance DR on all ~88% normal tracking envs):
1. **`events["push_robot"]`** *(NEW wrapper `push_by_setting_velocity_recovery_gated` + `_masked_handler` for CUDA Graph!)*: Mask `eff_mask = mask & (~cmd.in_recovery_grace()) & (cmd.anchor_pos_w[:, 2] >= 0.40)` so recovery and prone/L-sit envs are never instantaneously slammed into the floor by `vz = -0.25 m/s` or `vxy = ±1.05 m/s`.
2. **`WindowedEndEffectorPayload`** (HEFT 2–16 kg hand wrenches): multiply `gain` by `(~cmd.in_recovery_grace()).float()`.
3. **`SustainedTorsoPush`** (55–145 N sustained torso push): multiply `gain` by `(~cmd.in_recovery_grace()).float()`.

---

## 5. Exact Termination & Reward Changes (Eliminating "Dead-Bug Stall" + Zero Normal Drift)

### 5.1 Terminations (`terminations.py`)

```python
def bad_global_body_pos(
  env: ManagerBasedRlEnv,
  command_name: str = "motion",
  threshold: float = 0.5,
  recovery_threshold: float = 2.0,
) -> torch.Tensor:
  cmd: BfmMotionCommand = env.command_manager.get_term(command_name)
  if cmd.is_evaluating:
    return torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
  err = torch.norm(cmd.body_pos_w - cmd.robot_body_pos_w, dim=-1)
  max_err = torch.max(err, dim=-1).values
  eff_thresh = torch.where(cmd.in_recovery_grace(), recovery_threshold, threshold)
  return max_err > eff_thresh
```

### 5.2 Rewards (`rewards.py` & `env_cfgs.py`) *(closes P0-5 & P1-6)*

To eliminate the **"Dead-Bug Stall" local optimum** (where lying motionless & symmetric on a frozen `v=0, w=0, waist=0` target earned `~+5.03/step` while initiating an asymmetric roll lost `-3.5 to -4.3/step`), all velocity/symmetry/waist/pinch tracking rewards are smoothly muted strictly during `cmd.recovery_hold_alpha()` (exact `0.0` outside recovery!).

| Reward Term | `v14` Exact Gating / Definition | Normal Upright/Kneel Envs (`~88%`) |
| :--- | :--- | :---: |
| **`recovery_coarse_progress`** *(NEW, `w=2.5`)* | Strictly masked by `grace_alpha = clamp(_rec_grace_ticks / 25.0, 0.0, 1.0)`:<br>`0.40 * exp(-(ref_z - rob_z)^2 / 0.55^2) + 0.35 * exp(-quat_err(ref_q, rob_q)^2 / 1.35^2) + 0.25 * exp(-mean(||bp_ref - bp_rob||^2) / 0.85^2)` | **Exact `0.0`** |
| **`motion_body_lin_vel`** (`w=1.0`), **`motion_body_ang_vel`** (`w=1.0`), **`waist_joint_tracking`** (`w=0.95`), **`symmetric_pose_balance`** (`w=0.60`), **`bimanual_pinch_consistency`** (`w=0.55`) | Multiplied by `(1.0 - cmd.recovery_hold_alpha())` — muted `0.0×` while lying/rolling on frozen standing target, smoothly ramping back to `1.0×` over `0.5 s` once upright! Eliminates dead-bug stall completely. | **Exact `1.0×`** |
| **`arm_hip_clearance`** (`w=-7.0`) | `h_gate = clamp((ref_pelvis_z - 0.24) / 0.22, 0.15, 1.0)`<br>`gate = where(in_recovery_grace, 0.15, h_gate)` *(keeps full `1.0×` on stand/walk/carry AND double-knee kneel at `0.46 m`!)* | **Exact `1.0×`** for `ref_z >= 0.46 m` |
| **`torso_wobble_suppression`** (`w=-0.06`) | `gate = where(in_recovery_grace, 0.20, 1.0)` | **Exact `1.0×`** |
| **`waist_smoothness`** (`w=-0.25`) | `gate = where(in_recovery_grace, 0.45, 1.0)` | **Exact `1.0×`** |
| **All remaining 15 `v13` rewards** (`motion_body_height`, `motion_body_pos`, `motion_body_rot`, `survival`, `joint_limit`, `action_rate_l2`, `action_acc_l2`, `joint_acc_l2`, `normalized_torque_barrier`, `mechanical_power_cot`, `parallel_ankle_motor_singularity`, 4 power barriers) | **100% UNCHANGED** (parallel-ankle ±50 Nm & singularity protection + hard `2700 W / 38 A / 22 A / 18 A` power safety active everywhere!) | **Exact `1.0×`** |

**Dilution-Free Recovery Telemetry *(closes P2)***: Log both `recovery_episode_frac` (`_is_recovery_env.float()`) and `recovery_succeeded_episode` (`(_is_recovery_env & _rec_reached_upright).float()`), plus an iteration summary hook printing true `recovery_success_rate = sum(succeeded) / max(sum(is_rec), 1)`.

---

## 6. Zero-Forgetting PPO Fine-Tuning Schedule

- **Pre-Launch Diagnostic *(closes P2)***: Before launching training, inspect `model_36000.pt` action `std` vector across all 29 joints to verify shoulder/elbow/hip/waist exploration `std >= 0.15` (if any arm/hip joint collapsed `< 0.12`, apply a minimal targeted floor `std >= 0.18` only on those joints at init or verify sufficient KL exploration).
- **Checkpoint Init**: `/data/Huan/scalebfm_tiangong3/logs/tiangong3_bfm_xxxl6l_v13_responsive_causal_from34500_1gpu/model_36000.pt`
- **Training Horizon**: `36,000 → 38,500` (`2,500 iters`, ~6.5–7.5 h on `pro6000-1` GPU 0; `39,500` extension contingency if recovery success rate is still climbing at `38,500`).
  - **Iters `36,000 → 36,400`**: `_rec_prob_cur` ramps linearly `0.0 → 0.12` (Critic stabilizes on ground mocap first, zero cold-start advantage shock).
  - **Iters `36,400 → 38,500`**: Full `12%` recovery curriculum + `sys0_heft_ground_v14`.
- **Optimizer**: `actor_lr = 2.5e-6`, `max_actor_lr = 6.0e-6`, `min_actor_lr = 1.0e-6`, `desired_kl = 0.008`, `critic_lr = 1.5e-4`, `--reset-critic-optim`, `--no-clipped-value-loss`, `save_interval = 500`.
- **Pre-Flight Smoke Test**: 50-iter CUDA Graph run verifying `0` NaN, `0` graph recaptures, `0` MuJoCo `nconmax/njmax` overflows, `fallen_init_bank` max initial contact force `< 1500 N`, `FPS > 24k`.

---

## 7. Paired Real-Hardware Deployment Upgrades (`Xmimic_sdk3`, Gated for `v14`)

> **Production Safety**: Today's live `v13` Thor deployment stays strictly unchanged (`kinematic_z_floor_m: 0.45`, `ground_interaction_enabled: false`, `auto_recovery_enabled: false`). All upgrades below are gated behind explicit `v14` config flags and fail-closed safety interlocks.

### 7.1 Singularity-Free Heading & Whole-Body Analytic Contact FK (`kinematic_estimator.py`, `fsm_scalebfm.py`) *(closes P0-1, P0-2, P0-6, P1-5)*

1. **Singularity-Free Heading Helper (`_heading_yaw_safe_from_quat_wxyz`)**:
   - Compute `fn = hypot(R[0,0], R[1,0])` and `ln = hypot(R[1,1], -R[0,1])`; use `atan2(R[1,0], R[0,0])` iff `(fn >= 0.25) and (R[2,2] >= 0.17 or fn >= ln)`, else return `atan2(-R[0,1], R[1,1])` (guaranteed `0.0°` error across supine/prone/side-lying all the way past `|pitch| ∈ [101°, 105°]` and bit-for-bit identical on all upright/kneel poses!).
   - **Disable Heading Bleed / Yaw Trim When Tilted**: Gate OFF `heading_slip_bleed_tau_s` and `heading_max_yaw_err_deg` whenever `robot_tilt_deg > 45°` OR `human_pelvis_tilt_deg > 45°` (prevents `±162°` target slams during prone/all-fours teleop!).
2. **Exact ~20-Primitive Whole-Body Analytic Contact FK (`kinematic_estimator.py`)**:
   - Replace scalar link-origin clearances (which had up to `-13.6 cm` error on prone/supine/L-sit) with the exact ~20 sphere/capsule endpoints from `tiangong_capsule_collision.py` (heel + toe on `ankle_roll_{l,r}`, knee caps, pelvis lower/front/back, hip lateral trochanters, torso lower + upper, head sphere, shoulders, elbows, hand TCP tips at `0.149 m` from `wrist_roll_{l,r}`), computing `z_floor_k = p_end_w[k, 2] - r_k` in `< 50 µs` pure NumPy (`< 5 mm` accuracy across all poses!).
   - Lower clamp floor to **`[0.10, 1.15] m`** when `whole_body_contacts=True` (opt-in for `v14`).
   - Expose `self.last_stance_id` on `Tiangong3KinematicPelvisEstimator` (100% backward-compatible return signature); in `fsm_scalebfm.py`, **freeze & rapidly bleed `_xy_lag_err`** whenever `last_stance_id not in {0, 1, 2, 3}` OR `pel_z_est < 0.40 m` (eliminates upright L-sit XY lag drift!).
3. **Remove Hardcoded `0.30 m` Floor in `fsm_scalebfm.py:992`**:
   - Replace `if 0.30 <= pel_z_est <= 1.15:` with `if self.kinematic_z_est_min_m <= pel_z_est <= 1.15:` (`0.10 m` when `whole_body_contacts=True`, `0.30 m` otherwise).
   - Set `kinematic_z_floor_m: 0.10` when `ground_interaction_enabled: true` (keeping `0.45 m` default for `v13`).

### 7.2 3D Relative Tilt Guard & Hardened Operator-Authorized `RECOVER` State *(closes P0-1, P0-7, P1-4)*

1. **True 3D Pelvis-Body-Frame Gravity-Vector Relative Tilt Guard (`ground_interaction_enabled: true` for `v14`)**:
   - Compute projected gravity in **pelvis body frame** for both robot and calibrated human pelvis (`g_rob_b = conj(robot_q) * [0, 0, -1]`, `g_ref_b = conj(ref_pelvis_quat) * [0, 0, -1]`) and take `rel_tilt_err_deg = degrees(arccos(clip(dot(g_rob_b, g_ref_b), -1, 1)))` (100% yaw-invariant, zero gimbal lock, yields `0°` when identically prone/supine/side-lying and `145°`/`180°` on opposite-fall or prone-vs-supine!).
   - Use `z_guard = min(self._last_ref_pelvis_z, pel_z_est)` with a **`2.0 s` rising-edge decay hysteresis** when rising from `< 0.60 m` back above `0.65 m` (prevents false `STOP` when operator stands up `0.3–0.8 s` faster than robot!).
   - While low (`z_guard < 0.60 m` or inside hysteresis), allow `rel_tilt_err_deg <= 38°` AND `robot_tilt_deg <= 115°`. Above `0.65 m` (normal upright teleop/STANDBY), retain strict `robot_tilt_deg <= 35°`.
   - **Low-Pose Pause / L3 Safety**: If Right-A pause or L3 disconnect triggers while `pel_z_est < 0.60 m` or `robot_tilt_deg > 35°`, route through `RECOVER` (with latched `recovery_yaw` + `Kin-Z dz`) instead of the `1.40 s` upright blend.
2. **Hardened Operator-Authorized `RECOVER` (`gotoSCALEBFM_RECOVER`)**:
   - **Hardware Power-Limiter Mandatory Interlock**: Enable `robot_interface.power_limit.enabled: true` directly in `v14` Thor YAML AND make `RECOVER` **fail-refuse entry** if `power_limit` is inactive on hardware!
   - **Dedicated One-Shot FSM Event**: `RECOVER` enters ONLY via a fresh one-shot `gotoSCALEBFM_RECOVER` event (immediately cleared on entry so timeout -> `STOP` can NEVER re-enter/loop), keeping normal `gotoSCALEBFM`'s `require_fix_entry=True` and `max_entry_tilt_deg=15°` 100% intact!
   - **Smooth `PASSIVE` → `RECOVER` `kp` Ramp**: Ramp `joint_kp_s_` smoothly from `0 → self.kp` over `0.20 s` (paired with `0.40 s` target warm-start) when entering from `PASSIVE` so motors never experience an instantaneous `350 Nm/rad` stiffness slam.
   - **Exact Training-Aligned Recovery Target**:
     - Latch `recovery_yaw = _heading_yaw_safe_from_quat_wxyz(robot_q)` **once on entry** (matching training's fixed `ref_yaw`!).
     - Every tick, compute live `pel_z_est` from whole-body FK, `dz = clip(0.955 - pel_z_est, -0.90, +0.90)`, and construct `pos_w = _CANONICAL_STAND_POS_W + [0, 0, dz]` transformed into robot base via full 3D `conj(robot_q) * _yaw_to_quat_wxyz(recovery_yaw)`, with `active_mode = 2 (VR-3)` and `xy_lag = 0.0` (1:1 parity with Mode 1b training!).
   - **Smooth `RECOVER → STANDBY` Latch**: Once `robot_tilt_deg < 15°` AND `pel_z_est > 0.90 m` for `0.5 s`, smoothly fade `dz → 0` over `0.50 s` while transitioning into canonical upright `STANDBY`. If `recovery_timeout_s = 6.0 s` expires without standing up, drop safely to `STOP`.

---

## 8. Acceptance Gates (500 Hz MuJoCo CAD-Mesh `sdk_a_scene.xml` + Real `3000 W / 40 A` Limiter)

`v14` MUST pass **BOTH** zero-regression suites (A–D) **AND** new Suite E before any ONNX/TRT promotion to Thor:

| Suite | Cases | Mandatory Pass Gate |
| :--- | :---: | :--- |
| **Suite A–D (`v13` Full 96-Case Regression)** | HW25 4 segs @ `100/80/60/200 ms`, 7 pillars (`220 N` push + `40 ms` latency + `0.85×` PD, `12 kg` box, dual-5 kg kneel), 7 active modes (`0,1,2,3,5,6,7`), `3000 W / 40 A` small hop | **96 / 96 ZERO FALLS**; `HW25` `zMAE`, `xLag`, `flw`, `tilt`, `torsoW`, and `mode_7` within **≤ +5%** of `v13_36000` (target: equal or better) |
| **Suite E1: Hardware Kneel-Arm-Raise Replay** | Exact `20261225_204255_thor_hw` kneel + bilateral arm-raise (`t=170–190 s`) + held-out Kimodo kneel-arm-raise | **100% ZERO FALLS**, `max_tilt < 25°`, `power_clip = 0%`, `ankle_diamond < 0.90` |
| **Suite E2: BFM-Native Autonomous Getup (CAD-Mesh Settled!)** | `24` trials settled directly in CAD-mesh `sdk_a_scene.xml` (4 each: supine, prone, left-side, right-side, kneel-forward-topple, collapsed floor-sit) in **BOTH `VR-3 (Mode 2)` and `WB-14 (Mode 7)`** under `3000 W / 40 A` + `18 A` arm branch limit + real whole-body `Kin-Z` estimator (no GT Z, latched `recovery_yaw`) | **≥ 90% stand-up success within `5.0 s`** (`final pelvis_z >= 0.88 m`, `final tilt <= 12°`), `0` ankle singularities, `0` motor/bus faults |
| **Suite E3: Flat-Floor L-Sit ↔ Stand** | Held-out `md_ground` + Kimodo flat-floor L-sit ↔ stand clips (`pelvis_z ∈ [0.185, 0.27] ↔ 0.95 m`) | **≥ 85% completion without fall**, legs-flat seated pose (`pelvis_z ∈ [0.185, 0.27] m`), clean stand-up under `3000 W / 40 A` |
| **Suite E4: All-Fours / Prone Teleop** | Held-out `test_ground_v14` all-fours + prone-to-kneel-to-stand teleop clips @ `100 ms [0,1,2,3,4,5]` with singularity-free heading & 3D relative tilt guard | **≥ 90% completion**, `0` gimbal-lock yaw flips, smooth transition back to upright walking |
| **Thor Blackwell TRT FP16 Parity** | 8-mode ONNX↔TRT parity + latency benchmark on `192.168.41.2` | `max_diff < 2.0e-3`, `p50 < 1.1 ms`, `p95 < 1.5 ms` |
