"""Fixed-standing FSM: raised-cosine interpolate pose & gains once, then hold."""
import json
import math
from pathlib import Path
import numpy as np
from FSM.fsm_base import FSMState, FSMStateName


class FSMStateFix(FSMState):
    # Peak joint speed cap (rad/s) for raised-cosine SCALEBFM -> FIX handoff
    # Peak velocity of raised cosine is (pi/2) * delta / T -> T >= (pi/2) * delta / v_max
    _BFM_MAX_JOINT_VEL_RAD_S = 0.60
    _BFM_MAX_DURATION_S = 5.0
    _BFM_QD_CLAMP_RAD = 0.60

    def __init__(self, robot_data):
        super().__init__(robot_data)
        c = json.loads(Path(__file__).with_name('config.json').read_text())
        self.current_state_name = FSMStateName.FIX
        self.target = np.asarray(c['target'], dtype=float)
        self.kp = np.asarray(c['kp'], dtype=float)
        self.kd = np.asarray(c['kd'], dtype=float)
        self.duration = float(c['duration_s'])
        if self.duration <= 0 or any(x.shape != (29,) or not np.isfinite(x).all() for x in (self.target, self.kp, self.kd)):
            raise ValueError('Invalid FIX joint targets/gains/duration')
        self.effective_duration = self.duration
        self.start = self.target.copy()
        self.start_kp = self.kp.copy()
        self.start_kd = self.kd.copy()
        self.elapsed = 0.0
        self._prev_state = None

    def prepare_transition(self, prev_state, flag=None):
        self._prev_state = prev_state

    def on_enter(self):
        qa = np.asarray(self.robot_data_.q_a_s_[-29:], dtype=float)
        qd = np.asarray(self.robot_data_.q_d_s_[-29:], dtype=float)
        has_qa = bool(np.isfinite(qa).all() and np.any(qa))
        has_qd = bool(np.isfinite(qd).all() and np.any(qd))

        from_active_policy = self._prev_state in (FSMStateName.SCALEBFM, FSMStateName.SDK_A)
        if from_active_policy and has_qd:
            # Torque-continuous handoff from active policy (SCALEBFM or SDK-A): start raised-cosine
            # from the last commanded q_d (safety-bounded near measured q_a) so gravity-comp
            # torque never drops to 0 Nm on tick 0.
            if has_qa:
                self.start = np.clip(qd, qa - self._BFM_QD_CLAMP_RAD, qa + self._BFM_QD_CLAMP_RAD).copy()
            else:
                self.start = qd.copy()
        else:
            self.start = (qa if has_qa else qd).copy()

        prev_kp = np.asarray(self.robot_data_.joint_kp_s_[:29], dtype=float)
        prev_kd = np.asarray(self.robot_data_.joint_kd_s_[:29], dtype=float)
        self.start_kp = np.where(np.isfinite(prev_kp) & (prev_kp > 0.0), prev_kp, self.kp).copy()
        self.start_kd = np.where(np.isfinite(prev_kd) & (prev_kd > 0.0), prev_kd, self.kd).copy()

        max_err_rad = float(np.max(np.abs(self.target - self.start)))
        if from_active_policy:
            self.effective_duration = min(
                self._BFM_MAX_DURATION_S,
                max(self.duration, (0.5 * math.pi * max_err_rad) / self._BFM_MAX_JOINT_VEL_RAD_S),
            )
        else:
            self.effective_duration = self.duration

        self.elapsed = 0.0
        max_err_deg = float(np.rad2deg(max_err_rad))
        if self._prev_state == FSMStateName.SCALEBFM:
            src_tag = 'SCALEBFM -> FIX (torque-continuous)'
        elif self._prev_state == FSMStateName.SDK_A:
            src_tag = 'SDK-A -> FIX (torque-continuous)'
        else:
            src_tag = 'neutral standing pose'
        print(
            f'[FIX] Smooth cosine interpolation for {src_tag} over {self.effective_duration:.2f}s '
            f'(max delta={max_err_deg:.1f} deg)',
            flush=True,
        )

    def run(self, flag):
        u = min(max(self.elapsed / max(self.effective_duration, 1e-9), 0.0), 1.0)
        blend = 0.5 * (1.0 - math.cos(math.pi * u))
        self.robot_data_.q_d_s_[-29:] = (1.0 - blend) * self.start + blend * self.target
        self.robot_data_.q_dot_d_s_[-29:] = 0.0
        self.robot_data_.tau_d_s_[-29:] = 0.0
        self.robot_data_.joint_kp_s_[:29] = (1.0 - blend) * self.start_kp + blend * self.kp
        self.robot_data_.joint_kd_s_[:29] = (1.0 - blend) * self.start_kd + blend * self.kd
        self.elapsed += float(self.robot_data_.control_dt_ or 0.02)

    def on_exit(self):
        self._prev_state = None

    def check_transition(self, flag):
        return {
            'gotoSTOP': FSMStateName.STOP,
            'gotoZERO': FSMStateName.ZERO,
            'gotoSDK_A': FSMStateName.SDK_A,
            'gotoMULTIAMP': FSMStateName.MULTIAMP,
            'gotoDEXAMP': FSMStateName.DEXAMP,
            'gotoSCALEBFM': FSMStateName.SCALEBFM,
            'gotoFIX': FSMStateName.FIX,
            'gotoPASSIVE': FSMStateName.PASSIVE,
        }.get(flag.fsm_state_command)
