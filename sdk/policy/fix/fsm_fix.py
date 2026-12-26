"""Fixed-standing FSM: raised-cosine interpolate pose & gains once, then hold."""
import json
import math
from pathlib import Path
import numpy as np
from FSM.fsm_base import FSMState, FSMStateName
from common.fsm_transition import (
    ACTIVE_CONTROL_STATES,
    cosine_ease,
    latch_handoff_state,
    velocity_scaled_duration,
)


class FSMStateFix(FSMState):
    # Peak joint speed cap (rad/s) for raised-cosine active-policy -> FIX handoff
    # Peak velocity of raised cosine is (pi/2) * delta / T -> T >= (pi/2) * delta / v_max
    _BFM_MAX_JOINT_VEL_RAD_S = 0.60
    _BFM_MAX_DURATION_S = 5.0
    _BFM_QD_CLAMP_RAD = 0.60
    _PASSIVE_GAIN_RAMP_S = 0.40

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
        self._gain_duration = self.duration
        self.start = self.target.copy()
        self.start_kp = self.kp.copy()
        self.start_kd = self.kd.copy()
        self.elapsed = 0.0
        self._prev_state = None

    def prepare_transition(self, prev_state, flag=None):
        self._prev_state = prev_state

    def on_enter(self):
        self.start, self.start_kp, self.start_kd, from_passive = latch_handoff_state(
            self.robot_data_,
            self._prev_state,
            self.kp,
            self.kd,
            motor_num=29,
            qd_clamp_rad=self._BFM_QD_CLAMP_RAD,
            max_kp=2000.0,
            max_kd=100.0,
        )

        from_active_policy = self._prev_state in ACTIVE_CONTROL_STATES
        max_err_rad = float(np.max(np.abs(self.target - self.start)))
        if from_active_policy:
            self.effective_duration = velocity_scaled_duration(
                self.start,
                self.target,
                min_s=self.duration,
                max_s=self._BFM_MAX_DURATION_S,
                max_vel_rad_s=self._BFM_MAX_JOINT_VEL_RAD_S,
            )
        else:
            self.effective_duration = self.duration
        self._gain_duration = self._PASSIVE_GAIN_RAMP_S if from_passive else self.effective_duration

        self.elapsed = 0.0
        max_err_deg = float(np.rad2deg(max_err_rad))
        if from_active_policy and self._prev_state is not None:
            src_name = self._prev_state.name.replace('SDK_A', 'SDK-A')
            src_tag = f'{src_name} -> FIX (torque-continuous)'
        elif from_passive:
            src_tag = 'PASSIVE -> FIX (soft gain ramp-up)'
        else:
            src_tag = 'neutral standing pose'
        print(
            f'[FIX] Smooth cosine interpolation for {src_tag} over {self.effective_duration:.2f}s '
            f'(max delta={max_err_deg:.1f} deg)',
            flush=True,
        )

    def run(self, flag):
        blend_q = cosine_ease(self.elapsed / max(self.effective_duration, 1e-9))
        blend_g = cosine_ease(self.elapsed / max(self._gain_duration, 1e-9))
        self.robot_data_.q_d_s_[-29:] = (1.0 - blend_q) * self.start + blend_q * self.target
        self.robot_data_.q_dot_d_s_[-29:] = 0.0
        self.robot_data_.tau_d_s_[-29:] = 0.0
        self.robot_data_.joint_kp_s_[:29] = (1.0 - blend_g) * self.start_kp + blend_g * self.kp
        self.robot_data_.joint_kd_s_[:29] = (1.0 - blend_g) * self.start_kd + blend_g * self.kd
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
            'gotoDEXDELTA': FSMStateName.DEXDELTA,
            'gotoSCALEBFM': FSMStateName.SCALEBFM,
            'gotoFIX': FSMStateName.FIX,
            'gotoPASSIVE': FSMStateName.PASSIVE,
        }.get(flag.fsm_state_command)
