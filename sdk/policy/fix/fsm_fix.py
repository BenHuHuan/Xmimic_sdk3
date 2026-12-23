"""Fixed-standing FSM: raised-cosine interpolate pose & gains once, then hold."""
import json
import math
from pathlib import Path
import numpy as np
from FSM.fsm_base import FSMState, FSMStateName


class FSMStateFix(FSMState):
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
        self.start = self.target.copy()
        self.start_kp = self.kp.copy()
        self.start_kd = self.kd.copy()
        self.elapsed = 0.0

    def on_enter(self):
        qa = self.robot_data_.q_a_s_[-29:]
        self.start = (qa if np.any(qa) else self.robot_data_.q_d_s_[-29:]).astype(float).copy()
        prev_kp = np.asarray(self.robot_data_.joint_kp_s_[:29], dtype=float)
        prev_kd = np.asarray(self.robot_data_.joint_kd_s_[:29], dtype=float)
        self.start_kp = np.where(np.isfinite(prev_kp) & (prev_kp > 0.0), prev_kp, self.kp).copy()
        self.start_kd = np.where(np.isfinite(prev_kd) & (prev_kd > 0.0), prev_kd, self.kd).copy()
        self.elapsed = 0.0
        max_err_deg = float(np.rad2deg(np.max(np.abs(self.target - self.start))))
        print(f'[FIX] Smooth cosine interpolation to neutral standing pose over {self.duration:.2f}s (max delta={max_err_deg:.1f} deg)', flush=True)

    def run(self, flag):
        u = min(max(self.elapsed / self.duration, 0.0), 1.0)
        blend = 0.5 * (1.0 - math.cos(math.pi * u))
        self.robot_data_.q_d_s_[-29:] = (1.0 - blend) * self.start + blend * self.target
        self.robot_data_.q_dot_d_s_[-29:] = 0.0
        self.robot_data_.tau_d_s_[-29:] = 0.0
        self.robot_data_.joint_kp_s_[:29] = (1.0 - blend) * self.start_kp + blend * self.kp
        self.robot_data_.joint_kd_s_[:29] = (1.0 - blend) * self.start_kd + blend * self.kd
        self.elapsed += float(self.robot_data_.control_dt_ or 0.02)

    def on_exit(self):
        pass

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
