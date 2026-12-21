"""Offline onboard command/FSM test: no ROS nodes or motor/network publishers."""
from pathlib import Path
import os,sys,queue,io
from unittest.mock import patch
import numpy as np
import yaml
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'sdk'))
from common.robot_data import RobotData
from common.state_terminal import parse_terminal_command,start_state_terminal
from common.websocket_control import WebsocketController
from FSM.robot_fsm import RobotFSMImpl

cfgpath=ROOT/'sdk/config/sdk_a_hardware.yaml'
cfg=yaml.safe_load(cfgpath.read_text())
assert not cfg['sim'] and cfg['sdk_a_only'] and not cfg['sdk_a_autostart']
rd=RobotData(29,35);rd.config_file_=str(cfgpath);rd.control_dt_=cfg['dt']
fsm=RobotFSMImpl(rd,cfg)
ctrl=WebsocketController(rd,fsm)  # Constructor only: do not call init()/start().
assert ctrl.max_x_plus_speed==cfg['websocket']['max_x_plus_speed']
assert not hasattr(ctrl,'simulation_fix')
states={'STOP':'STOP','ZERO':'ZERO','PASSIVE':'PASSIVE','FIX':'FIX','SDK-A':'SDK_A','WALK':'DEXAMP'}
def execute(text):
 event,value=parse_terminal_command(text)
 reply=queue.Queue()
 ctrl._apply_event('terminal_request',(event,value,reply))
 fsm.run_fsm(ctrl.flag)
 ctrl.complete_terminal_requests()
 result=reply.get(timeout=1)
 assert np.isfinite(rd.q_d_s_).all(),text
 return result
for source in states:
 for dest,expected in states.items():
  execute(source)
  answer=execute(dest)
  assert fsm.get_current_state().name==expected,(source,dest,answer)
execute('WALK')
walk=fsm.state_objects[fsm.get_current_state()]
assert 'Velocity applied' in execute('VEL 0.3 0')
assert ctrl.flag.x_speed_command==.3 and ctrl.flag.yaw_speed_command==0
assert fsm.state_objects[fsm.get_current_state()] is walk
execute('FIX')
assert ctrl.flag.x_speed_command==ctrl.flag.y_speed_command==ctrl.flag.yaw_speed_command==0
assert 'Not executed' in execute('VEL 0.3 0')
assert fsm.get_current_state().name=='FIX'
execute('SDK-A')
sdka_obj=fsm.state_objects[fsm.get_current_state()]
assert sdka_obj.ref_name=='STAND' and sdka_obj.settings.get('ref_start')==184 and sdka_obj.settings.get('ref_end')==184
assert 'DANCE (frames 250..430' in execute('REF DANCE')
assert '304..430 (frames 304..430' in execute('REF 304 430')
assert 'STAND (frames 184..184' in execute('REF STAND')
assert 'FULL (frames 0..6573' in execute('REF FULL')
assert 'ON (alpha=0.35' in execute('FILTER ON')
assert 'ON (alpha=0.25' in execute('FILTER STRONG')
assert 'ON (alpha=0.4' in execute('FILTER 0.4')
assert 'OFF' in execute('FILTER')
assert 'ON (alpha=0.4' in execute('FILTER')
assert 'OFF' in execute('FILTER OFF')
assert ctrl._apply_event('filter_toggle', 2) and fsm.state_objects[fsm.get_current_state()].action_filter_enabled
assert ctrl._apply_event('filter_off', 2) and not fsm.state_objects[fsm.get_current_state()].action_filter_enabled
# Verify smooth T-pose -> PASSIVE two-stage stow + fade (no instant arm slam or re-entry jump)
execute('SDK-A')
tpose = rd.q_a_s_[6:].copy()
tpose[16] = 1.446   # shoulder_roll_l ~ +82.9 deg
tpose[23] = -1.390  # shoulder_roll_r ~ -79.6 deg
tpose[18] = -0.92   # elbow_pitch_l ~ -52.7 deg
tpose[25] = -0.75   # elbow_pitch_r ~ -43.0 deg
rd.q_a_s_[6:] = tpose
ans = execute('PASSIVE')
assert 'PASSIVE (STOW)' in ans, ans
pobj = fsm.state_objects[fsm.get_current_state()]
assert pobj.stage == 'STOW' and np.all(rd.joint_kp_s_[:29] > 0)
# Per-joint fallback: even if one arm joint had kp=0 previously, it must not go limp during STOW.
rd.joint_kp_s_[16] = 0.0
pobj.on_enter()
assert pobj.start_kp_[16] > 0.0
prev_q = rd.q_d_s_[6:].copy()
max_step_deg = 0.0
for _ in range(int(round(pobj.stow_duration_s / cfg['dt']))):
 fsm.run_fsm(ctrl.flag)
 max_step_deg = max(max_step_deg, float(np.rad2deg(np.max(np.abs(rd.q_d_s_[6:] - prev_q)))))
 prev_q = rd.q_d_s_[6:].copy()
assert max_step_deg < 2.0, f'PASSIVE stow step too large: {max_step_deg:.2f} deg/tick'
for _ in range(int(round(pobj.fade_duration_s / cfg['dt'])) + 2):
 fsm.run_fsm(ctrl.flag)
assert pobj.stage == 'PASSIVE' and pobj.is_complete
assert np.all(rd.joint_kp_s_[:29] == 0.0) and np.all(rd.joint_kd_s_[:29] > 0.0)
# Re-selecting PASSIVE must NOT jump kp back up.
execute('PASSIVE')
assert np.all(rd.joint_kp_s_[:29] == 0.0)
# Zero-damping exit (used by SIGINT/SIGTERM) fades kd all the way to 0.
pobj.request_zero_damping_exit()
for _ in range(int(round(pobj.fade_duration_s / cfg['dt'])) + 2):
 fsm.run_fsm(ctrl.flag)
assert pobj.zero_damping_active and np.all(rd.joint_kp_s_[:29] == 0.0) and np.all(rd.joint_kd_s_[:29] == 0.0)
# Verify ZERO cosine ramp latches start_q with no snap jump.
rd.q_a_s_[6:] = tpose
execute('ZERO')
prev_z = rd.q_d_s_[6:].copy()
max_z_deg = 0.0
for _ in range(150):
 fsm.run_fsm(ctrl.flag)
 max_z_deg = max(max_z_deg, float(np.rad2deg(np.max(np.abs(rd.q_d_s_[6:] - prev_z)))))
 prev_z = rd.q_d_s_[6:].copy()
assert max_z_deg < 2.0, f'ZERO ramp step too large: {max_z_deg:.2f} deg/tick'
assert np.allclose(rd.q_d_s_[6:], fsm.state_objects[fsm.get_current_state()].zero_positions_)
# Use the actual stdin parser in hardware mode: HANG is rejected locally.
out=io.StringIO()
with patch.dict(os.environ,{},clear=True),patch('sys.stdin',io.StringIO('HANG ON\n')),patch('sys.stdout',out):
 thread=start_state_terminal(ctrl);thread.join(timeout=2)
 assert not thread.is_alive()
assert 'HANG is available only in simulation.' in out.getvalue()
print('PASS: hardware-config 25 state transitions, WALK velocity, clearing/rejection, HANG exclusion; no hardware I/O.')
