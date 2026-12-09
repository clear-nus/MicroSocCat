"""v1.1: joint ranges (collision-free from STAND, checked on the meshes), keyframes found in MuJoCo, joints json."""
import sys, json, math, yaml, numpy as np
sys.path.insert(0, '/home/claude/v11/tools'); from sim_util import *
D = '/home/claude/v11/out'; Y = yaml.safe_load(open(D+'/robot.yaml')); fr = json.load(open('/home/claude/v11/free_ranges.json'))
def rr(a): return [math.ceil(a[0]), math.floor(a[1])]
for j in Y['joints']:
    n = j['name']
    if n.startswith('left_') and n in fr: j['range'] = rr(fr[n])
    elif n.startswith('right_'):
        L = 'left_' + n[6:]
        if L in fr:
            lo, hi = rr(fr[L]); j['range'] = [lo, hi] if 'shoulder' in n else [-hi, -lo]
    elif n in fr: j['range'] = rr(fr[n])
    j['source'] = j['source'].replace('v1.0 model', 'v1.0 model; v1.1 range: collision-free from STAND on the meshes') if 'v1.1' not in j['source'] else j['source']
txt = open(D+'/robot.yaml').read(); hdr = ''.join(l for l in txt.splitlines(True) if l.startswith('#'))
open(D+'/robot.yaml', 'w').write(hdr + yaml.safe_dump(Y, sort_keys=False, width=200, default_flow_style=None))
import shutil, subprocess
shutil.copy(D+'/robot.yaml', D+'/sim/robot.yaml'); shutil.rmtree(D+'/sim/assets', ignore_errors=True); shutil.copytree(D+'/hardware/stl', D+'/sim/assets')
subprocess.run(['python3', 'build_mjcf.py'], cwd=D+'/sim', check=True)
m, d = load(D+'/sim/scene_soccat.xml')
KEYS = [('STAND', (-26.24, -0.28, 25.95), None, False, 'Microduck HOME (hip roll 0). Needs the policy: under XL330 gains it tips over passively, as Microduck and v1.0 do'),
        ('CROUCH', (-25.0, 30.0, 55.0), None, True, 'Knees bent, trunk 20 mm lower than STAND. Holds 10 s with position control alone if undisturbed'),
        ('SIT', (-94.0, -28.0, 91.0), -25.0, True, 'Cat sit: on the butt, body leaned back about 30 deg, knees up, paws flat in front. Only butt and paws touch the floor. Holds 10 s and survives 0.2 N s pushes forward and back'),
        ('KNEEL', (-11.0, -76.0, 76.0), 20.0, True, 'Kneel: belly-front on the floor, shins folded under, soles up (the old v1.1 SIT). Holds 10 s and shrugs off pushes')]
keys = []; info = {}
for nm, q3, pit, settle, note in KEYS:
    q = legs(*q3); q['left_shoulder_roll'] = 10; q['right_shoulder_roll'] = 10
    place(m, d, q, pit); d.ctrl[:] = ctrl_from(m, q)
    if settle:
        for i in range(int(4.0/m.opt.timestep)): mujoco.mj_step(m, d)
        d.qpos[0:2] = 0
    keys.append(dict(name=nm, qpos=[round(float(x), 5) for x in d.qpos], ctrl=[round(float(x), 5) for x in d.ctrl]))
    info[nm] = dict(left_hip_pitch=q3[0], left_knee=q3[1], left_ankle=q3[2], shoulder_roll=10, trunk_height_mm=round(float(d.qpos[2])*1000, 1), trunk_tilt_deg=round(tilt(d), 1), note=note)
Y['keyframes'] = keys
open(D+'/robot.yaml', 'w').write(hdr + yaml.safe_dump(Y, sort_keys=False, width=200, default_flow_style=None))
shutil.copy(D+'/robot.yaml', D+'/sim/robot.yaml'); subprocess.run(['python3', 'build_mjcf.py'], cwd=D+'/sim', check=True)
m, d = load(D+'/sim/scene_soccat.xml')
for k in range(m.nkey):
    mujoco.mj_resetDataKeyframe(m, d, k); t0 = tilt(d); mx = 0
    for i in range(int(10/m.opt.timestep)): mujoco.mj_step(m, d); mx = max(mx, abs(tilt(d)-t0))
    info[m.key(k).name]['hold_10s_max_tilt_change_deg'] = round(mx, 2); print(m.key(k).name, 'max tilt change over 10 s', round(mx, 2))
J = dict(model='SoCCat v1.4 (2026-12-09): Siyu v1.3 merged with v1.1 build fixes', units='mm, degrees', mass_g=round(float(sum(m.body_mass))*1000, 1),
         joints=[dict(id=j['id'], name=j['name'], parent=j['parent'], axis=j['axis'], point_mm=j['point'], range_deg=j['range']) for j in Y['joints']],
         keyframes=info, notes=['Joint ids 1-14 keep v1.0 order and conventions; 15, 16 are shoulder roll (+ = out, 0 = hanging down).',
                                'Right leg: mirror of the left, stand values negated, ranges mirrored.'])
json.dump(J, open(D+'/soccat_v14_joints.json', 'w'), indent=1); print('mass', J['mass_g'])
