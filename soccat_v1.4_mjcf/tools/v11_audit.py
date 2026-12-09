import sys,os;sys.path.insert(0,'/home/claude'); os.environ.setdefault('V10D','/home/claude/v11/out')
from v10_load import *
from f_coll import Checker, sweep
import numpy as np, trimesh, json
P,T,Y=load(); C=Checker(P,T); PR=C.pairs(); S=stand_q(Y)
JOINT=[{'S13','SHBALLL'},{'S15','SHBALLR'},{'S11','NBR'},{'NBR','S12'},{'S1','leg_L_YB'},{'S6','leg_R_YB'}]
for s in 'LR':
    JOINT+=[{f'leg_{s}_RS',f'leg_{s}_HORN_roll'},{f'leg_{s}_HORN_hip',f'leg_{s}_PS'},{f'leg_{s}_KS',f'leg_{s}_HORN_knee'},{f'leg_{s}_KS',f'leg_{s}_HORN_kneein'},
            {f'leg_{s}_HORN_ankle',f'leg_{s}_AS'},{f'leg_{s}_AS',f'leg_{s}_HORN_anklein'},{f'leg_{s}_RS',f'leg_{s}_YB2'},{f'HORN_sr{s}',f'SR{s}'},
            {f'leg_{s}_HORN_roll',f'leg_{s}_RBA'},{f'leg_{s}_HORN_hip',f'leg_{s}_RBB'},{f'leg_{s}_YB',f'leg_{s}_YB2'}]
PR2=[p for p in PR if set(p) not in JOINT]
if __name__=='__main__':
    bad=[(k,m.is_watertight,len(m.split(only_watertight=False))) for k,m in P.items() if (not m.is_watertight) or len(m.split(only_watertight=False))>1]
    print('parts not one closed piece:',bad)
    print('zero contacts:',[(a,b) for a,b,_ in C.check({},PR2)])
    print('stand contacts:',[(a,b) for a,b,_ in C.check(S,PR2)])
    for a,b in [('leg_L_SPO','leg_L_SPC'),('leg_L_SPO','leg_L_THIGH'),('leg_L_SPO','leg_L_FOOT'),('leg_L_SPI','leg_L_THIGH'),('leg_L_SPI','leg_L_FOOT'),('leg_L_YB','leg_L_RBA'),('leg_L_YB','leg_L_RBB'),('leg_L_TPO','leg_L_HORN_knee'),('leg_L_RS','leg_R_RS'),('HEADSHELL','S12'),('HEADSHELL','NBR'),('ARML','SHBRL'),('ARML','SHBALLL'),('ARML','FRONT'),('ARML','BACK')]:
        print(f'  gap {a} / {b}: {C.dist(S,a,b):.2f}')
    F=P['leg_L_FOOT']; print('ankle servo corners inside paw:',int(F.contains(P['leg_L_AS'].vertices).sum()),'/8', ' min depth', round(trimesh.proximity.ProximityQuery(F).signed_distance(P['leg_L_AS'].vertices).min(),2))
