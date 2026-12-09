exec(open('/home/claude/v11_audit.py').read().split("if __name__")[0])
import random
for b in ['leg_L_RBB','leg_L_HORN_hip','leg_L_HORN_kneein','leg_L_KS','leg_L_PS','leg_L_THIGH','leg_L_SPI','BACK','FRONT']:
    try: print(f'  gap leg_L_TPI / {b}: {C.dist(S,"leg_L_TPI",b):.2f}')
    except Exception as e: print(b,e)
print('TPI pairs in PR2:',sum(1 for p in PR2 if 'leg_L_TPI' in p))
# gait box sweep (same box as v1.1 audit)
random.seed(0); box={'hip_yaw':(-15,15),'hip_roll':(-12,12),'hip_pitch':(-60,20),'knee':(-10,80),'ankle':(-40,40)}
hits={}; n=0
for i in range(400):
    q=dict(S)
    for s,sg in (('left',1),('right',-1)):
        for k,(lo,hi) in box.items(): q[f'{s}_{k}']=S[f'{s}_{k}']+sg*random.uniform(lo,hi)*0.5
    h=C.check(q,PR2)
    if h: n+=1
    for a,b,_ in h: hits[(a,b)]=hits.get((a,b),0)+1
print('gait box hits',n,'/400', sorted(hits.items(),key=lambda x:-x[1])[:8])
