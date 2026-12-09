import sys,json; sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__))); from sim_util import *
m,d=load(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'..','sim','scene_soccat.xml'))
def settle(q,pitch,T=5.0):
    place(m,d,q,pitch); d.ctrl[:]=ctrl_from(m,q); tl=[];xs=[]
    for i in range(int(T/m.opt.timestep)):
        mujoco.mj_step(m,d)
        if i%50==0: tl.append(tilt(d)); xs.append(d.qpos[0])
    tl=np.array(tl[-40:]); return dict(settle=float(np.ptp(tl)),dx=float(np.ptp(xs[-40:]))*1000,tilt=float(tl[-1]),h=d.qpos[2]*1000,c=contacts(m,d))
out=[]
for hp in range(-88,8,11):
    for kn in range(-88,44,12):
        for an in range(-36,91,14):
            for pit in (20,40,60):          # trunk leaned back (positive about +y = nose up here? both tried)
                for sg in (1,-1):
                    q=legs(hp,kn,an); q['left_shoulder_roll']=10; q['right_shoulder_roll']=10
                    r=settle(q,sg*pit,4.0); c=r['c']
                    if r['settle']<0.5 and r['dx']<1 and any(x.startswith('col_trunk') for x in c) and 'col_head' not in c and not any(x.startswith('col_arm') for x in c) and (('left_foot_collision' in c and 'right_foot_collision' in c) or ('col_paw_L' in c and 'col_paw_R' in c)):
                        out.append(dict(q=[hp,kn,an],pitch=sg*pit,tilt=r['tilt'],h=r['h'],c=c))
json.dump(out,open('sit_cands.json','w'))
print(len(out))
for o in sorted(out,key=lambda o:o['h'])[:10]: print(o)
