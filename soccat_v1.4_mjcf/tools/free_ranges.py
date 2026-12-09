"""Single-joint collision-free ranges from STAND (2 deg steps), on the exported meshes."""
import sys,os,json; sys.path.insert(0,'/home/claude'); os.environ.setdefault('V10D','/home/claude/v11/out')
exec(open('/home/claude/v11_audit.py').read().split("if __name__")[0])
lim={j['name']:[-150,150] for j in Y['joints']}
out={}
for j in ['left_hip_yaw','left_hip_roll','left_hip_pitch','left_knee','left_ankle','left_shoulder_pitch','left_shoulder_roll','neck_yaw','head_pitch']:
    st=S[j]; lo,hi={'left_shoulder_pitch':(-140,150),'left_shoulder_roll':(-10,110),'neck_yaw':(-90,90),'head_pitch':(-15,10),'left_knee':(-90,90),'left_ankle':(-90,90),'left_hip_pitch':(-90,90),'left_hip_yaw':(-30,30),'left_hip_roll':(-30,30)}[j]
    res=[]
    for sg in (-1,1):
        last=st; a=st
        while True:
            a+=sg*2
            if a<lo-1e-6 or a>hi+1e-6: break
            q=dict(S); q[j]=a
            if C.check(q,PR2): break
            last=a
        res.append(round(last,1))
    out[j]=res; print(j,'stand',round(st,1),'free',res)
for a in range(0,31,2):
    q=dict(S); q['left_hip_yaw']=a; q['right_hip_yaw']=-a; h1=C.check(q,PR2); q['left_hip_yaw']=-a; q['right_hip_yaw']=a; h2=C.check(q,PR2)
    if h1 or h2: print('both hips yawed together collide at',a,[(x,y) for x,y,_ in (h1 or h2)][:2]); break
json.dump(out,open(sys.argv[1] if len(sys.argv)>1 else '/home/claude/v11/free_ranges.json','w'))
