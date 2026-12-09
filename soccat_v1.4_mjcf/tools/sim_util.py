import os; os.environ.setdefault('MUJOCO_GL','egl')
import mujoco, numpy as np, math
def load(path): m=mujoco.MjModel.from_xml_path(path); return m, mujoco.MjData(m)
def jadr(m,name): return m.jnt_qposadr[m.joint(name).id]
def tilt(d):
    w,x,y,z=d.qpos[3:7]; return math.degrees(math.acos(max(-1,min(1,1-2*(x*x+y*y)))))
def legs(hp,kn,an,yaw=0,roll=0):
    """left-leg angles (deg, her convention); right = negated mirror"""
    q={}
    for n,v in (('hip_yaw',yaw),('hip_roll',roll),('hip_pitch',hp),('knee',kn),('ankle',an)):
        q['left_'+n]=v; q['right_'+n]=-v
    return q
def place(m,d,qdeg,pitch=None):
    mujoco.mj_resetData(m,d)
    for n,v in qdeg.items(): d.qpos[jadr(m,n)]=math.radians(v)
    d.qpos[3:7]=[1,0,0,0]; d.qpos[2]=0.4; mujoco.mj_forward(m,d)
    if pitch is None:   # rotate trunk so the left foot box is flat
        R=d.geom_xmat[m.geom('left_foot_collision').id].reshape(3,3); pitch=-math.degrees(math.atan2(R[0,2],R[2,2]))
    ph=math.radians(pitch); d.qpos[3:7]=[math.cos(ph/2),0,math.sin(ph/2),0]; mujoco.mj_forward(m,d)
    zmin=1e9
    for g in range(m.ngeom):
        if m.geom_contype[g]==0 or m.geom_bodyid[g]==0: continue
        if m.geom_type[g]==mujoco.mjtGeom.mjGEOM_BOX:
            R=d.geom_xmat[g].reshape(3,3); h=m.geom_size[g]
            c=np.array([[sx,sy,sz] for sx in(-1,1) for sy in(-1,1) for sz in(-1,1)])*h
            zmin=min(zmin,(c@R.T+d.geom_xpos[g])[:,2].min())
        elif m.geom_type[g]==mujoco.mjtGeom.mjGEOM_MESH:
            mid=m.geom_dataid[g]; v=m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid]+m.mesh_vertnum[mid]]
            R=d.geom_xmat[g].reshape(3,3); zmin=min(zmin,(v@R.T+d.geom_xpos[g])[:,2].min())
    d.qpos[2]-=zmin; mujoco.mj_forward(m,d); return pitch
def ctrl_from(m,qdeg):
    c=np.zeros(m.nu)
    for i in range(m.nu): c[i]=math.radians(qdeg.get(m.actuator(i).name,0.0))
    return c
def hold(m,d,qdeg,T=10.0,pitch=None,push=0.0):
    place(m,d,qdeg,pitch); d.ctrl[:]=ctrl_from(m,qdeg); x0=d.qpos[:2].copy(); tl=[]
    for i in range(int(T/m.opt.timestep)):
        d.xfrc_applied[1,0]=push if abs(d.time-3.0)<0.05 else 0.0
        mujoco.mj_step(m,d)
        if i%50==0: tl.append(tilt(d))
    tl=np.array(tl)
    return dict(tilt=tl[-1],settle=float(np.ptp(tl[-30:])),h=d.qpos[2]*1000,drift=float(np.linalg.norm(d.qpos[:2]-x0))*1000,qpos=d.qpos.copy())
def contacts(m,d):
    s=set()
    for i in range(d.ncon):
        c=d.contact[i]; a,b=m.geom(c.geom1).name,m.geom(c.geom2).name
        if 'floor' in (a,b): s.add(b if a=='floor' else a)
    return sorted(s)
