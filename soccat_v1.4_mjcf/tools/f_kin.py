# generic kinematic tree for SoCCat v0.9f (zero pose frame = Siyu's frame B, legs unrolled)
import numpy as np
from scipy.spatial.transform import Rotation as R
def rot(axis, ang_deg, p):
    T=np.eye(4); Rm=R.from_rotvec(np.asarray(axis,float)/np.linalg.norm(axis)*np.radians(ang_deg)).as_matrix()
    T[:3,:3]=Rm; T[:3,3]=np.asarray(p)-Rm@np.asarray(p); return T
class Tree:
    def __init__(self):
        self.links={}   # name -> dict(parent, joint, point, axis, parts)
        self.order=[]
    def add(self,name,parent,joint,point,axis,parts):
        self.links[name]=dict(parent=parent,joint=joint,point=np.array(point,float),axis=np.array(axis,float)/np.linalg.norm(axis),parts=list(parts)); self.order.append(name)
    def link_T(self,q):
        T={}
        for n in self.order:
            L=self.links[n]; Tp=T[L['parent']] if L['parent'] else np.eye(4)
            if L['joint']:
                p=(Tp@np.r_[L['point'],1])[:3]; a=Tp[:3,:3]@L['axis']
                T[n]=rot(a,q.get(L['joint'],0.0),p)@Tp
            else: T[n]=Tp
        return T
    def part_T(self,q):
        LT=self.link_T(q); return {p:LT[n] for n in self.order for p in self.links[n]['parts']}
    def link_of(self):
        return {p:n for n in self.order for p in self.links[n]['parts']}
    def parent(self,n): return self.links[n]['parent']
