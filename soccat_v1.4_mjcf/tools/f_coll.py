import sys; import os as _os; sys.path.insert(0,_os.path.dirname(_os.path.abspath(__file__)))
import numpy as np, fcl, collections
SOFT={'EYEL','HLL','BLUSHL','EARINL','EYER','HLR','BLUSHR','EARINR','MOUTH','TAIL','PLUG','PLUG0','LIPL','LIPR'}
class Checker:
    def __init__(self,P,tree):
        self.tree=tree; self.lof=tree.link_of(); self.keys=[k for k in P if k in self.lof and k not in SOFT]; self.obj={}
        for k in self.keys:
            m=P[k]; b=fcl.BVHModel(); b.beginModel(len(m.vertices),len(m.faces)); b.addSubModel(m.vertices,m.faces); b.endModel()
            self.obj[k]=fcl.CollisionObject(b,fcl.Transform())
    def setq(self,q):
        T=self.tree.part_T(q)
        for k,o in self.obj.items(): o.setTransform(fcl.Transform(T[k][:3,:3],T[k][:3,3]))
    def pairs(self):
        ks=self.keys; return [(a,b) for i,a in enumerate(ks) for b in ks[i+1:] if self.lof[a]!=self.lof[b]]
    def check(self,q,pairs,margin=0.0):
        self.setq(q); hits=[]
        for a,b in pairs:
            if margin<=0:
                r=fcl.CollisionResult()
                if fcl.collide(self.obj[a],self.obj[b],fcl.CollisionRequest(),r): hits.append((a,b,0.0))
            else:
                r=fcl.DistanceResult(); d=fcl.distance(self.obj[a],self.obj[b],fcl.DistanceRequest(),r)
                if d<margin: hits.append((a,b,d))
        return hits
    def dist(self,q,a,b):
        self.setq(q); r=fcl.DistanceResult(); return fcl.distance(self.obj[a],self.obj[b],fcl.DistanceRequest(),r)
def sweep(C,P,ranges,base,n=300,seed=0):
    rng=np.random.default_rng(seed); cnt=collections.Counter(); bad=0; worst=[]
    for i in range(n):
        q=dict(base)
        for k,(lo,hi) in ranges.items(): q[k]=base.get(k,0)+rng.uniform(lo,hi)
        h=C.check(q,P)
        if h: bad+=1; worst.append(q)
        for a,b,_ in h: cnt[(a,b)]+=1
    return bad,cnt,worst
