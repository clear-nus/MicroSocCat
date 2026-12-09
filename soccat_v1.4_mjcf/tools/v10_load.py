import sys,yaml,numpy as np,trimesh; import os as _os; sys.path.insert(0,_os.path.dirname(_os.path.abspath(__file__)))
from f_kin import Tree
import os
D=os.environ.get('V10D',os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'))
Y=yaml.safe_load(open(D+'/robot.yaml'))
def load():
    P={}
    for link,parts in Y['links'].items():
        for k in parts: P[k]=trimesh.load(f'{D}/hardware/stl/{k}.stl',process=True)
    T=Tree(); T.add('trunk_base',None,None,None,(0,0,1),Y['links']['trunk_base'])
    for j in Y['joints']:
        T.add(j['name'],j['parent'],j['name'],j['point'],j['axis'],Y['links'].get(j['name'],[]))
    return P,T,Y
def stand_q(Y):
    names=[j['name'] for j in Y['joints']]; return {n:np.degrees(v) for n,v in zip(names,Y['poses']['stand'])}
