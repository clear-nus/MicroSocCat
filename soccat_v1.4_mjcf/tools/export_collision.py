"""v1.1: collision shapes for the MJCF (written into hardware/stl as col_*.stl and listed under `collision:` in robot.yaml).
Bits: 1 floor, 2 trunk, 4 paws, 8 hip roll servos and yaw brackets.
 - trunk: upper body one convex hull, lower body (below the hip axis) as 14 mm convex columns so the toe pockets and leg
   openings keep their shape; conaffinity 2 (paws touch it)
 - paws: convex hull of paw + ankle servo, contype 7 conaffinity 4 (floor, trunk, other paw)
 - head, thighs, haunches, arms: convex hulls, floor only
 - hip roll servo + yaw brackets: boxes/hulls on the yaw link, bit 8, so the two hips cannot yaw into each other"""
import sys, os, yaml, numpy as np, trimesh
D=sys.argv[1]; STL=D+'/hardware/stl'; Y=yaml.safe_load(open(D+'/robot.yaml'))
L=Y['links']; col=[]
def save(name, m, body, contype, conaff):
    m.export(f'{STL}/{name}.stl'); col.append(dict(body=body, mesh=name, contype=contype, conaffinity=conaff))
ld=lambda k: trimesh.load(f'{STL}/{k}.stl', process=True)
S=trimesh.util.concatenate([ld('FRONT'), ld('BACK')]); V=S.vertices
hip_z=min(j['point'][2] for j in Y['joints'] if j['name'].endswith('hip_pitch'))
save('col_trunk_upper', trimesh.convex.convex_hull(V[V[:,2]>hip_z-2]), 'trunk_base', 1, 2)
low=V[V[:,2]<=hip_z]; W=14.0; ci=0
for x0 in np.arange(low[:,0].min(), low[:,0].max()+W, W):
    for y0 in np.arange(low[:,1].min(), low[:,1].max()+W, W):
        sel=low[(low[:,0]>=x0-1)&(low[:,0]<x0+W+1)&(low[:,1]>=y0-1)&(low[:,1]<y0+W+1)]
        if len(sel)<10: continue
        try: h=trimesh.convex.convex_hull(sel)
        except Exception: continue
        if h.volume<1.0: continue
        save(f'col_trunk_low{ci}', h, 'trunk_base', 1, 2); ci+=1
for s,side in (('L','left'),('R','right')):
    save(f'col_paw_{s}', trimesh.convex.convex_hull(np.vstack([ld(f'leg_{s}_FOOT').vertices, ld(f'leg_{s}_AS').vertices])), f'{side}_ankle', 7, 4)
    save(f'col_thigh_{s}', trimesh.convex.convex_hull(ld(f'leg_{s}_THIGH').vertices), f'{side}_hip_pitch', 1, 0)
    save(f'col_haunch_{s}', trimesh.convex.convex_hull(ld(f'leg_{s}_HAUNCH').vertices), f'{side}_hip_pitch', 1, 0)
    save(f'col_yaw_{s}', trimesh.convex.convex_hull(np.vstack([ld(f'leg_{s}_RS').vertices, ld(f'leg_{s}_YB').vertices, ld(f'leg_{s}_YB2').vertices])), f'{side}_hip_yaw', 8, 8)
    save(f'col_arm_{s}', trimesh.convex.convex_hull(np.vstack([ld(f'ARM{s}').vertices, ld(f'SR{s}').vertices])), f'{side}_shoulder_roll', 1, 0)
save('col_head', trimesh.convex.convex_hull(ld('HEADSHELL').vertices), 'head_pitch', 1, 0)
Y['collision']=col
txt=open(D+'/robot.yaml').read(); hdr=''.join(l for l in txt.splitlines(True) if l.startswith('#'))
open(D+'/robot.yaml','w').write(hdr+yaml.safe_dump(Y,sort_keys=False,width=200,default_flow_style=None))
print(len(col),'collision meshes')
