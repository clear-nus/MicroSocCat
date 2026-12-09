import numpy as np, trimesh
from f_kin import rot
def box_frame(m):
    """8-vertex box mesh -> (centre, axes(3x3 rows unit), half extents)"""
    V=m.vertices; c=V.mean(0); vs=sorted([V[i]-V[0] for i in range(1,8)],key=np.linalg.norm); E=[]
    for v in vs:
        if all(abs(np.dot(v,e))<1e-3*np.linalg.norm(v)*np.linalg.norm(e) for e in E): E.append(v)
        if len(E)==3: break
    ax=np.array([e/np.linalg.norm(e) for e in E]); he=np.array([np.linalg.norm(e)/2 for e in E])
    return c,ax,he
def make_box(c,ax,he):
    A=np.array(ax,float).T; U_,_,Vt=np.linalg.svd(A); A=U_@Vt
    if np.linalg.det(A)<0: A[:,2]*=-1
    T=np.eye(4); T[:3,:3]=A; T[:3,3]=c
    return trimesh.creation.box(extents=2*np.asarray(he),transform=T)
def grow_box(m,g):
    c,ax,he=box_frame(m); return make_box(c,ax,he+g)
def cyl_y(c, r, y0, y1, sections=64):
    m=trimesh.creation.cylinder(radius=r,height=abs(y1-y0),sections=sections)
    m.apply_transform(rot([1,0,0],90,[0,0,0])); m.apply_translation([c[0],(y0+y1)/2,c[2]]); return m
def stadium_y(p0,p1,r,y0,y1,sections=64):
    a=cyl_y(p0,r,y0,y1,sections); b=cyl_y(p1,r,y0,y1,sections)
    return trimesh.convex.convex_hull(np.vstack([a.vertices,b.vertices]))
def U(ms): return trimesh.boolean.union(ms,engine='manifold')
def D(a,bs): 
    if not isinstance(bs,(list,tuple)): bs=[bs]
    return trimesh.boolean.difference([a]+list(bs),engine='manifold')
def I(a,b): return trimesh.boolean.intersection([a,b],engine='manifold')
def sweep(parts, point, axis, angles):
    out=[]
    for th in angles:
        T=rot(axis,th,point)
        for p in parts: q=p.copy(); q.apply_transform(T); out.append(q)
    return U(out)
def mirror_y(m):
    q=m.copy(); q.apply_transform(np.diag([1,-1,1,1])); q.invert(); return q
def cap_holes(m):
    import networkx as nx
    m=m.copy(); e=trimesh.grouping.group_rows(m.edges_sorted,require_count=1); be=m.edges_sorted[e]
    G=nx.Graph(); G.add_edges_from(be); V=list(m.vertices); F=list(m.faces)
    for comp in nx.connected_components(G):
        cyc=nx.cycle_basis(G.subgraph(comp))[0]
        c=m.vertices[cyc].mean(0); ci=len(V); V.append(c)
        for i in range(len(cyc)): F.append([cyc[i],cyc[(i+1)%len(cyc)],ci])
    out=trimesh.Trimesh(np.array(V),np.array(F),process=True); out.fix_normals(); return out
def thicken(m, t=1.8, small=40):
    """zero-thickness skin -> watertight shell, offset inward along vertex normals (normals assumed outward)."""
    import networkx as nx
    m=m.copy(); m.merge_vertices()
    e=trimesh.grouping.group_rows(m.edges_sorted,require_count=1); be=m.edges_sorted[e]
    G=nx.Graph(); G.add_edges_from(be); V=list(m.vertices); F=list(m.faces)
    for comp in list(nx.connected_components(G)):
        if len(comp)<=small:
            cyc=nx.cycle_basis(G.subgraph(comp))[0]; c=m.vertices[cyc].mean(0); ci=len(V); V.append(c)
            for i in range(len(cyc)): F.append([cyc[i],cyc[(i+1)%len(cyc)],ci])
    m=trimesh.Trimesh(np.array(V),np.array(F),process=True); trimesh.repair.fix_winding(m)
    # orient: make normals point away from the body centre on average
    if m.is_watertight:
        if m.volume<0: m.invert()
    elif np.mean(np.einsum('ij,ij->i',m.face_normals,m.triangles_center-np.array([-5,0,15])))<0: m.invert()
    n=m.vertex_normals; nV=len(m.vertices)
    inner=m.vertices-n*t
    Vall=np.vstack([m.vertices,inner]); Fo=m.faces; Fi=m.faces[:,::-1]+nV
    # boundary edges oriented as in faces
    eo=m.edges[trimesh.grouping.group_rows(m.edges_sorted,require_count=1)]
    side=[]
    for a,b in eo: side+= [[b,a,a+nV],[b,a+nV,b+nV]]
    F_=[Fo,Fi]+([np.array(side)] if side else [])
    out=trimesh.Trimesh(Vall,np.vstack(F_),process=True)
    return out
