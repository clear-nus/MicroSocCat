import sys,json; sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__))); from sim_util import *
m,d=load(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'..','sim','scene_soccat.xml'))
out=[]
for hp in np.arange(-45,-4,2.5):
    for kn in np.arange(-30,41,5):
        for da in (-6,-3,0,3,6):
            an=kn-hp+da; q=legs(hp,kn,an); q['left_shoulder_roll']=10; q['right_shoulder_roll']=10
            if not (-36<=an<=90 and -88<=kn<=43 and -88<=hp<=7.8): continue
            r=hold(m,d,q,T=6.0)
            if r['settle']>0.5 or r['tilt']>12 or r['h']<40: continue
            rp=hold(m,d,q,T=6.0,push=0.5); rn=hold(m,d,q,T=6.0,push=-0.5)
            out.append(dict(q=[float(hp),float(kn),float(an)],h=float(r['h']),tilt=float(r['tilt']),pp=float(rp['tilt']),pn=float(rn['tilt'])))
json.dump(out,open('stand_cands.json','w'))
ok=[o for o in out if o['pp']<15 and o['pn']<15]
print(len(out),'stable',len(ok),'push-robust')
for o in sorted(ok,key=lambda o:-o['h'])[:6]: print('high',o)
for o in sorted(ok,key=lambda o:o['h'])[:6]: print('low',o)
for o in sorted(ok,key=lambda o:o['tilt'])[:6]: print('upright',o)
