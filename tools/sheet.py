"""A sheet of labelled strips to look through: sheet.py LABELS.jsonl OUT.jpg [KIND[,KIND]] [COUNT] ("" for every kind)."""
import json,sys,random,cv2,numpy as np
sys.path[:0]=['.']
from wb import glyphs as G, spread
src,out,kinds,n=sys.argv[1],sys.argv[2],(sys.argv[3:4] or [''])[0].split(','),int((sys.argv[4:5] or [64])[0])
L=[json.loads(x) for x in open(src,encoding='utf-8')]
if kinds!=['']: L=[d for d in L if d.get('kind') in kinds]
random.seed(1); random.shuffle(L); L=L[:n]; T=[]
for d in L:
    im=G.small(cv2.imdecode(np.fromfile(d['img'],np.uint8),1))
    if d.get('seat'): up=spread.upright(im,d['seat']); im=np.zeros_like(im); im[:up.shape[0],:up.shape[1]]=up
    s=G.strip(im,d['box'],G.LONG if d['long'] else G.WIDTH)
    s=cv2.resize(s,None,fx=1.5,fy=1.5); w=s.shape[1]
    lab=np.zeros((22,w,3),np.uint8); cv2.putText(lab,f"{d['text']}"+(f" > {d['got']} {d['sure']}" if 'got' in d else ''),(2,16),0,0.5,(0,255,255),1); T.append(cv2.vconcat([s,lab]))
c=max(1,1540//T[0].shape[1]) if T else 1
while len(T)%c: T.append(np.zeros_like(T[0]))
T=[t if t.shape==T[0].shape else cv2.resize(t,T[0].shape[1::-1]) for t in T]
cv2.imwrite(out,cv2.vconcat([cv2.hconcat(T[i:i+c]) for i in range(0,len(T),c)]))
