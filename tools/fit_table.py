"""Where the plane of the table lies on the screen: prints UPRIGHT of wb/spread.py. fit_table.py AUDIT.jsonl [...]

Needed again only if the game moves its camera. Finds the corners of cards that lie alone in recorded frames, knows that every
seat has the same places turned by 90 degrees, and solves for the projection (2026-12-22: 1.9 pixels rms)."""
import cv2,json,glob,numpy as np,sys
ROI={0:(400,490,900,625),1:(320,235,470,470),2:(500,125,790,210),3:(810,215,970,510)}
def quads(img):
    hsv=cv2.cvtColor(img,cv2.COLOR_BGR2HSV); m=((hsv[...,2]>205)&(hsv[...,1]<40)).astype('uint8')*255
    m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((9,9),'uint8')); out={}
    for s,(x0,y0,x1,y1) in ROI.items():
        z=np.zeros_like(m); z[y0:y1,x0:x1]=m[y0:y1,x0:x1]; L=[]
        for c in cv2.findContours(z,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0]:
            a=cv2.contourArea(c)
            if a<2200: continue
            h=cv2.convexHull(c); q=cv2.approxPolyDP(h,0.05*cv2.arcLength(h,True),True)
            if len(q)==4 and cv2.contourArea(q)>0.9*cv2.contourArea(h) and a>0.80*cv2.contourArea(h) and cv2.contourArea(h)<11500: L.append(q[:,0].astype(float))
        out[s]=L
    return out
rows=[json.loads(x) for f in sys.argv[1:] for x in open(f,encoding='utf-8')]
rows=[d for d in rows if d['kind']=='table' and all(5<=(d['points'].get(s) or 0) for s in '0123') and any(f'第{k}回' in (d['turn'] or '') for k in (2,3,4))]
import random; random.seed(1); random.shuffle(rows)
got=[]
for d in rows[:140]:
    img=cv2.imread(f"runs/record/{d['run']}/{d['frame']}.jpg"); q=quads(img)
    for s in q: got+=[(s,x) for x in q[s]]
print({s:sum(1 for a,_ in got if a==s) for s in range(4)})
AT={0:(0,{-1.5:486,-1:537,-.5:589,0:640,.5:691,1:743,1.5:796}),2:(0,{-1.5:520,-1:560,-.5:600,0:640,.5:680,1:720,1.5:760}),
    1:(1,{-1.5:250,-1:282,-.5:315,0:350,.5:387,1:423,1.5:462}),3:(1,{-1.5:250,-1:282,-.5:315,0:350,.5:387,1:423,1.5:462})}
LIM={0:(7600,8300),1:(4300,6600),2:(3500,3900),3:(4300,6600)}
def tl(q):            # screen order TL TR BR BL
    o=q[np.argsort(q[:,1])]; a=o[:2][np.argsort(o[:2,0])]; b=o[2:][np.argsort(o[2:,0])]; return np.array([a[0],a[1],b[1],b[0]])
acc={}
for s,q in got:
    ax,P=AT[s]; c=q.mean(0)[ax]; t=min(P,key=lambda t:abs(P[t]-c)); a=cv2.contourArea(q.astype('float32'))
    if abs(P[t]-c)<4 and LIM[s][0]<a<LIM[s][1]: acc.setdefault((s,t),[]).append(tl(q))
obs={k:np.median(v,0) for k,v in acc.items()}
for k in sorted(obs): print(k,len(acc[k]),obs[k].round(0).astype(int).tolist())
ROT={0:0,1:1,2:0,3:-1}
def plane(s,t,hg,d,st,d2):
    # upright card in the seat's own view, y down; centre of the table at 0
    x=t*st; r=np.array([[x-.5,-hg/2],[x+.5,-hg/2],[x+.5,hg/2],[x-.5,hg/2]])
    if s==0: return r+[0,d]
    if s==2: return r+[0,-d2]
    r=r+[0,d2]
    if s==1: return np.stack([-r[:,1],r[:,0]],1)      # top of the card points right
    return np.stack([r[:,1],-r[:,0]],1)               # top of the card points left
def scr(p,s):                    # plane rectangle -> screen order TL TR BR BL
    return p[{0:[0,1,2,3],2:[0,1,2,3],1:[3,0,1,2],3:[1,2,3,0]}[s]]
def proj(H,p):
    q=np.c_[p,np.ones(len(p))]@np.append(H,1).reshape(3,3).T; return q[:,:2]/q[:,2:]
def res(z):
    H=z[:8]; return np.concatenate([(proj(H,scr(plane(s,t if s!=3 else -t,*z[8:12]),s))-o).ravel() for (s,t),o in obs.items()])
z=np.array([90,0,640,0,65,330,0,-.05, 1.4,2.7,1.15,2.7],float)
lam=1e-2; r=res(z); 
for it in range(400):
    J=np.stack([(res(z+e)-r)/1e-5 for e in np.eye(12)*1e-5],1); A=J.T@J; step=np.linalg.solve(A+lam*np.diag(np.diag(A)+1e-9),-J.T@r); r2=res(z+step)
    if (r2@r2)<(r@r): z,r,lam=z+step,r2,lam/3
    else: lam*=4
    if lam>1e9: break
print('rms',np.sqrt((r**2).mean()),'max',abs(r).max()); print(z.round(5).tolist())
i=0
for k,o in obs.items(): print(k,abs(r[i:i+8]).max().round(1),end=' '); i+=8
hg,d,st,d2=z[8:12]; H=np.append(z[:8],1).reshape(3,3); hg,d,st,d2=z[8:12]
CW,CH,UW,UH=77,100,460,110          # upright view: size of a card, size of the canvas
A=np.array([[1/CW,0,-UW/2/CW],[0,hg/CH,-hg/2-4*hg/CH],[0,0,1]])      # canvas -> seat's own plane, card centre line at y 0
T={0:np.array([[1,0,0],[0,1,d],[0,0,1]]),2:np.array([[1,0,0],[0,1,-d2],[0,0,1]]),
   1:np.array([[0,-1,-d2],[1,0,0],[0,0,1]]),3:np.array([[0,1,d2],[-1,0,0],[0,0,1]])}
M={s:H@T[s]@A for s in T}
for s in (1,2,3): print(s,(M[s]/M[s][2,2]).round(9).tolist())
