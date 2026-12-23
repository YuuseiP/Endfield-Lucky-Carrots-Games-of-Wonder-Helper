"""Decisions of a recorded round, made again by the present code: replay.py RUN ROUND FIRST LAST (frame numbers).

Prints what is read of all four seats, the new advice and the one that was given then."""
import sys,os,tempfile,pathlib,json,re; sys.path[:0]=['.','scripts']; os.environ.setdefault('WITCH_TEMP','0')   # as scripts/assist.py
import cv2, assist
from wb.vision import Reader
from wb.advisor import Tracker
from wb.shopvision import ShopMemory
from wb.deck import DeckMemory
from wb.brain import Brain
from wb import deckpage
R=f'runs/record/{sys.argv[1]}/'; rnd,a,b_=map(int,sys.argv[2:5])
L=[json.loads(x) for x in open(R+'advice.jsonl',encoding='utf-8')]; old={d['frame'][:5]:d['advice'] for d in L}
P=[json.loads(x) for x in open(R+'players.jsonl',encoding='utf-8')]; seat={p['player']:p['seat'] for p in P if p['seat'] is not None}
tmp=pathlib.Path(tempfile.mkdtemp()); mine=[p for p in P if p['me'] and p['round']==rnd and p['page']=='bless'][-1]['data'].split('（')[0].split()
(tmp/'m.json').write_text(json.dumps({'owned':mine,'round':rnd-1,'suits':{'R71':1,'R74':1,'R76':1}}))
b=Brain(threads=6); step=assist.Step(Reader(),Tracker(),ShopMemory(tmp/'m.json'),None,DeckMemory(tmp/'d.json'),brain=b)
load=lambda n: cv2.resize(cv2.imread(R+f'{n:05d}.jpg'),(2560,1440),interpolation=cv2.INTER_CUBIC)
have=lambda n: pathlib.Path(R+f'{n:05d}.jpg').exists()
step.tracker.round=rnd
pages=[int(d['frame'][:5]) for d in L if d['kind']=='deck' and int(d['frame'][:5])<a]
lo=min(int(d['frame'][:5]) for d in L if d['kind']=='table' and f'"round": {rnd},' in d['info'])
for n in range(lo,a):
    if not have(n): continue
    im=load(n)
    if not deckpage.is_open(im): continue
    step.seat=seat.get(deckpage.player(step.reader,im)); step(im); step(im)
for s,v in sorted(step.players.items()): print('座',s,v.get('bless'),' '.join(map(str,v.get('deck') or ())))
print('我',mine,len(step.deck.cards),step.deck.size)
f=lambda t: re.sub(r"Advice\(action='(\w+)', confidence=([\d.]{1,4})[\d]*, reason='(.*)'\)",r'\1 \3',str(t))
for n in range(a,b_):
    if not have(n): continue
    out=step(load(n))
    if out[0]!='table': print(n,out[0],str(out[1])[:90],'|',str(out[2])[:70],'| 旧:',str(old.get(f'{n:05d}'))[:90]); continue
    s=out[2]; print(n,dict(s.points),'限',dict(s.caps),'加',dict(s.extras),'停',[k for k in s.stood if s.stood[k]],'堆',s.pile,'手',[c[0] for c in b.held],'对手',{k:v[1] for k,v in s.hands.items() if v[0]==s.points.get(k)},'| 新:',f(out[1]),'| 旧:',f(old.get(f'{n:05d}')))
