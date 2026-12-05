import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

# CELL 3 — Deterministic evaluation and fusion engine (reuse unchanged for R4)
def ious(box,boxes):
    a=np.asarray(box,float); b=np.asarray(boxes,float).reshape(-1,4)
    if not len(b):return np.empty(0)
    wh=np.maximum(0,np.minimum(a[2:],b[:,2:])-np.maximum(a[:2],b[:,:2])); inter=wh.prod(axis=1)
    area=(a[2:]-a[:2]).prod(); areas=(b[:,2:]-b[:,:2]).prod(axis=1)
    return inter/np.maximum(area+areas-inter,1e-12)

def overlap(box,boxes,thr): return bool(len(boxes) and np.any(ious(box,boxes)>=thr))

def legacy_match(ps,how,tau):
    e=[p for p in ps if p['relation_probability']>=tau]
    if not e:return []
    if how=='greedy':
        out=[]; hs=set(); ts=set()
        for x in sorted(e,key=lambda x:(-x['relation_probability'],x['hi'],x['ti'])):
            if x['hi'] not in hs and x['ti'] not in ts: out.append(x);hs.add(x['hi']);ts.add(x['ti'])
        return out
    h=sorted({x['hi'] for x in e}); t=sorted({x['ti'] for x in e}); hi={v:i for i,v in enumerate(h)};ti={v:i for i,v in enumerate(t)}
    w=np.full((len(h),len(t)+len(h)),-1e6);w[:,len(t):]=0; lookup={}
    for x in e:
        k=(hi[x['hi']],ti[x['ti']]);w[k]=x['relation_probability']-tau+1e-10;lookup[k]=x
    a,b=linear_sum_assignment(-w)
    return [lookup[i,j] for i,j in zip(a,b) if (i,j) in lookup and w[i,j]>0]

def exact_budget(ps,key,cap):
    if not ps:return []
    h=sorted({x['hi'] for x in ps});t=sorted({x['ti'] for x in ps});n,m=len(h),len(t);k=min(n,m,cap)
    if not k:return []
    hi={v:i for i,v in enumerate(h)};ti={v:i for i,v in enumerate(t)};lookup={}
    assert len(ps)==n*m
    # Exact cardinality: m-k dummy rows and n-k dummy columns. Dummy-to-dummy forbidden.
    w=np.full((n+m-k,n+m-k),-1e6);w[:n,m:]=0;w[n:,:m]=0
    for x in ps:
        pos=(hi[x['hi']],ti[x['ti']]);w[pos]=x[key];lookup[pos]=x
    a,b=linear_sum_assignment(-w);out=[lookup[i,j] for i,j in zip(a,b) if i<n and j<m]
    assert len(out)==k and len({x['hi'] for x in out})==len({x['ti'] for x in out})==k
    return out

METHODS=('E1','E2','E3','E4','E5','C1','C2','C3')
SCORE={'C1':'conf_only','C2':'geometry_rank','C3':'learned_score'}
def detections(pred,ps,method,cfg,track='ranked',cap=3):
    direct=pred['detections']['person']; base=[x for x in direct if x['conf']>=.25]
    originals=base if track=='legacy' else direct
    out=[dict(xyxy=x['xyxy'],conf=x['conf'],source='direct') for x in originals]
    if method=='E1':return out,dict(pool=len(ps),selected=0,score_rejected=0,invalid=0,duplicate=0,nms=0,added=0)
    if method=='E2':
        chosen=[x for x in ps if x['geometry_gate'] and x['legacy_e2_score']>=.30];key='legacy_e2_score'; box='fixed'; dup=.25; nms=.40; floor=.30
    elif method in SCORE:
        key=SCORE[method];chosen=exact_budget(ps,key,cap);box='fixed';dup=.25;nms=.40;floor=0.
    else:
        chosen=legacy_match(ps,'greedy' if method=='E3' else 'hungarian',cfg['relation']); key='learned_score';box='adaptive' if method=='E5' else 'fixed';dup=cfg['dup'];nms=.40;floor=cfg['fusion']
    a=dict(pool=len(ps),selected=len(chosen),score_rejected=0,invalid=0,duplicate=0,nms=0,added=0); added=[];baseboxes=[x['xyxy'] for x in base]
    for x in sorted(chosen,key=lambda p:(-p[key],p['hi'],p['ti'])):
        b=x[box];sc=x[key]
        if sc<floor:a['score_rejected']+=1;continue
        if b is None:a['invalid']+=1;continue
        if overlap(b,baseboxes,dup):a['duplicate']+=1;continue
        if overlap(b,[z['xyxy'] for z in added],nms):a['nms']+=1;continue
        added.append(dict(xyxy=b,conf=sc,source='fusion'))
    a['added']=len(added);assert a['selected']==sum(a[k] for k in ('score_rejected','invalid','duplicate','nms','added'))
    return out+added,a

def build(seed,method,cfg,track='ranked',cap=3):
    pred,ps=DATA[seed]; out={}; stats=[]
    for i in sorted(GT):
        out[i],a=detections(pred[i],ps[i]['pairs'],method,cfg,track,cap);stats.append(dict(image_id=i,**a))
    return out,pd.DataFrame(stats)

def events(out,gt,threshold=.5):
    assert set(out)==set(gt)
    g={i:np.array([x['xyxy'] for x in v['person']],float).reshape(-1,4) for i,v in gt.items()}
    used={i:np.zeros(len(b),bool) for i,b in g.items()}
    ranked=sorted(((float(x['conf']),i,j,x) for i,ds in out.items() for j,x in enumerate(ds)),key=lambda a:(-a[0],a[1],a[2]))
    scores=[];tp=[]
    for sc,i,j,x in ranked:
        ov=ious(x['xyxy'],g[i]);ov[used[i]]=-1
        yes=bool(len(ov) and ov.max()>=threshold)
        if yes:used[i][int(ov.argmax())]=True
        scores.append(sc);tp.append(int(yes))
    return np.array(scores,float),np.array(tp,int),sum(map(len,g.values()))

def curve(out,gt,threshold=.5):
    sc,tp,n=events(out,gt,threshold); ct=np.cumsum(tp); cf=np.cumsum(1-tp)
    ends=np.flatnonzero(np.r_[sc[:-1]!=sc[1:],True]) if len(sc) else np.array([],int)
    # Include no detections, and only realizable thresholds (ties kept together).
    t=np.r_[0,ct[ends]];f=np.r_[0,cf[ends]];th=np.r_[1.000001,sc[ends]]
    p=np.divide(t,t+f,out=np.zeros(len(t),float),where=(t+f)>0);r=t/max(n,1)
    return pd.DataFrame(dict(threshold=th,tp=t,fp=f,fn=n-t,precision=p,recall=r,f1=np.divide(2*t,2*t+f+n-t,out=np.zeros(len(t),float),where=(2*t+f+n-t)>0),fppi=f/len(gt)))

def ap101(out,gt,thr):
    _,tp,n=events(out,gt,thr)
    if not len(tp) or not n:return 0.
    rec=np.cumsum(tp)/n;prec=np.cumsum(tp)/np.arange(1,len(tp)+1)
    return float(np.mean([prec[rec>=r].max() if np.any(rec>=r) else 0. for r in np.linspace(0,1,101)]))

def metrics(out,gt):
    c=curve(out,gt); z=c.iloc[-1].to_dict(); ap=[ap101(out,gt,t) for t in np.linspace(.5,.95,10)]
    return {**z,'ap50':ap[0],'ap75':ap[5],'ap50_95':float(np.mean(ap))}

def operating(c,target):
    # Maximum recall under <= target FPPI; tie lower FP then higher threshold.
    return c[c.fppi<=target+1e-12].sort_values(['recall','fp','threshold'],ascending=[False,True,False]).iloc[0].to_dict()

