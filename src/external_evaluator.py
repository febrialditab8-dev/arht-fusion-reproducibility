import math
from collections import defaultdict, Counter
import numpy as np
import pandas as pd

def clipbox(raw,W,H):
    if raw is None:return None
    a=np.asarray(raw,float)
    assert a.shape==(4,) and np.isfinite(a).all(),raw
    x,y,w,h=a
    if w<=0 or h<=0:return None
    b=[max(0,min(W,x)),max(0,min(H,y)),max(0,min(W,x+w)),max(0,min(H,y+h))]
    return b if b[2]>b[0] and b[3]>b[1] else None


def area(b): return (b[2]-b[0])*(b[3]-b[1]) if b is not None else 0.


def stretch(b,W,H):return [b[0]*640/W,b[1]*640/H,b[2]*640/W,b[3]*640/H]


def visibility(f,v):
    if v is None:return None
    return float(np.clip(area(v)/area(f),0,1))


def occ_bin(r):return 'unknown' if r is None else 'low_visibility' if r<.5 else 'medium_visibility' if r<.8 else 'high_visibility'


def scale_bin(h):return 'small' if h<64 else 'medium' if h<128 else 'large'


def overlaps_matrix(a,b,ioa=False):
    a=np.asarray(a,float).reshape(-1,4);b=np.asarray(b,float).reshape(-1,4)
    wh=np.maximum(0,np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2])); inter=wh.prod(axis=2)
    da=(a[:,2:]-a[:,:2]).prod(axis=1)[:,None]; ga=(b[:,2:]-b[:,:2]).prod(axis=1)[None,:]
    return inter/np.maximum(da if ioa else da+ga-inter,1e-12)


def image_match(ds,g,thr):
    order=sorted(range(len(ds)),key=lambda j:(-float(ds[j]['conf']),j)); ds=[ds[j] for j in order]
    a=[x['xyxy'] for x in ds]; b=[x['xyxy'] for x in g['person']]
    ov=overlaps_matrix(a,b); ign=overlaps_matrix(a,g['ignore'],True)
    used=np.zeros(len(b),bool); rows=[]
    for j,d in enumerate(ds):
        o=ov[j].copy();o[used]=-1
        if len(o) and o.max()>=thr:
            k=int(o.argmax());used[k]=True; status='TP'
        elif ign.shape[1] and ign[j].max()>=.5:k=-1;status='IGNORE'
        else:k=-1;status='FP'
        rows.append((float(d['conf']),order[j],status,k,d['source']))
    return rows


def summarize_events(rows,n,ni):
    # rows: (score,image_id,det_idx,status,gt_idx,source)
    ranked=sorted((x for x in rows if x[3]!='IGNORE'),key=lambda x:(-x[0],x[1],x[2]))
    sc=np.array([x[0] for x in ranked]); tp=np.array([x[3]=='TP' for x in ranked],int)
    ct=np.cumsum(tp);cf=np.cumsum(1-tp)
    ends=np.flatnonzero(np.r_[sc[:-1]!=sc[1:],True]) if len(sc) else np.array([],int)
    t=np.r_[0,ct[ends]]; f=np.r_[0,cf[ends]]; th=np.r_[1.000001,sc[ends]]
    p=np.divide(t,t+f,out=np.zeros(len(t),float),where=t+f>0);r=t/max(n,1)
    c=pd.DataFrame(dict(threshold=th,tp=t,fp=f,fn=n-t,precision=p,recall=r,f1=np.divide(2*t,t+f+n,out=np.zeros(len(t),float),where=t+f+n>0),fppi=f/ni))
    # 101-point interpolated AP uses individual score-ranked events as in R3.4B.
    rec=ct/max(n,1);prec=ct/np.arange(1,len(tp)+1)
    ap=float(np.mean([prec[rec>=x].max() if np.any(rec>=x) else 0. for x in np.linspace(0,1,101)])) if n else float('nan')
    return c,ap


def evaluate_external(out,gt,thresholds):
    assert set(out)==set(gt)
    n=sum(len(v['person']) for v in gt.values());ni=len(gt); assert n>0
    ap=[]; rows50=[]; curve50=None
    for thr in np.linspace(.5,.95,10):
        rows=[(s,i,j,k,g,src) for i in sorted(gt) for s,j,k,g,src in image_match(out[i],gt[i],thr)]
        c,a=summarize_events(rows,n,ni);ap.append(a)
        if thr==.5:rows50=rows;curve50=c
    z=curve50.iloc[-1].to_dict();z.update(ap50=ap[0],ap75=ap[5],ap50_95=float(np.mean(ap)),ignored=sum(r[3]=='IGNORE' for r in rows50),images=ni,person_gt=n)
    # Descriptive log-average miss rate at 9 FPPI anchors; no threshold deployment selection.
    miss=[max(1e-10,1-curve50.loc[curve50.fppi<=x+1e-12,'recall'].max()) for x in np.logspace(-2,0,9)]
    z['lamr_01_1']=float(np.exp(np.mean(np.log(miss))))
    ops=[]; strata=[]; traces=[]
    for label,th in thresholds:
        active=[r for r in rows50 if r[0]>=th]; c,_=summarize_events(active,n,ni);v=c.iloc[-1].to_dict();v['threshold']=th;v['operating_point']=label;v['ignored']=sum(r[3]=='IGNORE' for r in active);ops.append(v)
        hits={(r[1],r[4]) for r in active if r[3]=='TP'}
        for axis in ('visibility_bin','scale_bin'):
            count=Counter(); detected=Counter()
            for i,g in gt.items():
                for k,x in enumerate(g['person']):
                    cat=x[axis];count[cat]+=1; detected[cat]+=int((i,k) in hits)
            for cat in sorted(count):strata.append(dict(operating_point=label,axis=axis,stratum=cat,gt=count[cat],tp=detected[cat],fn=count[cat]-detected[cat],recall=detected[cat]/count[cat]))
        if label=='legacy_025': traces=[dict(image_id=i,gt_idx=k,detected=int((i,k) in hits),visibility_bin=x['visibility_bin'],scale_bin=x['scale_bin']) for i,g in gt.items() for k,x in enumerate(g['person'])]
    return z,curve50,ops,strata,traces

