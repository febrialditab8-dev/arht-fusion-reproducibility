import math
import numpy as np
import pandas as pd
import torch
from torch import nn
from scipy.optimize import linear_sum_assignment
MATCH_IOU=0.50
FEATURE_CLIP=20.0
PAIR_CONF=0.25
DEVICE=0
EXPECTED_R33="fc4b552c57ba937eb13b01b591bea5e6c178d76fc3402c26494fad5c0d3ab017"

FEATURE_NAMES = [
    "f01_dx_head_to_torso", "f02_dy_head_to_torso", "f03_log_width_ratio",
    "f04_log_height_ratio", "f05_log_area_ratio", "f06_vertical_gap",
    "f07_horizontal_overlap", "f08_center_distance", "f09_union_aspect",
    "f10_union_area_fraction", "f11_head_conf", "f12_torso_conf", "f13_conf_product"
]


TARGET_NAMES = ["t_x1","t_y1","t_x2","t_y2"]


def iou_xyxy(a,b):
    x1=max(float(a[0]),float(b[0])); y1=max(float(a[1]),float(b[1]))
    x2=min(float(a[2]),float(b[2])); y2=min(float(a[3]),float(b[3]))
    inter=max(0,x2-x1)*max(0,y2-y1)
    area_a=max(0,float(a[2])-float(a[0]))*max(0,float(a[3])-float(a[1]))
    area_b=max(0,float(b[2])-float(b[0]))*max(0,float(b[3])-float(b[1]))
    return inter/(area_a+area_b-inter+1e-9)


def match_pred_to_gt(preds,gts,threshold=MATCH_IOU):
    """Satu-ke-satu; dummy unmatched dan IoU threshold masuk ke optimisasi."""
    n,m=len(preds),len(gts)
    if not n or not m:
        return {}
    scores=np.array([[iou_xyxy(p["xyxy"],g["xyxy"]) for g in gts] for p in preds],dtype=float)
    # Dummy cols = 0. GT scores = IoU - threshold (+eps untuk IoU tepat threshold).
    weights=np.concatenate([scores-threshold+1e-9,np.zeros((n,n))],axis=1)
    rr,cc=linear_sum_assignment(-weights)
    return {int(r):{"gt_idx":int(c),"iou":float(scores[r,c])}
            for r,c in zip(rr,cc) if c<m and scores[r,c]>=threshold}


def box_union(h,t):
    a,b=h["xyxy"],t["xyxy"]
    return [min(a[0],b[0]),min(a[1],b[1]),max(a[2],b[2]),max(a[3],b[3])]


def relation_features(h,t,W,H):
    a,b=h["xyxy"],t["xyxy"]
    wh=max(a[2]-a[0],1e-9); hh=max(a[3]-a[1],1e-9)
    wt=max(b[2]-b[0],1e-9); ht=max(b[3]-b[1],1e-9)
    cxh=(a[0]+a[2])/2; cyh=(a[1]+a[3])/2
    cxt=(b[0]+b[2])/2; cyt=(b[1]+b[3])/2
    u=box_union(h,t)
    wu=max(u[2]-u[0],1e-9); hu=max(u[3]-u[1],1e-9)
    overlap=max(0,min(a[2],b[2])-max(a[0],b[0]))
    sh=float(h["conf"]); st=float(t["conf"])
    v=[(cxt-cxh)/wt,(cyt-cyh)/ht,math.log(wh/wt),math.log(hh/ht),
       math.log((wh*hh)/(wt*ht)),(b[1]-a[3])/ht,
       overlap/min(wh,wt),math.hypot(cxt-cxh,cyt-cyh)/math.hypot(wt,ht),
       wu/hu,(wu*hu)/max(W*H,1),sh,st,sh*st]
    if len(v)!=13 or not all(map(math.isfinite,v)):
        raise ValueError("13 fitur tidak valid; cek bounding box prediksi.")
    return [float(np.clip(x,-FEATURE_CLIP,FEATURE_CLIP)) for x in v],u


def person_offset_targets(union_box,person_box):
    u=union_box;p=person_box
    wu=u[2]-u[0];hu=u[3]-u[1]
    if wu<=0 or hu<=0:
        raise ValueError("Union box tidak valid.")
    return [(p[0]-u[0])/wu,(p[1]-u[1])/hu,
            (p[2]-u[2])/wu,(p[3]-u[3])/hu]


class ARHTNet(nn.Module):
    def __init__(self,input_dim=13,d1=64,d2=32,dropout1=0.2,dropout2=0.1):
        super().__init__()
        self.shared=nn.Sequential(
            nn.Linear(input_dim,d1),nn.LayerNorm(d1),nn.ReLU(),nn.Dropout(dropout1),
            nn.Linear(d1,d2),nn.LayerNorm(d2),nn.ReLU(),nn.Dropout(dropout2))
        self.relation_head=nn.Sequential(nn.Linear(d2,16),nn.ReLU(),nn.Linear(16,1))
        self.box_head=nn.Sequential(nn.Linear(d2,16),nn.ReLU(),nn.Linear(16,4))
    def forward(self,x):
        z=self.shared(x)
        return self.relation_head(z).squeeze(-1),self.box_head(z)


def union_box(a,b):
    return [min(a[0],b[0]),min(a[1],b[1]),max(a[2],b[2]),max(a[3],b[3])]


def fixed_expand(u,W,H):
    wu=u[2]-u[0];hu=u[3]-u[1]
    return [max(0,u[0]-0.20*wu),max(0,u[1]-0.05*hu),
            min(W,u[2]+0.20*wu),min(H,u[3]+0.45*hu)]


def decode_learned(offset,u,W,H):
    wu=u[2]-u[0];hu=u[3]-u[1]
    b=[u[0]+offset[0]*wu,u[1]+offset[1]*hu,u[2]+offset[2]*wu,u[3]+offset[3]*hu]
    if not np.all(np.isfinite(b)):return None
    b=[max(0,min(W,b[0])),max(0,min(H,b[1])),max(0,min(W,b[2])),max(0,min(H,b[3]))]
    return b if b[2]>b[0] and b[3]>b[1] else None


def result_to_boxes(result,semantic_ids):
    out = {"head":[],"torso":[],"person":[]}
    if result.boxes is None:
        return out
    xyxy = result.boxes.xyxy.cpu().numpy()
    conf = result.boxes.conf.cpu().numpy()
    cls = result.boxes.cls.cpu().numpy().astype(int)
    H,W = result.orig_shape
    for box,score,cid in zip(xyxy,conf,cls):
        if int(cid) not in semantic_ids:
            continue
        x1,y1,x2,y2 = map(float,box)
        x1,x2 = max(0,min(W,x1)),max(0,min(W,x2))
        y1,y2 = max(0,min(H,y1)),max(0,min(H,y2))
        if x2<=x1 or y2<=y1:
            continue
        name = semantic_ids[int(cid)]
        out[name].append({"xyxy":[x1,y1,x2,y2],"conf":float(score)})
    for name in out:
        out[name].sort(key=lambda x:x["conf"],reverse=True)
        for i,b in enumerate(out[name]):
            b["pred_idx"] = i
    return out


def geometry_gate(h,t):
    # Identical spatial criteria to legacy E2, excluding its score threshold.
    a,b=h['xyxy'],t['xyxy']
    wh=a[2]-a[0]; wt=b[2]-b[0]; ht=b[3]-b[1]
    return bool((a[1]+a[3])<(b[1]+b[3]) and
        abs((a[0]+a[2]-b[0]-b[2])/2)<=max(.75*wt,1.5*wh)
        and b[1]-a[3]<=.75*ht and .20<=wh/max(wt,1e-9)<=1.20)


def load_bundle(path,seed,sc):
    # Load only verified, self-generated weights.
    b=torch.load(path,map_location='cpu',weights_only=True)
    assert b['protocol_sha256']==EXPECTED_R33 and b['seed']==seed+42 and b['detector_seed']==seed
    assert b['feature_names']==sc['feature_names']==FEATURE_NAMES
    assert b['feature_clip']==sc['feature_clip']==FEATURE_CLIP
    mu=np.asarray(b['scaler_mean'],np.float32); sd=np.asarray(b['scaler_std'],np.float32)
    assert mu.shape==sd.shape==(13,) and np.isfinite(mu).all() and np.isfinite(sd).all() and (sd>0).all()
    np.testing.assert_allclose(mu,sc['mean'],rtol=1e-6,atol=1e-7)
    np.testing.assert_allclose(sd,sc['std'],rtol=1e-6,atol=1e-7)
    model=ARHTNet(**b['model_config']); model.load_state_dict(b['model_state'])
    assert sum(x.numel() for x in model.parameters())==4309
    return model.to(f'cuda:{DEVICE}').eval(),mu,sd


@torch.no_grad()
def forward_features(model,raw,mu,sd):
    raw=np.asarray(raw,np.float32).reshape(-1,13)
    if len(raw)==0: return np.empty(0),np.empty((0,4))
    x=(np.clip(raw,-FEATURE_CLIP,FEATURE_CLIP)-mu)/sd
    device=next(model.parameters()).device
    probs=[]; offs=[]
    for i in range(0,len(x),1024):
        l,o=model(torch.from_numpy(x[i:i+1024]).to(device))
        probs.append(torch.sigmoid(l).cpu().numpy()); offs.append(o.cpu().numpy())
    pr,of=np.concatenate(probs),np.concatenate(offs)
    assert np.isfinite(pr).all() and np.isfinite(of).all()
    return pr,of


def score_common_pairs(pred,model,mu,sd):
    # Pair pool identical across all future methods, no GT filtering.
    heads=[h for h in pred['detections']['head'] if h['conf']>=PAIR_CONF]
    torsos=[t for t in pred['detections']['torso'] if t['conf']>=PAIR_CONF]
    W,H=pred['width'],pred['height']
    raw=[]; keys=[]; unions=[]
    for h in heads:
        for t in torsos:
            f,u=relation_features(h,t,W,H); raw.append(f); keys.append((h,t)); unions.append(u)
    probs,offs=forward_features(model,raw,mu,sd)
    out=[]
    for (h,t),u,pr,off in zip(keys,unions,probs,offs):
        c=math.sqrt(h['conf']*t['conf']); gate=geometry_gate(h,t)
        b=decode_learned(off,u,W,H)
        out.append(dict(hi=int(h['pred_idx']),ti=int(t['pred_idx']),
            head_conf=float(h['conf']),torso_conf=float(t['conf']),
            conf_only=float(c),geometry_gate=gate,
            geometry_rank=float(.5*int(gate)+.5*c),
            legacy_e2_score=float((h['conf']+t['conf'])/2),
            relation_probability=float(pr),learned_score=float(pr*c),
            union=list(map(float,u)),fixed=list(map(float,fixed_expand(u,W,H))),
            adaptive=None if b is None else list(map(float,b)),
            offsets=list(map(float,off))))
    assert len(out)==len(heads)*len(torsos)
    return out


def regression_diagnostic(f,seed):
    q=f[f.has_box_target.eq(1)]
    assert len(q)>0 and q.relation_label.eq(1).all()
    vals=[]
    for r in q.itertuples(index=False):
        u=[r.union_x1,r.union_y1,r.union_x2,r.union_y2]
        gt=[r.person_gt_x1,r.person_gt_y1,r.person_gt_x2,r.person_gt_y2]
        off=[r.offset_pred_x1,r.offset_pred_y1,r.offset_pred_x2,r.offset_pred_y2]
        b=decode_learned(off,u,r.image_w,r.image_h)
        vals.append(dict(detector_seed=seed,image_id=r.image_id,head_pred_idx=r.head_pred_idx,
            torso_pred_idx=r.torso_pred_idx,union_iou=iou_xyxy(u,gt),
            fixed_iou=iou_xyxy(fixed_expand(u,r.image_w,r.image_h),gt),
            adaptive_iou=iou_xyxy(b,gt) if b is not None else 0.,
            adaptive_valid=b is not None))
    return pd.DataFrame(vals)

