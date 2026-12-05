"""CPU-only checks, no dataset, no pretrained weights, no network."""
from pathlib import Path
import sys, json, hashlib, inspect
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src import fusion as f, evaluator as e, external_evaluator as x, training_objective as loss
import numpy as np
import torch

def digest(functions):
    return hashlib.sha256(json.dumps({a.__name__:inspect.getsource(a) for a in functions},sort_keys=True,ensure_ascii=False,default=str).encode()).hexdigest()
root=Path(__file__).resolve().parents[1]
protocol=json.loads((root/'protocols/R42B_external_protocol.json').read_text())['protocol']
assert digest([getattr(e,k) for k in ('ious','overlap','legacy_match','exact_budget','detections','build','events','curve','ap101','metrics','operating')])==protocol['engine_sha256']
assert digest([getattr(x,k) for k in ('clipbox','area','stretch','visibility','occ_bin','scale_bin','overlaps_matrix','image_match','summarize_events','evaluate_external')])==protocol['external_evaluator_sha256']
assert digest([getattr(f,k) for k in ('relation_features','decode_learned','load_bundle','forward_features','score_common_pairs','result_to_boxes')])==protocol['fusion_functions_sha256']
print('SOURCE FINGERPRINTS: 3/3 PASS')
h={'xyxy':[40.,20.,60.,40.],'conf':.9,'pred_idx':0};t={'xyxy':[30.,45.,70.,100.],'conf':.8,'pred_idx':0}
features,u=f.relation_features(h,t,200,200)
assert len(features)==13 and f.geometry_gate(h,t)
assert f.fixed_expand(u,200,200)==[22.,16.,78.,136.]
assert f.decode_learned([0,0,0,0],u,200,200)==u
assert f.decode_learned([2,0,-2,0],u,200,200) is None
model=f.ARHTNet().eval();assert sum(p.numel() for p in model.parameters())==4309
p,o=f.forward_features(model,[features],np.zeros(13,np.float32),np.ones(13,np.float32));assert p.shape==(1,) and o.shape==(1,4)
assert torch.isfinite(loss.pair_ciou(torch.tensor([[0.,0.,10.,10.]]),torch.tensor([[0.,0.,10.,10.]]))).all()
val,cl,box=loss.batch_loss(torch.tensor([0.]),torch.zeros(1,4),torch.ones(1),torch.zeros(1,4),torch.tensor([[0.,0.,10.,10.]]),torch.tensor([[0.,0.,10.,10.]]),torch.tensor([True]));assert torch.isfinite(val) and abs(float(box))<1e-5
ps=[dict(hi=i,ti=j,relation_probability=v,learned_score=v,conf_only=v,geometry_rank=v) for i,j,v in [(0,0,.9),(0,1,.8),(1,0,.85),(1,1,.1)]]
assert len(e.exact_budget(ps,'learned_score',2))==2
assert len(e.legacy_match(ps,'greedy',.5))==1 and len(e.legacy_match(ps,'hungarian',.5))==2
g={'a':{'person':[{'xyxy':[0,0,10,10]}]},'b':{'person':[]}}
d={'a':[{'xyxy':[0,0,10,10],'conf':.9},{'xyxy':[0,0,10,10],'conf':.8}],'b':[{'xyxy':[0,0,10,10],'conf':.8}]}
c=e.curve(d,g);assert len(c)==3 and c.iloc[-1].fp==2 and e.operating(c,0)['tp']==1 and e.ap101(d,g,.5)==1
# Valid GT priority over ignore; one unmatched prediction in ignore; one FP.
g={'a':{'person':[{'xyxy':[0,0,10,10],'visibility_bin':'high_visibility','scale_bin':'small'}],'ignore':[[0,0,10,10],[20,20,30,30]]}}
d={'a':[dict(xyxy=b,conf=s,source='direct') for b,s in [([0,0,10,10],.9),([20,20,30,30],.8),([40,40,50,50],.7)]]}
z,c,op,st,tr=x.evaluate_external(d,g,[('legacy_025',.25)])
assert z['tp']==1 and z['fp']==1 and z['ignored']==1 and z['ap50']==1 and len(tr)==1 and tr[0]['detected']==1
assert x.occ_bin(.5)=='medium_visibility' and x.occ_bin(.8)=='high_visibility' and x.scale_bin(64)=='medium'
print('SYNTHETIC CPU SMOKE TESTS PASS')
