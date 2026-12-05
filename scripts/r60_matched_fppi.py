"""R6.0: descriptive recall at common FPPI ceilings; no model inference.
Usage: python r60_matched_fppi.py INPUT_DIR OUTPUT_DIR
Requires Python 3, pandas, numpy.
"""
import argparse, hashlib, json
from pathlib import Path
import pandas as pd
import numpy as np

def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda:f.read(1048576),b""):
            h.update(chunk)
    return h.hexdigest()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    src,dst=args.input,args.output
    dst.mkdir(parents=True,exist_ok=True)
    inputs={}
    def read_verified(name,manifest):
        p=src/name
        expected=json.loads((src/manifest).read_text())["artifacts"][name]
        actual=sha(p)
        assert actual==expected,(name,actual,expected)
        inputs[name]=actual
        return pd.read_csv(p)
    a=pd.concat([
        read_verified("R41_test_curves_descriptive.csv","R41_test_manifest.json"),
        read_verified("R42A_test_curves_descriptive.csv","R42A_test_manifest.json")
    ],ignore_index=True)
    b=read_verified("R42B_curves_descriptive.csv","R42B_manifest.json").assign(scope="all")
    f=pd.concat([
        read_verified("R41_fppi_operating_points.csv","R41_test_manifest.json"),
        read_verified("R42A_test_fppi_operating_points.csv","R42A_test_manifest.json")
    ],ignore_index=True)
    scopes={"all":(287,810),"SG_S05":(182,524),"SG_S07":(105,286)}
    targets=(.10,.25,.50,1.)
    def select(curves,dimensions):
        keys=["scope","method","seed"]
        assert not curves.isna().any().any()
        assert not curves.duplicated(keys+["threshold"]).any()
        rows=[]
        for (scope,method,seed),g in curves.groupby(keys):
            n,gt=dimensions[scope]
            assert (g.tp+g.fn==gt).all()
            assert np.allclose(g.recall,g.tp/gt)
            assert np.allclose(g.fppi,g.fp/n)
            assert (g.sort_values("threshold",ascending=False)[["tp","fp"]].diff().fillna(0)>=0).all().all()
            for t in targets:
                cap=int(np.floor(t*n+1e-9))
                q=g[g.fp<=cap].sort_values(["recall","fp","threshold"],ascending=[False,True,False]).iloc[0].to_dict()
                q.update(target_fppi=t,images=n,fp_budget=cap)
                rows.append(q)
        return pd.DataFrame(rows)
    def aggregate(r):
        return r.groupby(["scope","method","target_fppi"]).agg(
            recall_mean=("recall","mean"),recall_sd=("recall","std"),
            fppi_mean=("fppi","mean"),fppi_sd=("fppi","std"),
            precision_mean=("precision","mean"),f1_mean=("f1","mean"),
            tp_mean=("tp","mean"),fp_mean=("fp","mean")).reset_index()
    r=select(a,scopes)
    er=select(b,{"all":(4370,99481)})
    assert len(r)==324 and len(er)==36
    # Replay frozen campus operating points from the saved ranked curves.
    replay=[]
    for (scope,method,seed),g in a.groupby(["scope","method","seed"]):
        for z in f[(f.scope==scope)&(f.method==method)&(f.seed==seed)].itertuples():
            q=g[g.threshold>=z.threshold-1e-12].sort_values("threshold").iloc[0]
            replay.append(dict(scope=scope,method=method,seed=seed,target_fppi=z.target_fppi,
                frozen_threshold=z.threshold,match=bool(q.tp==z.tp and q.fp==z.fp and q.fn==z.fn)))
    replay=pd.DataFrame(replay)
    assert len(replay)==324 and replay.match.all()
    dr=[]
    for (scope,t,seed),g in r.groupby(["scope","target_fppi","seed"]):
        g=g.set_index("method")
        for x,y in [("E5","E1"),("E6","E1"),("E5","E6"),("C3","C1"),("C3","C2")]:
            dr.append(dict(scope=scope,target_fppi=t,seed=seed,comparison=x+"-"+y,
                           delta_recall=g.loc[x,"recall"]-g.loc[y,"recall"],
                           delta_fppi=g.loc[x,"fppi"]-g.loc[y,"fppi"]))
    d=pd.DataFrame(dr)
    da=d.groupby(["scope","comparison","target_fppi"]).agg(
        delta_mean=("delta_recall","mean"),delta_sd=("delta_recall","std"),
        positive_seeds=("delta_recall",lambda x:(x>0).sum()),
        zero_seeds=("delta_recall",lambda x:(x==0).sum()),
        negative_seeds=("delta_recall",lambda x:(x<0).sum())).reset_index()
    results={"campus_points":r,"campus_aggregate":aggregate(r),"campus_paired":d,
             "campus_paired_aggregate":da,"campus_frozen_replay":replay,
             "crowdhuman_points":er,"crowdhuman_aggregate":aggregate(er)}
    files={}
    for name,table in results.items():
        p=dst/f"R60_{name}.csv"
        table.to_csv(p,index=False)
        files[p.name]={"rows":len(table),"sha256":sha(p)}
    manifest={"status":"R60_DESCRIPTIVE_MATCHED_FPPI_COMPLETE","inputs_sha256":inputs,
        "campus_curve_rows":len(a),"crowdhuman_curve_rows":len(b),
        "frozen_campus_replay_pass":int(replay.match.sum()),"artifacts":files,
        "policy":"Post-hoc descriptive common FPPI ceilings; no deployment threshold selection; same saved curves; seed SD is descriptive."}
    (dst/"R60_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(manifest["status"],len(r),len(er))
if __name__=="__main__":
    main()
