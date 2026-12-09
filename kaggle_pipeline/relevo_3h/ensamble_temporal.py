"""Evaluate fixed and forward-only ensembles on official training labels, optionally export the frozen candidate."""
import sys, os, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.ndimage import gaussian_filter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from cv import FOLDS, cv_media_ponderada, fold_masks
from metrics import clim_by_hour, hours_utc, kaggle_hour_mask, score_with_clim
from oof_io import load_oof,load_pred_test,save_oof
from run_local_kernel import aligned
from check_submission import check_submission_df,build_submission
from paths import DATA_DIR

out=Path(os.environ["PASSWORD_VALIDATION_EXPORT"])
baseline_dir=out.parent/"experimento-kernel-local/final"
members=[
    ("local_synoptic",0,baseline_dir),
    ("unet-lagthree_hour-topox-wh-aa-px",203,out),
    ("fno-lagthree_hour-aa",304,out/"fno"),
    ("multiscale-lagthree_hour-aa-z0",777,out/"multiscale"),
]
prior=np.array([0.55,0.15,0.12,0.18])
def fit_weights(cov):
    def loss(w):
        return w@cov@w+0.03*np.square(w-prior).sum()
    res=minimize(loss,prior,method="SLSQP",bounds=[(0,1)]*len(prior),
        constraints={"type":"eq","fun":lambda w:w.sum()-1},options={"ftol":1e-11})
    if not res.success: raise RuntimeError(res.message)
    return res.x

def predict(stack,h,weights):
    value=stack[0].copy()
    ix=h!=0
    for v in range(4):
        value[ix,...,v]=sum(w*stack[i][ix,...,v] for i,w in enumerate(weights[v]))
    return value

def bands(field):
    local=gaussian_filter(field,sigma=(0,1.2,1.2,0))
    regional=gaussian_filter(field,sigma=(0,4,4,0))
    return [regional,local-regional,field-local]

def predict_bands(stack,h,w):
    parts=[bands(p) for p in stack]
    pred=sum(predict(list(group),h,w[i]) for i,group in enumerate(zip(*parts)))
    pred[h==0]=stack[0][h==0]
    pred[...,0]=np.clip(pred[...,0],0,100)
    return pred

def validate():
    with np.load(DATA_DIR/"train.npz") as d: y,t=d["Y"],d["times"]
    scores,weights,covs={}, {}, []
    band_covs,band_weights=[],{}
    for f in FOLDS:
        train,val=fold_masks(t,f)
        val &= kaggle_hour_mask(t)
        tv=t[val]; hours=hours_utc(tv); truth=y[val]
        clim=clim_by_hour(y[train],t[train])
        stack=[aligned(load_oof(name,seed,f.k,d/"oof"),tv) for name,seed,d in members]
        fixed=np.tile(prior,(4,1))
        w=np.stack([fit_weights(np.mean(covs,axis=0)[v]) for v in range(4)]) if covs else fixed
        weights[f.k]=w.tolist()
        bw=np.array([[fit_weights(mat) for mat in group] for group in np.mean(band_covs,axis=0)]) if band_covs else np.stack([fixed]*3)
        band_weights[f.k]=bw.tolist()
        preds={"referencia_3h":stack[0],"mezcla_fija":predict(stack,hours,fixed),
               "mezcla_progresiva":predict(stack,hours,w),"mezcla_por_escala":predict_bands(stack,hours,bw)}
        scores[f.k]={name:score_with_clim(pred,truth,tv,clim) for name,pred in preds.items()}
        for name in ("mezcla_fija","mezcla_progresiva","mezcla_por_escala"):
            save_oof(preds[name],tv,name,0,f.k,out/"oof")
        # Only after scoring add this fold to the data for future fits.
        use=hours!=0; cov=[]
        for v in range(4):
            err=np.stack([(p[use,...,v]-truth[use,...,v]).reshape(-1) for p in stack]).astype("d")
            cov.append((err@err.T)/(err[0]@err[0]))
        covs.append(cov)
        err_bands=[bands(p[use]-truth[use]) for p in stack]
        band_cov=[]
        for group in zip(*err_bands):
            band_cov.append([])
            for v in range(4):
                err=np.stack([a[...,v].ravel() for a in group]).astype("d")
                band_cov[-1].append((err@err.T)/(err[0]@err[0]))
        band_covs.append(band_cov)
        print(f.k,{name:round(s["score"],6) for name,s in scores[f.k].items()},flush=True)
    cv={name:cv_media_ponderada({k:r[name]["score"] for k,r in scores.items()},require_all=True) for name in scores[1]}
    # Deployment uses exactly the policy tested on the chronologically final fold.
    report={"cv":cv,"folds":scores,"pesos_por_fold":weights,"variables":["RH","T","U","V"],"miembros":[x[0] for x in members]}
    report["pesos_por_escala"]=band_weights
    (out/"ensamble_final_cv.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(cv,flush=True)

def export():
    report=json.loads((out/"ensamble_final_cv.json").read_text())
    sample=pd.read_csv(DATA_DIR/"sample_submission.csv")
    previous=pd.read_csv(baseline_dir/"sub_three_hour_synoptic_cv0.4146.csv")
    assert previous.id.equals(sample.id)
    times=sample.id.str.split("_",n=1).str[0].drop_duplicates().to_numpy()
    pieces=sample.id.str.split("_",expand=True)
    ti=pd.Index(times).get_indexer(pieces[0])
    rr=pieces[1].astype(int).to_numpy();cc=pieces[2].astype(int).to_numpy()
    base=np.full((len(times),70,35,4),np.nan,dtype="f")
    base[ti,rr,cc]=previous.iloc[:,1:].to_numpy()
    stack=[base]+[aligned(load_pred_test(name,seed,d/"refit"),times) for name,seed,d in members[1:]]
    h=hours_utc(times)
    w=np.array(report["pesos_por_fold"]["3"])
    choices={"mezcla_progresiva":predict(stack,h,w),"mezcla_fija":predict(stack,h,np.tile(prior,(4,1))),
             "mezcla_por_escala":predict_bands(stack,h,np.array(report["pesos_por_escala"]["3"]))}
    for name,prediction in choices.items():
        sub=build_submission(prediction,times,sample)
        errors,warnings=check_submission_df(sub,sample)
        if errors: raise ValueError(errors)
        p=out/f"sub_3h_{name}_cv{report['cv'][name]:.4f}.csv"
        sub.to_csv(p,index=False)
        assert np.isfinite(pd.read_csv(p).iloc[:,1:]).all().all()
        print(name,len(sub),p,warnings,flush=True)
if __name__=="__main__":
    if "--export" in sys.argv: export()
    else: validate()
