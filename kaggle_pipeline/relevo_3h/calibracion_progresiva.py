"""Forward-only residual calibration by hour group and relief, with shrinkage to zero correction."""
import os,sys,json
from pathlib import Path
import numpy as np
from scipy.ndimage import uniform_filter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from paths import DATA_DIR
from cv import FOLDS,fold_masks,cv_media_ponderada
from metrics import hours_utc,kaggle_hour_mask,clim_by_hour,score_with_clim
from local_kernel import grid_index,interpolate_gfs
from oof_io import load_oof
from run_local_kernel import aligned

if __name__=="__main__":
    out=Path(os.environ["PASSWORD_VALIDATION_EXPORT"])
    with np.load(DATA_DIR/"train.npz") as d: x,y,t=d["X"],d["Y"],d["times"]
    with np.load(DATA_DIR/"static.npz") as st:
        r=grid_index(st["wrf_lats"],st["gfs_lats"]);c=grid_index(st["wrf_lons"],st["gfs_lons"])
        z=st["dem"]; relief=z-uniform_filter(z,11)
    region=np.digitize(relief,np.quantile(relief,[0.25,0.75]))
    prior={}
    scores={}
    for fold in FOLDS:
        tr,va=fold_masks(t,fold);va &= kaggle_hour_mask(t); tv=t[va]; h=hours_utc(tv)
        base=aligned(load_oof("local_synoptic",0,fold.k,out.parent/"experimento-kernel-local/final/oof"),tv)
        truth=y[va]; clim=clim_by_hour(y[tr],t[tr])
        clim_x=interpolate_gfs(clim_by_hour(x[tr],t[tr]),r,c)
        gfs=interpolate_gfs(x[va],r,c)
        normal=np.array([12.0,1.5,2.5,2.5])
        a=(base-clim[h])/normal
        b=(gfs-clim_x[h])/normal
        gradient=(base-uniform_filter(base,size=(1,5,5,1)))/normal
        feats=np.concatenate([np.ones_like(a[...,:1]),a,b,gradient],axis=-1)
        residual=(truth-base)/normal
        result=base.copy()
        for clock in (1,2,3):
            time=(h>0)&((h+5)//9==clock) if clock!=1 else (h>0)&((h+5)//9<=1)
            if not time.any(): continue
            for reg in range(3):
                area=region==reg
                features=feats[time][:,area,:].reshape(-1,feats.shape[-1])
                labels=residual[time][:,area,:].reshape(-1,4)
                key=(clock,reg)
                if key in prior:
                    gram,rhs=prior[key]
                    slopes=np.linalg.solve(gram + np.eye(len(gram))*0.5, rhs)
                    ix=np.flatnonzero(time); rr,cc=np.where(area)
                    correction=np.clip(features@slopes,-0.25,0.25).reshape(len(ix),len(rr),4)
                    result[ix[:,None],rr,cc]+=normal*correction
                gram=features.T@features/len(features)
                rhs=features.T@labels/len(features)
                if key in prior: gram=(gram+prior[key][0])*0.5;rhs=(rhs+prior[key][1])*0.5
                prior[key]=(gram,rhs)
        result[...,0]=result[...,0].clip(0,100)
        scores[fold.k]=score_with_clim(result,truth,tv,clim)
        print(fold.k,scores[fold.k]["score"],flush=True)
    cv=cv_media_ponderada({k:v["score"] for k,v in scores.items()},require_all=True)
    (out/"calibracion_progresiva.json").write_text(json.dumps({"cv":cv,"folds":scores},indent=2))
    print(cv)
