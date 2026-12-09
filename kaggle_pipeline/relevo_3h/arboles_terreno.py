"""Fit a terrain-aware tree downscaler from GFS at t-2, t-1 and t."""
import os, sys, json
from pathlib import Path
import numpy as np
from scipy.ndimage import uniform_filter
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from paths import DATA_DIR
from cv import FOLDS, fold_masks, cv_media_ponderada
from metrics import clim_by_hour,hours_utc,kaggle_hour_mask,score_with_clim
from local_kernel import three_hour_fields,grid_index
from run_local_kernel import aligned
from oof_io import load_oof,save_oof

def bilinear(x,t,r,c):
    r=np.clip(r,0,x.shape[1]-1.00001)
    c=np.clip(c,0,x.shape[2]-1.00001)
    i,j=r.astype(int),c.astype(int)
    dr,dc=(r-i).astype('f')[:,None],(c-j).astype('f')[:,None]
    return (1-dr)*((1-dc)*x[t,i,j]+dc*x[t,i,j+1])+dr*((1-dc)*x[t,i+1,j]+dc*x[t,i+1,j+1])

def run(x, y, times, train, val, st):
    curr,dt1,dt2=three_hour_fields(x,times)
    dem=st["dem"]
    nr,nc=dem.shape
    rows=grid_index(st["wrf_lats"],st["gfs_lats"])
    cols=grid_index(st["wrf_lons"],st["gfs_lons"])
    yr,yc=np.gradient(dem)
    static=np.stack([dem,yr,yc,dem-uniform_filter(dem,5),dem-uniform_filter(dem,15),
                     np.hypot(yr,yc)],axis=-1)
    h=hours_utc(times)
    train_ids,eval_ids=np.flatnonzero(train),np.flatnonzero(val)
    yc_mean=clim_by_hour(y,times[train])
    xc_mean=clim_by_hour(x[train],times[train])
    day=x.mean(axis=(1,2))
    freq=np.bincount(h[train],minlength=24)
    inverse=np.full(len(x),-1,dtype=int); inverse[train]=np.arange(len(y))
    def features(t,rr,cc,learn):
        r,c=rows[rr],cols[cc]
        current=bilinear(x,t,r,c)
        xc=bilinear(xc_mean,h[t],r,c)
        yc=yc_mean[h[t],rr,cc]
        if learn:
            n=freq[h[t],None]
            yc=(n*yc-y[inverse[t],rr,cc])/(n-1)
            xc=(n*xc-current)/(n-1)
        anom=current-xc
        anchor=yc+anom
        ang=h[t,None]*(2*np.pi/24)
        dx=bilinear(x,t,r,c+1)-bilinear(x,t,r,c-1)
        dy=bilinear(x,t,r+1,c)-bilinear(x,t,r-1,c)
        speed=np.hypot(current[:,2],current[:,3])
        terrain=static[rr,cc]
        predictors=[rr[:,None],cc[:,None],terrain,np.sin(ang),np.cos(ang),h[t,None],
                    current,anom,yc,xc,dx,dy,day[t],
                    bilinear(dt1,t,r,c),bilinear(dt2,t,r,c),
                    (terrain[:,1]*current[:,3]+terrain[:,2]*current[:,2])[:,None],
                    speed[:,None]]
        return np.asarray(np.column_stack(predictors),dtype="f",order="C"),anchor
    rng=np.random.default_rng(203)
    # Equal numbers of pixels per hour. Only fold-training dates contribute labels.
    t=np.repeat(train_ids,90)
    rr=rng.integers(0,nr,len(t)); cc=rng.integers(0,nc,len(t))
    feats,anchor=features(t,rr,cc,True)
    target=y[inverse[t],rr,cc]-anchor
    tt=np.repeat(eval_ids,nr*nc)
    rr,cc=np.indices((nr,nc))
    ef,ea=features(tt,np.tile(rr.ravel(),len(eval_ids)),np.tile(cc.ravel(),len(eval_ids)),False)
    for i in range(4):
        model=HistGradientBoostingRegressor(learning_rate=0.07,max_iter=210,max_leaf_nodes=31,
                   l2_regularization=15,min_samples_leaf=90,max_bins=127,early_stopping=False,random_state=203)
        model.fit(feats,target[:,i])
        ea[:,i]+=model.predict(ef)
    ea[:,0]=ea[:,0].clip(0,100)
    return ea.reshape(len(eval_ids),nr,nc,4).astype("f")

if __name__=="__main__":
    out=Path(os.environ["PASSWORD_VALIDATION_EXPORT"])
    with np.load(DATA_DIR/"train.npz") as d: x,y,t=d["X"],d["Y"],d["times"]
    with np.load(DATA_DIR/"static.npz") as d: st=dict(d)
    scores={}
    for f in FOLDS:
        tr,va=fold_masks(t,f); va &= kaggle_hour_mask(t)
        with threadpool_limits(limits=4):
            pred=run(x,y[tr],t,tr,va,st)
        save_oof(pred,t[va],"arboles_terreno",0,f.k,out/"oof")
        base=aligned(load_oof("local_synoptic",0,f.k,out.parent/"experimento-kernel-local/final/oof"),t[va])
        use=hours_utc(t[va])!=0; mix=base.copy(); mix[use]=0.8*base[use]+0.2*pred[use]
        clim=clim_by_hour(y[tr],t[tr]); scores[f.k]={k:score_with_clim(v,y[va],t[va],clim) for k,v in (("arboles",pred),("mezcla",mix))}
        print(f.k,{k:round(v["score"],5) for k,v in scores[f.k].items()},flush=True)
    cv={k:cv_media_ponderada({i:r[k]["score"] for i,r in scores.items()},require_all=True) for k in scores[1]}
    (out/"arboles_cv.json").write_text(json.dumps({"folds":scores,"cv":cv},indent=2))
    print(cv)
