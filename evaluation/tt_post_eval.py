#!/usr/bin/env python3
"""Blitz WDL: validate on 2025 Nov-Dec only. See the accompanying Markdown for the schema."""
import argparse, json, re
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import softmax
from stats_baseline.elo import higher_rated_side,elo400_expected_score

JAN24, NOV25, JAN26 = 1704067200, 1761955200, 1767225600
ROW = np.dtype([('g','<i8'),('pid','<i8'),('side','<i4'),('y','<i4'),
                ('r','<i4'),('t','<i8'),('eid','<i8'),('hist','<i8',(15,)),
                ('x','<f4',(16,7))])
KEY = ['g','side']
PROBS = ['pW','pD','pL']

def require(test, msg):
    if not test: raise ValueError(msg)

def table(path):
    return pd.read_parquet(path) if path.suffix.lower()=='.parquet' else pd.read_csv(path)

def load_data(path, val):
    if path.suffix=='.bin':
        require(path.stat().st_size and path.stat().st_size % ROW.itemsize==0,
                'Expected v1.0 raw .bin. Export a table if the schema changed.')
        z=np.memmap(path,mode='r',dtype=ROW)
        q=z['x'][:,15,:]
        require(not q[:,2:5].any() and np.array_equal(q[:,1]+q[:,0]*.5,z['r']),
                'Unexpected query format or own rating')
        a=pd.DataFrame({**{k:z[k] for k in ('g','side','y','t','eid')},
                        **{k:q[:,j] for k,j in zip(('diff','mean','base','inc'),(0,1,5,6))}})
    else:
        a=table(path)
        if 'x' in a.columns: raise ValueError('Export the four raw query columns, omit x')
    require(all(pd.api.types.is_integer_dtype(a[k]) for k in ['g','side','t','y']),
            'Use integer g, side, t (UTC seconds) and y')
    require(len(a)>0 and a.g.notna().all() and a.g.gt(0).all() and
            a.side.isin([0,1]).all() and a.y.isin([0,1,2]).all() and
            not a.duplicated(KEY).any(), 'Bad game/side, label, or duplicate key')
    lo,hi=(NOV25,JAN26) if val else (JAN24,NOV25)
    require(a.t.ge(lo).all() and a.t.lt(hi).all(),'Unexpected start time or wrong split')
    require(np.isfinite(a[['diff','mean','base','inc']]).all().all() and
            (a['mean'] > .5*a['diff'].abs()).all() and a.base.gt(0).all() and a.inc.ge(0).all(),
            'Invalid raw inputs')
    if val:
        require(pd.api.types.is_integer_dtype(a.eid) and a.eid.notna().all() and a.eid.gt(0).all(), 'Missing event IDs')
        a=a.sort_values(KEY).reset_index(drop=True)
        a['yw']=np.where(a.side==0,a.y,2-a.y).astype(int)
        a['dw']=np.where(a.side==0,a['diff'],-a['diff'])
        ok=a.groupby('g')[['t','eid','yw','dw','mean','base','inc']].nunique().eq(1).all(axis=1)
        require(ok.all(),f'{(~ok).sum()} games have inconsistent paired views. Audit ratings first.')
    return a

def fit(train, val, extended):
    # Enforce W/L symmetry. Both models use the same unweighted training views.
    # logits=[a*diff/400, b + c*mean_z + d*base_z + e*inc_z, -a*diff/400]
    feats=['mean','base','inc'] if extended else []
    d=train['diff'].to_numpy(float)/400.
    y=train.y.to_numpy(int)
    target=1.-y
    draw=(y==1).astype(float)
    cols=[]
    stats={}
    for k in feats:
        x=train[k].to_numpy(float)
        mu,sd=x.mean(),x.std()
        if sd>1e-10:
            stats[k]=(mu,sd)
            cols.append((x-mu)/sd)
    def logits(theta, z, cov):
        u=theta[0]*z
        v=np.full(len(z),theta[1])
        for w,x in zip(theta[2:],cov):v+=w*x
        return u,v
    def cost(theta):
        u,v=logits(theta,d,cols)
        lse=np.logaddexp(np.logaddexp(u,-u),v)
        loss=(lse-u*target-v*draw).mean()
        r=np.exp(v-lse)-draw
        s=np.exp(u-lse)-np.exp(-u-lse)-target
        grad=np.array([(s*d).mean(),r.mean()]+[(r*x).mean() for x in cols])
        return loss,grad
    res=minimize(cost,[1.,-1.]+[0.]*len(cols),method='L-BFGS-B',jac=True,
                 options={'ftol':1e-12,'gtol':1e-8,'maxiter':200})
    require(res.success,str(res.message))
    cov=[(val[k].to_numpy(float)-mu)/sd for k,(mu,sd) in stats.items()]
    u,v=logits(res.x,val.dw.to_numpy(float)/400.,cov)
    config = dict(a=float(res.x[0]),b=float(res.x[1]),
                  extra={k:dict(weight=float(w),mu=float(mu),sd=float(sd))
                         for w,(k,(mu,sd)) in zip(res.x[2:],stats.items())})
    return softmax(np.column_stack([u,v,-u]),axis=1),config

def external(path,val):
    a=table(path)
    require(len(a)==len(val) and not a.duplicated(KEY).any(),'Bad prediction count or duplicate keys')
    a=a.set_index(KEY).reindex(pd.MultiIndex.from_frame(val[KEY]))
    require({'eid','t','y_white'}.issubset(a.columns), 'Provide eid,t,y_white for alignment')
    for k,ref in [('eid','eid'),('t','t'),('y_white','yw')]:
        if k in a: require(np.array_equal(a[k].to_numpy(),val[ref].to_numpy()),'Mismatch: '+k)
    p=a[PROBS].to_numpy(float)
    require(np.isfinite(p).all() and (p>=0).all() and (p<=1).all() and
            np.max(abs(p.sum(axis=1)-1))<=1e-6,'Unmatched keys or invalid probabilities')
    return p

def coverage(v,universe):
    ro=v.groupby('g',as_index=False).agg(eid=('eid','first'),views=('side','size'))
    if universe is not None:
        u=table(universe)[['g','eid']].copy()
        require(not u.isna().any().any() and not u.g.duplicated().any() and
                (u>0).all().all(),'Expected one row per real validation game')
        require(len(ro.merge(u,on=['g','eid']))==len(ro),'Validation key outside the universe')
        ro=u.merge(ro,on=['g','eid'],how='left').fillna({'views':0})
    def count(eid,b):
        n=len(b)
        s=int((b.views==1).sum())
        d=int((b.views==2).sum())
        return dict(event=eid,covered=s+d,single=s,dual=d,views=s+2*d,
                    dual_among_covered=d/(s+d) if s+d else np.nan,
                    universe=n if universe is not None else np.nan,
                    zero=n-s-d if universe is not None else np.nan,
                    coverage=(s+d)/n if universe is not None else np.nan)
    return pd.DataFrame([count('ALL',ro)]+[count(k,g) for k,g in ro.groupby('eid')])

def groups(info):
    yield 'all',info.index
    for key in ['views','gap','eid']:
        for value,grp in info.groupby(key,observed=True):
            yield f'{key}={value}',grp.index

def diagnostics(name,kind,y,h,w,p=None):
    c=np.bincount(3*y+h,weights=w,minlength=9).reshape(3,3)
    den=c.sum(0)+c.sum(1)
    f=np.divide(2*np.diag(c),den,out=np.zeros(3),where=den!=0)
    def ratio(a,b):return a/b if b else np.nan
    row=dict(model=name,unit=kind,accuracy=c.trace()/w.sum(),macro_f1=f.mean(),
             draw_rate=c[1].sum()/w.sum(),draw_recall=ratio(c[1,1],c[1].sum()),
             draw_precision=ratio(c[1,1],c[:,1].sum()),draw_f1=f[1],
             argmax_draw_fraction=c[:,1].sum()/w.sum())
    bins=[]
    if p is not None:
        row['mean_p_draw']=np.average(p[:,1],weights=w)
        for k,label in enumerate('WDL'):
            idx=np.minimum((p[:,k]*10).astype(int),9)
            ece=0.
            for j in range(10):
                sel=idx==j
                if not sel.any():continue
                mass=w[sel].sum()
                pred=np.average(p[sel,k],weights=w[sel])
                obs=np.average(y[sel]==k,weights=w[sel])
                ece+=mass*abs(pred-obs)
                bins.append(dict(model=name,unit=kind,cls=label,bin=j,rows=int(sel.sum()),
                                 weight=mass,predicted=pred,observed=obs))
            row['ece_'+label]=ece/w.sum()
    return row,bins

def run(v,tr,models,out,universe=None):
    require(not out.exists(),'Use a new output path')
    cov=coverage(v,universe)
    pred,params={},{}
    if tr is not None:
        require(not tr.g.isin(v.g).any(),'Training and validation share target IDs')
        for key,extra in [('diff_only',False),('current_only',True)]:
            pred[key],params[key]=fit(tr,v,extra)
    for key,path in models.items():
        require(re.fullmatch(r'[A-Za-z][A-Za-z0-9_]*',key) and
                key not in {'diff_only','current_only','higher_elo','elo400'},'Invalid model name')
        pred[key]=external(path,v)
    y=v.yw.to_numpy(int)
    d=v.dw.to_numpy(float)
    s=1-y*.5
    h=higher_rated_side(d)
    wt=1/v.groupby('g').g.transform('size').to_numpy(float)
    info=v.groupby('g').agg(eid=('eid','first'),views=('side','size'),
                             delta=('dw','first'),yw=('yw','first'))
    info['gap']=pd.cut(info.delta.abs(),[0,25,50,100,150,200,300,np.inf],right=False,
              labels=['0-24','25-49','50-99','100-149','150-199','200-299','300+'])
    def collapse(**kw):
        return pd.DataFrame(kw).groupby(v.g).mean().reindex(info.index)
    metrics={'higher_elo':collapse(accuracy=h==y),
             'elo400':collapse(score_mse=(elo400_expected_score(d)-s)**2)}
    diag=[diagnostics('higher_elo','view',y,h,wt)[0]]
    bins,upsets,tv=[],[],[]
    out.mkdir(parents=True,exist_ok=False)
    for key,p in pred.items():
        idx=np.arange(len(y))
        ph=p.argmax(axis=1)
        ll=-np.log(p[idx,y].clip(1e-15,1))
        br=np.square(p-np.eye(3)[y]).sum(1)
        b=collapse(accuracy=ph==y,log_loss=ll,brier=br,score_mse=(p[:,0]+.5*p[:,1]-s)**2)
        f=pd.DataFrame(p,columns=PROBS).groupby(v.g).mean().reindex(info.index)
        fq=f.to_numpy()
        fy=info.yw.to_numpy(int)
        b['fused_ll']=-np.log(fq[np.arange(len(fy)),fy].clip(1e-15,1))
        b['fused_brier']=np.square(fq-np.eye(3)[fy]).sum(1)
        b['fused_accuracy']=fq.argmax(1)==fy
        require((b.fused_ll<=b.log_loss+1e-10).all(),'Check score orientation')
        metrics[key]=b
        if key in params:
            tmp=v[['g','side','eid','t','yw']].rename(columns={'yw':'y_white'}).copy()
            tmp[PROBS]=p
            tmp.to_csv(out/(key+'_views.csv'),index=False)
        for unit,yy,hh,ww,pp in [('view',y,ph,wt,p),('fused',fy,fq.argmax(1),np.ones(len(fy)),fq)]:
            summary,bs=diagnostics(key,unit,yy,hh,ww,pp)
            diag.append(summary)
            bins.extend(bs)
        dd=info.delta.to_numpy()
        hh=fq.argmax(1)
        for tag,valid in [('nonzero',dd!=0),('gap50',abs(dd)>=50)]:
            elo=np.where(dd>0,0,2)
            actual=valid & (fy==2-elo)
            picked=valid & (hh==2-elo)
            hit=int((actual & picked).sum())
            diff=valid & (hh!=elo)
            upsets.append(dict(model=key,gap_set=tag,games=int(valid.sum()),
                      disagreements=int(diff.sum()),model_right=int((diff & (hh==fy)).sum()),
                      elo_right=int((diff & (elo==fy)).sum()),
                      neither_right=int((diff & (elo!=fy) & (hh!=fy)).sum()),
                      actual_upsets=int(actual.sum()),picked_upsets=int(picked.sum()),hits=hit,
                      precision=hit/picked.sum() if picked.any() else np.nan,
                      recall=hit/actual.sum() if actual.any() else np.nan))
        dist=collapse(dev=np.abs(p-f.loc[v.g].to_numpy()).sum(1)).dev
        dist=dist.where(info.views==2)
        # For two predictions, |p1 - mean|_1 = 0.5 |p1 - p2|_1.
        t=info[['eid','views','yw']].join(b).join(f)
        t['tv']=dist
        t.to_csv(out/(key+'_games.csv'))
        for left,right in [(0,.1),(.1,.2),(.2,.3),(.3,1.000001)]:
            sub=t[(dist>=left)&(dist<right)]
            if len(sub):
                tv.append(dict(model=key,tv_lower=left,games=len(sub),mean_tv=sub.tv.mean(),
                      draw_rate=sub.yw.eq(1).mean(),p_draw=sub.pD.mean(),fused_ll=sub.fused_ll.mean()))
    results=[]
    for subset,ix in groups(info):
        for name,b in metrics.items():
            results.append(dict(group=subset,model=name,games=len(ix),views=int(info.loc[ix,'views'].sum()),
                    draw_rate=info.loc[ix,'yw'].eq(1).mean(),**b.loc[ix].mean().to_dict()))
    pairs,loo=[],[]
    for base in ('uniform','diff_only','current_only','no_history','no_history_linear','no_history_uniform'):
        if base not in pred:continue
        for name in pred:
            if name==base:continue
            delta=metrics[name].log_loss-metrics[base].log_loss
            blocks=delta.groupby(info.eid).agg(['sum','size'])
            n=len(blocks)
            low=high=np.nan
            if n>=2:
                take=np.random.default_rng(42).integers(n,size=(10000,n))
                reps=blocks['sum'].to_numpy()[take].sum(1)/blocks['size'].to_numpy()[take].sum(1)
                low,high=np.quantile(reps,[.025,.975])
                for eid,row in blocks.iterrows():
                    loo.append(dict(model=name,reference=base,skip_eid=eid,
                          delta_without=(delta.sum()-row['sum'])/(len(delta)-row['size'])))
            pairs.append(dict(model=name,reference=base,delta_ll=delta.mean(),lo95=low,hi95=high,
                         events=n,events_lower=int((blocks['sum']<0).sum()),
                         event_equal_delta=(blocks['sum']/blocks['size']).mean()))
    summary=pd.DataFrame(results)
    cov.to_csv(out/'coverage.csv',index=False)
    summary.to_csv(out/'metrics.csv',index=False)
    for fn,rows in [('classes',diag),('calibration',bins),('paired_by_event',pairs),
                    ('leave_one_out',loo),('upsets',upsets),('disagreement',tv)]:
        if rows:pd.DataFrame(rows).to_csv(out/(fn+'.csv'),index=False)
    (out/'parameters.json').write_text(json.dumps(params,indent=2,allow_nan=False))
    (out/'COMPLETE').write_text('Finished validation calculations, not a data provenance certificate.\n')
    return summary,pairs

def self_test():
    with TemporaryDirectory() as temp:
        root=Path(temp)
        rng=np.random.default_rng(42)
        z=np.zeros(900,dtype=ROW)
        z['g']=np.arange(900)+100
        z['t']=JAN24+np.arange(900)
        z['y']=rng.integers(0,3,len(z))
        z['r']=rng.integers(1600,2800,len(z))
        z['x'][:,15,0]=rng.integers(-400,401,len(z))
        z['x'][:,15,1]=z['r']-z['x'][:,15,0]/2
        z['x'][:,15,5]=300
        z.tofile(root/'train.bin')
        a=pd.DataFrame(dict(g=[1,1,2,3],side=[0,1,1,0],eid=[1,1,2,2],t=[NOV25]*4,
                y=[0,2,2,1],diff=[50,-50,80,0],mean=[1600,1600,1800,2000],base=[300]*4,inc=[0]*4))
        a.to_csv(root/'v.csv',index=False)
        v=load_data(root/'v.csv',True)
        u=pd.DataFrame(dict(g=[1,2,3,4],eid=[1,2,2,2]))
        u.to_csv(root/'u.csv',index=False)
        pv=a[['g','side','eid','t']].copy()
        pv['y_white']=[0,0,0,1]
        pv[PROBS]=[[.5,.2,.3],[.6,.1,.3],[.4,.2,.4],[.1,.7,.2]]
        pv.iloc[::-1].to_csv(root/'p.csv',index=False)
        m,pairs=run(v,load_data(root/'train.bin',False),{'linear':root/'p.csv','uniform':root/'p.csv'},
                    root/'out',root/'u.csv')
        row=m.query("group=='all' and model=='linear'").iloc[0]
        expected=-((np.log(.5)+np.log(.6))/2+np.log(.4)+np.log(.7))/3
        require(np.isclose(row.log_loss,expected) and row.games==3 and row.views==4,'LL mismatch')
        require(pd.read_csv(root/'out/coverage.csv').iloc[0].zero==1,'coverage mismatch')
        require(np.isclose(pd.read_csv(root/'out/linear_games.csv').tv.iloc[0],.1),'TV mismatch')
        require(next(x for x in pairs if x['reference']=='uniform' and x['model']=='linear')['hi95']==0,
                'bootstrap mismatch')
        for col,value in [('t',JAN26),('side',0),('diff',5)]:
            invalid=a.copy()
            invalid.loc[1,col]=value
            invalid.to_csv(root/'invalid.csv',index=False)
            try:load_data(root/'invalid.csv',True)
            except ValueError:continue
            raise AssertionError('invalid '+col+' accepted')
        print('PASS: synthetic 2025 validation, baselines, alignment, metrics, bootstrap and rejection tests')

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ['train','valid','out','universe']:
        ap.add_argument('--'+name,type=Path)
    ap.add_argument('--views',nargs='*',default=[])
    ap.add_argument('--self-test',action='store_true')
    args=ap.parse_args()
    if args.self_test:self_test()
    else:
        if not args.valid or not args.out:ap.error('--valid and --out required')
        models={k:Path(p) for k,p in (s.split('=',1) for s in args.views)}
        require(len(models)==len(args.views),'Duplicate model names')
        valid=load_data(args.valid,True)
        train=load_data(args.train,False) if args.train else None
        summary,pairs=run(valid,train,models,args.out,args.universe)
        print(summary[summary.group=='all'].to_string(index=False))
        if pairs:
            pairs=pd.DataFrame(pairs)
            print(pairs[pairs.model=='linear'].to_string(index=False))
