"""Exploratory four-view recognition comparisons. No test-set hyperparameter selection."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

base=Path(__file__).resolve().parent/'evidence'
seeds=[42,108,2026]

def generate(cache):
    from train import datasets,normalized
    records=[]
    for key,d in datasets(cache):
        x=normalized(d).mean(axis=1)
        y=d['y']
        train,val,test=[d['splits']==s for s in ['train','val','test']]
        tr,va,te=x[train],x[val],x[test]
        labels=np.eye(d['num_classes'])[y]
        def record(name,seed,choice,pred):
            records.append(pd.DataFrame(dict(protocol=key,head=name,seed=seed,choice=choice,
                image_id=d['image_ids'][test],label=y[test],prediction=pred)))
        # DINOv2 weighted nearest-neighbour evaluation, after mean pooling.
        unit=x/np.linalg.norm(x,axis=1,keepdims=True)
        def knn(mask,k):
            sim=unit[mask]@unit[train].T
            ix=np.argsort(-sim,axis=1,kind='stable')[:,:k]
            votes=np.exp(np.take_along_axis(sim,ix,axis=1)/.07)
            return (votes[:,:,None]*labels[train][ix]).sum(1).argmax(1)
        k=max([10,20,100,200],key=lambda n:(knn(val,n)==y[val]).mean())
        record('DINO-kNN',0,k,knn(test,k))
        # Single-batch RanPAC random feature readout. Dual ridge equals primal ridge.
        for seed in seeds:
            projection=np.random.default_rng(seed).standard_normal((x.shape[1],10000))
            h=np.maximum(x@projection,0.)
            gram=h[train]@h[train].T
            eig,Q=np.linalg.eigh(gram)
            assert eig.min()>0
            rhs=Q.T@labels[train]
            v=h[val]@h[train].T@Q
            def coeff(lam):
                return rhs/(eig+lam)[:,None]
            penalty=min(10.**np.arange(-8,9),key=lambda lam:np.mean((v@coeff(lam)-labels[val])**2))
            scores=(h[test]@h[train].T)@(Q@coeff(penalty))
            record('RanPAC',seed,penalty,scores.argmax(1))
    return pd.concat(records,ignore_index=True)

def summary(df):
    results=[]
    for index,k in enumerate(['P1','P2','FP']):
        ref=[]
        for seed in seeds:
            with np.load(base/'predictions'/f'{k}_cisd_net_single_seed{seed}_predictions.npz') as p:
                ids,y=p['test_image_ids'],p['test_y_true']
                ref.append(p['test_probs'].argmax(1)==y)
        ix=np.random.default_rng(64201+index).integers(len(y),size=(20000,len(y)))
        for name in ['DINO-kNN','RanPAC']:
            acc=[];f1=[];selected=[]
            for seed,g in df[(df.protocol==k)&(df['head']==name)].groupby('seed'):
                assert np.array_equal(ids,g.image_id.values) and np.array_equal(y,g.label.values)
                yp=g.prediction.values
                acc.append(yp==y)
                f1.append(np.mean([2*((yp==c)&(y==c)).sum()/((yp==c).sum()+(y==c).sum()) for c in np.unique(y)]))
                selected.append('%g'%g.choice.iloc[0])
            assert len(acc)==(3 if name=='RanPAC' else 1)
            diff=100*(np.mean(ref,axis=0)-np.mean(acc,axis=0))
            lo,hi=np.quantile(diff[ix].mean(1),[.025,.975])
            results.append(dict(protocol=k,head=name,accuracy=100*np.mean(acc),macro_f1=100*np.mean(f1),
                                delta=diff.mean(),lower=lo,upper=hi,settings=' / '.join(selected)))
    return pd.DataFrame(results)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--cache',type=Path)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if args.cache:
        if not args.output:parser.error('--output is required with --cache')
        args.output.mkdir(exist_ok=False,parents=True)
        df=generate(args.cache)
        df.to_csv(args.output/'reference_predictions.csv',index=False)
        summary(df).to_csv(args.output/'reference_summary.csv',index=False)
    else:
        df=pd.read_csv(base/'reference_predictions.csv')
        pd.testing.assert_frame_equal(summary(df),pd.read_csv(base/'reference_summary.csv'),atol=1e-9,rtol=1e-10,check_dtype=False)
    print(summary(df).to_string(index=False))
