"""Train on the original frozen features and recover the geometry of every selected model."""
import os
for variable in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[variable]='1'
from pathlib import Path
import sys, argparse, json, math, multiprocessing as mp
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
import numpy as np, pandas as pd
import controls as F
from src.train_and_evaluate import extract_or_load_real_4view_embeddings
from src.cisd_net import softmax_rows, JointStiefelCayleyTransform

def datasets(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    b=extract_or_load_real_4view_embeddings(ROOT,path)
    for key,split,counts in [('P1','split_P1_official',[1492,245,245,203]),('P2','split_P2_stratified',[1528,219,219,219]),('FP','split_FP_grouped',[761,129,126,257])]:
        fp=key=='FP'
        df=pd.read_csv(ROOT/'evidence'/('FP.csv' if fp else 'PlantDoc.csv'))
        i=df.target_idx.to_numpy()
        assert df.target_id.is_unique and np.array_equal(b['target_ids'][i].astype(str),df.target_id.values)
        assert np.allclose(b['clutter_raw'][i],df.clutter_score)
        assert [sum(df[split]==s) for s in ['train','val','cal','test']]==counts
        yield key,dict(name=key,X_dino=b['X_dino'][i],X_conv=b['X_conv'][i],y=df['label_6' if fp else 'label_19'].values,clutter=b['clutter_raw'][i],splits=df[split].values,image_ids=df.target_id.values,num_classes=5 if fp else 24)

def normalized(d):
    x=d['X_dino']
    full=x[d['splits']=='train',0,:]
    z=(x-full.mean(0))/(full.std(0)+1e-6)
    return z/(np.linalg.norm(z,axis=2,keepdims=True)+1e-8)*math.sqrt(x.shape[2])

def fit(job):
    protocol,name,seed=job
    result=F.fit(protocol,DATA[protocol],name,seed,OUT)
    print(protocol,name,seed,result['top1_acc'],flush=True)
    return result

def geometry(DATA,records,out):
    drows=[]; summ=[]; weights=[]; viewrows=[]
    for protocol,d in DATA.items():
        X=d['X_dino'];te=d['splits']=='test';Xte=normalized(d)[te];ids=d['image_ids'][te]
        y=d['y'][te]
        for row in [x for x in records if x['protocol']==protocol]:
            name=row['config_name'];seed=row['seed'];a=.4
            b={F.B20:.2,F.B50:.5}.get(name,.35)
            c=np.load(out/row['checkpoint_file'],allow_pickle=False)
            p=np.load(out/row['prediction_file'],allow_pickle=False)
            z=p['test_probs']
            assert np.array_equal(p['test_y_true'],y)
            expected_file = ROOT/"evidence/predictions"/Path(row["prediction_file"]).name
            with np.load(expected_file,allow_pickle=False) as ref:
                for field in ("test_probs","cal_probs","test_sets_lac"):
                    np.testing.assert_allclose(ref[field],p[field],atol=1e-6,rtol=0)
            m=F.Model(config_name=name,D=X.shape[2],num_classes=d['num_classes'],d_P=64,d_B=16,seed=seed,beta_suppress=b)
            for k in ('W_cls','b_cls','w_gate','b_gate'):setattr(m,k,c[k].copy())
            if m.use_joint_stiefel:m.stiefel.S_raw=c['S_raw'].copy();m.stiefel.B=c['B'].copy()
            elif m.is_subspace_model:m.U_raw=c['U_raw'].copy()
            f,attn=m.pool_views(Xte); h=f; prefix=dict(protocol=protocol,config_name=name,seed=seed,origin='refit');
            assert np.max(abs(attn.mean(0)-np.array(json.loads(row['learned_gate_probs']) if isinstance(row['learned_gate_probs'],str) else row['learned_gate_probs'])))<1e-13
            for i,ident in enumerate(ids):viewrows.append(dict(**prefix,image_id=ident,F=attn[i,0],C=attn[i,1],M=attn[i,2],L=attn[i,3]))
            if m.is_subspace_model:
                P,B=m.get_subspace_bases();U=np.hstack((P,B)); zp=f@P;zb=f@B;h=(1-a)*f+a*zp@P.T-b*zb@B.T
                dist=(h-f)@P;within=a*zp@(P.T@P-np.eye(P.shape[1]));cross=-b*zb@(B.T@P); identerr=np.linalg.norm(dist-within-cross,axis=1); assert identerr.max()<1e-11
                fn=np.linalg.norm(f,axis=1); assert fn.min()>0; norms={'distortion':np.linalg.norm(dist,axis=1),'within':np.linalg.norm(within,axis=1),'cross':np.linalg.norm(cross,axis=1)}
                vals=dict(**norms,**{k+'_normalized':v/fn for k,v in norms.items()}); ort=JointStiefelCayleyTransform.measure_orthogonality(P,B)
                for i,ident in enumerate(ids):drows.append(dict(**prefix,image_id=ident,label=int(y[i]),input_norm=fn[i],identity_error=identerr[i],**{k:v[i] for k,v in vals.items()}))
                ss=dict(**prefix,beta=b,background_gain=1-a-b,max_identity_error=identerr.max(),**ort)
                for k,v in vals.items():
                    for stat,n in [('rms',np.sqrt(np.mean(v*v))),('median',np.median(v)),('p95',np.quantile(v,.95)),('max',v.max())]:ss[k+'_'+stat]=n
                if ort['joint_stiefel_fro_err']<1e-12:
                    W=m.W_cls; wt=(1-a)*W+a*P@(P.T@W)-b*B@(B.T@W); wp=P.T@wt;wb=B.T@wt;wr=wt-U@(U.T@wt); total=np.sum(wt**2); fr=np.array([np.sum(wp**2),np.sum(wb**2),np.sum(wr**2)])/total; assert abs(fr.sum()-1)<1e-12
                    penalty=np.sum(wp**2)+np.sum(wb**2)/(1-a-b)**2+np.sum(wr**2)/(1-a)**2; assert abs(penalty-np.sum(W**2))<1e-10
                    weights.append(dict(**prefix,pathology_fraction=fr[0],background_fraction=fr[1],residual_fraction=fr[2],sum=fr.sum(),eq8_abs_error=abs(penalty-np.sum(W**2))))
                summ.append(ss)
            logits=(h@m.W_cls+m.b_cls)/float(c['temperature_val'][0]); le=np.max(abs(logits.astype(np.float32)-p['test_logits'])); pe=np.max(abs(softmax_rows(logits).astype(np.float32)-z));assert le<1e-5 and pe<1e-6
    for filename,rows in [('distortion_per_fit',summ),('distortion_per_image',drows),('effective_weight_fractions',weights)]:
        result=pd.DataFrame(rows)
        result.to_csv(out/(filename+'.csv'),index=False)
        expected=pd.read_csv(ROOT/'evidence'/(filename+'.csv'),float_precision="round_trip")
        idx=['protocol','config_name','seed']+(['image_id'] if 'image_id' in result else [])
        numeric=expected.set_index(idx).select_dtypes('number').sort_index()
        actual=result.set_index(idx).sort_index()[numeric.columns]
        assert actual.index.equals(numeric.index)
        np.testing.assert_allclose(actual,numeric,rtol=1e-7,atol=1e-10)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--cache',required=True,type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args()
    OUT=args.output.resolve()
    OUT.mkdir(parents=True,exist_ok=False)
    DATA=dict(datasets(args.cache))
    fits=pd.read_csv(ROOT/'evidence/fits.csv')
    jobs=list(fits[['protocol','config_name','seed']].itertuples(index=False,name=None))
    with mp.get_context('fork').Pool(args.workers) as pool:
        rows=pool.map(fit,jobs,chunksize=1)
    (OUT/'records.json').write_text(json.dumps(rows,indent=2))
    geometry(DATA,rows,OUT)
    print("Geometry verified",flush=True)
