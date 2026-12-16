"""Additional recognition heads for CISD-Net v1.0.1."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
import numpy as np, pandas as pd
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
OUT=Path("checks")
from src import train_and_evaluate as t
from src.cisd_net import CISDNetV3Model, JointStiefelCayleyTransform, softmax_rows
BASE=dict(t.CONFIRMED_HYPERPARAMETERS)
SEEDS=[42,108,2026]
GATE='learned_gate_linear'; QR='joint_qr'; B20='cayley_b020'; B50='cayley_b050'
CONTROLS=['ablation_qr_decoupled_v1','ablation_unconstrained','ablation_soft_ortho']
def qr(A):
    q,r=np.linalg.qr(A,mode='reduced'); s=np.where(np.diag(r)<0,-1.,1.); return q*s,r*s[:,None]
def qr_backward(q,r,g):
    m=-g.T@q; l=np.tril(m); sym=l+np.tril(m,-1).T
    return np.linalg.solve(r,(g+q@sym).T).T
class Model(CISDNetV3Model):
    def __init__(self,*args,**kw):
        name=kw['config_name']; self.followup_name=name; self.trace=[]
        if name in (QR,B20,B50): kw['config_name']='cisd_net_single'
        super().__init__(*args,**kw)
        if name==QR:
            self.U_raw=self.stiefel.forward()[0].copy(); self.initial_frame=self.U_raw.copy()
            self.use_joint_stiefel=False
    def get_subspace_bases(self):
        if self.followup_name!=QR: return super().get_subspace_bases()
        q,r=qr(self.U_raw); self.qr_cache=(q,r)
        # SVD verifies actual numerical rank, not just diagonal nonzero.
        s=np.linalg.svd(r,compute_uv=False); orth=np.linalg.norm(q.T@q-np.eye(self.K)); cross=np.linalg.norm(q[:,:self.d_P].T@q[:,self.d_P:]); assert s[-1]>1e-10 and orth<1e-12 and cross<1e-12
        self.trace.append(dict(min_singular=float(s[-1]),max_singular=float(s[0]),joint_fro=float(orth),cross_fro=float(cross)))
        return q[:,:self.d_P],q[:,self.d_P:]
    def forward_and_loss(self,X_views,y,clutter,compute_backward=True,cpi_identity_check=False):
        out=super().forward_and_loss(X_views,y,clutter,compute_backward,cpi_identity_check)
        if self.followup_name==QR and compute_backward:
            out['grads']['U_raw']=qr_backward(*self.qr_cache,out['grads']['U_raw'])
        if self.followup_name==GATE:
            out['loss_total']+=.5e-4*np.sum(self.w_gate**2)
            if compute_backward:
                f,alpha=self.pool_views(X_views); dl=out['probs'].copy(); dl[np.arange(len(y)),y]-=1; dl/=len(y)
                df=dl@self.W_cls.T; ds=alpha*np.einsum('nvd,nd->nv',X_views-f[:,None,:],df)
                out['grads']['w_gate']=np.einsum('nv,nvd->d',ds,X_views)+1e-4*self.w_gate
                out['grads']['b_gate']=ds.sum(0)
        return out

def tests():
    rng=np.random.default_rng(314159); checks=[]
    A=rng.normal(size=(31,8)); G=rng.normal(size=A.shape); q,r=qr(A); grad=qr_backward(q,r,G)
    for j in range(10):
        v=rng.normal(size=A.shape); v/=np.linalg.norm(v); h=1e-5
        fd=np.sum((qr(A+h*v)[0]-qr(A-h*v)[0])*G)/(2*h); exact=np.sum(grad*v); checks.append(dict(test='QR directional',trial=j,finite=fd,analytic=exact,error=abs(fd-exact))); assert abs(fd-exact)<1e-8
    m=Model(config_name=GATE,D=11,num_classes=3,d_P=4,d_B=2,seed=42); m.w_gate=rng.normal(size=11)*.03; m.b_gate=rng.normal(size=4)*.03
    X=rng.normal(size=(13,4,11)); y=rng.integers(3,size=13); c=rng.normal(size=13); g=m.forward_and_loss(X,y,c)['grads']
    for name in ('w_gate','b_gate'):
        p=getattr(m,name)
        for j in range(len(p)):
            old=p[j]; h=1e-5;p[j]=old+h; a=m.forward_and_loss(X,y,c,False)['loss_total'];p[j]=old-h;b=m.forward_and_loss(X,y,c,False)['loss_total'];p[j]=old; fd=(a-b)/(2*h); exact=g[name][j]; checks.append(dict(test=name,trial=j,finite=fd,analytic=exact,error=abs(fd-exact)));assert abs(fd-exact)<1e-8
    for seed in SEEDS:
        kw=dict(D=768,num_classes=24,d_P=64,d_B=16,seed=seed); a=CISDNetV3Model(config_name='cisd_net_single',**kw); b=Model(config_name=QR,**kw); u=np.hstack(a.get_subspace_bases()); v=np.hstack(b.get_subspace_bases()); err=np.max(abs(u-v)); assert err<1e-14
        for key in ('W_cls','b_cls','w_gate','b_gate','w_nuis_P','w_nuis_B'): assert np.array_equal(getattr(a,key),getattr(b,key))
        X=rng.normal(size=(8,4,768)); y=rng.integers(24,size=8); c=rng.normal(size=8); errp=np.max(abs(a.forward_and_loss(X,y,c,False)['logits']-b.forward_and_loss(X,y,c,False)['logits'])); assert errp<1e-12
        checks.append(dict(test='initial frame and predictions',trial=seed,error=err,prediction_error=errp))
    pd.DataFrame(checks).to_csv(OUT/'tests.csv',index=False)


def fit(protocol, dataset, name, seed, output):
    '''Run one control on a protocol dictionary from the v1.0.1 loader.'''
    original, options = t.CISDNetV3Model, t.CONFIRMED_HYPERPARAMETERS
    try:
        t.CONFIRMED_HYPERPARAMETERS = dict(BASE)
        if name in (B20,B50):
            t.CONFIRMED_HYPERPARAMETERS['beta_suppress'] = {B20:.2,B50:.5}[name]
        if name in (GATE,QR,B20,B50):
            t.CISDNetV3Model = Model
        return t.train_and_eval_one_run_v3(protocol, dataset, name, 'single', seed, Path(output))
    finally:
        t.CISDNetV3Model, t.CONFIRMED_HYPERPARAMETERS = original, options

if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    tests()
