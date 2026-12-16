"""Audit public prediction arrays, pseudonymous IDs and (if present) source splits."""
from pathlib import Path
import re
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
E=ROOT/'evidence'
keys={'cal_image_ids','cal_y_true','cal_probs','test_image_ids','test_y_true','test_probs','test_sets_lac'}
files=sorted((E/'predictions').glob('*.npz'))
assert len(files)==66
for f in files:
    with np.load(f,allow_pickle=False) as z:
        assert set(z.files)==keys
        for k in z.files:
            a=z[k]
            if 'image_ids' in k:
                assert a.ndim==1 and all(re.fullmatch(r'(PD|FP)\d{5}',s) for s in a)
            else:
                assert a.dtype.kind in 'bifu' and np.isfinite(a).all()
        for split in ('cal','test'):
            q=z[split+'_probs']; y=z[split+'_y_true']
            assert q.ndim==2 and len(q)==len(y) and np.all((q>=0)&(q<=1))
            np.testing.assert_allclose(q.sum(1),1,atol=1e-6)
            assert np.all((y>=0)&(y<q.shape[1]))
for f in E.glob('*.csv'):
    df=pd.read_csv(f)
    for c in set(df.columns)&{'image_id','target_id'}:
        assert df[c].astype(str).str.fullmatch(r'(PD|FP)\d{5}').all(), f
print('PASS: 66 safe numerical NPZ files; all CSV target/image IDs are pseudonymous')
M=ROOT.parent/'manifests'
for name,path,cols in [('PlantDoc','plantdoc_P1_P2_manifest.csv',['split_P1_official','split_P2_stratified']),('FP','fieldplant_FP_grouped_manifest.csv',['split_FP_grouped'])]:
    df=pd.read_csv(E/(name+'.csv'))
    if M.exists():
        source=pd.read_csv(M/path)
        pd.testing.assert_frame_equal(df,source[df.columns],check_exact=False,rtol=1e-12,atol=1e-12)
        targets=pd.read_csv(M/'provenance/targets.csv')
        assert np.array_equal(targets.target_id.values[df.target_idx],df.target_id.values)
    for col in cols:
        protocol={'split_P1_official':'P1','split_P2_stratified':'P2','split_FP_grouped':'FP'}[col]
        label='label_6' if name=='FP' else 'label_19'
        for f in files:
            if f.name.startswith(protocol+'_'):
                with np.load(f,allow_pickle=False) as z:
                    for split in ('cal','test'):
                        sub=df[df[col]==split]
                        assert np.array_equal(sub.target_id.values,z[split+'_image_ids'])
                        assert np.array_equal(sub[label].values,z[split+'_y_true'])
print('PASS: all calibration/test IDs, labels and ordering match extension split metadata')
print('PASS: original public manifests and cache target ordering' if M.exists() else 'NOTE: source manifest check requires the full repository checkout')
