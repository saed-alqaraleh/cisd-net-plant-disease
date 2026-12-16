"""CPU replay from saved calibration and test predictions and geometric measurements."""
from pathlib import Path
import numpy as np
import pandas as pd

data = Path(__file__).resolve().parent / "evidence"
fits = pd.read_csv(data / "fits.csv")
pairs = pd.read_csv(data / "paired_bootstrap.csv")
metrics = ["accuracy", "lac_size", "coverage", "aurcc"]
assert len(fits) == 66 and len(pairs) == 84

def risk(order, error):
    return (error[order].cumsum(axis=-1) / np.arange(1, len(error)+1)).mean(axis=-1)

for protocol, seed in zip(["P1","P2","FP"],[64201,64202,64203]):
    subset = fits[fits.protocol == protocol]
    n = {"P1":203,"P2":219,"FP":257}[protocol]
    idx = np.random.default_rng(seed).integers(n, size=(20000,n))
    short = idx[:2000]
    ids, stats = {}, {}
    for row in subset.itertuples():
        with np.load(data / row.prediction_file, allow_pickle=False) as p:
            for split in ["cal","test"]:
                for suffix in ["image_ids","y_true"]:
                    k = split+"_"+suffix
                    assert np.array_equal(ids.setdefault(k,p[k]),p[k])
            y, z = p["test_y_true"], p["test_probs"].astype(float)
            cy, cp = p["cal_y_true"], p["cal_probs"].astype(float)
            rank = int(np.ceil(.95*(len(cy)+1)))
            q = np.sort(1-cp[np.arange(len(cy)),cy])[rank-1]
            sets = 1-z <= q
            pred = z.argmax(1)
            empty = ~sets.any(1)
            sets[empty,pred[empty]] = True
            assert np.array_equal(sets,p["test_sets_lac"])
        correct = pred == y
        sizes, cover = sets.sum(1), sets[np.arange(n),y]
        conf = z.max(1)
        f1 = np.mean([2*((y==j)&correct).sum()/((pred==j).sum()+(y==j).sum())
                      for j in range(z.shape[1])])
        aur = risk(np.argsort(-conf,kind="stable"),~correct)
        np.testing.assert_allclose([correct.mean(),f1,aur,sizes.mean(),cover.mean()],
              [row.top1_acc,row.macro_f1,row.aurcc,row.lac_set_size,row.lac_coverage],rtol=0,atol=1e-12)
        order = np.take_along_axis(short,np.argsort(-conf[short],axis=1,kind="stable"),axis=1)
        stats.setdefault(row.config_name,[]).append([
            correct[idx].mean(1)*100,sizes[short].mean(1),cover[short].mean(1)*100,
            risk(order,~correct)*100])
    for row in pairs[pairs.protocol==protocol].itertuples():
        j = metrics.index(row.metric)
        def average(head):
            return np.mean([v[j] for v in stats[head]],axis=0)
        delta = average("cisd_net_single")-average(row.control)
        np.testing.assert_allclose(np.quantile(delta,[.025,.975]),[row.ci_low,row.ci_high],atol=1e-10,rtol=0)
    print(protocol, len(subset), "fits verified")

keys = ["protocol","config_name","seed"]
images = pd.read_csv(data / "distortion_per_image.csv",float_precision="round_trip")
geo = pd.read_csv(data / "distortion_per_fit.csv",float_precision="round_trip").set_index(keys)
assert len(images)==14259 and len(geo)==63
for k,group in images.groupby(keys):
    for term in ("distortion","within","cross"):
        value = group[term]/group.input_norm
        np.testing.assert_allclose(np.sqrt(np.mean(value**2)),geo.loc[k,term+"_normalized_rms"],rtol=1e-10,atol=1e-25)
    assert group.identity_error.max()<1e-10
qr = geo.reset_index().query('config_name=="ablation_qr_decoupled_v1"')
rms = qr.groupby("protocol").cross_orthogonality_fro_err.max()*.35/np.sqrt(16)
np.testing.assert_allclose(rms.loc[["P1","P2","FP"]],[.1820,.2163,.1598],atol=.00005)
w = pd.read_csv(data / "effective_weight_fractions.csv")
assert len(w)==36 and w.eq8_abs_error.max()<1e-10
np.testing.assert_allclose(w[["pathology_fraction","background_fraction","residual_fraction"]].sum(1),1,rtol=0,atol=1e-12)
v = w.pivot(index=["protocol","seed"],columns="config_name",values="background_fraction")
v = v[["cayley_b020","cisd_net_single","cayley_b050"]]
assert (np.diff(v.values,axis=1)<0).all()
print("Mean background weight shares (%)",100*v.mean().values)
print("Verified 84 paired intervals, 63 distortion profiles and 36 weight summaries.")
