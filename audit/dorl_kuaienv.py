#!/usr/bin/env python
"""Audit of the PUBLISHED KuaiEnv simulator (DORL, Gao et al., SIGIR 2023; github.com/chongminggao/DORL-codes, MIT).

1. Clone DORL-codes, put raw KuaiRec 2.0 data in environments/KuaiRec/data, run their preprocessing_kuairec.py and
   run_worldModel_ensemble.py exactly as in their README (KuaiEnv-v0, 5 DeepFM members, pointneg loss, 5 epochs).
   Only changes: (a) a sitecustomize shim restoring pandas DataFrame.append / numpy aliases removed in newer releases;
   (b) one added line that also saves the per-member mean predictions (their code saves only the ensemble mean and the
   max predicted variance, which DORL uses as its uncertainty penalty).
2. Score their predictions and uncertainty against KuaiRec's fully observed small matrix (test users only):
   AUC/GAUC, top-10 true like rate and calibrated optimism, failure-AUROC of DORL's variance and of member disagreement
   (raw and stratified by predicted probability), shared-error fraction, and a penalty sweep (score - lambda * z(unc))
   reporting true Liked@10 and Lift@10 (like minus the video's dev-user like rate).
Note found while reading their code: preprocessing_kuairec.py normalises watch_ratio per video with mean/std computed
over big AND small matrix, i.e. small-matrix statistics enter the training targets. We run it as published and report.
"""
import json, os, pickle, subprocess, sys, time, urllib.request, zipfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = "/kaggle/working/dorl_out" if os.path.isdir("/kaggle") else os.path.join(HERE, "dorl_out")
REPO = "/tmp/DORL-codes" if os.path.isdir("/kaggle") else os.path.join(HERE, "DORL-codes")
KUAIREC = ["https://zenodo.org/records/18164998/files/KuaiRec.zip?download=1",
           "https://nas.chongminggao.top:4430/datasets/KuaiRec.zip"]
SHIM = '''
import pandas as _pd, numpy as _np
if not hasattr(_pd.DataFrame, "append"):
    def _append(self, other, ignore_index=False, **kw):
        return _pd.concat([self, other], ignore_index=ignore_index)
    _pd.DataFrame.append = _append
    _pd.Series.append = _append
for _n, _t in [("float", float), ("int", int), ("bool", bool), ("object", object)]:
    if not hasattr(_np, _n):
        setattr(_np, _n, _t)
'''


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def sh(cmd, cwd=None, env=None, check=True):
    log("+", cmd)
    r = subprocess.run(cmd, shell=True, cwd=cwd, env=env)
    if check and r.returncode:
        raise SystemExit(f"failed ({r.returncode}): {cmd}")


def setup():
    if not os.path.isdir(REPO):
        sh(f"git clone -q https://github.com/chongminggao/DORL-codes.git {REPO}")
        sh("git rev-parse HEAD", cwd=REPO)
        sh(f"git clone -q https://github.com/chongminggao/tianshou.git {REPO}/src/tianshou", check=False)
    sh("pip install -q gym logzero numba")
    open(os.path.join(REPO, "sitecustomize.py"), "w").write(SHIM)
    # save per-member means too (one added line, right where their code stacks them)
    p = os.path.join(REPO, "src", "core", "user_model_ensemble.py")
    s = open(p).read()
    tag = "        var_max = np.stack(var_mat_list).max(0)\n"
    if "AUDIT_MEANS" not in s:
        assert s.count(tag) == 1
        s = s.replace(tag, tag + "        np.save(os.path.join(os.path.dirname(self.PREDICTION_MAT_PATH), 'AUDIT_MEANS.npy'), "
                                 "np.stack(mean_mat_list)); np.save(os.path.join(os.path.dirname(self.PREDICTION_MAT_PATH), "
                                 "'AUDIT_VARS.npy'), np.stack(var_mat_list))\n")
        open(p, "w").write(s)
    data = os.path.join(REPO, "environments", "KuaiRec", "data")
    os.makedirs(data, exist_ok=True)
    if not os.path.exists(os.path.join(data, "small_matrix.csv")):
        z = "/tmp/KuaiRec.zip"
        for u in KUAIREC:
            try:
                log("downloading", u)
                urllib.request.urlretrieve(u, z)
                break
            except Exception as e:
                log("failed", e)
        with zipfile.ZipFile(z) as zf:
            for m in zf.namelist():
                if m.startswith("KuaiRec 2.0/data/") and m.endswith(".csv"):
                    with zf.open(m) as src, open(os.path.join(data, os.path.basename(m)), "wb") as dst:
                        dst.write(src.read())
        os.remove(z)
    return data


def make_holdout(data):
    """Sanity check: hold out the last 10% (by time) of logged interactions of 1,500 random users, train DORL's
    ensemble on the rest, and evaluate it on that held-out slice (in-distribution, same normalised target).
    Two one-line patches point DORL's validation loader at the held-out file and give it full user/item features."""
    import pandas as pd
    p = os.path.join(data, "big_matrix_processed.csv")
    df = pd.read_csv(p)
    cut = df.timestamp.quantile(0.9)
    users = np.random.default_rng(0).choice(df.user_id.unique(), 1500, replace=False)
    hold = df[(df.timestamp >= cut) & df.user_id.isin(users)]
    df.drop(hold.index).to_csv(p, index=False)
    hold.to_csv(os.path.join(data, "big_holdout_processed.csv"), index=False)
    log(f"holdout: {len(hold):,} rows, {hold.user_id.nunique()} users, {hold.item_id.nunique()} items; train {len(df) - len(hold):,}")
    for f, a_, b_ in [(os.path.join(REPO, "src", "core", "configs.py"),
                       'KuaiEnv.get_df_kuairec("small_matrix_processed.csv")', 'KuaiEnv.get_df_kuairec("big_holdout_processed.csv")'),
                      (os.path.join(REPO, "environments", "KuaiRec", "env", "KuaiEnv.py"),
                       'if name == "big_matrix_processed.csv":', 'if name in ("big_matrix_processed.csv", "big_holdout_processed.csv"):'),
                      # their per-epoch interactive check runs inside the small-matrix environment and cannot handle
                      # held-out videos outside it; it only logs extra metrics, so it is switched off here
                      (os.path.join(REPO, "src", "core", "user_model_variance.py"),
                       "        self.RL_eval_fun = RL_eval_fun", "        self.RL_eval_fun = None")]:
        t = open(f).read()
        assert t.count(a_) == 1, (f, a_)
        open(f, "w").write(t.replace(a_, b_))


def evaluate_holdout(data):
    import pandas as pd
    from sklearn.metrics import roc_auc_score
    from scipy.stats import spearmanr
    mdir = os.path.join(REPO, "saved_models", "KuaiEnv-v0", "DeepFM", "matsPre")
    pred = np.load(os.path.join(mdir, "AUDIT_MEANS.npy")).mean(0)
    h = pd.read_csv(os.path.join(data, "big_holdout_processed.csv"), usecols=["user_id", "item_id", "watch_ratio_normed"])
    us, its = np.sort(h.user_id.unique()), np.sort(h.item_id.unique())
    assert pred.shape == (len(us), len(its)), (pred.shape, len(us), len(its))
    p = pred[np.searchsorted(us, h.user_id), np.searchsorted(its, h.item_id)]
    y = h.watch_ratio_normed.values
    h["p"] = p
    g = [roc_auc_score(x.watch_ratio_normed > 0, x.p) for _, x in h.groupby("user_id")
         if 0 < (x.watch_ratio_normed > 0).sum() < len(x)]
    R = {"holdout_rows": int(len(h)), "spearman": float(spearmanr(p, y).correlation),
         "AUC_normed_gt0": float(roc_auc_score(y > 0, p)), "GAUC_normed_gt0": float(np.mean(g)),
         "within_user_pred_std": float(h.groupby("user_id").p.std().mean()),
         "between_user_pred_std": float(h.groupby("user_id").p.mean().std())}
    os.makedirs(OUT, exist_ok=True)
    json.dump(R, open(os.path.join(OUT, "dorl_holdout_sanity.json"), "w"), indent=1)
    log(json.dumps(R, indent=1))


def run_dorl(data, msg="pointneg"):
    env = dict(os.environ, PYTHONPATH=REPO, PYTHONUNBUFFERED="1")
    if not os.path.exists(os.path.join(data, "small_matrix_processed.csv")):
        sh(f"{sys.executable} preprocessing_kuairec.py", cwd=REPO, env=env)
    if "--sanity" in sys.argv:
        make_holdout(data)
    cmd = (f'{sys.executable} run_worldModel_ensemble.py --env KuaiEnv-v0 --cuda 0 --epoch 5 --loss "pointneg" '
           f'--message "pointneg"')
    if "--sanity" not in sys.argv:
        if "--dorlseed" in sys.argv:
            cmd += f" --seed {sys.argv[sys.argv.index('--dorlseed') + 1]}"
        sh(cmd, cwd=REPO, env=env)
        return
    # DORL's heteroscedastic DeepFM can diverge to NaN (their code then aborts); retry with other seeds and record it
    means = os.path.join(REPO, "saved_models", "KuaiEnv-v0", "DeepFM", "matsPre", "AUDIT_MEANS.npy")
    tried = []
    for seed in [2022, 0, 1, 2, 3]:
        r = subprocess.run(cmd + f" --seed {seed}", shell=True, cwd=REPO, env=env)
        tried.append({"seed": seed, "exit": r.returncode, "ok": os.path.exists(means)})
        log(f"DORL seed {seed}: exit {r.returncode}, predictions saved: {os.path.exists(means)}")
        if os.path.exists(means):
            break
    os.makedirs(OUT, exist_ok=True)
    json.dump(tried, open(os.path.join(OUT, "dorl_sanity_seed_attempts.json"), "w"), indent=1)


def evaluate(data):
    import pandas as pd
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    sys.path.insert(0, HERE)
    from audit import split_users, strat_auroc
    mdir = os.path.join(REPO, "saved_models", "KuaiEnv-v0", "DeepFM", "matsPre")
    means = np.load(os.path.join(mdir, "AUDIT_MEANS.npy"))            # [M, nU, nI] in sorted small-id order
    vars_ = np.load(os.path.join(mdir, "AUDIT_VARS.npy"))
    var_max = vars_.max(0)                                             # DORL's uncertainty (their matVar)
    pred = means.mean(0)
    dis = means.std(0)                                                 # member disagreement (MOPO-style)
    small = pd.read_csv(os.path.join(data, "small_matrix.csv"), usecols=["user_id", "video_id", "watch_ratio"])
    su, si = np.sort(small.user_id.unique()), np.sort(small.video_id.unique())
    assert pred.shape == (len(su), len(si)), (pred.shape, len(su), len(si))
    Y = np.full(pred.shape, np.nan, np.float32)
    Y[np.searchsorted(su, small.user_id), np.searchsorted(si, small.video_id)] = (small.watch_ratio >= 2).astype(np.float32)
    dev, test = split_users(su)
    D, T = np.searchsorted(su, dev), np.searchsorted(su, test)
    obs = ~np.isnan(Y)
    R = {"source": "github.com/chongminggao/DORL-codes", "n_members": int(means.shape[0]), "shape": list(pred.shape)}
    o = obs[T]
    R["AUC_test"] = float(roc_auc_score(Y[T][o], pred[T][o]))
    g = [roc_auc_score(Y[r][obs[r]], pred[r][obs[r]]) for r in T if 0 < np.nansum(Y[r]) < obs[r].sum()]
    R["GAUC_test"] = float(np.mean(g))
    # calibrate DORL's score to P(like) on dev users (their output is a normalised watch ratio, not a probability)
    od = obs[D]
    lr = LogisticRegression(max_iter=1000).fit(pred[D][od][:, None], Y[D][od])
    cal = lambda X: lr.predict_proba(X.reshape(-1, 1))[:, 1].reshape(X.shape)
    P = cal(pred)
    item_rate = np.nan_to_num(np.nanmean(Y[D], 0), nan=float(np.nanmean(Y)))
    zs = lambda x: (x - x.mean()) / (x.std() + 1e-9)

    def top10(S):
        S = np.where(obs, S, -1e9)
        return np.argsort(-S[T], 1)[:, :10]

    def slate_stats(pk):
        y = np.take_along_axis(Y[T], pk, 1)
        return {"Liked": float(np.nanmean(y)), "Lift": float(np.nanmean(y - item_rate[pk])),
                "pred": float(np.take_along_axis(P[T], pk, 1).mean()),
                "optimism": float(np.take_along_axis(P[T], pk, 1).mean() - np.nanmean(y))}
    pk0 = top10(pred)
    R["greedy"] = slate_stats(pk0)
    # detectors on the pairs DORL's own greedy policy picks
    rows = np.repeat(T, 10)
    cols = pk0.ravel()
    y_sel, p_sel = Y[rows, cols], P[rows, cols]
    m = ~np.isnan(y_sel)
    fail = (y_sel[m] == 0).astype(int)
    R["detectors_selected"] = {}
    for name, U in [("dorl_var_max", var_max), ("member_disagreement", dis)]:
        v = U[rows, cols][m]
        R["detectors_selected"][name] = {"auroc_failure": float(roc_auc_score(fail, v)),
                                         "auroc_failure_pstrat": strat_auroc(fail, v, p_sel[m])}
    # shared vs disagreement error (on calibrated member scale)
    Pm = np.stack([cal(x) for x in means])
    sh_err = (Pm[:, rows, cols][:, m] - y_sel[m]).mean(0)
    R["shared_error_fraction_selected"] = float((sh_err ** 2).mean() / ((sh_err ** 2).mean() + Pm[:, rows, cols][:, m].var(0).mean()))
    # penalty sweep: DORL-style (var_max) and MOPO-style (disagreement)
    R["penalty_sweep"] = {}
    for name, U in [("dorl_var_max", var_max), ("member_disagreement", dis)]:
        Z = zs(U)
        R["penalty_sweep"][name] = {str(lam): slate_stats(top10(zs(pred) - lam * Z)) for lam in [0, 0.25, 0.5, 1, 2, 4]}
    os.makedirs(OUT, exist_ok=True)
    json.dump(R, open(os.path.join(OUT, "dorl_kuaienv_audit.json"), "w"), indent=1)
    np.savez_compressed(os.path.join(OUT, "dorl_preds.npz"), means=means.astype(np.float16), var_max=var_max.astype(np.float16),
                        users=su, items=si)
    log(json.dumps(R, indent=1))


if __name__ == "__main__":
    d = setup()
    run_dorl(d)
    if "--sanity" in sys.argv:
        evaluate_holdout(d)
    else:
        evaluate(d)
