"""04 matched context"""

import io, zipfile, hashlib, json, platform, shutil
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from local_io import files
SEED=20261116
N_BOOT=1000
OUT=Path('context_matched_evaluation'); OUT.mkdir(exist_ok=True)
uploaded={n:Path(n).read_bytes() for n in ['verified_predictive_evaluation.zip','pro_v1_predictive_evaluation.zip']}


def load_inputs(uploaded):
    cohorts={}; predictions={}; hashes={}
    for filename,raw in uploaded.items():
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            names=z.namelist()
            for name in ['historical_verified','pro_v1']:
                if name+'_cohort.csv' not in names: continue
                assert name not in cohorts, 'Duplicate cohort archive'
                d=pd.read_csv(z.open(name+'_cohort.csv'))
                keys=['task_id','agent']; assert not d.duplicated(keys).any()
                assert d.failure.isin([0,1]).all()
                assert not d[['repo','text','patch_chars','test_patch_chars','gold_changed_files']].isna().any().any()
                cohorts[name]=d; hashes[name]=hashlib.sha256(raw).hexdigest()
                for protocol in ['task_grouped','repository_grouped','leave_one_repository_out']:
                    p=pd.read_csv(z.open(f'{name}_{protocol}_oof.csv'))
                    assert not p.duplicated(keys).any() and len(p)==len(d)
                    q=d.merge(p,on=keys,validate='one_to_one',suffixes=('','_saved'))
                    assert len(q)==len(d)
                    assert (q.failure==q.failure_saved).all() and (q.repo==q.repo_saved).all()
                    group='task_id' if protocol=='task_grouped' else 'repo'
                    assert q.groupby(group).fold.nunique().max()==1
                    predictions[name,protocol]=q
    assert set(cohorts)=={'historical_verified','pro_v1'}, 'Both result ZIPs required'
    return cohorts,predictions,hashes
cohorts,predictions,hashes=load_inputs(uploaded)
for name,d in cohorts.items(): print(name,len(d),d.task_id.nunique(),d.agent.nunique(),d.repo.nunique())


CTX=['agent','repo']; ORACLE=['patch_chars','test_patch_chars','gold_changed_files']
PRE='WordTFIDF+AgentRepo'; COMB=PRE+'+OracleAll'; NEW='LR+AgentRepo+OracleAll'
def fit_context_oracle(d):
    p=np.full(len(d),np.nan)
    for f in sorted(d.fold.unique()):
        tr=d.fold!=f; te=~tr
        model=Pipeline([('features',ColumnTransformer([('num',StandardScaler(),ORACLE),('cat',OneHotEncoder(handle_unknown='ignore'),CTX)])),('clf',LogisticRegression(solver='liblinear',max_iter=1400,random_state=SEED,C=1))])
        model.fit(d.loc[tr],d.loc[tr,'failure']); p[te]=model.predict_proba(d.loc[te])[:,1]
    assert np.isfinite(p).all(); return p
for (name,protocol),d in predictions.items():
    print(name,protocol,flush=True); d[NEW]=fit_context_oracle(d)
    d[['task_id','agent','repo','failure','fold',NEW]].to_csv(OUT/f'{name}_{protocol}_new_oof.csv',index=False)


def auc(y,p): return roc_auc_score(y,p) if len(np.unique(y))==2 else np.nan
def delta_samples(d,a,b,group,seed=SEED):
    rng=np.random.default_rng(seed); groups=list(d.groupby(group,sort=True).indices.values()); y=d.failure.to_numpy(); p=d[a].to_numpy(); q=d[b].to_numpy(); vals=[]
    for _ in range(N_BOOT):
        ix=np.concatenate([groups[i] for i in rng.integers(len(groups),size=len(groups))]); vals.append(auc(y[ix],p[ix])-auc(y[ix],q[ix]))
    return np.array(vals)
metrics=[]; contrasts=[]; coverage=[]; draws={}
for (name,protocol),d in predictions.items():
    full=d.groupby('task_id').agent.nunique(); complete=full[full==d.agent.nunique()].index
    for scope,s in [('all',d),('complete_tasks_fixed_predictions',d[d.task_id.isin(complete)])]:
        s=s.reset_index(drop=True); coverage.append(dict(cohort=name,protocol=protocol,scope=scope,n=len(s),tasks=s.task_id.nunique(),agents=s.agent.nunique(),repos=s.repo.nunique()))
        if s.failure.nunique()!=2: continue
        arms=['AgentRepo','OracleAll',PRE,NEW,COMB]
        for arm in arms:
            assert np.isfinite(s[arm]).all()
            metrics.append(dict(cohort=name,protocol=protocol,scope=scope,arm=arm,n=len(s),roc_auc=auc(s.failure,s[arm]),average_precision=average_precision_score(s.failure,s[arm]),brier=brier_score_loss(s.failure,s[arm])))
        for a,b in [(NEW,PRE),(NEW,'AgentRepo'),(PRE,'AgentRepo'),(COMB,PRE),(COMB,NEW),('OracleAll',PRE)]:
            for group in ['task_id','repo']:
                v=delta_samples(s,a,b,group,SEED+(0 if name=='historical_verified' else 1)); good=v[np.isfinite(v)]
                lo,hi=np.quantile(good,[.025,.975]) if len(good) else (np.nan,np.nan)
                contrasts.append(dict(cohort=name,protocol=protocol,scope=scope,first=a,second=b,cluster=group,delta=auc(s.failure,s[a])-auc(s.failure,s[b]),ci_low=lo,ci_high=hi,valid_boot=len(good)))
                if scope=='all' and a==COMB and b==PRE: draws[name,protocol,group]=v
    print(name,protocol,'complete',len(complete),flush=True)
for filename,rows in [('metrics',metrics),('contrasts',contrasts),('coverage',coverage)]: pd.DataFrame(rows).to_csv(OUT/f'{filename}.csv',index=False)


h=cohorts['historical_verified']; p=cohorts['pro_v1']
shared_tasks=set(h.task_id)&set(p.task_id); shared_repos=set(h.repo)&set(p.repo)
rows=[]
for protocol in ['task_grouped','repository_grouped','leave_one_repository_out']:
    x=predictions['historical_verified',protocol]; y=predictions['pro_v1',protocol]
    point=(auc(x.failure,x[COMB])-auc(x.failure,x[PRE]))-(auc(y.failure,y[COMB])-auc(y.failure,y[PRE]))
    for group in ['task_id','repo']:
        v=draws['historical_verified',protocol,group]-draws['pro_v1',protocol,group]; v=v[np.isfinite(v)]
        lo,hi=np.quantile(v,[.025,.975]) if len(v) and not shared_tasks and not shared_repos else (np.nan,np.nan)
        rows.append(dict(protocol=protocol,cluster=group,verified_minus_pro_increment=point,ci_low=lo,ci_high=hi,shared_exact_task_ids=len(shared_tasks),shared_exact_repo_ids=len(shared_repos),valid_boot=len(v),interpretation='Exploratory conditional contrast; not causal'))
pd.DataFrame(rows).to_csv(OUT/'cross_benchmark_increment.csv',index=False)
print(pd.DataFrame(rows).to_string(index=False))


manifest=dict(seed=SEED,bootstrap_replicates=N_BOOT,input_sha256=hashes,python=platform.python_version(),sklearn=sklearn.__version__,numpy=np.__version__,pandas=pd.__version__,notes=['Only missing matched-context LR arm refitted','Complete-task analysis uses fixed predictions','Post hoc unadjusted intervals','No independent agent outcome verification'])
(OUT/'manifest.json').write_text(json.dumps(manifest,indent=2))
shutil.make_archive('context_matched_evaluation','zip',OUT)
files.download('context_matched_evaluation.zip')

