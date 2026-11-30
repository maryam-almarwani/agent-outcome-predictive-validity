"""05 robustness"""

import io, zipfile, hashlib, json, platform, shutil
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
import matplotlib.pyplot as plt
SEED=20261116
N_BOOT=1000
ROOT=Path('.')
OUT=Path('robustness_and_agent_generalization'); OUT.mkdir(exist_ok=True)
patterns=['verified_predictive_evaluation*.zip','pro_v1_predictive_evaluation*.zip','context_matched_evaluation*.zip']
def locate():
    return [sorted(ROOT.glob(p)) for p in patterns]
if not all(locate()):
    raise FileNotFoundError('Required input archives are missing from the working directory.')
paths=[]
for matches in locate():
    if not matches: raise FileNotFoundError('Required archive missing')
    hashes={hashlib.sha256(p.read_bytes()).hexdigest() for p in matches}
    if len(hashes)>1: raise ValueError(f'Ambiguous archive versions: {matches}; retain only intended version')
    paths.append(matches[0])
U,E,F=[zipfile.ZipFile(p) for p in paths]
def read(z,name): return pd.read_csv(z.open(name))
COHORTS={'historical_verified':U,'pro_v1':E}
PROTOCOLS=['task_grouped','repository_grouped','leave_one_repository_out']
KEY=['task_id','agent']; META=KEY+['repo','failure','fold']
ARMS={'C':'AgentRepo','O':'OracleAll','D':'WordTFIDF+AgentRepo','OC':'LR+AgentRepo+OracleAll','D+O':'WordTFIDF+AgentRepo+OracleAll'}
cohorts={}; preds={}
for b,z in COHORTS.items():
    d=read(z,b+'_cohort.csv'); assert not d.duplicated(KEY).any() and d.failure.isin([0,1]).all()
    assert len(d)=={'historical_verified':2447,'pro_v1':5580}[b]
    cohorts[b]=d
    for q in PROTOCOLS:
        p=read(z,f'{b}_{q}_oof.csv'); r=read(F,f'{b}_{q}_new_oof.csv')
        assert len(p)==len(r)==len(d)
        p=p.merge(r,on=META,validate='one_to_one'); assert len(p)==len(d) and not p.duplicated(KEY).any()
        check=d[KEY+['repo','failure']].merge(p[META],on=KEY+['repo','failure'],validate='one_to_one'); assert len(check)==len(d)
        assert p.groupby('task_id' if q=='task_grouped' else 'repo').fold.nunique().max()==1
        if q=='leave_one_repository_out': assert p.groupby('fold').repo.nunique().max()==1
        assert np.isfinite(p[list(ARMS.values())]).all().all()
        assert p[list(ARMS.values())].apply(lambda x:x.between(0,1).all()).all()
        preds[b,q]=p
print({b:len(d) for b,d in cohorts.items()})

def auc(y,p): return roc_auc_score(y,p) if len(np.unique(y))==2 else np.nan
def metric(d,col):
    y=d.failure; p=d[col]
    return dict(n=len(d),failures=int(y.sum()),roc_auc=auc(y,p),average_precision=average_precision_score(y,p) if y.nunique()==2 else np.nan,brier=brier_score_loss(y,p))
rows=[]; sub=[]; macro=[]
for (b,q),d in preds.items():
    for a,col in ARMS.items():
        rows.append(dict(cohort=b,protocol=q,arm=col,**metric(d,col)))
        for g in ['repo','agent']:
            vals=[]
            for name,s in d.groupby(g):
                m=metric(s,col); vals.append(m['roc_auc']); sub.append(dict(cohort=b,protocol=q,arm=a,group_type=g,group=name,**m))
            macro.append(dict(cohort=b,protocol=q,arm=a,group_type=g,eligible_groups=int(np.isfinite(vals).sum()),total_groups=len(vals),macro_auc=np.nanmean(vals)))
audit=pd.DataFrame(rows).merge(read(F,'metrics.csv').query("scope=='all'"),on=['cohort','protocol','arm'],suffixes=('_computed','_archived'),validate='one_to_one')
assert len(audit)==30
for m in ['roc_auc','average_precision','brier']:
    audit[m+'_abs_error']=(audit[m+'_computed']-audit[m+'_archived']).abs(); assert audit[m+'_abs_error'].max()<1e-9
assert (audit.n_computed==audit.n_archived).all()
audit.to_csv(OUT/'numerical_audit.csv',index=False)
pd.DataFrame(sub).to_csv(OUT/'subgroup_metrics.csv',index=False)
mac=pd.DataFrame(macro); mac.to_csv(OUT/'macro_metrics.csv',index=False)
print(mac.query("protocol=='leave_one_repository_out' and group_type=='repo'").to_string(index=False))

rng=np.random.default_rng(SEED); out=[]
for (b,q),d in preds.items():
    s=pd.DataFrame(sub).query("cohort==@b and protocol==@q and group_type=='repo'").pivot(index='group',columns='arm',values='roc_auc')
    for a,c in [('OC','D'),('D+O','D'),('D+O','OC'),('O','D')]:
        v=(s[a]-s[c]).dropna().to_numpy(); assert len(v)>0
        draws=v[rng.integers(len(v),size=(N_BOOT,len(v)))].mean(axis=1)
        lo,hi=np.quantile(draws,[.025,.975]); out.append(dict(cohort=b,protocol=q,first=a,second=c,eligible_repos=len(v),delta=v.mean(),ci_low=lo,ci_high=hi))
pd.DataFrame(out).to_csv(OUT/'macro_auc_contrasts.csv',index=False)

cal=[]; cov=[]; sens=[]
source_coverage=read(E,'coverage.csv'); source_coverage.to_csv(OUT/'original_pro_coverage.csv',index=False)
for b,d in cohorts.items():
    denominator=500 if b=='historical_verified' else 731
    for a,s in d.groupby('agent'):
        cov.append(dict(cohort=b,agent=a,n=len(s),failures=int(s.failure.sum()),reference_tasks=denominator,coverage=s.task_id.nunique()/denominator))
    p=preds[b,'task_grouped']; fig,ax=plt.subplots(figsize=(5,5)); ax.plot([0,1],[0,1],'--',label='Ideal')
    for a,col in ARMS.items():
        obs,mean=calibration_curve(p.failure,p[col],n_bins=10,strategy='quantile'); ax.plot(mean,obs,marker='o',label=a)
        for x,y in zip(mean,obs): cal.append(dict(cohort=b,arm=a,mean_probability=x,observed_failure=y))
    ax.set(xlabel='Mean predicted failure probability',ylabel='Observed failure proportion',title=b,xlim=(0,1),ylim=(0,1)); ax.legend(); fig.tight_layout(); fig.savefig(OUT/f'{b}_calibration.pdf'); plt.close(fig)
    for threshold in [.8,.9,.95,.99]:
        agents=[r['agent'] for r in cov if r['cohort']==b and r['coverage']>=threshold]
        for q in PROTOCOLS:
            s=preds[b,q].query('agent in @agents')
            if s.empty: continue
            for a,col in ARMS.items(): sens.append(dict(cohort=b,protocol=q,threshold=threshold,agents=len(agents),arm=a,**metric(s,col)))
for name,data in [('calibration',cal),('agent_coverage',cov),('coverage_sensitivity_fixed_predictions',sens)]: pd.DataFrame(data).to_csv(OUT/f'{name}.csv',index=False)

ORACLE=['patch_chars','test_patch_chars','gold_changed_files']
loao=[]; loao_metrics=[]
for b,d in cohorts.items():
    d=d.reset_index(drop=True); assert not d[['text','repo','agent']+ORACLE].isna().any().any()
    for a in ARMS:
        scores=np.full(len(d),np.nan)
        for agent in sorted(d.agent.unique()):
            te=d.agent==agent; tr=~te
            transformers=[]
            if a in ['C','D','OC','D+O']: transformers.append(('context',OneHotEncoder(handle_unknown='ignore'),['agent','repo']))
            if a in ['D','D+O']: transformers.append(('text',TfidfVectorizer(ngram_range=(1,2),max_features=20000,min_df=2,sublinear_tf=True),'text'))
            if a in ['O','OC','D+O']: transformers.append(('oracle',StandardScaler(),ORACLE))
            model=Pipeline([('features',ColumnTransformer(transformers)),('lr',LogisticRegression(solver='liblinear',C=1,max_iter=1400,random_state=SEED))])
            model.fit(d.loc[tr],d.loc[tr,'failure']); scores[te]=model.predict_proba(d.loc[te])[:,1]
        assert np.isfinite(scores).all()
        s=d[KEY+['repo','failure']].copy(); s['probability']=scores; s['cohort']=b; s['arm']=a; loao.append(s)
        loao_metrics.append(dict(cohort=b,arm=a,scope='pooled',**metric(s,'probability')))
        for agent,t in s.groupby('agent'): loao_metrics.append(dict(cohort=b,arm=a,scope=agent,**metric(t,'probability')))
pd.concat(loao,ignore_index=True).to_csv(OUT/'loao_predictions.csv',index=False)
pd.DataFrame(loao_metrics).to_csv(OUT/'loao_metrics.csv',index=False)

for label,z in [('unified',U),('external',E),('final',F)]:
    read(z,'contrasts.csv').to_csv(OUT/f'{label}_archived_contrasts.csv',index=False)
manifest=dict(seed=SEED,bootstrap_replicates=N_BOOT,python=platform.python_version(),sklearn=sklearn.__version__,pandas=pd.__version__,numpy=np.__version__,inputs={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},limitations=['Exploratory conditional macro intervals','Coverage sensitivity retains original configurations and predictions','LOAO allows shared tasks and repositories','No new structural features','No independent agent execution or exhaustive bootstrap reproduction'])
(OUT/'manifest.json').write_text(json.dumps(manifest,indent=2))
archive=shutil.make_archive('robustness_and_agent_generalization','zip',OUT)
print(archive)
try:
    from local_io import files
    files.download(archive)
except ImportError: pass
