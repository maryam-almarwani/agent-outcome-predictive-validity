"""01 historical evaluation"""

import os, re, json, hashlib, zipfile, pathlib, warnings, platform, importlib.metadata as im
import numpy as np, pandas as pd, requests
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.calibration import calibration_curve
from datasets import load_dataset
from local_io import files
from pathlib import Path
SEED=20261116
OUT=Path('verified_predictive_evaluation'); OUT.mkdir(exist_ok=True)
RUN_MODERN=False
RUN_PRO=False
RUN_EMBEDDINGS=True
RUN_NESTED=True
RUN_LORO=True
N_BOOT=1000
MAX_MODERN=8
MIN_DATE='20260101'
# Optional explicit Pro outcome CSV: task_id, agent, failure, source_url.
# Only include explicit per-instance verdicts, not inferred failures.
PRO_LABELS='pro_outcomes.csv'
status=[]
def note(stage,state,detail):
    status.append(dict(stage=stage,state=state,detail=str(detail)))
    pd.DataFrame(status).to_csv(OUT/'run_status.csv',index=False)
    print(stage,state,detail)
def sha(b): return hashlib.sha256(b).hexdigest()


archive='verified_outcome_audit.zip'
if not Path(archive).is_file(): raise FileNotFoundError(archive)
with zipfile.ZipFile(archive) as z:
    hist=pd.read_csv(z.open(next(x for x in z.namelist() if x.endswith('frozen_analysis_cohort.csv'))))
    audit=pd.read_csv(z.open(next(x for x in z.namelist() if x.endswith('all_2500_per_instance_verification_audit.csv'))))
    audit.to_csv(OUT/'historical_candidate_audit.csv',index=False)
cols=['task_id','agent','repo','text','failure','patch_chars','test_patch_chars','gold_changed_files','issue_chars']
def validate(d):
    assert set(cols)<=set(d.columns)
    assert not d[cols].isna().any().any()
    assert not d.duplicated(['task_id','agent']).any()
    assert set(d.failure.unique())=={0,1}
    assert d.task_id.nunique()>=5 and d.repo.nunique()>=5
    return d.reset_index(drop=True)
hist=validate(hist)
assert (len(hist),hist.task_id.nunique(),hist.agent.nunique(),hist.repo.nunique(),int(hist.failure.sum()))==(2447,500,5,12,1697)
cohorts={'historical_verified':hist}
note('historical','loaded',f'{len(hist)} pairs; input SHA256={sha(Path(archive).read_bytes())}')


BASE='https://api.github.com/repos/SWE-bench/experiments'
def get(url):
    r=requests.get(url,timeout=60); r.raise_for_status(); return r
def tasks_from_dataset(name):
    ds=load_dataset(name,split='test'); d=pd.DataFrame(ds)
    required=['instance_id','repo','problem_statement','patch','test_patch']
    if not set(required)<=set(d): raise ValueError(f'Missing fields: {set(required)-set(d)}')
    d=d[required].copy().rename(columns={'instance_id':'task_id','problem_statement':'text'})
    if d.isna().any().any(): raise ValueError('Missing benchmark fields')
    d['issue_chars']=d.text.str.len(); d['patch_chars']=d.patch.str.len(); d['test_patch_chars']=d.test_patch.str.len()
    d['gold_changed_files']=d.patch.map(lambda p:len(set(re.findall(r'^diff --git a/(.*?) b/.*$',p,re.M))))
    return d.drop(columns=['patch','test_patch']), getattr(ds,'_fingerprint',None)
def explicit_ids(obj,keys):
    for k in keys:
        v=obj.get(k)
        if isinstance(v,list) and all(isinstance(x,str) for x in v): return set(v)
    return None
if RUN_MODERN:
    try:
        tasks,fp=tasks_from_dataset('princeton-nlp/SWE-bench_Verified')
        commit=get(BASE+'/commits/main').json()['sha']
        entries=get(BASE+'/contents/evaluation/verified?ref='+commit).json()
        names=sorted([x['name'] for x in entries if x['type']=='dir' and re.match(r'^\d{8}',x['name']) and x['name'][:8]>=MIN_DATE],reverse=True)
        rows=[]; provenance=[]
        for agent in names:
            if len(provenance)>=MAX_MODERN: break
            url=f'https://raw.githubusercontent.com/SWE-bench/experiments/{commit}/evaluation/verified/{agent}/results/results.json'
            try:
                r=get(url); obj=r.json()
                yes=explicit_ids(obj,['resolved','resolved_ids']); no=explicit_ids(obj,['unresolved','unresolved_ids'])
                if yes is None or no is None or yes&no: raise ValueError('No disjoint explicit outcome lists')
                ids=set(tasks.task_id)
                if not (yes|no)<=ids: raise ValueError('Unknown task IDs')
                if not yes or not no: raise ValueError('Missing outcome class')
                rows.extend(dict(task_id=t,agent=agent,failure=y,source_url=url,source_sha256=sha(r.content)) for y,s in [(0,yes),(1,no)] for t in sorted(s))
                provenance.append(dict(agent=agent,resolved=len(yes),unresolved=len(no),excluded=len(ids-yes-no),url=url,sha256=sha(r.content),dataset_fingerprint=fp,archive_commit=commit))
                (OUT/f'modern_summary_{agent}.json').write_bytes(r.content)
            except Exception as e: note('modern_candidate','excluded',f'{agent}: {e}')
        pd.DataFrame(provenance).to_csv(OUT/'modern_provenance.csv',index=False)
        if len(provenance)<2: raise ValueError('Fewer than two eligible submissions; no modern analysis')
        modern=validate(pd.DataFrame(rows).merge(tasks,on='task_id',validate='many_to_one'))
        cohorts['modern_verified']=modern; note('modern','loaded',len(modern))
    except Exception as e: note('modern','blocked',e)


if RUN_PRO:
    try:
        if not Path(PRO_LABELS).exists():
            raise FileNotFoundError(PRO_LABELS)
        if not Path(PRO_LABELS).exists(): raise FileNotFoundError('Explicit Pro per-instance verdict CSV not supplied')
        labels=pd.read_csv(PRO_LABELS)
        assert {'task_id','agent','failure','source_url'}<=set(labels)
        assert labels.source_url.notna().all() and labels.source_url.str.startswith('http').all()
        assert labels.agent.nunique()>=2
        tasks,fp=tasks_from_dataset('ScaleAI/SWE-bench_Pro')
        assert set(labels.task_id)<=set(tasks.task_id)
        pro=validate(labels.merge(tasks,on='task_id',validate='many_to_one'))
        cohorts['pro_replication']=pro
        note('pro','loaded',f'{len(pro)} pairs; dataset fingerprint {fp}; supplied label provenance; not independently verified')
    except Exception as e: note('pro','blocked',e)


ORACLE=['patch_chars','test_patch_chars','gold_changed_files']
CONTEXT=['agent','repo']
ARMS={'IssueLength':(['issue_chars'],[],None),'WordTFIDF':([],[],'word'),'CharTFIDF':([],[],'char'),'AgentRepo':([],CONTEXT,None),'WordTFIDF+AgentRepo':([],CONTEXT,'word'),'OraclePatchLength':(['patch_chars'],[],None),'OracleTestPatchLength':(['test_patch_chars'],[],None),'OracleChangedFiles':(['gold_changed_files'],[],None),'OracleAll':(ORACLE,[],None),'WordTFIDF+AgentRepo+OracleAll':(ORACLE,CONTEXT,'word'),'AgentOnly':([],['agent'],None),'RepoOnly':([],['repo'],None),'CharTFIDF+AgentRepo':([],CONTEXT,'char')}
STRONG='WordTFIDF+AgentRepo'; COMBINED=STRONG+'+OracleAll'
def pipe(spec,forest=False):
    nums,cats,txt=spec; tr=[]
    if nums: tr.append(('num',StandardScaler(),nums))
    if cats: tr.append(('cat',OneHotEncoder(handle_unknown='ignore'),cats))
    if txt=='word': tr.append(('text',TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=20000,sublinear_tf=True),'text'))
    if txt=='char': tr.append(('text',TfidfVectorizer(analyzer='char',ngram_range=(3,5),min_df=3,max_features=30000,sublinear_tf=True),'text'))
    if txt=='semantic': tr.append(('embedding',StandardScaler(),[x for x in EMB_COLS]))
    clf=RandomForestClassifier(n_estimators=250,min_samples_leaf=5,n_jobs=-1,random_state=SEED) if forest else LogisticRegression(solver='liblinear',max_iter=1400,random_state=SEED,C=1)
    return Pipeline([('features',ColumnTransformer(tr)),('clf',clf)])
def metrics(y,p):
    return dict(roc_auc=roc_auc_score(y,p) if len(set(y))==2 else np.nan,average_precision=average_precision_score(y,p),brier=brier_score_loss(y,p))
def bootstrap(d,p,q,group):
    rng=np.random.default_rng(SEED); groups=list(d.groupby(group,sort=True).indices.values()); y=d.failure.to_numpy(); vals=[]
    for _ in range(N_BOOT):
        ix=np.concatenate([groups[i] for i in rng.integers(0,len(groups),len(groups))]); yy=y[ix]
        if len(np.unique(yy))==2: vals.append(roc_auc_score(yy,p[ix])-roc_auc_score(yy,q[ix]))
    return np.quantile(vals,[.025,.975]) if vals else [np.nan,np.nan]


all_metrics=[]; all_contrasts=[]; all_folds=[]; all_cal=[]; all_sub=[]
for name,d0 in cohorts.items():
    d=d0.copy(); d.to_csv(OUT/f'{name}_cohort.csv',index=False)
    arms=ARMS.copy(); EMB_COLS=[]
    if RUN_EMBEDDINGS:
        try:
            from sentence_transformers import SentenceTransformer
            model=SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
            unique=d[['task_id','text']].drop_duplicates('task_id')
            emb=model.encode(unique.text.tolist(),batch_size=32,show_progress_bar=True,normalize_embeddings=True)
            EMB_COLS=[f'emb_{i}' for i in range(emb.shape[1])]
            ed=pd.DataFrame(emb,columns=EMB_COLS); ed['task_id']=unique.task_id.to_numpy()
            d=d.merge(ed,on='task_id',validate='many_to_one'); arms.update({'Semantic+AgentRepo':([],CONTEXT,'semantic'),'Semantic+AgentRepo+OracleAll':(ORACLE,CONTEXT,'semantic')})
            note(name+'_embeddings','complete','all-MiniLM-L6-v2; pretrained encoder truncates long text')
        except Exception as e: note(name+'_embeddings','blocked',e)
    arms['RF+OracleAll']=(ORACLE,[],None); arms['RF+AgentRepo+OracleAll']=(ORACLE,CONTEXT,None); arms['RF+AgentRepo']=([],CONTEXT,None)
    if EMB_COLS: arms.update({'RF+Semantic+AgentRepo':([],CONTEXT,'semantic'),'RF+Semantic+AgentRepo+OracleAll':(ORACLE,CONTEXT,'semantic')})
    y=d.failure.to_numpy()
    protocols=[('task_grouped','task_id',GroupKFold(5)),('repository_grouped','repo',GroupKFold(5))]
    if RUN_LORO: protocols.append(('leave_one_repository_out','repo',LeaveOneGroupOut()))
    for protocol,group,splitter in protocols:
        splits=list(splitter.split(d,y,d[group])); preds={}; fold_ids=np.full(len(d),-1)
        for i,(tr,te) in enumerate(splits):
            assert not set(d.iloc[tr][group])&set(d.iloc[te][group]); fold_ids[te]=i
        assert (fold_ids>=0).all()
        for arm,spec in arms.items():
            try:
                p=np.full(len(d),np.nan)
                for i,(tr,te) in enumerate(splits):
                    est=pipe(spec,arm.startswith('RF+')); est.fit(d.iloc[tr],y[tr]); p[te]=est.predict_proba(d.iloc[te])[:,1]
                assert np.isfinite(p).all(); preds[arm]=p
                all_metrics.append(dict(cohort=name,protocol=protocol,arm=arm,n=len(d),**metrics(y,p)))
                frac,mean=calibration_curve(y,p,n_bins=10,strategy='quantile')
                all_cal.extend(dict(cohort=name,protocol=protocol,arm=arm,mean_probability=a,observed_failure=b) for a,b in zip(mean,frac))
                for repo,ix in d.groupby('repo').indices.items():
                    all_sub.append(dict(cohort=name,protocol=protocol,arm=arm,repo=repo,n=len(ix),**metrics(y[ix],p[ix])))
            except Exception as e: note(f'{name}/{protocol}/{arm}','blocked',e)
        if RUN_NESTED and protocol!='leave_one_repository_out':
            # Select the decision-time representation and regularization only in inner grouped folds.
            try:
                p=np.full(len(d),np.nan); p_comb=np.full(len(d),np.nan)
                for i,(tr,te) in enumerate(splits):
                    train=d.iloc[tr]; g=train[group]; inner=GroupKFold(min(4,g.nunique()))
                    candidates=[STRONG,'CharTFIDF+AgentRepo','AgentRepo']+(['Semantic+AgentRepo'] if EMB_COLS else [])
                    fitted=[]
                    for arm in candidates:
                        grid=GridSearchCV(pipe(arms[arm]),{'clf__C':[.1,1,10]},cv=inner,scoring='roc_auc',error_score='raise',n_jobs=1)
                        grid.fit(train,y[tr],groups=g); fitted.append((grid.best_score_,arm,grid))
                    _,chosen,best=max(fitted,key=lambda x:x[0]); p[te]=best.predict_proba(d.iloc[te])[:,1]
                    num,cat,txt=arms[chosen]; augmented=GridSearchCV(pipe((list(dict.fromkeys(num+ORACLE)),cat,txt)),{'clf__C':[.1,1,10]},cv=inner,scoring='roc_auc',error_score='raise',n_jobs=1)
                    augmented.fit(train,y[tr],groups=g); p_comb[te]=augmented.predict_proba(d.iloc[te])[:,1]
                    all_folds.append(dict(cohort=name,protocol=protocol,fold=i,selected_arm=chosen,C=best.best_params_['clf__C'],combined_C=augmented.best_params_['clf__C']))
                for arm,pp in [('NestedDecision',p),('NestedCombined',p_comb)]:
                    preds[arm]=pp; all_metrics.append(dict(cohort=name,protocol=protocol,arm=arm,n=len(d),**metrics(y,pp)))
            except Exception as e: note(f'{name}/{protocol}/nested','blocked',e)
        pairs=[('OracleAll','IssueLength'),('OracleAll','WordTFIDF'),('OracleAll',STRONG),(COMBINED,STRONG),('OracleAll','OraclePatchLength'),('Semantic+AgentRepo+OracleAll','Semantic+AgentRepo'),('RF+Semantic+AgentRepo+OracleAll','RF+Semantic+AgentRepo'),('NestedCombined','NestedDecision')]
        for a,b in pairs:
            if a in preds and b in preds:
                delta=roc_auc_score(y,preds[a])-roc_auc_score(y,preds[b])
                # Task-level intervals conditional on fixed OOF predictions. Repository intervals are exploratory (few groups).
                for unit in (['task_id'] if group=='task_id' else ['task_id','repo']):
                    lo,hi=bootstrap(d,preds[a],preds[b],unit)
                    all_contrasts.append(dict(cohort=name,protocol=protocol,first=a,second=b,cluster=unit,delta_auc=delta,ci_low=lo,ci_high=hi))
        frame=d[['task_id','agent','repo','failure']].copy(); frame['fold']=fold_ids
        for arm,p in preds.items(): frame[arm]=p
        frame.to_csv(OUT/f'{name}_{protocol}_oof.csv',index=False)
        for filename,rows in [('metrics',all_metrics),('contrasts',all_contrasts),('nested_selection',all_folds),('calibration',all_cal),('per_repository',all_sub)]: pd.DataFrame(rows).to_csv(OUT/f'{filename}.csv',index=False)
        note(f'{name}/{protocol}','complete',f'{len(preds)} successful arms')


m=pd.DataFrame(all_metrics)
reference={'IssueLength':.5453,'WordTFIDF':.6296,'CharTFIDF':.6337,'AgentRepo':.6009,STRONG:.659580,'OracleAll':.650658,COMBINED:.726944}
r=m[(m.cohort=='historical_verified')&(m.protocol=='task_grouped')].copy(); r['manuscript_auc']=r.arm.map(reference); r['difference']=r.roc_auc-r.manuscript_auc
r.to_csv(OUT/'historical_reproduction_comparison.csv',index=False)
print(r[['arm','roc_auc','manuscript_auc','difference']].to_string(index=False))
print('Historical failure prevalence bounds:',1697/2500,1750/2500)
pd.DataFrame([{'candidate_pairs':2500,'eligible':2447,'excluded':53,'failure_prevalence_lower':1697/2500,'failure_prevalence_upper':1750/2500}]).to_csv(OUT/'historical_exclusion_bounds.csv',index=False)


import shutil, datetime
versions={p:im.version(p) for p in ['numpy','pandas','scikit-learn','datasets','sentence-transformers','requests']}
manifest={'seed':SEED,'python':platform.python_version(),'packages':versions,'historical_input_sha256':sha(Path(archive).read_bytes()),'cohorts':{k:len(v) for k,v in cohorts.items()},'bootstrap_replicates':N_BOOT,'modern_min_date':MIN_DATE,'modern_max_submissions':MAX_MODERN,'utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
(OUT/'manifest.json').write_text(json.dumps(manifest,indent=2))
shutil.make_archive('verified_predictive_evaluation','zip',OUT)
files.download('verified_predictive_evaluation.zip')

