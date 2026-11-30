"""03 external evaluation"""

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
import tempfile
OUT=Path(tempfile.mkdtemp(prefix='benchmark_acquisition_'))
RUN_MODERN=True
RUN_PRO=True
RUN_EMBEDDINGS=True
RUN_NESTED=True
RUN_LORO=True
N_BOOT=1000
MAX_MODERN=30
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

from huggingface_hub import HfApi
from urllib.parse import quote
import yaml
cohorts={}
MIN_COVERAGE=.80
RUN_PRO_V2=True
RUN_PRO_V1=True
MAX_CANDIDATES=30

RUN_PRO_V2=False
RETRY_MODERN=True
MAX_REPORTS_PER_RUN=500


from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlparse
import shutil
archive=Path('benchmark_source_acquisition.zip')
if not archive.exists():
    raise FileNotFoundError(archive)
z=zipfile.ZipFile(archive)
audit=pd.read_csv(z.open('candidate_audit.csv'))
print(audit.groupby('cohort').size())
source_rows=[]; raw_labels=[]; coverage=[]; revisions={}


session=requests.Session()
session.headers['User-Agent']='agent-outcome-research'
# Optional GitHub API token from the environment.
try:
    from local_io import userdata
    token=userdata.get('GITHUB_TOKEN')
except Exception: token=None

def get(url):
    headers={'Authorization':f'Bearer {token}'} if token and url.startswith('https://api.github.com/') else {}
    r=session.get(url,headers=headers,timeout=60); r.raise_for_status(); return r

def tree(repo):
    base='https://api.github.com/repos/'+repo
    info=get(base).json(); branch=info['default_branch']
    commit=get(base+'/commits/'+quote(branch,safe='')).json()['sha']
    obj=get(base+'/git/trees/'+commit+'?recursive=1').json()
    if obj.get('truncated'): note(repo,'warning','Recursive tree truncated; discovery may be incomplete')
    return commit,[x['path'] for x in obj['tree'] if x['type']=='blob']

def raw(repo,commit,path):
    return f'https://raw.githubusercontent.com/{repo}/{commit}/{quote(path,safe="/")}'

def tasks_from_dataset(name,config=None):
    rev=HfApi().dataset_info(name).sha
    ds=load_dataset(name,config,split='test',revision=rev) if config else load_dataset(name,split='test',revision=rev)
    d=pd.DataFrame(ds)
    required=['instance_id','repo','problem_statement','patch','test_patch']
    if not set(required)<=set(d): raise ValueError(f'Missing benchmark fields: {set(required)-set(d)}')
    d=d[required].rename(columns={'instance_id':'task_id','problem_statement':'text'}).copy()
    if d.isna().any().any() or d.task_id.duplicated().any(): raise ValueError('Missing or duplicate task fields')
    for field in ['text','patch','test_patch']:
        if not d[field].map(lambda x:isinstance(x,str)).all(): raise ValueError(f'Non-text field {field}')
    d['issue_chars']=d.text.str.len(); d['patch_chars']=d.patch.str.len(); d['test_patch_chars']=d.test_patch.str.len()
    d['gold_changed_files']=d.patch.map(lambda p:len(set(re.findall(r'^diff --git a/(.*?) b/.*$',p,re.M))))
    return d.drop(columns=['patch','test_patch']),rev



def unique_json(raw_bytes):
    def hook(pairs):
        d={}
        for k,v in pairs:
            if k in d: raise ValueError('Duplicate JSON key: '+k)
            d[k]=v
        return d
    return json.loads(raw_bytes,object_pairs_hook=hook)

def recover_source(url,digest):
    b=z.read('source_'+digest+'.json')
    if sha(b)!=digest: raise ValueError('Source hash mismatch')
    (OUT/f'source_{digest}.json').write_bytes(b)
    return unique_json(b)

def parse_pro(obj):
    if not isinstance(obj,dict): raise ValueError('Unexpected Pro schema')
    return {k:int(not v) for k,v in obj.items() if isinstance(k,str) and k.startswith('instance_') and type(v) is bool}

def align(labels,ids):
    ids=set(ids); index=defaultdict(list); source_index=defaultdict(list)
    def key(s):return s.removeprefix('instance_')
    for t in ids:index[key(t)].append(t)
    for t in labels:source_index[key(t)].append(t)
    found={}; rows=[]; conflicts=set()
    for t,y in labels.items():
        match=t if t in ids else None
        method='exact' if match else 'unmatched'
        if match is None and len(index[key(t)])==1 and len(source_index[key(t)])==1:
            match=index[key(t)][0];method='prefix_alias'
        if match is not None:
            if match in found and found[match]!=y:conflicts.add(match)
            found[match]=y
        rows.append(dict(source_id=t,task_id=match,method=method,failure=y))
    for t in conflicts:found.pop(t,None)
    return found,rows,conflicts
assert parse_pro({'instance_a':True,'instance_b':False,'instance_c':None})=={'instance_a':0,'instance_b':1}
assert align({'instance_a':0},{'a'})[0]=={'a':0}
assert not align({'instance_a-v1':0},{'a-v2'})[0]
assert not align({'instance_a':0,'a':1},{'a'})[0].get('instance_a')

def modern_report(obj,ids):
    out={}; excluded=set()
    if not isinstance(obj,dict):return out,excluded
    for k in ('no_generation','error','error_ids','errors','incomplete_ids','empty_patch_ids'):
        if isinstance(obj.get(k),list):excluded.update(t for t in obj[k] if isinstance(t,str))
    for k,y in [('resolved_ids',0),('unresolved_ids',1),('resolved',0),('unresolved',1)]:
        if isinstance(obj.get(k),list):
            for t in obj[k]:
                if isinstance(t,str) and t in ids:
                    if t in out and out[t]!=y:excluded.add(t)
                    out[t]=y
    for t,v in obj.items():
        if t not in ids or not isinstance(v,dict):continue
        if any(v.get(k) for k in ('infra_failure','error','error_message','exception')):
            excluded.add(t);continue
        ts=v.get('tests_status',{})
        if type(v.get('resolved')) is bool and v.get('patch_successfully_applied') is True and isinstance(ts,dict) and all(k in ts for k in ('FAIL_TO_PASS','PASS_TO_PASS')):
            out[t]=int(not v['resolved'])
    return {t:y for t,y in out.items() if t not in excluded},excluded

def accept(name,agent,labels,tasks,conflicts,raw_count):
    eligible=len(labels)>=MIN_COVERAGE*len(tasks)
    coverage.append(dict(cohort=name,agent=agent,raw_count=raw_count,matched=len(labels),missing=len(tasks)-len(labels),coverage=len(labels)/len(tasks),conflicts=len(conflicts),resolved=sum(y==0 for y in labels.values()),unresolved=sum(y==1 for y in labels.values()),eligible=eligible))
    pd.DataFrame(coverage).to_csv(OUT/'coverage.csv',index=False)
    print(name,agent,len(labels),'/',len(tasks),'eligible=',eligible,flush=True)
    return [dict(task_id=t,agent=agent,failure=y) for t,y in sorted(labels.items())] if eligible else []

def finish(name,rows,tasks):
    if not rows:note(name,'blocked','No eligible submissions');return
    d=pd.DataFrame(rows).merge(tasks,on='task_id',validate='many_to_one').sort_values(['task_id','agent']).reset_index(drop=True)
    d.to_csv(OUT/f'{name}_eligible_pairs.csv',index=False)
    if d.agent.nunique()<2 or d.repo.nunique()<5 or set(d.failure)!={0,1}:
        note(name,'blocked','Insufficient multi-submission or repository/class coverage');return
    assert not d.duplicated(['task_id','agent']).any()
    cohorts[name]=d
    note(name,'loaded',f'{len(d)} pairs; {d.agent.nunique()} submissions; {d.task_id.nunique()} tasks')


# Recover all nine archived Pro V1 files without another GitHub download.
try:
    tasks,rev=tasks_from_dataset('ScaleAI/SWE-bench_Pro','v1')
    if len(tasks)!=731:raise ValueError(f'Unexpected Pro V1 size {len(tasks)}')
    revisions['pro_v1']=rev; tasks.to_csv(OUT/'pro_v1_tasks.csv',index=False)
    rows=[]; mappings=[]
    for r in audit[audit.cohort=='pro_v1'].itertuples():
        try:
            sources=json.loads(r.sources)
            if len(sources)!=1:raise ValueError('Expected one pinned source per run')
            url,digest,_=sources[0]
            if not re.fullmatch(r'https://raw.githubusercontent.com/scaleapi/SWE-bench_Pro-os/[0-9a-f]{40}/traj/[^/]+/eval_results.json',url):raise ValueError('Unexpected source path')
            if url.split('/')[-2]!=r.agent.split('/')[-1]:raise ValueError('Source/agent mismatch')
            obj=recover_source(url,digest); labels=parse_pro(obj)
            matched,detail,conflicts=align(labels,tasks.task_id)
            mappings.extend(dict(agent=r.agent,**x) for x in detail)
            source_rows.append(dict(cohort='pro_v1',agent=r.agent,url=url,sha256=digest,parsed=len(labels)))
            rows.extend(accept('pro_v1',r.agent,matched,tasks,conflicts,len(labels)))
        except Exception as e:note(r.agent,'blocked',e)
    pd.DataFrame(mappings).to_csv(OUT/'pro_v1_id_mapping.csv',index=False)
    finish('pro_v1',rows,tasks)
except Exception as e:note('pro_v1','blocked',e)


# Recover modern Verified sources from V2 and optionally discover missing reports.
try:
    tasks,rev=tasks_from_dataset('princeton-nlp/SWE-bench_Verified')
    if len(tasks)!=500:raise ValueError('Unexpected Verified dataset size')
    revisions['modern_verified']=rev; ids=set(tasks.task_id); rows=[]
    tasks.to_csv(OUT/'modern_verified_tasks.csv',index=False)
    modern=audit[audit.cohort=='modern_verified']
    commit=None; paths=[]
    if RETRY_MODERN:
        try:commit,paths=tree('SWE-bench/experiments')
        except Exception as e:note('modern_discovery','blocked',e)
    for r in modern.itertuples():
        labels={}; bad=set(); seen=set()
        def consume(url,digest,obj):
            parsed,excluded=modern_report(obj,ids);bad.update(excluded)
            for t,y in parsed.items():
                if t in labels and labels[t]!=y:bad.add(t)
                labels[t]=y
            seen.add(url);source_rows.append(dict(cohort='modern_verified',agent=r.agent,url=url,sha256=digest,parsed=len(parsed)))
        for url,digest,_ in json.loads(r.sources):
            try:consume(url,digest,recover_source(url,digest))
            except Exception as e:note(r.agent,'source_blocked',e)
        if RETRY_MODERN and commit and len(set(labels)-bad)<MIN_COVERAGE*len(ids):
            prefix='evaluation/verified/'+r.agent+'/'
            pp=[p for p in paths if p.startswith(prefix)]
            urls=[raw('SWE-bench/experiments',commit,p) for p in pp if p.rsplit('/',1)[-1] in ('results.json','report.json','results_ids.json','summary.json')]
            for p in pp:
                if p.endswith(('metadata.yaml','metadata.yml')):
                    try:
                        meta=yaml.safe_load(get(raw('SWE-bench/experiments',commit,p)).text) or {}
                        assets=meta.get('assets',{})
                        ar=assets.get('repo') if isinstance(assets,dict) else None
                        if isinstance(ar,str):
                            ar=ar.removeprefix('https://github.com/').removesuffix('.git').strip('/')
                            if re.fullmatch(r'[\w.-]+/[\w.-]+',ar):
                                ac,ap=tree(ar)
                                urls.extend(raw(ar,ac,x) for x in ap if x.rsplit('/',1)[-1] in ('report.json','results.json','summary.json','results_ids.json'))
                    except Exception as e:note(r.agent,'asset_blocked',e)
            urls=[u for u in dict.fromkeys(urls) if u not in seen][:MAX_REPORTS_PER_RUN+10]
            def download(u):
                try:
                    b=get(u).content; h=sha(b); obj=unique_json(b); (OUT/f'source_{h}.json').write_bytes(b);return u,h,obj,None
                except Exception as e:return u,None,None,str(e)
            with ThreadPoolExecutor(max_workers=5) as pool:
                for u,h,obj,err in pool.map(download,urls):
                    if err:note(r.agent,'source_blocked',f'{u}: {err}')
                    else:consume(u,h,obj)
        # Conservative exclusion of contradictory or explicitly ineligible evidence.
        clean={t:y for t,y in labels.items() if t not in bad}
        rows.extend(accept('modern_verified',r.agent,clean,tasks,bad,len(labels)))
    finish('modern_verified',rows,tasks)
except Exception as e:note('modern_verified','blocked',e)
pd.DataFrame(source_rows).to_csv(OUT/'provenance.csv',index=False)
print('Eligible cohorts:',{k:len(v) for k,v in cohorts.items()})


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
    if txt=='semantic': tr.append(('embedding','passthrough',[x for x in EMB_COLS]))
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
            print(name,protocol,arm,flush=True)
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
            print(name,protocol,'nested selection',flush=True)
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
                    assert np.isfinite(pp).all(); preds[arm]=pp; all_metrics.append(dict(cohort=name,protocol=protocol,arm=arm,n=len(d),**metrics(y,pp)))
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


import shutil,datetime
versions={p:im.version(p) for p in ['numpy','pandas','scikit-learn','datasets','sentence-transformers','requests']}
manifest={'seed':SEED,'python':platform.python_version(),'packages':versions,'cohorts':{k:len(v) for k,v in cohorts.items()},'dataset_revisions':revisions,'bootstrap_replicates':N_BOOT,'modern_min_date':MIN_DATE,'min_coverage':MIN_COVERAGE,'utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
(OUT/'manifest.json').write_text(json.dumps(manifest,indent=2))
if not cohorts:note('evaluation','blocked','No eligible modern or external cohort; acquisition diagnostics only')
shutil.make_archive('pro_v1_predictive_evaluation','zip',OUT)
files.download('pro_v1_predictive_evaluation.zip')

