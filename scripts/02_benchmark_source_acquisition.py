"""02 external acquisition"""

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

from huggingface_hub import HfApi
from urllib.parse import quote
import yaml
cohorts={}
MIN_COVERAGE=.80
RUN_PRO_V2=True
RUN_PRO_V1=True
MAX_CANDIDATES=30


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

def verdict(v):
    if isinstance(v,str) and v.lower() in ('resolved','unresolved'): return int(v.lower()=='unresolved')
    if isinstance(v,dict):
        if any(v.get(k) for k in ('error','error_message','error_type','exception')): return None
        for k in ('status','verdict'):
            if isinstance(v.get(k),str) and v[k].lower() in ('resolved','unresolved'): return verdict(v[k])
        if type(v.get('resolved')) is bool and (v['resolved'] or (v.get('completed') is True or v.get('patch_successfully_applied') is True)):
            return int(not v['resolved'])
    return None

def parse(obj,ids):
    found={}; bad=set()
    def add(t,y):
        if t not in ids or y is None: return
        if t in found and found[t]!=y: bad.add(t)
        found[t]=y
    def visit(o,depth=0):
        if depth>4:return
        if isinstance(o,dict):
            for k,y in [('resolved_ids',0),('unresolved_ids',1),('resolved',0),('unresolved',1)]:
                if isinstance(o.get(k),list):
                    for t in o[k]:
                        if isinstance(t,str):add(t,y)
            for k in ('error_ids','errors','incomplete_ids','empty_patch_ids'):
                if isinstance(o.get(k),list): bad.update(t for t in o[k] if isinstance(t,str))
            t=o.get('instance_id',o.get('task_id'))
            if isinstance(t,str):add(t,verdict(o))
            for k,v in o.items():
                if k in ids:add(k,verdict(v))
                elif k in ('results','instances','reports','grades','evaluations','data'):visit(v,depth+1)
        elif isinstance(o,list):
            for x in o:visit(x,depth+1)
    visit(obj)
    return {t:y for t,y in found.items() if t not in bad}

# Parser regression tests: missing IDs, errors, conflicts and ungraded false are excluded.
assert parse({'resolved_ids':['a'],'unresolved_ids':['b','c'],'error_ids':['c']},{'a','b','c','d'})=={'a':0,'b':1}
assert parse({'a':{'resolved':False},'b':{'resolved':False,'completed':True},'c':'resolved'},{'a','b','c'})=={'b':1,'c':0}
assert parse({'resolved_ids':['a'],'unresolved_ids':['a']},{'a'})=={}

provenance=[]; candidate_audit=[]
def record(name,agent,tasks,rev,sources):
    ids=set(tasks.task_id); labels={}; conflicts=set(); used=[]
    for url in sources:
        try:
            r=get(url); obj=r.json(); parsed=parse(obj,ids)
            digest=sha(r.content)
            (OUT/f'source_{digest}.json').write_bytes(r.content)
            used.append((url,digest,len(parsed)))
            for t,y in parsed.items():
                if t in labels and labels[t]!=y:conflicts.add(t)
                labels[t]=y
        except Exception as e: note(f'{name}/{agent}/source','blocked',f'{url}: {e}')
    for t in conflicts:labels.pop(t,None)
    eligible=len(labels)>=MIN_COVERAGE*len(ids)
    candidate_audit.append(dict(cohort=name,agent=agent,eligible=eligible,observed=len(labels),missing=len(ids)-len(labels),conflicts=len(conflicts),sources=json.dumps(used)))
    pd.DataFrame(candidate_audit).to_csv(OUT/'candidate_audit.csv',index=False)
    if not eligible:return []
    provenance.append(dict(cohort=name,agent=agent,dataset_revision=rev,sources=json.dumps(used),resolved=sum(y==0 for y in labels.values()),unresolved=sum(y==1 for y in labels.values())))
    return [dict(task_id=t,agent=agent,failure=y) for t,y in sorted(labels.items())]

def finish(name,rows,tasks):
    d=pd.DataFrame(rows)
    if d.empty or d.agent.nunique()<2:raise ValueError('Fewer than two eligible runs')
    d=d.merge(tasks,on='task_id',validate='many_to_one').sort_values(['task_id','agent']).reset_index(drop=True)
    if d.duplicated(['task_id','agent']).any() or set(d.failure.unique())!={0,1} or d.repo.nunique()<5 or d.task_id.nunique()<5:raise ValueError('Invalid cohort')
    cohorts[name]=d
    d.to_csv(OUT/f'{name}_cohort.csv',index=False)
    note(name,'loaded',f'{len(d)} pairs, {d.agent.nunique()} runs, {d.task_id.nunique()} tasks')


def summary_paths(paths):
    return [p for p in paths if p.rsplit('/',1)[-1].lower() in ('results.json','eval_results.json','report.json','summary.json','results_ids.json','resolved_ids.json') and '/logs/' not in p and '/trajs/' not in p]
if RUN_MODERN:
    try:
        tasks,rev=tasks_from_dataset('princeton-nlp/SWE-bench_Verified')
        repo='SWE-bench/experiments'; commit,paths=tree(repo)
        groups={}
        for p in paths:
            parts=p.split('/')
            if len(parts)>=4 and parts[:2]==['evaluation','verified'] and re.match(r'^\d{8}',parts[2]) and parts[2][:8]>=MIN_DATE:groups.setdefault(parts[2],[]).append(p)
        rows=[]; accepted=0
        for agent,pp in sorted(groups.items(),reverse=True)[:MAX_CANDIDATES]:
            urls=[raw(repo,commit,p) for p in summary_paths(pp)]
            for p in pp:
                if p.endswith('metadata.yaml') or p.endswith('metadata.yml'):
                    try:
                        meta=yaml.safe_load(get(raw(repo,commit,p)).text) or {}; assets=meta.get('assets',{})
                        ar=assets.get('repo') if isinstance(assets,dict) else None
                        if isinstance(ar,str):
                            ar=ar.removeprefix('https://github.com/').removesuffix('.git').strip('/')
                            if re.fullmatch(r'[\w.-]+/[\w.-]+',ar):
                                ac,ap=tree(ar); urls.extend(raw(ar,ac,x) for x in summary_paths(ap))
                    except Exception as e:note(agent,'asset_discovery_blocked',e)
            rr=record('modern_verified',agent,tasks,rev,list(dict.fromkeys(urls)))
            if rr:rows.extend(rr); accepted+=1
            if accepted>=MAX_MODERN:break
        finish('modern_verified',rows,tasks)
    except Exception as e:note('modern_verified','blocked',e)


if RUN_PRO_V1 or RUN_PRO_V2:
    try:
        repo='scaleapi/SWE-bench_Pro-os'; commit,paths=tree(repo)
        candidates=[p for p in paths if p.rsplit('/',1)[-1].lower() in ('eval_results.json','results.json','grades.json','per_task_grades.json') and '/tasks/' not in p]
        pd.DataFrame({'path':candidates,'commit':commit}).to_csv(OUT/'pro_discovered_paths.csv',index=False)
        for version,enabled in [('v1',RUN_PRO_V1),('v2',RUN_PRO_V2)]:
            if not enabled:continue
            name='pro_'+version
            try:
                tasks,rev=tasks_from_dataset('ScaleAI/SWE-bench_Pro','v1' if version=='v1' else 'default')
                expected=731 if version=='v1' else 642
                if len(tasks)!=expected:raise ValueError(f'Unexpected version size {len(tasks)}')
                if version=='v1':
                    pp=[p for p in candidates if p.split('/')[0].lower() in ('traj','final_results') and 'v2' not in p.lower()]
                else:
                    pp=[p for p in candidates if p.startswith('v2/') and 'locked' in p.lower()]
                rows=[]; accepted=0
                for p in sorted(pp)[:MAX_CANDIDATES]:
                    agent=p.rsplit('/',1)[0]
                    rr=record(name,agent,tasks,rev,[raw(repo,commit,p)])
                    if rr:rows.extend(rr);accepted+=1
                    if accepted>=MAX_MODERN:break
                finish(name,rows,tasks)
            except Exception as e:note(name,'blocked',e)
    except Exception as e:note('pro_discovery','blocked',e)
pd.DataFrame(provenance).to_csv(OUT/'provenance.csv',index=False)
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
manifest={'seed':SEED,'python':platform.python_version(),'packages':versions,'cohorts':{k:len(v) for k,v in cohorts.items()},'bootstrap_replicates':N_BOOT,'modern_min_date':MIN_DATE,'min_coverage':MIN_COVERAGE,'utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
(OUT/'manifest.json').write_text(json.dumps(manifest,indent=2))
if not cohorts:note('evaluation','blocked','No eligible modern or external cohort; acquisition diagnostics only')
shutil.make_archive('benchmark_source_acquisition','zip',OUT)
files.download('benchmark_source_acquisition.zip')

