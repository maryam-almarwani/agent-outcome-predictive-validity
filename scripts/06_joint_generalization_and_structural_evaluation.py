"""06 joint structural"""

import sys, subprocess, importlib.util
if importlib.util.find_spec('datasets') is None:
    subprocess.check_call([sys.executable,'-m','pip','-q','install','datasets'])
import hashlib, json, zipfile, shutil, platform, re, os, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
SEED=20261116
N_BOOT=1000
RUN_STRUCTURE=True
MIN_SNAPSHOT_COVERAGE=0.80
ROOT=Path('.')
OUT=Path('joint_generalization_and_structural_evaluation'); OUT.mkdir(exist_ok=True)
patterns=['verified_predictive_evaluation*.zip','pro_v1_predictive_evaluation*.zip']
if not all(list(ROOT.glob(p)) for p in patterns):
    raise FileNotFoundError("Required input archives are missing from the working directory.")
paths=[]
for p in patterns:
    matches=sorted(ROOT.glob(p)); assert matches, p
    assert len({hashlib.sha256(x.read_bytes()).hexdigest() for x in matches})==1, 'Conflicting input archive versions'
    paths.append(matches[0])
Z=dict(zip(['historical_verified','pro_v1'],map(zipfile.ZipFile,paths)))
ORACLE=['patch_chars','test_patch_chars','gold_changed_files']
KEY=['task_id','agent']; PROTOCOLS=['task_grouped','repository_grouped','leave_one_repository_out']
cohorts={}; folds={}
for b,z in Z.items():
    d=pd.read_csv(z.open(b+'_cohort.csv'))
    assert len(d)=={'historical_verified':2447,'pro_v1':5580}[b]
    assert not d.duplicated(KEY).any() and d.failure.isin([0,1]).all()
    assert not d[['text','repo','agent']+ORACLE].isna().any().any()
    cohorts[b]=d
    for q in PROTOCOLS:
        f=pd.read_csv(z.open(f'{b}_{q}_oof.csv'))[KEY+['repo','failure','fold']]
        s=d.merge(f,on=KEY+['repo','failure'],validate='one_to_one')
        assert len(s)==len(d)==len(f)
        assert s.groupby('task_id' if q=='task_grouped' else 'repo').fold.nunique().max()==1
        folds[b,q]=s
print({b:len(d) for b,d in cohorts.items()})

def model(arm, structural):
    parts=[]
    if arm!='O': parts.append(('context',OneHotEncoder(handle_unknown='ignore'),['agent','repo']))
    if arm in ['D','D+O','D*','D*+O']:
        parts.append(('text',TfidfVectorizer(ngram_range=(1,2),max_features=20000,min_df=2,sublinear_tf=True),'text'))
    if arm in ['O','OC','D+O','D*+O']: parts.append(('oracle',StandardScaler(),ORACLE))
    if arm in ['D*','D*+O']: parts.append(('structure',StandardScaler(),structural))
    return Pipeline([('features',ColumnTransformer(parts)),('lr',LogisticRegression(solver='liblinear',C=1,max_iter=1400,random_state=SEED))])
def auc(y,p): return roc_auc_score(y,p) if len(np.unique(y))==2 else np.nan
def metrics(s,a):
    y=s.failure; p=s[a]
    return dict(n=len(s),failures=int(y.sum()),auc=auc(y,p),ap=average_precision_score(y,p) if y.nunique()==2 else np.nan,brier=brier_score_loss(y,p))
def evaluate(d,arms,structural,joint=False):
    d=d.reset_index(drop=True).copy()
    for a in arms: d[a]=np.nan
    agents=sorted(d.agent.unique()) if joint else [None]
    audit=[]
    for agent in agents:
        for f in sorted(d.fold.unique()):
            te=(d.fold==f); tr=(d.fold!=f)
            if joint: te &= d.agent.eq(agent); tr &= d.agent.ne(agent)
            if not te.any(): continue
            assert not set(d.loc[tr,'task_id']) & set(d.loc[te,'task_id'])
            if joint: assert not set(d.loc[tr,'agent']) & set(d.loc[te,'agent'])
            assert d.loc[tr,'failure'].nunique()==2
            audit.append(dict(agent=agent,fold=int(f),train_n=int(tr.sum()),test_n=int(te.sum()),train_tasks=d.loc[tr,'task_id'].nunique(),test_tasks=d.loc[te,'task_id'].nunique()))
            for a in arms:
                m=model(a,structural); m.fit(d.loc[tr],d.loc[tr,'failure'])
                assert d.loc[te,a].isna().all()
                d.loc[te,a]=m.predict_proba(d.loc[te])[:,1]
    assert np.isfinite(d[arms]).all().all() and d[arms].apply(lambda s:s.between(0,1).all()).all()
    return d[KEY+['repo','failure','fold']+arms],pd.DataFrame(audit)
def report(s,arms,b,q):
    rows=[]
    for a in arms:
        rows.append(dict(cohort=b,protocol=q,arm=a,scope='pooled',group='all',**metrics(s,a)))
        for col in ['repo','agent']:
            for k,t in s.groupby(col): rows.append(dict(cohort=b,protocol=q,arm=a,scope=col,group=k,**metrics(t,a)))
    return rows
def contrasts(s,pairs,b,q):
    rng=np.random.default_rng(SEED); rows=[]
    y=s.failure.to_numpy()
    for cluster in ['task_id','repo','agent']:
        groups=list(s.groupby(cluster).indices.values())
        # Conditional one-way cluster intervals; not a joint multiway bootstrap.
        draws=[np.concatenate([groups[i] for i in rng.integers(len(groups),size=len(groups))]) for _ in range(N_BOOT)]
        for a,c in pairs:
            x=s[a].to_numpy(); z=s[c].to_numpy()
            vals=[auc(y[ix],x[ix])-auc(y[ix],z[ix]) for ix in draws if np.unique(y[ix]).size==2]
            lo,hi=np.quantile(vals,[.025,.975]) if vals else (np.nan,np.nan)
            rows.append(dict(cohort=b,protocol=q,first=a,second=c,cluster=cluster,clusters=len(groups),valid_replicates=len(vals),delta=auc(y,x)-auc(y,z),ci_low=lo,ci_high=hi))
    return rows

arms=['C','O','D','OC','D+O']; jm=[]; jc=[]; ja=[]; jp=[]
for b in cohorts:
    q='joint_agent_task_held_out'
    s,a=evaluate(folds[b,'task_grouped'],arms,[],joint=True)
    jp.append(s.assign(cohort=b)); ja.append(a.assign(cohort=b))
    jm.extend(report(s,arms,b,q)); jc.extend(contrasts(s,[('O','D'),('OC','D'),('D+O','D')],b,q))
    print(b, pd.DataFrame(jm).query('cohort==@b and scope=="pooled"')[['arm','auc']].to_string(index=False))
for name,df in [('joint_predictions',pd.concat(jp)),('joint_fold_audit',pd.concat(ja)),('joint_metrics',pd.DataFrame(jm)),('joint_contrasts',pd.DataFrame(jc))]: df.to_csv(OUT/(name+'.csv'),index=False)

from datasets import load_dataset
from collections import Counter
from pathlib import PurePosixPath
REV=json.loads(Z['pro_v1'].read('manifest.json'))['dataset_revisions']
SOURCES={'historical_verified':('princeton-nlp/SWE-bench_Verified',None,REV['modern_verified']),'pro_v1':('ScaleAI/SWE-bench_Pro','v1',REV['pro_v1'])}
CACHE=Path('snapshot_git_cache'); CACHE.mkdir(exist_ok=True)
STRUCT=['log_files','log_dirs','log_blob_bytes','log_source_files','log_test_files','log_extensions','mean_depth']
SOURCE_EXT={'.py','.js','.ts','.jsx','.tsx','.java','.go','.rs','.c','.cpp','.h','.hpp','.cs','.rb','.php','.scala','.kt','.swift','.sh','.vue','.svelte'}
env=dict(os.environ,GIT_TERMINAL_PROMPT='0',GIT_CONFIG_NOSYSTEM='1')
def git(args,timeout=180):
    p=subprocess.run(['git']+list(args),capture_output=True,timeout=timeout,env=env)
    if p.returncode: raise RuntimeError(p.stderr.decode(errors='replace')[-500:])
    return p.stdout
def snapshot(repo,commit):
    assert re.fullmatch(r'[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+',repo) and all(x not in ['.','..'] for x in repo.split('/'))
    assert re.fullmatch(r'[0-9a-fA-F]{40}',commit)
    commit=commit.lower(); folder=CACHE/hashlib.sha256(repo.encode()).hexdigest()[:20]
    if not folder.exists(): git(['init','--bare',str(folder)])
    prefix=['--git-dir='+str(folder)]
    try: git(prefix+['cat-file','-e',commit+'^{commit}'])
    except RuntimeError: git(prefix+['fetch','--no-tags','--depth=1','https://github.com/'+repo+'.git',commit],timeout=240)
    assert git(prefix+['rev-parse',commit+'^{commit}']).decode().strip()==commit
    raw=git(prefix+['ls-tree','-r','-l','-z',commit],timeout=120)
    paths=[]; sizes=[]; dirs=set(); exts=set(); src=tests=0
    for row in raw.split(b'\0'):
        if not row: continue
        meta,path=row.split(b'\t',1); mode,kind,oid,size=meta.split()
        if kind!=b'blob' or mode not in [b'100644',b'100755']: continue
        p=PurePosixPath(path.decode('utf-8',errors='surrogateescape')); paths.append(p); sizes.append(int(size))
        dirs.update(str(x) for x in p.parents if str(x)!='.')
        ext=p.suffix.lower(); exts.add(ext)
        src+=ext in SOURCE_EXT
        tests+=any(x.lower() in {'test','tests','spec','specs','__tests__'} for x in p.parts[:-1]) or p.name.lower().startswith('test_') or p.stem.lower().endswith(('_test','.test','.spec'))
    if not paths: raise ValueError('Empty regular-file tree')
    return dict(zip(STRUCT,[np.log1p(len(paths)),np.log1p(len(dirs)),np.log1p(sum(sizes)),np.log1p(src),np.log1p(tests),np.log1p(len(exts)),np.mean([len(p.parts)-1 for p in paths])])) | {'tree_listing_sha256':hashlib.sha256(raw).hexdigest()}
status=[]; features=[]; memo={}
if RUN_STRUCTURE:
    for b,d in cohorts.items():
        name,config,rev=SOURCES[b]
        try:
            ds=load_dataset(name,config,split='test',revision=rev) if config else load_dataset(name,split='test',revision=rev)
            raw=pd.DataFrame(ds.select_columns(['instance_id','repo','problem_statement','base_commit']))
            raw=raw.rename(columns={'instance_id':'task_id','problem_statement':'text'})
            assert not raw.task_id.duplicated().any()
            tasks=d[['task_id','repo','text']].drop_duplicates(); assert not tasks.task_id.duplicated().any()
            tasks=tasks.merge(raw,on=['task_id','repo','text'],how='left',validate='one_to_one')
            assert len(tasks)==d.task_id.nunique()
        except Exception as e:
            status.append(dict(cohort=b,status='dataset_unavailable',error=str(e)))
            pd.DataFrame(status).to_csv(OUT/'snapshot_status.csv',index=False); continue
        for i,r in enumerate(tasks.itertuples(index=False)):
            entry=dict(cohort=b,task_id=r.task_id,repo=r.repo,base_commit=r.base_commit,dataset=name,revision=rev)
            try:
                if not isinstance(r.base_commit,str): raise ValueError('Exact task/base commit unavailable')
                k=(r.repo,r.base_commit)
                if k not in memo: memo[k]=snapshot(*k)
                features.append(entry|memo[k]); status.append(entry|{'status':'ok'})
            except Exception as e: status.append(entry|{'status':'unavailable','error':str(e)})
            if (i+1)%20==0:
                pd.DataFrame(status).to_csv(OUT/'snapshot_status.csv',index=False)
                pd.DataFrame(features).to_csv(OUT/'snapshot_features.csv',index=False)
                print(b,i+1,'/',len(tasks),flush=True)
pd.DataFrame(status).to_csv(OUT/'snapshot_status.csv',index=False)
pd.DataFrame(features).to_csv(OUT/'snapshot_features.csv',index=False)

sm=[]; sc=[]; sa=[]; coverage=[]; sp=[]
if features:
    ff=pd.DataFrame(features)
    for b,d in cohorts.items():
        x=ff[ff.cohort==b][['task_id','repo']+STRUCT]; assert not x.duplicated(['task_id','repo']).any()
        matched=d.merge(x,on=['task_id','repo'],validate='many_to_one')
        rate=matched.task_id.nunique()/d.task_id.nunique()
        coverage.append(dict(cohort=b,tasks=matched.task_id.nunique(),total_tasks=d.task_id.nunique(),observations=len(matched),total_observations=len(d),coverage=rate,eligible=rate>=MIN_SNAPSHOT_COVERAGE))
        if rate<MIN_SNAPSHOT_COVERAGE: continue
        for q in PROTOCOLS:
            s=folds[b,q].merge(x,on=['task_id','repo'],validate='many_to_one')
            assert len(s)==len(matched)
            arms=['D','D+O','OC','D*','D*+O']
            try:
                p,a=evaluate(s,arms,STRUCT)
            except Exception as e:
                coverage.append(dict(cohort=b,protocol=q,error=str(e),eligible=False)); continue
            sp.append(p.assign(cohort=b,protocol=q)); sa.append(a.assign(cohort=b,protocol=q)); sm.extend(report(p,arms,b,q))
            sc.extend(contrasts(p,[('D*','D'),('D+O','D'),('D*+O','D*'),('OC','D*'),('D*+O','D+O')],b,q))
            # Difference of incremental gains, paired on identical clusters.
            rng=np.random.default_rng(SEED); y=p.failure.to_numpy(); arr=p[arms].to_numpy(); ixcol={a:i for i,a in enumerate(arms)}
            def diff(ix):
                return (auc(y[ix],arr[ix,ixcol['D*+O']])-auc(y[ix],arr[ix,ixcol['D*']]))-(auc(y[ix],arr[ix,ixcol['D+O']])-auc(y[ix],arr[ix,ixcol['D']]))
            for cluster in ['task_id','repo','agent']:
                gs=list(p.groupby(cluster).indices.values()); vals=[]
                for _ in range(N_BOOT):
                    ix=np.concatenate([gs[i] for i in rng.integers(len(gs),size=len(gs))]);
                    if np.unique(y[ix]).size==2: vals.append(diff(ix))
                lo,hi=np.quantile(vals,[.025,.975]) if vals else (np.nan,np.nan)
                sc.append(dict(cohort=b,protocol=q,first='increment_D*',second='increment_D',cluster=cluster,clusters=len(gs),valid_replicates=len(vals),delta=diff(np.arange(len(p))),ci_low=lo,ci_high=hi))
for name,df in [('structural_metrics',pd.DataFrame(sm)),('structural_contrasts',pd.DataFrame(sc)),('structural_coverage',pd.DataFrame(coverage)),('structural_predictions',pd.concat(sp) if sp else pd.DataFrame()),('structural_fold_audit',pd.concat(sa) if sa else pd.DataFrame())]: df.to_csv(OUT/(name+'.csv'),index=False)

manifest=dict(seed=SEED,bootstrap_replicates=N_BOOT,python=platform.python_version(),sklearn=sklearn.__version__,pandas=pd.__version__,numpy=np.__version__,inputs={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},dataset_revisions=REV,structure_requested=RUN_STRUCTURE,structure_coverage_gate=MIN_SNAPSHOT_COVERAGE,structural_features=STRUCT,joint_completed=len(jp)==2,structural_completed_protocols=[{'cohort':str(p.cohort.iloc[0]),'protocol':str(p.protocol.iloc[0])} for p in sp],limitations=['Joint evaluation allows shared repositories','Conditional one-way cluster bootstrap; no simultaneous multiway adjustment','Structural comparisons restricted to exact available snapshots','No current-tree substitution','No agent re-execution'])
(OUT/'manifest.json').write_text(json.dumps(manifest,indent=2))
archive=shutil.make_archive('joint_generalization_and_structural_evaluation','zip',OUT)
print(archive,manifest['structural_completed_protocols'])
try:
    from local_io import files
    files.download(archive)
except ImportError: pass
