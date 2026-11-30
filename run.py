"""Execute a selected research workflow in an isolated working directory."""
import argparse, pathlib, shutil, subprocess, sys
ROOT=pathlib.Path(__file__).resolve().parent
STAGES={1:'01_verified_predictive_evaluation',2:'02_benchmark_source_acquisition',3:'03_pro_v1_predictive_evaluation',4:'04_context_matched_evaluation',5:'05_robustness_and_agent_generalization',6:'06_joint_generalization_and_structural_evaluation'}
INPUTS={1:['verified_outcome_audit.zip'],2:[],3:['benchmark_source_acquisition.zip'],4:['verified_predictive_evaluation.zip','pro_v1_predictive_evaluation.zip'],5:['verified_predictive_evaluation.zip','pro_v1_predictive_evaluation.zip','context_matched_evaluation.zip'],6:['verified_predictive_evaluation.zip','pro_v1_predictive_evaluation.zip']}
p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',type=int,choices=STAGES);args=p.parse_args()
work=ROOT/'work'/STAGES[args.stage];work.mkdir(parents=True,exist_ok=True)
for name in INPUTS[args.stage]:
    source=ROOT/'inputs'/name
    if not source.is_file(): raise FileNotFoundError(source)
    shutil.copy2(source,work/name)
subprocess.run([sys.executable,str(ROOT/'scripts'/(STAGES[args.stage]+'.py'))],cwd=work,check=True)
