"""Measured expanded-data costs and explicit extrapolations for200 terminal attempts."""
from pathlib import Path
import json
import pandas as pd
import numpy as np
from topk_sae.sweeps.large_protocol import quality

ROOT=Path('results/20261210/sprint4')

def main():
    measurements=pd.read_csv(ROOT/'architecture_resources/resource_measurements.csv');rows=[]
    full=json.loads((ROOT/'full_validation_pilot67/metrics.json').read_text());budget=33554432
    dictionary_checks=[json.loads(p.read_text()) for p in (ROOT/'final_dictionary_check').glob('*.json')]
    dictionary_seconds=max(v['final_dictionary_evaluation_seconds'] for v in dictionary_checks)
    for case in (ROOT/'architecture_resources').iterdir():
        path=case/'training_history.csv'
        if not path.exists():continue
        h=pd.read_csv(path);metrics=json.loads((case/'metrics.json').read_text());keep=h.optimizer_step.ge(6)&((h.optimizer_step-1)%4!=0)
        step=float(h.wall_seconds.diff()[keep].median());projected=step*budget/metrics['batch_size']
        rows.append({'case':case.name,'architecture':metrics['architecture'],'batch_size':metrics['batch_size'],
            'measured_steady_step_seconds':step,'measured_steady_training_tokens_per_second':metrics['batch_size']/step,
            'projected_33554432_token_training_seconds':projected,'projected_trial_training_plus_evaluation_seconds':projected+full['validation_wall_seconds']+dictionary_seconds,
            'projection_scope':'largest width32768; short warmed step intervals excluding following quarter-checkpoint/development pauses; includes no assumptions about model quality'})
    frame=pd.DataFrame(rows);frame.to_csv(ROOT/'resource_projections.csv',index=False)
    training=pd.DataFrame([{'case':p.parent.name,**json.loads(p.read_text())} for p in (ROOT/'budget_diagnostics').glob('*/training_metrics.json')]);training.to_csv(ROOT/'measured_full_budget_resources.csv',index=False)
    values={'token_budget':budget,'unique_training_tokens':1381750,'effective_passes':budget/1381750,
      'actual_33554432_token_training_seconds_by_case':dict(zip(training.case,training.training_wall_seconds)),
      'measured_final_snapshot_training_corpus_pass_seconds_range':[min(v['final_dictionary_evaluation_seconds'] for v in dictionary_checks),dictionary_seconds],
      'actual_256_sequence_validation_seconds':full['validation_wall_seconds'],'actual_256_sequence_targets':full['n_valid_residue_tokens'],
      'largest_width_measured_peak_gpu_gib':float(measurements.peak_gpu_memory_bytes.max()/1024**3),
      'largest_checkpoint_mib':float(measurements.checkpoint_bytes.max()/1024**2),
      'maximum_200_selected_checkpoints_gib':float(measurements.checkpoint_bytes.max()*200/1024**3),
      'largest_width_projected_training_seconds_range':[float(frame.projected_33554432_token_training_seconds.min()),float(frame.projected_33554432_token_training_seconds.max())],
      'largest_width_projected_200_training_plus_evaluation_gpu_hours_range':[float(frame.projected_trial_training_plus_evaluation_seconds.min()*200/3600),float(frame.projected_trial_training_plus_evaluation_seconds.max()*200/3600)],
      'representative_measured_budget_projected_200_gpu_hours_range':[float((training.training_wall_seconds.min()+full['validation_wall_seconds']+dictionary_seconds)*200/3600),float((training.training_wall_seconds.max()+full['validation_wall_seconds']+dictionary_seconds)*200/3600)],
      'minimum_free_disk_gib':80,'new_extraction_required':False,
      'limitations':'Architecture-dependent mixed200-trial runtime unknown. Final dictionary pass7–9s measured on twoTopK checkpoints; other architecture final-pass cost not fully bounded. Add startup, checkpoints/plotting, failures and contention. Full-budget timings include intermediate32-development behavioral validation; production validates at end. Largest-width timings extrapolate short warmed intervals, not measured full runs. No extrapolation from old49-minute sweep.'}
    (ROOT/'resource_estimate.json').write_text(json.dumps(values,indent=2))
    pilot_training=json.loads((ROOT/'budget_diagnostics/pilot67/training_metrics.json').read_text());qualified=quality({**full,**pilot_training},budget)
    (ROOT/'full_validation_pilot67/qualification.json').write_text(json.dumps(qualified,indent=2))
    print(json.dumps(values,indent=2))
if __name__=='__main__':main()
