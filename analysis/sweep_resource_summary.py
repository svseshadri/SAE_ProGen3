"""Extrapolate frozen screening budget costs from measured architecture smoke runs."""
from pathlib import Path
import json
import pandas as pd

def main():
    root=Path('results/20261209/sprint3');frame=pd.read_csv(root/'architecture_smoke/resource_measurements.csv')
    budget=4194304
    frame['projected_training_seconds']=budget/frame.training_tokens_per_second
    # 16 development proteins measured. Linear count scaling to 39 is an estimate, not a timing measurement.
    overhead=frame.validation_wall_seconds.dropna()
    evaluation_seconds=float(overhead.median())*39/16
    frame['projected_training_plus_evaluation_seconds']=frame.projected_training_seconds+evaluation_seconds
    frame.to_csv(root/'resource_projection.csv',index=False)
    values={'token_budget':budget,'measured_cases':len(frame),'measured_training_tokens_per_second_min':float(frame.training_tokens_per_second.min()),
        'measured_training_tokens_per_second_max':float(frame.training_tokens_per_second.max()),
        'measured_peak_gpu_gib':float(frame.peak_gpu_memory_bytes.max()/1024**3),'measured_checkpoint_max_mib':float(frame.checkpoint_bytes.max()/1024**2),
        'measured_16_sequence_evaluation_seconds_range':[float(overhead.min()),float(overhead.max())],
        'projected_39_sequence_evaluation_seconds':evaluation_seconds,
        'projected_training_seconds_range':[float(frame.projected_training_seconds.min()),float(frame.projected_training_seconds.max())],
        'projected_100_trial_gpu_hours_range':[float(frame.projected_training_plus_evaluation_seconds.min()*100/3600),float(frame.projected_training_plus_evaluation_seconds.max()*100/3600)],
        'projected_100_maximum_selected_checkpoint_gib':float(frame.checkpoint_bytes.max()*100/1024**3),
        'reserved_disk_minimum_gib':40,'limitations':'Short 16-step cases include four checkpoint writes and development evaluation; linear extrapolation can overestimate fixed checkpoint overhead. Does not bound every sparsity/lr combination. Plotting/startup add wall time. No architecture ranking inferred.'}
    (root/'resource_estimate.json').write_text(json.dumps(values,indent=2))
if __name__=='__main__':main()
