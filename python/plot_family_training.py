"""Summarize development checkpoint selection for a completed refit family."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--family',type=Path,default=root/'output/training/hover_family_v2')
    args = parser.parse_args()
    family = args.family
    manifest = json.loads((family/'manifest.json').read_text())
    if manifest['status']!='complete' or manifest['completed_segments']!=100:
        raise ValueError('A complete 100-model family is required')
    rows = manifest['segments']
    times = np.array([r['time_seconds'] for r in rows])
    epochs = np.array([r['selected_epoch'] for r in rows])
    scores = np.array([r['best_selection_score'] for r in rows])
    baseline = np.array([r['baseline_selection_score'] for r in rows])
    gain = 100*(1-scores/baseline)
    summary = dict(status='complete_refit_family',model_count=100,
        prediction_times_seconds=[float(times.min()),float(times.max())],
        selection_epoch_min=int(epochs.min()),selection_epoch_median=float(np.median(epochs)),
        selection_epoch_max=int(epochs.max()),zero_epoch_models=int((epochs==0).sum()),
        validation_normalized_rmse_min=float(scores.min()),validation_normalized_rmse_max=float(scores.max()),
        development_rmse_improvement_percent_min=float(gain.min()),
        development_rmse_improvement_percent_median=float(np.median(gain)),
        development_rmse_improvement_percent_max=float(gain.max()),
        models_better_than_constant_on_development_rmse=int((scores<baseline).sum()),
        training_samples_per_refit=manifest['training_samples'],calibration_accessed=False,
        selection_seconds_sum=float(sum(r['selection_seconds'] for r in rows)),
        selection_and_refit_seconds_sum=float(sum(r['total_seconds'] for r in rows)),
        python_export_max_absolute_error=max(r['refit_export_max_abs_error'] for r in rows),
        manifest_sha256=hashlib.sha256((family/'manifest.json').read_bytes()).hexdigest(),
        summary_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (family/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    fig,axes = plt.subplots(1,2,figsize=(11,4))
    axes[0].plot(times,scores,color='#669966',label='Selected development model')
    axes[0].plot(times,baseline,color='#777777',linestyle='--',label='Constant fitting-mean predictor')
    axes[0].set(xlabel='Prediction time (seconds)',ylabel='Validation normalized RMSE')
    axes[0].legend(fontsize=8)
    axes[1].plot(times,epochs,color='#669966',linewidth=1,marker='.',markersize=3)
    axes[1].set(xlabel='Prediction time (seconds)',ylabel='Selected epoch count')
    for ax in axes:
        ax.grid(alpha=.15)
    fig.suptitle('Development checkpoint selection across 100 time steps')
    fig.tight_layout()
    fig.savefig(family/'training_summary.png',dpi=180)
    plt.close(fig)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
