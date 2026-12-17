"""Train one segmented surrogate using the explicitly assumed 2024 loss."""
import argparse
import copy
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.io import savemat
from surrogate import SegmentNet, load_training_segment, quantile_loss


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--step',type=int,default=50)
    parser.add_argument('--epochs',type=int,default=200)
    parser.add_argument('--seed',type=int,default=20261102)
    parser.add_argument('--initial-q',type=float,default=0.001)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    folder = root/'data/generated/hover_exp1_v1'
    if args.initial_q<=0:
        raise ValueError('Initial q must be positive')
    out = root/f'output/training/segment_{args.step:03d}_seed_{args.seed}_q{args.initial_q:g}'
    out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    x,y,files = load_training_segment(folder,args.step)
    order = np.random.default_rng(args.seed).permutation(len(x))
    val_idx, fit_idx = order[:4200],order[4200:]
    np.savez(out/'split_indices.npz',fit=fit_idx,validation=val_idx)
    xm, xs = x[fit_idx].mean(0),x[fit_idx].std(0)
    xs = np.where(xs>1e-10,xs,1.)
    ym, ys = y[fit_idx].mean(0),y[fit_idx].std(0)
    ys = np.maximum(ys,1e-8)
    net = SegmentNet(xm,xs,ym,ys)
    tx,ty = torch.tensor(x[fit_idx]),torch.tensor(y[fit_idx])
    vx,vy = torch.tensor(x[val_idx]),torch.tensor(y[val_idx])
    log_alpha = torch.nn.Parameter(torch.tensor(np.log(1/ys)))
    initial_q = args.initial_q
    raw_q = torch.nn.Parameter(torch.tensor(np.log(np.expm1(initial_q)),dtype=torch.float64))
    optimizer = torch.optim.Adam([*net.parameters(),log_alpha,raw_q],lr=1e-3)
    config = dict(step=args.step,time_seconds=args.step*.05,epochs=args.epochs,seed=args.seed,
        architecture=[12,24,12],optimizer='Adam',learning_rate=.001,batch_size=600,
        training_quantile=.9999,penalty=1e6,training_samples=len(fit_idx),validation_samples=len(val_idx),
        calibration_accessed=False,training_files=files,device='cpu',precision='float64',
        loss_assumption='2024 quantile plus width, independently per segment',
        q_parameterization='softplus',alpha_parameterization='exp',initial_q=initial_q,
        selection_metric='validation 0.9999 quantile of max absolute error / fixed fit-set output SD',
        normalization='fit subset only; affine transforms folded into exported weights',
        dataset_manifest_sha256=hashlib.sha256((folder/'manifest.json').read_bytes()).hexdigest(),
        torch_version=str(torch.__version__),numpy_version=np.__version__)
    config['source_sha256'] = {p.name:hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [Path(__file__),root/'python/surrogate.py',root/'configs/hover_surrogate_training.json']}
    (out/'config.json').write_text(json.dumps(config,indent=2))
    history=[]
    best=float('inf')
    best_state=None
    started=time.perf_counter()
    scale=torch.tensor(ys)
    baseline=((vy-torch.tensor(ym)).abs()/scale).amax(1)
    baseline_score=torch.quantile(baseline,.9999).item()
    for epoch in range(args.epochs+1):
        if epoch:
            permutation=torch.randperm(len(tx))
            for idx in permutation.split(600):
                optimizer.zero_grad()
                loss=quantile_loss(net(tx[idx]),ty[idx],log_alpha.exp(),torch.nn.functional.softplus(raw_q))
                if not torch.isfinite(loss):
                    raise RuntimeError('Non-finite loss; inspect optimization conditioning')
                loss.backward()
                optimizer.step()
        with torch.no_grad():
            pred=net(vx)
            errors=pred-vy
            score=torch.quantile((errors.abs()/scale).amax(1),.9999).item()
            alpha=log_alpha.exp()
            q=torch.nn.functional.softplus(raw_q)
            row=dict(epoch=epoch,validation_score=score,
                validation_rmse=torch.sqrt((errors**2).mean(0)).tolist(),
                q=q.item(),alpha=alpha.tolist(),width_proxy=(q/alpha).sum().item(),
                seconds=time.perf_counter()-started)
            diagnostic_loss=quantile_loss(net(tx[:600]),ty[:600],alpha,q).item()
            row['fixed_fit_batch_objective']=diagnostic_loss
            row['fixed_fit_batch_pinball_sum']=(diagnostic_loss-row['width_proxy'])/1e6
            if not np.isfinite(score):
                raise RuntimeError('Non-finite validation predictions')
            history.append(row)
            if score<best:
                best=score
                best_state=copy.deepcopy(net.state_dict())
                best_extra=dict(epoch=epoch,alpha=alpha.numpy().copy(),q=q.item())
        if epoch%20==0:
            print(f'epoch={epoch} validation_score={score:.5f} q={q.item():.5f} width={row["width_proxy"]:.5f}',flush=True)
    net.load_state_dict(best_state)
    weights=net.physical_weights()
    check_x=x[val_idx[:256]]
    with torch.no_grad():
        expected=net(torch.tensor(check_x)).numpy()
    exported=np.maximum(check_x@weights['W1'].T+weights['b1'],0)@weights['W2'].T+weights['b2']
    np.testing.assert_allclose(exported,expected,atol=1e-12,rtol=1e-12)
    savemat(out/'surrogate.mat',dict(**weights,alpha=best_extra['alpha'],q=best_extra['q'],
        step=args.step,time_seconds=args.step*.05,check_inputs=check_x,check_predictions=expected))
    torch.save(dict(model=best_state,alpha=best_extra['alpha'].tolist(),q=best_extra['q'],config=config),out/'checkpoint.pt')
    with torch.no_grad():
        errors=net(vx)-vy
        rmse=torch.sqrt(errors.square().mean(0)).tolist()
    result=dict(status='trained_single_segment',best_epoch=best_extra['epoch'],
        baseline_validation_score=baseline_score,best_validation_score=best,
        initial_validation_score=history[0]['validation_score'],validation_rmse=rmse,
        runtime_seconds=time.perf_counter()-started,calibration_accessed=False,
        export_max_abs_error=float(np.max(np.abs(exported-expected))))
    (out/'history.json').write_text(json.dumps(history,indent=2))
    (out/'result.json').write_text(json.dumps(result,indent=2))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,4))
    ax.plot([r['epoch'] for r in history],[r['validation_score'] for r in history],color='#669966')
    ax.axhline(baseline_score,color='gray',linestyle='--',label='Constant training-mean predictor')
    ax.set(xlabel='Epoch',ylabel='Validation normalized max-error quantile',title=f'Surrogate at {args.step*.05:g} seconds')
    ax.legend(); fig.tight_layout(); fig.savefig(out/'learning_curve.png',dpi=160); plt.close(fig)
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    main()
