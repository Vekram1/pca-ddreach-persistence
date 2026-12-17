"""Reproducible selection and full-training-data refits of segmented models."""
from dataclasses import asdict, dataclass
from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
import fcntl
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import platform
import shutil
import tempfile
import time

import numpy as np
import torch
from scipy.io import loadmat, savemat
from surrogate import SegmentNet, quantile_loss


@dataclass(frozen=True)
class FamilySettings:
    epochs: int = 200
    validation_count: int = 4200
    seed: int = 20261102
    batch_size: int = 600
    learning_rate: float = .001
    initial_q: float = .001
    delta: float = .9999
    penalty: float = 1e6


def load_training_family(folder):
    """Return N-by-12 initial states and N-by-100-by-12 future states."""
    folder = Path(folder).resolve()
    manifest = json.loads((folder/'manifest.json').read_text())
    if manifest['status'] != 'complete':
        raise ValueError('Dataset is incomplete')
    count = manifest['training_count']
    x = np.empty((count,12),dtype=np.float64)
    y = np.empty((count,100,12),dtype=np.float64)
    cursor = 0
    files = []
    for record in manifest['chunks']:
        if record['split'] != 'train':
            continue
        filename = (folder/record['file']).resolve()
        if not filename.is_relative_to(folder):
            raise ValueError('Training chunk escapes dataset directory')
        if hashlib.sha256(filename.read_bytes()).hexdigest() != record['file_sha256']:
            raise ValueError(f'Training chunk checksum mismatch: {filename}')
        data = loadmat(filename,simplify_cells=True)['samples']
        n = record['num_trajectories']
        x[cursor:cursor+n] = np.asarray(data['initial_states']).reshape(12,n).T
        y[cursor:cursor+n] = np.asarray(data['states']).reshape(12,101,n)[:,1:,:].transpose(2,1,0)
        cursor += n
        files.append(record['file'])
    if cursor != count or not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError('Invalid training count or nonfinite states')
    return x,y,files


def _digest(filename):
    h = hashlib.sha256()
    with Path(filename).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def _json(filename,value):
    filename = Path(filename)
    temporary = filename.with_suffix(filename.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    os.replace(temporary,filename)


def select_checkpoint_epoch(history):
    """Return the earliest checkpoint under the validation selection policy."""
    return min(history,key=lambda row:(row['validation_normalized_rmse'],row['epoch']))['epoch']


def _stage(x,y,settings,epochs,validation=None):
    """Fit from a reset seed; select only when separate validation is supplied."""
    torch.set_num_threads(1)
    torch.manual_seed(settings.seed)
    x,y = np.ascontiguousarray(x),np.ascontiguousarray(y)
    xm,xs = x.mean(0),x.std(0)
    xs = np.where(xs>1e-10,xs,1.)
    ym,ys = y.mean(0),np.maximum(y.std(0),1e-8)
    net = SegmentNet(xm,xs,ym,ys)
    tx,ty = torch.tensor(x),torch.tensor(y)
    log_alpha = torch.nn.Parameter(torch.tensor(np.log(1/ys)))
    raw_q = torch.nn.Parameter(torch.tensor(np.log(np.expm1(settings.initial_q)),dtype=torch.float64))
    optimizer = torch.optim.Adam([*net.parameters(),log_alpha,raw_q],lr=settings.learning_rate)
    baseline = None
    if validation is not None:
        vx,vy = map(torch.tensor,validation)
        scale = torch.tensor(ys)
        normalized = (vy-torch.tensor(ym))/scale
        baseline = dict(normalized_rmse=normalized.square().mean().sqrt().item(),
            tail_score=torch.quantile(normalized.abs().amax(1),settings.delta).item())
    history = []
    chosen = None
    started = time.perf_counter()
    for epoch in range(epochs+1):
        if epoch:
            for idx in torch.randperm(len(tx)).split(settings.batch_size):
                optimizer.zero_grad()
                loss = quantile_loss(net(tx[idx]),ty[idx],log_alpha.exp(),
                    torch.nn.functional.softplus(raw_q),settings.delta,settings.penalty)
                if not torch.isfinite(loss):
                    raise RuntimeError('Nonfinite training loss')
                loss.backward()
                optimizer.step()
        with torch.no_grad():
            alpha,q = log_alpha.exp(),torch.nn.functional.softplus(raw_q)
            if not torch.isfinite(alpha).all() or not (alpha>0).all() or not torch.isfinite(q):
                raise RuntimeError('Invalid learned quantile/scale parameters')
            n = min(settings.batch_size,len(tx))
            objective = quantile_loss(net(tx[:n]),ty[:n],alpha,q,settings.delta,settings.penalty).item()
            row = dict(epoch=epoch,q=q.item(),alpha=alpha.tolist(),
                width_proxy=(q/alpha).sum().item(),fixed_fit_batch_objective=objective,
                seconds=time.perf_counter()-started)
            if not np.isfinite(objective):
                raise RuntimeError('Nonfinite fitting diagnostic')
            row['fixed_fit_batch_pinball_sum'] = (objective-row['width_proxy'])/settings.penalty
            if validation is not None:
                errors = net(vx)-vy
                score = torch.quantile((errors.abs()/scale).amax(1),settings.delta).item()
                if not np.isfinite(score):
                    raise RuntimeError('Nonfinite validation predictions')
                row.update(validation_score=score,validation_rmse=errors.square().mean(0).sqrt().tolist(),
                    validation_normalized_rmse=(errors/scale).square().mean().sqrt().item())
                if select_checkpoint_epoch([*history,row])==epoch:
                    chosen = dict(epoch=epoch,model=copy.deepcopy(net.state_dict()),
                        alpha=alpha.tolist(),q=q.item())
            elif epoch==epochs:
                # A refit retains the final fixed-duration model without selecting
                # a new checkpoint from fitting or calibration errors.
                chosen = dict(epoch=epoch,model=copy.deepcopy(net.state_dict()),
                    alpha=alpha.tolist(),q=q.item())
            history.append(row)
    net.load_state_dict(chosen['model'])
    with torch.no_grad():
        fitting_rmse = (net(tx)-ty).square().mean(0).sqrt().tolist()
    return net,chosen,history,baseline,fitting_rmse


def _save_stage(folder,net,chosen,history,settings,count,step,stage,check_x):
    folder.mkdir()
    weights = net.physical_weights()
    if not all(np.isfinite(value).all() for value in weights.values()):
        raise RuntimeError('Nonfinite exported weights')
    with torch.no_grad():
        expected = net(torch.tensor(check_x)).numpy()
    actual = np.maximum(check_x@weights['W1'].T+weights['b1'],0)@weights['W2'].T+weights['b2']
    np.testing.assert_allclose(actual,expected,atol=1e-12,rtol=1e-12)
    savemat(folder/'surrogate.mat',dict(**weights,alpha=chosen['alpha'],q=chosen['q'],
        step=step,time_seconds=step*.05,epochs=chosen['epoch'],training_samples=count,
        check_inputs=check_x,check_predictions=expected))
    torch.save(dict(model=chosen['model'],alpha=chosen['alpha'],q=chosen['q'],
        training_samples=count,epochs=chosen['epoch'],step=step,stage=stage,
        settings=asdict(settings)),folder/'checkpoint.pt')
    _json(folder/'history.json',history)
    return float(np.max(np.abs(actual-expected)))


def _train_segment(step,x,targets,out,settings,fit,validation,fingerprint):
    parent = Path(out)/'segments'
    final = parent/f'{step:03d}'
    staging = Path(tempfile.mkdtemp(prefix=f'.{step:03d}.partial.',dir=parent))
    started = time.perf_counter()
    try:
        y = targets[:,step-1,:]
        check_x = x[validation[:256]].copy()
        net,chosen,history,baseline,_ = _stage(x[fit],y[fit],settings,settings.epochs,
            validation=(x[validation],y[validation]))
        selected_epoch = chosen['epoch']
        selection_error = _save_stage(staging/'selection',net,chosen,history,settings,
            len(fit),step,'selection',check_x)
        selected_row = history[selected_epoch]
        selection_seconds = time.perf_counter()-started
        net,refit,refit_history,_,fitting_rmse = _stage(x,y,settings,selected_epoch)
        refit_error = _save_stage(staging/'refit',net,refit,refit_history,settings,len(x),
            step,'full_training_data_refit',check_x)
        result = dict(step=step,time_seconds=step*.05,selected_epoch=selected_epoch,
            selection_fit_samples=len(fit),selection_validation_samples=len(validation),
            selection_metric='validation_normalized_rmse',
            baseline_selection_score=baseline['normalized_rmse'],
            best_selection_score=selected_row['validation_normalized_rmse'],
            baseline_validation_tail_score=baseline['tail_score'],
            selected_validation_tail_score=selected_row['validation_score'],
            minimum_validation_tail_score=min(row['validation_score'] for row in history),
            selection_validation_rmse=selected_row['validation_rmse'],
            refit_samples=len(x),refit_epochs=selected_epoch,refit_fitting_rmse=fitting_rmse,
            selection_export_max_abs_error=selection_error,refit_export_max_abs_error=refit_error,
            selection_seconds=selection_seconds,total_seconds=time.perf_counter()-started,
            calibration_accessed=False)
        _json(staging/'result.json',result)
        files = {str(p.relative_to(staging)):_digest(p) for p in sorted(staging.rglob('*')) if p.is_file()}
        _json(staging/'complete.json',dict(run_fingerprint=fingerprint,files=files))
        os.rename(staging,final)
        return result
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def _verified_segments(out,fingerprint):
    results = {}
    for step in range(1,101):
        folder = Path(out)/'segments'/f'{step:03d}'
        if not folder.exists():
            continue
        if not (folder/'complete.json').is_file():
            raise ValueError(f'Uncommitted segment directory: {folder}')
        marker = json.loads((folder/'complete.json').read_text())
        if marker['run_fingerprint']!=fingerprint:
            raise ValueError(f'Segment configuration mismatch: {folder}')
        for name,digest in marker['files'].items():
            filename = folder/name
            if not filename.is_file() or _digest(filename)!=digest:
                raise ValueError(f'Completed segment checksum mismatch: {filename}')
        result = json.loads((folder/'result.json').read_text())
        if result['step']!=step or result['calibration_accessed']:
            raise ValueError(f'Invalid segment record: {folder}')
        results[step] = result
    return results


_WORKER_DATA = None


def _initialize_worker(x,y,out,settings,fit,validation,fingerprint):
    global _WORKER_DATA
    x.flags.writeable = False
    y.flags.writeable = False
    _WORKER_DATA = x,y,out,settings,fit,validation,fingerprint
    torch.set_num_threads(1)


def _worker(step):
    return _train_segment(step,*_WORKER_DATA)


def run_family(dataset,out,settings,steps=None,workers=1):
    """Resume at committed model boundaries; reject changed settings/artifacts."""
    steps = list(range(1,101)) if steps is None else sorted(set(steps))
    if not steps or any(not isinstance(s,int) or not 1<=s<=100 for s in steps):
        raise ValueError('Steps must be integers between 1 and 100')
    if (workers<1 or settings.epochs<1 or settings.validation_count<1 or settings.batch_size<1
            or settings.learning_rate<=0 or settings.initial_q<=0 or settings.penalty<=0
            or not 0<settings.delta<1):
        raise ValueError('Invalid family training settings')
    dataset,out = Path(dataset),Path(out)
    manifest = json.loads((dataset/'manifest.json').read_text())
    count = manifest['training_count']
    if not settings.validation_count<count or manifest['status']!='complete':
        raise ValueError('Invalid training/validation counts or incomplete dataset')
    root = Path(__file__).resolve().parents[1]
    sources = [Path(__file__),root/'python/surrogate.py',root/'python/train_family.py',
        root/'configs/hover_surrogate_training.json',root/'configs/hover_surrogate_family.json']
    plan = dict(schema_version=2,settings=asdict(settings),expected_segments=100,
        architecture=[12,24,12],hidden_activation='relu',precision='float64',device='cpu',
        selection_rule='earliest minimum validation normalized RMSE including epoch zero; tail quantile remains diagnostic',
        refit_rule='fresh seed reset, normalize on all training data, selected number of full-data epochs',
        dataset_manifest_sha256=_digest(dataset/'manifest.json'),training_samples=count,
        loss_assumption='2024 quantile plus width independently per segment',
        calibration_accessed=False,torch_version=str(torch.__version__),numpy_version=np.__version__,
        python_version=platform.python_version(),source_sha256={p.name:_digest(p) for p in sources})
    fingerprint = hashlib.sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest()
    out.mkdir(parents=True,exist_ok=True)
    with (out/'.run.lock').open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as err:
            raise ValueError('This family run is already active') from err
        config = out/'config.json'
        if config.exists():
            if json.loads(config.read_text())!=plan:
                raise ValueError('Existing run configuration differs; use a new output directory')
            for name,digest in plan['source_sha256'].items():
                if not (out/'source'/name).is_file() or _digest(out/'source'/name)!=digest:
                    raise ValueError('Saved source checksum mismatch')
        else:
            (out/'source').mkdir(exist_ok=True)
            for source in sources:
                shutil.copy2(source,out/'source'/source.name)
            _json(config,plan)
        (out/'segments').mkdir(exist_ok=True)
        completed = _verified_segments(out,fingerprint)
        order = np.random.default_rng(settings.seed).permutation(count)
        validation,fit = order[:settings.validation_count],order[settings.validation_count:]
        splits = out/'split_indices.npz'
        if splits.exists():
            with np.load(splits) as saved:
                if not (np.array_equal(saved['fit'],fit) and np.array_equal(saved['validation'],validation)):
                    raise ValueError('Saved training/validation indices differ')
        else:
            np.savez(splits,fit=fit,validation=validation,refit=np.arange(count))

        def publish():
            entries = []
            for step,result in sorted(completed.items()):
                filename = f'segments/{step:03d}/refit/surrogate.mat'
                entries.append(dict(**result,refit_file=filename,refit_sha256=_digest(out/filename)))
            record = dict(schema_version=1,status='complete' if len(entries)==100 else 'partial',
                run_fingerprint=fingerprint,completed_segments=len(entries),expected_segments=100,
                training_samples=count,calibration_accessed=False,workers_last_run=workers,segments=entries)
            _json(out/'manifest.json',record)
            return record

        publish()
        pending = [step for step in steps if step not in completed]
        if pending:
            print(f'Loading training-only trajectories for {len(pending)} pending models...',flush=True)
            x,y,files = load_training_family(dataset)
            _json(out/'training_files.json',files)
            init = x,y,str(out),settings,fit,validation,fingerprint
            if workers==1:
                jobs = (_train_segment(step,*init) for step in pending)
                for result in jobs:
                    completed[result['step']] = result
                    publish()
                    print(f"Completed {len(completed)}/100: step {result['step']}, epoch {result['selected_epoch']}, normalized RMSE {result['best_selection_score']:.5f}",flush=True)
            else:
                with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn'),
                        initializer=_initialize_worker,initargs=init) as executor:
                    futures = [executor.submit(_worker,step) for step in pending]
                    for future in as_completed(futures):
                        result = future.result()
                        completed[result['step']] = result
                        publish()
                        print(f"Completed {len(completed)}/100: step {result['step']}, epoch {result['selected_epoch']}, normalized RMSE {result['best_selection_score']:.5f}",flush=True)
        return publish()
