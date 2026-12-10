"""Evaluate submitted DEE-MC and a newly trained lambda=0 ensemble with shared MF.

Requires the original AI_DEP_minimal directory (including restored MovieLens
data), NumPy, and PyTorch. Does not train or select checkpoints.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys

import numpy as np
import torch

SOURCE_SHA = 'e680d89162738f538c8b0602a3765619582e13aa13aebc2075b1c28f25b62824'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    project = Path(__file__).resolve().parents[1]
    p.add_argument('--source-root', default=project / 'original/AI_DEP_minimal', type=Path)
    p.add_argument('--baseline-dir', default=project / 'checkpoints/DEE-MC-baseline-lambda0', type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--device', default='auto', help='auto, cpu, or cuda:N')
    a = p.parse_args()
    root = a.source_root.resolve()
    base = a.baseline_dir.resolve()
    if a.output.exists():
        raise FileExistsError(a.output)
    if sha(root / 'GLocal_K_torch.py') != SOURCE_SHA:
        raise ValueError('Original training source hash mismatch')
    sys.path.insert(0, str(root))
    import runtime as rt
    torch.set_num_threads(4)
    device = torch.device(('cuda:0' if torch.cuda.is_available() else 'cpu') if a.device == 'auto' else a.device)
    cfg = rt.read_json(root / 'inference_config.json')
    fc = rt.read_json(root / cfg['original_config'])
    bc = rt.read_json(base / 'config.json')
    if fc['lambda_dee'] != 0.5 or bc['lambda_dee'] != 0.0:
        raise ValueError('Expected fair lambda=0.5 and baseline lambda=0')
    compared = ['dataset', 'frac', 'seed', 'torch_seed', 'num_models',
                'ensemble_basis', 'initial_seeds', 'optimizer', 'lr',
                'dee_threshold', 'map_threshold', 'dee_bandwidth',
                'dee_huber_delta', 'hyperparameters']
    for k in compared:
        if fc[k] != bc[k]:
            raise ValueError(f'Configuration mismatch: {k}: {fc[k]} != {bc[k]}')
    if bc['initial_seeds'] != [0, 1] or bc['ensemble_basis'] != 'last':
        raise ValueError('Expected seeds [0, 1] and fixed last/SWA ensemble')
    # Check fixed released files even if the download command was skipped.
    from download_weights import load_entries, missing_entries
    from download_baseline import load_manifest
    if missing_entries(project, load_entries(project / 'weights.json')):
        raise ValueError('Run scripts/download_weights.py first')
    baseline_manifest = load_manifest(project / 'baseline_weights.json')
    for entry in baseline_manifest['files']:
        relative = Path(entry['member']).relative_to('DEE-MC-baseline-lambda0')
        if sha(base / relative) != entry['sha256']:
            raise ValueError(f'Baseline checkpoint/config hash mismatch: {relative}')
    inputs = rt.load_inputs(cfg)
    tr, tm = [torch.from_numpy(x).to(device) for x in inputs[:2]]
    users, items = inputs[4:6]
    mf, _ = rt.mf_predict(root / cfg['mf_checkpoint'], users, items, cfg, device)
    results, hashes, preds = {}, {}, {}
    for arm in ('lambda0', 'fair'):
        member_predictions = []
        hashes[arm] = {}
        for i in (1, 2):
            path = (base / 'models' / f'model_{i:03d}.pt' if arm == 'lambda0'
                    else root / cfg['glocal_checkpoints'][i - 1])
            ck = torch.load(path, map_location='cpu', weights_only=True)
            expected = bc if arm == 'lambda0' else fc
            assert ck['config'] == expected
            assert ck['model_summary']['initial_seed'] == i - 1
            model = rt.original.GLocalK(len(items), len(users), expected['hyperparameters'])
            for name, tensor in ck['model_state_dict'].items():
                rt.require_finite(tensor, name)
            model.load_state_dict(ck['model_state_dict'], strict=True)
            model.to(device).eval()
            member_predictions.append(rt.glocal_predict(model, tr, tm))
            hashes[arm][path.name] = sha(path)
            del model, ck
        preds[arm] = rt.blend(member_predictions, mf, cfg['blend_weight'])
        met, details = rt.metrics(preds[arm], inputs, cfg['dee_threshold'])
        results[arm] = {'metrics': met, 'dee_groups': details}
        print(arm, json.dumps(met), flush=True)
        if arm == 'lambda0' and (base / 'predictions.npz').exists():
            with np.load(base / 'predictions.npz', allow_pickle=False) as saved:
                # Training used mf_blend=0. Its last/SWA ensemble must match
                # freshly loaded checkpoints before adding the shared MF.
                ensemble = ((member_predictions[0].astype(np.float64)
                             + member_predictions[1].astype(np.float64)) / 2).astype(np.float32)
                max_delta = float(np.max(np.abs(ensemble - saved['raw_prediction'])))
                if max_delta > 2e-5:
                    raise ValueError(f'Checkpoint reload mismatch: {max_delta}')
                results[arm]['reload_vs_training_max_abs_error'] = max_delta
        del member_predictions
    assert all(hashes['lambda0'][name] != hashes['fair'][name] for name in hashes['fair'])
    b, f = results['lambda0']['metrics'], results['fair']['metrics']
    report = {
        'status': 'verified', 'evaluated_utc': datetime.now(timezone.utc).isoformat(),
        'results': results, 'checkpoint_sha256': hashes,
        'shared_mf_sha256': sha(root / cfg['mf_checkpoint']),
        'source_sha256': SOURCE_SHA, 'matched_configuration_fields': compared,
        'formula': 'clip(0.85 * mean(GLocal-K_1, GLocal-K_2) + 0.15 * shared_MF, 1, 5)',
        'split': {'users':len(users), 'movies':len(items),
                  'train_ratings':int(inputs[1].sum()), 'test_ratings':int(inputs[3].sum())},
        'relative_change': {'rmse_percent': 100 * (f['test_rmse']/b['test_rmse'] - 1),
                            'dee_reduction_percent':100 * (1-f['dee']/b['dee']) if b['dee'] else None},
        'environment': {'python':sys.version, 'torch':str(torch.__version__),
                        'numpy':np.__version__, 'platform':platform.platform(),
                        'device':str(device), 'gpu':torch.cuda.get_device_name(device) if device.type=='cuda' else None},
        'interpretation': 'Historical submitted fair weights versus newly trained lambda=0 weights. Same architecture, split, seeds, hyperparameters, SWA schedule and saved MF; different training date/environment may contribute to differences. Fixed final/SWA checkpoints; no test-based model selection in this additional run. Original objective is (1-lambda)*base_loss + lambda*DEE, so lambda also rescales base loss. Not an accredited test certificate.'}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
