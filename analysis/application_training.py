"""Finish the user-selected Full seed123 run before application evaluation.

This external coordinator uses the recorded training checkout unchanged. It
does not modify model code, hyperparameters, the frozen split, or run identities.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default='/content/drive/MyDrive/GPT_SER_PROJECT')
    parser.add_argument('--source', default='/content/emotion-detection')
    args = parser.parse_args()
    root, source = Path(args.root), Path(args.source)
    os.chdir(source)
    sys.path.insert(0, str(source))
    from ser.util import read, write, stamp, git_commit, load_checkpoint
    ledger = read(root / 'status/execution_state.json')
    assert ledger['source_commit'] == git_commit(), 'Restore the recorded source first'
    assert ledger['stages']['07']['state'] == 'completed', 'Finish seed42 modes first'
    assert not (root / 'status/selection_lock.json').exists(), 'Final selection already locked'
    assert hashlib.sha256((root / 'manifests/english_v1/manifest.csv').read_bytes()).hexdigest() == 'ab00cfda7c98cfe9fa3b43dcf4e879b5606a8b1786aba564cd3644737a3f1bfe'
    lock = root / 'status/active_run.json'
    owner = {'host': socket.gethostname(), 'pid': os.getpid(), 'source': git_commit(),
             'started': stamp(), 'scope': 'user_approved_application_delivery_seed123'}
    with lock.open('x') as handle:
        json.dump(owner, handle)
        handle.flush()
        os.fsync(handle.fileno())
    registry = []
    output = root / 'status/isolated_workers'
    try:
        attempts = read(root / 'status/finetuning_attempts.json')
        feasible = {(a['model'], a['mode']) for a in attempts if a['state'] == 'completed'}
        for model, mode in sorted(feasible):
            if (model, mode) != ('microsoft/wavlm-large', 'wavlm_full'):
                continue
            stem = model.split('/')[-1] + '_' + mode
            config_path = output / (stem + '_full_config.json')
            cfg = read(config_path)
            assert cfg['seeds'] == [42, 123, 2026] and cfg['resume'] is True
            assert cfg['wavlm_microbatch'] == (8 if mode == 'wavlm_partial' else 2)
            for seed in cfg['seeds']:
                if seed != 123:
                    continue
                run_id = mode + '_' + model.split('/')[-1] + '_seed' + str(seed)
                status = output / (stem + '_seed' + str(seed) + '_status.json')
                log = output / (stem + '_seed' + str(seed) + '.log')
                command = [sys.executable, '-u', '-m', 'ser.fine_worker', '--config', str(config_path),
                           '--model-id', model, '--mode', mode, '--seed', str(seed), '--status', str(status)]
                with log.open('a') as handle:
                    handle.write('\nDECLARED_REPETITION_START ' + stamp() + '\n')
                    handle.flush()
                    child = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                             text=True, bufsize=1,
                                             env={**os.environ, 'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True'})
                    write(output / 'active_worker.json', {'pid': child.pid, 'run': run_id,
                          'state': 'running', 'started': stamp()})
                    try:
                        for line in child.stdout:
                            print(line, end='', flush=True)
                            handle.write(line)
                            handle.flush()
                        code = child.wait()
                    except BaseException:
                        child.terminate()
                        try:
                            child.wait(timeout=20)
                        except subprocess.TimeoutExpired:
                            child.kill()
                            child.wait()
                        write(output / 'active_worker.json', {'pid': child.pid, 'run': run_id,
                              'state': 'terminated_by_parent_interrupt', 'finished': stamp()})
                        raise
                result = read(status) if status.exists() else {'state': 'failed', 'error': 'Missing worker status'}
                result.update(run_id=run_id, model=model, mode=mode, seed=seed, returncode=code, log=str(log))
                write(output / 'active_worker.json', {'pid': child.pid, 'run': run_id,
                      'state': 'exited', 'returncode': code, 'finished': stamp()})
                registry.append(result)
                write(root / 'status/application_training_runs.json', registry)
                if code != 0 or result['state'] != 'completed':
                    raise RuntimeError('Preserved repetition needs recovery; see ' + str(log))
                marker = read(root / 'runs' / run_id / 'completed.json')
                load_checkpoint(root / 'runs' / run_id / 'checkpoints/best.pt', marker['identity'])
                print('DECLARED_REPETITION_COMPLETED', run_id, flush=True)
        write(root / 'status/application_training_complete.json', {
            'state': 'completed', 'finished': stamp(), 'feasible_seed42_modes': sorted(feasible),
            'runs': registry, 'final_test_consulted': False, 'scope': 'user_approved_application_delivery', 'omitted_runs': ['wavlm_full_wavlm-large_seed2026', 'wavlm_partial_wavlm-large_seed123', 'wavlm_partial_wavlm-large_seed2026']})
    finally:
        if lock.exists() and read(lock) == owner:
            lock.unlink()


if __name__ == '__main__':
    main()
