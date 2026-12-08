"""Run remaining declared baseline seeds serially under the original experiment identity.

Scheduling helper only: invoke after the previous coordinator has stopped and
released its run lock. No model, seed, split, optimizer or selection policy changes.
It does not evaluate calibration/test or mark the conditional fine-tune complete.
"""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import traceback


def main():
    import yaml
    from ser.pipeline import Pipeline
    from ser.train import train
    from ser.util import git_commit, read, stamp, write

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/english_colab/core_en.yaml')
    args = parser.parse_args()
    assert git_commit() == 'd432095fb31f90abcdc55f803e528f07c38b7985'
    assert not subprocess.check_output(['git', 'status', '--porcelain'], text=True).strip()
    cfg = yaml.safe_load(Path(args.config).read_text())
    assert cfg['seeds'] == [42, 123, 2026] and cfg['resume'] and cfg['limit'] is None
    pipeline = Pipeline(cfg)  # Verify the original ledger before mutable cache paths are added.
    root = Path(cfg['drive_root'])
    lock = root/'status/active_run.json'
    # Exclusive creation never silently removes a stale or live coordinator lock.
    owned = {'host': socket.gethostname(), 'pid': os.getpid(), 'started': stamp(),
             'source': git_commit(), 'phase': 'declared_baseline_repetitions'}
    with open(lock, 'x') as f:
        json.dump(owned, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    status = root/'status/repeated_baselines_20261208.json'
    state = {'state': 'running', 'started': stamp(), 'training_source': git_commit(),
             'reason': 'Schedule shorter declared repetitions before the long conditional full run; no experiment settings changed',
             'final_test_consulted': False, 'completed': []}
    try:
        assert read(lock) == owned
        write(status, state)
        pipeline.ready_frozen()
        for seed in cfg['seeds']:
            if seed == 42:
                continue
            for kind in ['cnn', 'bilstm', 'wavlm_frozen']:
                print('DECLARED_REPETITION_START', kind, seed, stamp(), flush=True)
                rid = train(cfg, pipeline.df, kind, seed, pipeline.stats, pipeline.index,
                            pipeline.backbone if kind == 'wavlm_frozen' else None)
                marker = read(root/'runs'/rid/'completed.json')
                assert marker['state'] == 'completed' and not marker['smoke']
                state['completed'].append({'run_id': rid, **marker})
                write(status, state)
                print('DECLARED_REPETITION_COMPLETED', rid, marker, flush=True)
        state.update(state='completed', finished=stamp())
        write(status, state)
    except BaseException as exc:
        state.update(state='checkpointed_handoff' if isinstance(exc, TimeoutError) else 'failed',
                     error=str(exc), trace=traceback.format_exc(), finished=stamp())
        write(status, state)
        raise
    finally:
        # Release only the exact lock this process owns.
        if lock.exists() and read(lock) == owned:
            lock.unlink()


if __name__ == '__main__':
    main()
