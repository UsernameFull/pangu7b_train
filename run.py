"""Run train, restart validation and benchmarking in separate torchrun groups."""
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from contract import WORLD

PHASES = ('train', 'resume', 'bench')


def launch(output):
    output = output.resolve()
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    if shutil.disk_usage(output).free < 142 << 30:
        raise OSError('Need at least 142 GiB free for snapshots, optimizer shards and reserve')
    env = dict(os.environ, TOKENIZERS_PARALLELISM='false', HF_HUB_OFFLINE='1',
               OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS=os.getenv('OMP_NUM_THREADS', '12'))
    for phase in PHASES:
        print(f'Launching {phase}: {output}', flush=True)
        subprocess.run([sys.executable, '-m', 'torch.distributed.run', '--standalone',
                        '--nnodes=1', f'--nproc-per-node={WORLD}', str(Path(__file__).resolve()),
                        str(output), '--worker-phase', phase], env=env, check=True)
    report = json.loads((output / 'bench.0.json').read_bytes())
    print(json.dumps({k: report[k] for k in ('step_seconds', 'tokens_per_second', 'mfu')}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='New directory for one complete run')
    parser.add_argument('--worker-phase', choices=PHASES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker_phase:
        import train
        train.run({'phase': args.worker_phase, 'job_dir': str(args.output)})
    else:
        launch(args.output)
