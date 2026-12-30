"""Check the runtime switch and the unsupported-full-mode guard before it is enabled."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

repo = Path(__file__).resolve().parents[1]
binary = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else repo / 'cmake-build-release/H2DB'
script = repo / 'run_benchmark.sh'


def run(*args, fail=False, cwd=repo):
    proc = subprocess.run(args, cwd=cwd, env={**os.environ, 'H2DB_EXECUTABLE': str(binary)},
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=30)
    assert (proc.returncode != 0) == fail, (args, proc.stdout[-600:])
    return proc.stdout


help_text = run(binary, '--help')
assert '--tpcc-full' in help_text and 'Creating Database' not in help_text
cpu = {0: 'SILO', 1: 'ARIA', 2: 'BAMBOO', 3: 'TICTOC', 5: 'NO_WAIT'}
gpu_backends = {7: 'LTPG', 8: 'GACCO', 9: 'EPIC', 10: 'SUB', 11: 'SUBStream', 12: 'THEO'}
backends = [(0, cc) for cc in cpu] + [(1, cc) for cc in gpu_backends]
for gpu, cc in backends:
    result = run(binary, '--benchmark', '0', '--cc', str(cc), '--use-gpu', str(gpu),
                 '--tpcc-full', '1', fail=True)
    assert 'full (NewOrder + Payment)' in result and 'not implemented yet' in result
    assert 'Creating Database' not in result and 'Loading Data' not in result
    assert 'Total Throughput' not in result
for args in ([], ['-1'], ['2'], ['on'], ['1', '--benchmark', '1']):
    assert '--tpcc-full' in run(binary, '--tpcc-full', *args, fail=True)

base = [binary, '--use-gpu', '0', '--cc', '0', '--threads', '1', '--scale-factor', '1', '--duration', '1']
for args in ([], ['--tpcc-full', '0']):
    result = run(*base, '--benchmark', '0', *args)
    assert 'simplified (NewOrder + Payment)' in result and 'Total Throughput' in result
result = run(*base, '--benchmark', '1')
assert 'TPC-C Mode' not in result and 'Total Throughput' in result

with tempfile.TemporaryDirectory() as work:
    dry = run('bash', script, '--tpcc', '--ycsb', '--tpcc-full', '1', '--dry-run', cwd=work)
    commands = [s for s in dry.splitlines() if '[DRY-RUN CMD]' in s]
    assert commands and any('--benchmark 1 ' in c for c in commands)
    assert all(('--tpcc-full 1' in c) == ('--benchmark 0 ' in c) for c in commands)
    assert not (Path(work) / 'results').exists()
    run('bash', script, '--tpcc', '--tpcc-full', '1', fail=True, cwd=work)
    logs = list(Path(work).glob('results/*/TPCC_FULL_*.txt'))
    assert len(logs) == 1 and 'not implemented yet' in logs[0].read_text()
print(f'PASS: modes, {len(backends)} backend guards, argument checks, YCSB, batch forwarding and early stop')
