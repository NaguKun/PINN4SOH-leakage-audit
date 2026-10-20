# PINN4SOH leakage benchmark on Kaggle. BENCH_ARGS is filled in per kernel.
import glob, os, shutil, subprocess, sys, zipfile

BENCH_ARGS = __BENCH_ARGS__
WORK = '/kaggle/working/code'

# locate the uploaded code: an extracted folder or the zip
hits = glob.glob('/kaggle/input/**/main_graybox.py', recursive=True)
if hits:
    shutil.copytree(os.path.dirname(hits[0]), WORK)
else:
    zips = glob.glob('/kaggle/input/**/pinn4soh.bin', recursive=True)  # a zip, renamed so Kaggle does not extract it
    zipfile.ZipFile(zips[0]).extractall('/kaggle/working')
os.chdir(WORK)
print('cpus:', os.cpu_count(), flush=True)
subprocess.run([sys.executable, '-c', 'import torch, pandas, numpy; print(torch.__version__, pandas.__version__, numpy.__version__)'])

# results go where BENCH_ARGS says; pass '--save_folder', '/kaggle/working/results' so that finished
# experiments sit in the kernel output even if the session is cut off at the 12-hour limit
SAVE = BENCH_ARGS[BENCH_ARGS.index('--save_folder') + 1] if '--save_folder' in BENCH_ARGS else 'results/benchmark'
code = subprocess.call([sys.executable, 'run_benchmark.py'] + BENCH_ARGS)
subprocess.call([sys.executable, 'results analysis/benchmark summary.py', SAVE])

# keep only small outputs in /kaggle/working; predictions (*.npy) are kept for battery-level tests
for f in glob.glob(os.path.join(SAVE, '**', 'model.pth'), recursive=True):  # incl. PIKAN group*/model.pth
    os.remove(f)
shutil.make_archive('/kaggle/working/benchmark_results', 'zip', SAVE)
shutil.make_archive('/kaggle/working/benchmark_logs', 'zip', 'benchmark_logs')
os.chdir('/kaggle/working')
shutil.rmtree(WORK)
sys.exit(code)
