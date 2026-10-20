# PC-DVN harness runs on a Kaggle GPU. RUNS is filled in per kernel: a list of argument lists for pcdvn/run.py.
import glob, os, shutil, subprocess, sys, zipfile

RUNS = __RUNS__
WORK = '/kaggle/working/code'

hits = glob.glob('/kaggle/input/**/main_graybox.py', recursive=True)
if hits:
    shutil.copytree(os.path.dirname(hits[0]), WORK)
else:
    zips = glob.glob('/kaggle/input/**/pinn4soh.bin', recursive=True)  # a zip, renamed so Kaggle does not extract it
    zipfile.ZipFile(zips[0]).extractall('/kaggle/working')
os.chdir(WORK)
# BatteryLife curves (output of the pinn4soh-batterylife-extract kernel, attached as a kernel source) -> /kaggle/tmp/bl_curves
bl = glob.glob('/kaggle/input/**/bl_curves.zip', recursive=True)
if bl:
    zipfile.ZipFile(bl[0]).extractall('/kaggle/tmp/bl_curves')
else:
    bl = [d for d in glob.glob('/kaggle/input/**/bl_curves', recursive=True) if os.path.isdir(d)]
    if bl:
        os.makedirs('/kaggle/tmp', exist_ok=True)
        os.symlink(bl[0], '/kaggle/tmp/bl_curves')
subprocess.run([sys.executable, '-c', 'import torch; print("cuda", torch.cuda.is_available(), '
                'torch.cuda.get_device_name(0) if torch.cuda.is_available() else "", torch.__version__)'])
print('cpus:', os.cpu_count(), flush=True)

code = 0
for args in RUNS:
    # an entry may start with a script name (e.g. 'pcdvn/run_partial.py'); otherwise pcdvn/run.py is used
    script, args = (args[0], args[1:]) if args[0].endswith('.py') else ('pcdvn/run.py', args)
    print(script, ' '.join(args), flush=True)
    code |= subprocess.call([sys.executable, script] + args)

for out in sorted({a[a.index('--out') + 1] for a in RUNS if '--out' in a}):
    if os.path.isdir(out):
        shutil.make_archive('/kaggle/working/' + os.path.basename(out), 'zip', out)
os.chdir('/kaggle/working')
shutil.rmtree(WORK)
sys.exit(code)
