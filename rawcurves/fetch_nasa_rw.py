'''
Download the NASA Randomized Battery Usage data set (PHM data repository, about 1.1 GB) and unpack all nested
archives, inside a Kaggle kernel with internet; then run the extraction.
  python rawcurves/fetch_nasa_rw.py --tmp /kaggle/tmp/nasa_rw --out data/nasa_rw
'''
import argparse
import glob
import os
import subprocess
import sys
import urllib.request
import zipfile

URL = 'https://phm-datasets.s3.amazonaws.com/NASA/11.+Randomized+Battery+Usage+Data+Set.zip'


def unzip_all(path, out):
    with zipfile.ZipFile(path) as z:
        z.extractall(out)
    for inner in glob.glob(os.path.join(out, '**', '*.zip'), recursive=True):
        sub = inner[:-4]
        if not os.path.isdir(sub):
            unzip_all(inner, sub)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tmp', default='/kaggle/tmp/nasa_rw')
    ap.add_argument('--out', default='data/nasa_rw')
    a = ap.parse_args()
    os.makedirs(a.tmp, exist_ok=True)
    dst = os.path.join(a.tmp, 'rw.zip')
    if not os.path.exists(dst):
        urllib.request.urlretrieve(URL, dst)
    unzip_all(dst, os.path.join(a.tmp, 'x'))
    os.remove(dst)
    sys.exit(subprocess.call([sys.executable, os.path.join(os.path.dirname(__file__), 'extract_nasa_rw.py'),
                              os.path.join(a.tmp, 'x'), a.out]))


if __name__ == '__main__':
    main()
