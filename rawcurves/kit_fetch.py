'''
Fetch the KIT battery aging dataset (Luh & Blank, Sci Data 2024; RADAR4KIT DOI 10.35097/1947, CC BY 4.0) on Kaggle.

The repository serves the whole dataset as one tar stream (~65 GB; the first member is the 60 GB extended log,
cell_logext.7z, which is not needed). The stream is read sequentially with transparent reconnects (HTTP Range from
the current offset) and only the small members are written: cell overview, configuration, end-of-charge (EOC),
check-up / EIS / pulse data, and the compact aging log (LOG_AGE). Afterwards the 7z member lists are printed.

  python rawcurves/kit_fetch.py --dest /kaggle/working/kit
'''
import argparse
import os
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request

URL = 'https://radar.kit.edu/radar-backend/archives/zYYmSEIWMwoELRCK/versions/1/content'
SKIP = ('cell_logext', 'pool', 'slave')


class Resumable:
    '''File-like view of the HTTP stream that reconnects with a Range header after errors.'''

    def __init__(self, url):
        self.url, self.pos, self.resp, self.t0 = url, 0, None, time.time()

    def _open(self):
        for k in range(30):
            try:
                req = urllib.request.Request(self.url, headers={'Range': f'bytes={self.pos}-'} if self.pos else {})
                self.resp = urllib.request.urlopen(req, timeout=300)
                return
            except (urllib.error.URLError, OSError) as e:
                wait = min(600, 30 * (k + 1))
                print(f'  open failed at {self.pos / 1e9:.2f} GB ({e}); retry in {wait} s', flush=True)
                time.sleep(wait)
        raise RuntimeError('cannot reopen stream')

    def read(self, n=-1):
        for k in range(30):
            if self.resp is None:
                self._open()
            try:
                b = self.resp.read(n)
                self.pos += len(b)
                return b
            except (urllib.error.URLError, OSError) as e:
                print(f'  read failed at {self.pos / 1e9:.2f} GB ({e}); reconnecting', flush=True)
                self.resp = None
        raise RuntimeError('too many read failures')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dest', default='/kaggle/working/kit')  # not --out: the kernel template would zip it again
    args = ap.parse_args()
    os.makedirs(args.dest, exist_ok=True)
    src = Resumable(URL)
    with tarfile.open(fileobj=src, mode='r|') as tar:
        for m in tar:
            rate = src.pos / 1e6 / max(1.0, time.time() - src.t0)
            keep = m.isfile() and not any(s in os.path.basename(m.name).lower() for s in SKIP)
            print(f'{"KEEP" if keep else "skip"} {m.name} {m.size / 1e9:.3f} GB  (at {src.pos / 1e9:.1f} GB, '
                  f'{rate:.0f} MB/s)', flush=True)
            if keep:
                f = tar.extractfile(m)
                with open(os.path.join(args.dest, os.path.basename(m.name)), 'wb') as g:
                    while True:
                        b = f.read(1 << 24)
                        if not b:
                            break
                        g.write(b)
    print(f'stream done: {src.pos / 1e9:.1f} GB in {(time.time() - src.t0) / 60:.0f} min', flush=True)
    subprocess.call([sys.executable, '-m', 'pip', 'install', '-q', 'py7zr'])
    import py7zr
    for f in sorted(os.listdir(args.dest)):
        p = os.path.join(args.dest, f)
        print(f, f'{os.path.getsize(p) / 1e6:.1f} MB')
        if f.endswith('.7z'):
            with py7zr.SevenZipFile(p) as z:
                names = z.getnames()
                print(f'  {len(names)} members, solid={z.archiveinfo().solid}:', names[:8], '...', names[-3:])


if __name__ == '__main__':
    main()
