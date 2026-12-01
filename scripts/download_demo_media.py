"""Download openly licensed genuine pig footage for offline demo playback.
Run from project root: python scripts/download_demo_media.py
"""
from pathlib import Path
from urllib.request import Request, urlopen

OUT = Path(__file__).resolve().parents[1] / 'frontend' / 'public' / 'static' / 'media' / 'real-pigs.webm'
URL = 'https://upload.wikimedia.org/wikipedia/commons/transcoded/f/ff/Pigs_eating_AppletonFarms_Massachusetts_2024-10.webm/Pigs_eating_AppletonFarms_Massachusetts_2024-10.webm.360p.vp9.webm'

def download():
    request = Request(URL, headers={'User-Agent': 'PigSense/2.0 (local demonstration; contact operator)'})
    OUT.parent.mkdir(parents=True,exist_ok=True)
    temp = OUT.with_suffix('.part')
    total=0
    try:
        with urlopen(request,timeout=50) as response, temp.open('wb') as target:
            while chunk := response.read(64 * 1024):
                total += len(chunk)
                if total > 25 * 1024 * 1024: raise RuntimeError('Unexpectedly large media download')
                target.write(chunk)
        if total < 10_000: raise RuntimeError('Media response too small')
        temp.replace(OUT)
        print(f'Cached {OUT} ({total/1024/1024:.1f} MB). Restart browser to use offline real footage.')
    finally:
        temp.unlink(missing_ok=True)

if __name__=='__main__': download()
