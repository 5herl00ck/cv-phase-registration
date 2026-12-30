"""Fetch only the two immutable test inputs, validating their SHA-256 digests."""
import shutil
import urllib.request
from benchmark import ROOT, SIDE_HASH
from dataset import HASHES, checksum


def fetch():
    root = ROOT/'data'
    root.mkdir(exist_ok=True)
    for name, repo, commit, count, digest in [
        ('test', 'levircd', '0e2b4b4f7fd844f33ae7924ce81f3da4ae6d2e3e', 1, HASHES['test']),
        ('side', 's2looking', '9b28e79ed7629248ec164883e77365e1f30e517b', 5, SIDE_HASH)
    ]:
        dest = root/(name+'.parquet')
        url = (f'https://huggingface.co/datasets/EVER-Z/torchange_{repo}/resolve/'
               f'{commit}/data/test-00000-of-{count:05d}.parquet')
        if not dest.exists():
            temp = dest.with_suffix('.partial')
            with urllib.request.urlopen(url,timeout=120) as src, temp.open('wb') as out:
                shutil.copyfileobj(src,out)
            if checksum(temp)!=digest:
                raise ValueError(f'Unexpected checksum for {name}')
            temp.replace(dest)
        if checksum(dest)!=digest:
            raise ValueError(f'Unexpected local input {dest}')
        print(name,digest)


if __name__=='__main__':
    fetch()
