"""Download original OpenAI ViT-B/32; verify its published SHA256."""
import argparse
import hashlib
from pathlib import Path
import urllib.request

SHA='40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af'
URL=f'https://openaipublic.azureedge.net/clip/models/{SHA}/ViT-B-32.pt'
def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('destination',type=Path);a=p.parse_args()
    if a.destination.exists():
        assert digest(a.destination)==SHA, 'Existing file hash differs; inspect it without overwriting'
    else:
        a.destination.parent.mkdir(parents=True,exist_ok=True)
        partial=a.destination.with_suffix('.pt.part')
        urllib.request.urlretrieve(URL,partial)
        assert digest(partial)==SHA, 'Download checksum mismatch'
        partial.replace(a.destination)
    print(a.destination, SHA)
