"""Targeted re-check when the verified training ZIP was removed to free space."""
import hashlib
import io
import urllib.request
import zipfile

from prepare import BASE,ARCHIVES

SIZE=276294756
# Central directory with EOCD, then the span covering all eight matching PPM files.
SPANS=((272562221,3732535,'107b36c5e27b5731515e945c6b4ac8d13b538404d8a6e7c8d7e0a43a7677bb6f'),
       (152024273,84813,'0bd6f17bf04386557be2c63d96c99c285837fa96366df25f6b8f9aa6608df38d'))


class PinnedRanges(io.RawIOBase):
    def __init__(self):
        super().__init__()
        self.offset=0
        self.parts=[]
        for start,n,sha in SPANS:
            end=start+n-1
            req=urllib.request.Request(BASE+ARCHIVES['train'][0],headers={
                'Range':f'bytes={start}-{end}','Accept-Encoding':'identity'})
            with urllib.request.urlopen(req,timeout=120) as src:
                if src.status!=206 or src.headers['Content-Range']!=f'bytes {start}-{end}/{SIZE}':
                    raise IOError('Range unavailable. Use the full pinned training ZIP.')
                b=src.read(n+1)
                if len(b)!=n or hashlib.sha256(b).hexdigest()!=sha:
                    raise IOError('Training archive span changed')
                self.parts.append((start,b))

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.offset

    def seek(self,n,whence=0):
        pos=(0,self.offset,SIZE)[whence]+n
        if pos<0:
            raise OSError('Invalid offset')
        self.offset=pos
        return pos

    def read(self,n=-1):
        i=self.offset
        end=SIZE if n is None or n<0 else min(SIZE,i+n)
        if i>=end:
            return b''
        for start,b in self.parts:
            if start<=i and end<=start+len(b):
                self.offset=end
                return b[i-start:end-start]
        raise OSError('Outside the pinned training spans')


def selected_train():
    return zipfile.ZipFile(PinnedRanges())
