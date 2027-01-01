"""Create one local HTML with embedded public sample pairs and held-out results."""
import base64
import json
from pathlib import Path
from corners import edges
from images import collect


def build(folder=Path('local')):
    quality = json.loads(Path('results.json').read_text('utf8'))
    sim = json.loads(Path('simulation.json').read_text('utf8'))
    views = json.loads((folder/'geometry.json').read_text('utf8'))
    original = collect(folder/'images')
    for key,v in views.items():
        v['images']=['data:image/jpeg;base64,'+base64.b64encode(b).decode('ascii') for b in original[int(key)]]
        for name,model in v['methods'].items():
            gold=next(x for x in quality['folds'][name] if x['key']==key)
            if any(model[k]!=value for k,value in gold.items()) or len(model['length'])!=93:
                raise ValueError('Stale fold record')
    templ=Path(__file__).with_name('gauge.html.in').read_text('utf8')
    stability=json.loads(Path('stability.json').read_text('utf8'))
    data=dict(views=views,edges=edges().tolist(),quality=quality,sim=sim,stability=stability)
    if templ.count('/*DATA*/null')!=1:
        raise ValueError('Expected one marker')
    packed=json.dumps(data,allow_nan=False,separators=(',',':')).replace('<',r'\u003c')
    (folder/'gauge.html').write_text(templ.replace('/*DATA*/null',packed),encoding='utf8')


if __name__=='__main__':
    build()
