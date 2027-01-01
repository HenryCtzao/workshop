"""Report thinning must preserve every observation and decision."""
from copy import deepcopy

import numpy as np
import pytest

from make_report import cases,item,previews


def sample():
    shape=(8,5,8)
    data={'name':[f'id{i}' for i in range(8)],'fold':np.arange(8)%3,
          'x':np.arange(np.prod(shape),dtype=np.uint8).reshape(shape),
          'y':np.zeros(shape,dtype='u1')}
    data['y'][:4,1,1]=1
    rows=cases(data,range(8))
    for i,gap in enumerate([-2,-1,1,2,-2,-1,0,2]):
        rows[i]['models']['a']=item(data['y'][i],gap,0,0,.5,0.)
    return data,rows


def test_thin_preserves_numerics_and_selects_extremes():
    data,rows=sample()
    tiny=previews(deepcopy(rows),data)
    full=previews(rows,data,full=True)
    assert {i for i,r in enumerate(tiny) if r['gray']}=={0,2,5,7}
    assert len(tiny)==len(full)==8
    for x,y in zip(tiny,full,strict=True):
        if not x['gray']:
            y.update(gray=None,truth=None)
            y['models']['a'].pop('mask')
        assert x==y


def test_union_per_method_and_nulls():
    data,rows=sample()
    for i,r in rows.items():
        r['models']['b']=dict(r['models']['a'],score=0 if i%2==0 else -1)
    tiny=previews(rows,data)
    for name in ['a','b']:
        for truth in [True,False]:
            for alarm in [True,False]:
                match=[r for r in tiny if bool(r['area'])==truth and (r['models'][name]['score']>=0)==alarm]
                assert any(r['gray'] for r in match)
    with pytest.raises(ValueError):
        previews({},data)
