"""Small fixtures for the deployment checks. No downloads, GPU or external data."""
import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh, TensorProto as T
import onnxruntime as ort
import pytest

from int8 import Reader, split, checks, paired_measure
from operator_audit import aggregate
from rewrite import convert


def fixture():
    # Two 1x1 kernels with unit and half scale, known accumulators and signed zero points.
    init = {
        'as': np.float32(.5), 'az': np.int8(-17),
        'kw': np.array([1,-2], dtype='i1').reshape(2,1,1,1),
        'ws': np.array([1.,.5], dtype='f4'), 'wz': np.zeros(2,dtype='i1'),
        'b': np.array([1,-2], dtype='i4'), 'bs': np.array([.5,.25], dtype='f4'),
        'bz': np.zeros(2, dtype='i4'), 'os': np.float32(.5), 'oz': np.int8(4)
    }
    nodes = [
        h.make_node('QuantizeLinear', ['x','as','az'], ['xq']),
        h.make_node('DequantizeLinear', ['xq','as','az'], ['a']),
        h.make_node('DequantizeLinear', ['kw','ws','wz'], ['w'], axis=0),
        h.make_node('DequantizeLinear', ['b','bs','bz'], ['bias'], axis=0),
        h.make_node('Conv', ['a','w','bias'], ['out'], name='probe', kernel_shape=[1,1]),
        h.make_node('QuantizeLinear', ['out','os','oz'], ['zq']),
        h.make_node('DequantizeLinear', ['zq','os','oz'], ['y'])]
    g = h.make_graph(nodes,'probe',[h.make_tensor_value_info('x', T.FLOAT, [1,1,2,3])],
                     [h.make_tensor_value_info('y', T.FLOAT, [1,2,2,3])],
                     [nh.from_array(np.asarray(v), k) for k,v in init.items()])
    return h.make_model(g, opset_imports=[h.make_opsetid('',17)], ir_version=9)


def run(model, x):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(model.SerializeToString(), opts, providers=['CPUExecutionProvider'])
    return sess.run(None, {'x':x})[0]


def test_integer_math_and_no_mutation():
    m = fixture()
    before = m.SerializeToString()
    m2 = convert(m, 1)
    assert m.SerializeToString() == before
    assert [n.op_type for n in m2.graph.node] == ['QuantizeLinear','QLinearConv','DequantizeLinear']
    arr = {p.name:nh.to_array(p) for p in m2.graph.initializer}
    assert arr['az'].dtype == np.uint8 and arr['az']==111 and arr['oz']==132
    x = np.array([[-8,-2.5,-.5],[0,.5,6]],dtype='f4')[None,None]
    truth = np.concatenate([x+.5, -x-.5], axis=1)
    np.testing.assert_equal(run(m2,x), truth)
    np.testing.assert_equal(run(m,x), truth)


def test_bad_bias_or_unexpected_layers():
    m = fixture()
    with pytest.raises(ValueError, match='count'):
        convert(m)
    next(v for v in m.graph.initializer if v.name=='bs').CopyFrom(
        nh.from_array(np.array([.5,.26],dtype='f4'), 'bs'))
    with pytest.raises(ValueError, match='bias scale'):
        convert(m,1)


def test_shared_tensor_refused():
    m = fixture()
    m.graph.node.append(h.make_node('Identity',['out'],['copy']))
    with pytest.raises(ValueError, match='exclusive'):
        convert(m,1)


def test_calibration_separation():
    d = dict(group=np.arange(400), fold=np.r_[np.zeros(320),np.ones(80)])
    cal, dev = split(d)
    assert len(cal) == len(set(cal)) == 128 and max(cal)<320
    assert set(cal).isdisjoint(dev)
    np.testing.assert_equal(cal,split(d)[0])
    r = Reader(np.arange(6).reshape(1,2,3))
    x = r.get_next()['gray']
    assert x.dtype==np.float32 and x.shape==(1,1,2,3) and r.get_next() is None
    r.rewind()
    np.testing.assert_equal(r.get_next()['gray'], x)


def test_pairing_and_new_miss_rule():
    order = []

    class Fake:
        def __init__(self, tag):
            self.tag = tag

        def run(self, names, feed):
            order.append(self.tag)
            img = feed['gray']
            i = int(img[0,0,0,0])
            return [np.full_like(img, 1. if i in ([0,2] if self.tag==0 else [1,3]) else -1.)]

    frames = np.tile(np.arange(16,dtype='u1')[:,None,None],(1,384,144))
    masks = (frames<2).astype('u1')
    r = paired_measure([Fake(0),Fake(1)],frames,masks,0.)
    assert order[:30] == [0,1]*15 and order[30:] == [0,1,1,0]*8
    assert r['newly_missed']==r['recovered']==r['removed_false_alarms']==r['new_false_alarms']==1
    assert r['decision_changes']==4 and r['checks']['cost_no_higher']
    assert not r['checks']['no_new_misses'] and not r['qualifies_for_further_study']
    basic = dict(ap=.9, cost=3, p95_ms=10.)
    candidate = dict(ap=.895, cost=3, p95_ms=9.)
    assert all(checks(dict(fp32=basic, int8=candidate, newly_missed=0)).values())


def test_profiler_filters_warmup():
    events = []
    for ts,op in [(0,'Ignore'),(50,'Conv')]:
        events.append(dict(cat='Session',name='model_run',ts=ts,ph='X',dur=40))
        events.append(dict(cat='Node',name='abc_kernel_time',ts=ts+3,ph='X',dur=14,
                           args=dict(op_name=op, provider='CPUExecutionProvider')))
    r = aggregate(events,1,1)
    assert list(r['operators']) == ['Conv'] and r['median_recorded_kernel_ms']==.014
    with pytest.raises(ValueError):
        aggregate(events,0,1)
