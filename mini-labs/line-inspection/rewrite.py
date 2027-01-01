"""Specialized QDQ to explicit U8S8 QLinearConv conversion for the opset-17 inspector."""
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from hashlib import sha256
import argparse
import json

import numpy as np
import onnx
from onnx import helper, numpy_helper
import onnxruntime as ort

from data import partitions, read_grid
from infer import read_model, session
from int8 import paired_measure
from operator_audit import analyze


def require(condition, message):
    if not condition:
        raise ValueError(message)


def convert(source, expected=15):
    """Return a new checked model. Refuse shared or nonstandard quantizers."""
    model = deepcopy(source)
    onnx.checker.check_model(model)
    require(any(o.domain == '' and o.version == 17 for o in model.opset_import),
            'Requires ONNX opset 17')
    g = model.graph
    init = {i.name: i for i in g.initializer}
    value = {name: numpy_helper.to_array(t) for name, t in init.items()}
    prod = {s: n for n in g.node for s in n.output}
    consumers = defaultdict(list)
    for n in g.node:
        for s in n.input:
            consumers[s].append(n)
    outputs = {x.name for x in g.output}

    def only(name, op):
        require(len(consumers[name]) == 1 and name not in outputs,
                f'Expected exclusive {op} edge at {name}')
        node = consumers[name][0]
        require(node.op_type == op and not node.domain and len(node.output) == 1,
                f'Expected one {op} output')
        return node

    def linear(n, op):
        require(n.op_type == op and not n.domain and len(n.input) == 3 and len(n.output) == 1
                and all(s in init for s in n.input[1:]), 'Expected static linear quantizer')
        scale, zero = (value[s] for s in n.input[1:])
        require(np.isfinite(scale).all() and (scale > 0).all() and scale.dtype == np.float32
                and (scale.shape == zero.shape or (scale.shape == (1,) and zero.shape == ()
                     and zero.dtype == np.int32)), 'Invalid scale or zero point')
        return scale, zero

    rebased, removed, replacements = set(), set(), {}
    for node in g.node:
        if node.op_type != 'Conv':
            continue
        require(not node.domain and len(node.input) == 3 and len(node.output) == 1 and
                all(s in prod for s in node.input), 'Expected biased convolution')
        a, w, b = [prod[s] for s in node.input]
        for name in node.input:
            only(name, 'Conv')
        sa, za = linear(a, 'DequantizeLinear')
        sw, zw = linear(w, 'DequantizeLinear')
        sb, zb = linear(b, 'DequantizeLinear')
        require(a.input[0] in prod, 'Missing activation quantizer')
        qa = prod[a.input[0]]
        linear(qa, 'QuantizeLinear')
        require(qa.input[1:] == a.input[1:] and not qa.attribute and not a.attribute,
                'Activation QDQ parameters do not match')
        only(qa.output[0], 'DequantizeLinear')
        qo = only(node.output[0], 'QuantizeLinear')
        so, zo = linear(qo, 'QuantizeLinear')
        do = only(qo.output[0], 'DequantizeLinear')
        linear(do, 'DequantizeLinear')
        require(do.input[1:] == qo.input[1:] and not qo.attribute and not do.attribute,
                'Output QDQ parameters do not match')
        require(sa.shape == so.shape == () and za.dtype == zo.dtype == np.int8,
                'Expected scalar signed activations')
        for pair in ((qa, a), (qo, do)):
            z = pair[0].input[2]
            require(z not in rebased and len(consumers[z]) == 2 and
                    set(n.output[0] for n in consumers[z]) == set(n.output[0] for n in pair),
                    'Shared zero point')
            rebased.add(z)
        require(w.input[0] in init and b.input[0] in init, 'Need constant kernel and bias')
        kernel, bias = value[w.input[0]], value[b.input[0]]
        require(kernel.ndim == 4 and kernel.dtype == zw.dtype == np.int8 and
                sw.shape == sb.shape == bias.shape == (len(kernel),) and
                bias.dtype == zb.dtype == np.int32 and not zb.any() and not zw.any(),
                'Expected per-channel symmetric kernel and int32 bias')
        for qdq in (w, b):
            require(all(attr.name == 'axis' and attr.i == 0 for attr in qdq.attribute)
                    and (qdq.attribute or len(kernel) == 1), 'Expected channel axis zero')
        require(np.allclose(sb, sa*sw, rtol=1e-6, atol=0.), 'Invalid bias scale')
        args = list(a.input) + list(w.input) + list(qo.input[1:]) + [b.input[0]]
        repl = helper.make_node('QLinearConv', args, list(qo.output), name=node.name+'_u8s8')
        repl.attribute.extend(node.attribute)
        replacements[node.output[0]] = repl
        removed.update(n.output[0] for n in (a, w, b, qo))
    require(len(replacements) == expected and expected > 0, 'Unexpected convolution count')
    nodes = [replacements.get(n.output[0], n) for n in g.node if n.output[0] not in removed]
    del g.node[:]
    g.node.extend(nodes)
    for name in rebased:
        new_zero = np.asarray(int(value[name])+128, dtype=np.uint8)
        init[name].CopyFrom(numpy_helper.from_array(new_zero, name))
    live = {name for n in g.node for name in n.input} | outputs
    kept = [i for i in g.initializer if i.name in live]
    del g.initializer[:]
    g.initializer.extend(kept)
    # The old intermediate value_info describes signed activations. Re-infer all types.
    del g.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    return model


def run(folder, dest, after_pair=None):
    fp = folder/'deploy'/'ksdd2-0-contrast-17.onnx'
    qdq = fp.with_suffix('.int8.onnx')
    u8s8 = fp.with_suffix('.u8s8.onnx')
    ref, cfg = read_model(fp)
    onnx.save(convert(onnx.load(str(qdq))), str(u8s8))
    candidate = session(u8s8)
    d = read_grid(folder, 'ksdd2')
    valid = partitions(d, 'ksdd2')[1]
    frames, masks = d['x'][valid], d['y'][valid]
    del d
    print(f'Checked graph. Comparing {len(frames)} validation pairs.', flush=True)
    result = paired_measure([ref, candidate], frames, masks, cfg['cutoff'], after_pair)
    result.update(model=fp.stem, split='validation', graph='Explicit U8S8 QLinearConv',
                  training_hash=cfg['config_hash'], batch=1, threads=1, warmup_per_session=15,
                  provider='CPUExecutionProvider', onnxruntime=ort.__version__,
                  source_qdq_sha256=sha256(qdq.read_bytes()).hexdigest(),
                  timing='Alternating order by frame. Only session.run timed, concurrent load possible.')
    for method, fn in (('fp32', fp), ('int8', u8s8)):
        result[method]['bytes'] = fn.stat().st_size
        result[method]['sha256'] = sha256(fn.read_bytes()).hexdigest()
    result['profile'] = analyze(u8s8, frames[:25])
    result['profile'].update(warmup=5, frames=20, notes='First 25 validation frames. Includes profiler overhead.')
    dest.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n', encoding='utf8')
    print(result['checks'], result['profile']['operators'].get('QLinearConv'))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    p.add_argument('--output', type=Path, default=Path('rewrite-results.json'))
    args = p.parse_args()
    run(args.folder, args.output)
