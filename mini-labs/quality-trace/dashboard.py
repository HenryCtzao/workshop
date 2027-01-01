"""Render the local dashboard without a server, external resources or user tracking."""
import json
from pathlib import Path


def render(report, path, origin, examples=None):
    template=Path(__file__).with_name('board.html.in').read_text(encoding='utf8')
    if template.count('/*DATA*/null')!=1:
        raise ValueError('Template requires one data marker')
    payload=dict(report=report,origin=origin,examples=examples or {})
    txt=json.dumps(payload,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('<',r'\u003c')
    html=template.replace('/*DATA*/null',txt)
    if path.suffix.lower()!='.html' or path.resolve()==Path(__file__).with_name('board.html.in').resolve():
        raise ValueError('Use a new .html output filename')
    with path.open('x',encoding='utf8') as f:
        f.write(html)
