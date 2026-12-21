"""Check lossless self-contained delivery, without automating a browser."""
from html.parser import HTMLParser
from pathlib import Path
import hashlib
import json
from datetime import datetime, timezone

ROOT=Path(__file__).resolve().parents[1]


class Document(HTMLParser):
    def __init__(self):
        super().__init__();self.ids=[];self.frames=[];self.external=[];self.fragments=[]

    def handle_starttag(self,tag,attrs):
        a=dict(attrs)
        if 'id' in a:self.ids.append(a['id'])
        if tag=='iframe':self.frames.append(a)
        if tag=='script' and 'src' in a:self.external.append(a['src'])
        if tag=='a' and a.get('href','').startswith('#'):self.fragments.append(a['href'][1:])


def main():
    report_bytes=(ROOT/'reports/system_levers/index.html').read_bytes()
    parent_bytes=(ROOT/'viz/optical-matrix-block.html').read_bytes()
    report=report_bytes.decode('utf-8');parent=parent_bytes.decode('utf-8')
    p=Document();p.feed(parent);c=Document();c.feed(report)
    assert len(p.ids)==len(set(p.ids)) and len(c.ids)==len(set(c.ids)), 'duplicate DOM IDs'
    assert len(p.frames)==1 and p.frames[0]['srcdoc']==report, 'report embedding is not lossless'
    assert 'tab-evidence' in p.ids and 'evidence' in p.ids
    assert not p.external and not c.external
    assert all(x in c.ids for x in c.fragments), 'broken report section link'
    assert all(x in p.ids for x in p.fragments), 'broken parent section link'
    v=json.loads((ROOT/'reports/system_levers/validation.json').read_text())
    assert hashlib.sha256((ROOT/'reports/system_levers/widget.js').read_bytes()).hexdigest()==v['source_sha256']['widget']
    manifest=json.loads((ROOT/'reports/system_levers/manifest.json').read_text())
    for name,expected in manifest['source_sha256'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==expected, 'stale data manifest: '+name
    result=dict(parent_bytes=len(parent_bytes),iframe_round_trip_exact=True,duplicate_ids=False,
                external_runtime_scripts=0,physics_tests=v['physics_tests_passed'],
                widget_combinations=v['widget_combinations_checked'],
                parent_sha256=hashlib.sha256(parent_bytes).hexdigest(),
                report_sha256=hashlib.sha256(report_bytes).hexdigest(),
                url='http://192.168.1.83:8766/#evidence',
                validation_boundary='HTML, embedded payload, scientific figures and widget logic checked; native browser/phone rendering not checked.',
                created_utc=datetime.now(timezone.utc).isoformat())
    (ROOT/'reports/system_levers/delivery.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result))


if __name__=='__main__':main()
