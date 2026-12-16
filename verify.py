import json, csv, math, struct, hashlib
from pathlib import Path
root=Path(__file__).resolve().parent
for line in (root/'SHA256SUMS').read_text().splitlines():
    digest,path=line.split('  ',1)
    assert hashlib.sha256((root/path).read_bytes()).hexdigest()==digest,path
for name,num in [('model_a',540672),('model_b',921600)]:
    p=root/name
    with (p/'adapter/adapter_model.safetensors').open('rb') as f:
        header=json.loads(f.read(struct.unpack('<Q',f.read(8))[0]))
    assert sum(math.prod(t['shape']) for k,t in header.items() if k!='__metadata__')==num
    rows=list(csv.DictReader((p/'submission.csv').open()))
    assert len(rows)==600 and all(r['id']==f'test_{i:04}' and int(r['answer'])!=-999999 for i,r in enumerate(rows))
    print(name,num,'parameters, 600 predictions')
assert list(csv.DictReader((root/'model_a/results/validation.csv').open()))[-1]['Total']=='295'
scores=list(csv.DictReader((root/'model_b/results/scores.csv').open()))
assert max((r for r in scores if r['stage'].startswith('grpo')),key=lambda r:float(r['overall']))['stage']=='grpo30'
assert next(float(r['overall']) for r in scores if r['stage']=='grpo30')==.99
print('All archive checks passed')
