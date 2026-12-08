from pathlib import Path
from collections import Counter
import hashlib
import json
import subprocess

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data/raw/RAGTruth'
OUT = ROOT / 'data/processed'

def read(name):
    return [json.loads(line) for line in (RAW / 'dataset' / name).read_text(encoding='utf-8').splitlines() if line.strip()]

def write(name, rows):
    (OUT / name).write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sources = {r['source_id']: r for r in read('source_info.jsonl')}
    responses = read('response.jsonl')
    groups = {'development': [], 'test': []}
    excluded = Counter()
    for r in responses:
        s = sources[r['source_id']]
        if s['task_type'] != 'QA':
            continue
        if r['quality'] != 'good':
            excluded[r['quality']] += 1
            continue
        assert r['split'] in ('train', 'test')
        split = 'development' if r['split'] == 'train' else 'test'
        groups[split].append((r, s))
    assert not ({r['source_id'] for r, _ in groups['development']} & {r['source_id'] for r, _ in groups['test']})
    summary = {'excluded_QA': dict(excluded), 'label_rule': 'At least one annotated span => unsupported. Includes implicit_true spans: evidence support, not world truth.', 'revision': subprocess.check_output(['git', '-C', str(RAW), 'rev-parse', 'HEAD'], text=True).strip(), 'sha256': {n: hashlib.sha256((RAW/'dataset'/n).read_bytes()).hexdigest() for n in ('response.jsonl','source_info.jsonl')}}
    for split, pairs in groups.items():
        inputs, labels = [], []
        for r, s in pairs:
            info = s['source_info']
            inputs.append({'id': r['id'], 'source_id': r['source_id'], 'question': info['question'], 'evidence': info['passages'], 'answer': r['response']})
            labels.append({'id': r['id'], 'unsupported': bool(r['labels']), 'spans': r['labels'], 'generator': r['model']})
        assert len({r['id'] for r in inputs}) == len(inputs)
        write(f'{split}_inputs.jsonl', inputs)
        write(f'{split}_labels.jsonl', labels)
        summary[split] = {'responses': len(inputs), 'sources': len({r['source_id'] for r in inputs}), 'unsupported': sum(r['unsupported'] for r in labels)}
    (OUT/'manifest.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))

if __name__ == '__main__':
    main()
