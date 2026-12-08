import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import ragjudge as r


def main():
    errors=[]; counts={}
    ledger=r.read_rows(r.ROOT/'results/budget_ledger.jsonl')
    reserve={e['attempt_id']:e for e in ledger if e['kind']=='reserve'}
    settled=[e['attempt_id'] for e in ledger if e['kind']=='settle']
    if len(settled)!=len(set(settled)): errors.append('Duplicate ledger settlement')
    total_attempts=0
    for phase in ('pilot','test','demo'):
        folder=r.ROOT/'results'/phase
        plan=r.read_json(folder/'plan.json')
        if plan['protocol_hash']!=r.digest(plan['protocol']): errors.append(f'{phase}: plan hash')
        inputs={x['id']:x for x in plan['protocol']['inputs']}
        responses=[r.read_json(f) for f in (folder/'responses').glob('*.json')]
        expected={(i,m) for i in inputs for m in (('generate',*r.METHODS) if phase=='demo' else r.METHODS)}
        seen={(x['id'],x['approach']) for x in responses}
        stopped=(folder/'early_stop.json').exists()
        if stopped:
            recorded={tuple(x) for x in r.read_json(folder/'early_stop.json')['completed_response_keys']}
            if seen!=recorded or not seen.issubset(expected): errors.append(f'{phase}: stopped result set changed')
        elif phase=='demo' and not responses:
            pass  # Retrieval code tested; live generation explicitly not executed.
        elif seen!=expected: errors.append(f'{phase}: expected {len(expected)} responses, found {len(seen)}')
        counts[phase]={'responses':len(responses),'valid':sum(x['status']=='valid' for x in responses)}
        for result in responses:
            if result['protocol_hash']!=plan['protocol_hash']: errors.append('Response protocol mismatch')
            row=inputs[result['id']]
            if phase!='demo':
                original=json.loads(result['request']['messages'][1]['content'])
                if original!={k:row[k] for k in ('question','evidence','answer')}: errors.append('Input mismatch or extra fields')
            for attempt in result['attempts']:
                total_attempts+=1
                if attempt['attempt_id'] not in reserve: errors.append('Unbudgeted request')
                if 'choices' in attempt.get('raw_response',{}):
                    raw=attempt['raw_response']
                    if raw.get('provider')!='DeepInfra': errors.append('Unexpected provider')
                    if raw.get('model')!=plan['protocol']['config']['model']: errors.append('Unexpected returned model')
            if result['status']=='valid':
                raw=result['attempts'][-1]['raw_response']
                parsed=r.validate_prediction(raw['choices'][0]['message']['content'],result['approach'])
                if parsed!=result['prediction']: errors.append('Prediction does not match raw response')
    output={'verified_utc':r.now(),'phases':counts,'recorded_attempts':total_attempts,'budget_totals':r.Budget(r.ROOT/'results/budget_ledger.jsonl',1.5).totals(),'errors':errors}
    r.save(r.ROOT/'results/verification.json',output)
    print(json.dumps(output,indent=2))
    if errors: raise SystemExit(1)


if __name__=='__main__': main()
