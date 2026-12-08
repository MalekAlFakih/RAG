import json
from pathlib import Path
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
import io
import ragjudge as r


class ExperimentTests(unittest.TestCase):
    def test_confusion_metrics_hand_calculation(self):
        m = r.metrics([True, True, False, False], [True, False, True, False])
        self.assertEqual([m[x] for x in ('tp','tn','fp','fn')], [1,1,1,1])
        self.assertEqual(m['balanced_accuracy'], .5)
        self.assertEqual(m['macro_f1'], .5)
        self.assertEqual(m['mcc'], 0)
        self.assertEqual(m['kappa'], 0)

    def test_undefined_metrics_not_zero(self):
        m = r.metrics([True, False], [False,False])
        self.assertIsNone(m['precision'])
        self.assertEqual(m['balanced_accuracy'], .5)
        self.assertIsNone(r.metrics([],[])['accuracy'])

    def test_strict_booleans_and_claim_aggregation(self):
        with self.assertRaises(ValueError):
            r.validate_prediction('{"unsupported":"false","explanation":"x"}', 'overall')
        with self.assertRaises(ValueError):
            r.validate_prediction('{"unsupported":false,"claims":[{"text":"x","supported":false,"explanation":"y"}]}', 'claim_by_claim')
        self.assertTrue(r.validate_prediction('{"unsupported":true,"claims":[{"text":"x","supported":false,"explanation":"y"}]}', 'claim_by_claim')['unsupported'])

    def test_budget_survives_restart_and_unknown_cost(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'budget.jsonl'
            b = r.Budget(path, .1)
            aid = b.reserve(.08, 'one')
            b.settle(aid, None)
            b = r.Budget(path, .1)
            with self.assertRaises(RuntimeError): b.reserve(.03,'two')
            b.settle(aid, .02)
            self.assertEqual(b.totals(), (.02,0))
            b.reserve(.07,'two')
            with self.assertRaises(ValueError): b.settle(aid,.02)

    def test_no_gold_leakage_and_price_bound(self):
        protocol={'config':r.read_json(r.ROOT/'config.json'),'prompts':{'overall':'Judge'}}
        row={'question':'Q','evidence':'E','answer':'A','unsupported':True,'generator':'secret'}
        p=r.make_payload(row,'overall',protocol)
        self.assertEqual(set(json.loads(p['messages'][1]['content'])),{'question','evidence','answer'})
        self.assertFalse(p['provider']['allow_fallbacks'])
        self.assertGreater(r.reservation(p,protocol['config']),0)

    def test_official_splits_and_label_joins(self):
        source_sets=[]
        for split in ('development','test'):
            inputs=r.read_rows(r.ROOT/f'data/processed/{split}_inputs.jsonl')
            labels=r.read_rows(r.ROOT/f'data/processed/{split}_labels.jsonl')
            self.assertEqual({x['id'] for x in inputs},{x['id'] for x in labels})
            self.assertEqual(len(inputs),len({x['id'] for x in inputs}))
            self.assertTrue(all(x['unsupported']==bool(x['spans']) for x in labels))
            source_sets.append({x['source_id'] for x in inputs})
        self.assertFalse(source_sets[0]&source_sets[1])

    def test_paired_bootstrap_identical_methods_has_zero_difference(self):
        rows=[{'id':str(i),'source_id':str(i//2)} for i in range(8)]
        labels={str(i):{'unsupported':bool(i%2)} for i in range(8)}
        results={(str(i),m):{'prediction':{'unsupported':bool(i%2)}} for i in range(8) for m in r.METHODS}
        ci=r.bootstrap(rows,labels,results,reps=100,seed=12)
        self.assertEqual(ci['difference_claims_minus_overall.balanced_accuracy'],{'low':0.0,'high':0.0,'valid_draws':100})
        self.assertEqual(ci['overall.balanced_accuracy']['low'],1.0)

    def test_resume_uses_saved_response_without_network_or_cost(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d); expected={'protocol_hash':'same','status':'valid'}
            r.save(path/'responses/x_overall.json',expected)
            plan={'protocol':{'config':{}},'protocol_hash':'same'}
            self.assertEqual(r.execute_job({'id':'x'},'overall',plan,'not-used',None,path),expected)
            plan['protocol_hash']='different'
            with self.assertRaises(RuntimeError): r.execute_job({'id':'x'},'overall',plan,'not-used',None,path)

    def test_concurrent_reservations_cannot_overspend(self):
        with tempfile.TemporaryDirectory() as d:
            b=r.Budget(Path(d)/'ledger.jsonl', .1)
            def attempt(i):
                try: b.reserve(.03,str(i)); return True
                except RuntimeError: return False
            with ThreadPoolExecutor(max_workers=8) as pool:
                successes=sum(pool.map(attempt,range(16)))
            self.assertEqual(successes,3)
            self.assertLessEqual(sum(b.totals()),.1)

    def test_invalid_api_output_is_saved_without_retry(self):
        config=r.read_json(r.ROOT/'config.json')
        protocol={'config':config,'phase':'unit_test','prompts':{'overall':'Judge'}}
        plan={'protocol':protocol,'protocol_hash':r.digest(protocol)}
        response={'choices':[{'finish_reason':'stop','message':{'content':'{"unsupported":"false","explanation":"x"}'}}], 'usage':{'cost':.001}}
        with tempfile.TemporaryDirectory() as d:
            path=Path(d); budget=r.Budget(path/'ledger.jsonl',.1)
            with patch('urllib.request.urlopen',return_value=io.BytesIO(json.dumps(response).encode())) as call:
                result=r.execute_job({'id':'unit','source_id':'unit','question':'Q','evidence':'E','answer':'A'},'overall',plan,'unit-key',budget,path)
            self.assertEqual(call.call_count,1)
            self.assertEqual(result['status'],'invalid_output')
            self.assertEqual(budget.totals(),(.001,0))
            self.assertIn('raw_response',result['attempts'][0])


if __name__=='__main__': unittest.main()
