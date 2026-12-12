"""CPU regression checks for credit selection and real training/evaluation entrypoints."""
from collections import Counter
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

from experiment import ROOT,OUT,read,save,sha,train,verify
from recovery_credit import prefixes
import train_recovery
import run as runner

def selection_checks():
    cases={case['case_id']:case for case in train.rows(train.DATA)}
    schedule=read(OUT/'schedule.json')
    phase0_checked=0
    middle_checked=0
    ecg_checked=0
    for item in schedule:
        case=cases[item['case_id']]
        node=train.base.replay(case,item['history'])
        actions=list(train.env.completion_actions(case,node))
        if node.phase==0:
            trace={'actions':actions[:-1]+['A01']}
            expected=item['history']+actions[:-1]
            found=prefixes(train.env,case,item['history'],[trace],1,False)
            assert expected in found
            assert all(train.base.replay(case,p).phase==1 for p in found)
            phase0_checked+=1
        if item['branch']=='omitted_evidence_completion':
            trace={'actions':['C01','C03','A01']}
            expected={tuple(item['history']+actions[:i]) for i in range(len(actions))}
            actual=set()
            for opportunity in range(1,2*len(actions)+1):
                selected=prefixes(train.env,case,item['history'],[trace],opportunity,True)
                assert len(selected)<=4
                actual.update(tuple(p) for p in selected)
            assert expected<=actual
            middle_checked+=1
            ecg_checked+=bool(case['ecg'])
    assert phase0_checked==55 and middle_checked==20 and ecg_checked==2
    return {'phase0_late_failure_cases':phase0_checked,'omission_full_rotation_cases':middle_checked,'ecg_omission_cases':ecg_checked}

class RecordingPolicy(train_recovery.Policy):
    updates=[]
    def __init__(self,model,tokenizer,counts):
        self.ids=list(train.env.CATALOG)
        self.calls=0
        self.input_tokens=0
        self.cache={}
    def score(self,case,node,history):
        labels=[]
        successors=[]
        for action in self.ids:
            if action not in train.env.actions(node):
                labels.append('unavailable')
                successors.append(None)
            else:
                after,meta=train.env.transition(case,node,action)
                labels.append('destroying' if meta['destroying'] else 'preserving')
                successors.append(after)
        self.calls+=1
        return dict(prompt='CPU_STUB',probabilities=[.04]*22,residual=.12,labels=labels,successors=successors)
    def backward_action(self,prompt,action,coefficient,expected_logp):
        assert action in self.ids
    def update_with_credit(self,*args,**kwargs):
        result=super().update_with_credit(*args,**kwargs)
        self.updates.append(result)
        return result

class FakeModel:
    def save_pretrained(self,path,**kwargs):
        path.mkdir(parents=True,exist_ok=True)
        (path/'cpu_test_only.json').write_text('{}')

class FakeOptimizer:
    def __init__(self,model):
        pass
    def step(self):
        return 1.
    def snapshot(self,path,*args):
        path.write_text('CPU_TEST_ONLY')

def entrypoint_checks():
    import torch
    with tempfile.TemporaryDirectory(prefix='viamed_entrypoint_test_') as folder:
        root=Path(folder)
        for name in ('release.json','reference.json','reference_receipt.json','schedule.json','states.json'):
            (root/name).write_bytes((OUT/name).read_bytes())
        model=FakeModel()
        with patch.object(train_recovery,'Policy',RecordingPolicy), \
             patch.object(train.engine,'load',return_value=(model,model,{})), \
             patch.object(train.engine,'UpdateAdam',FakeOptimizer), \
             patch.object(torch.cuda,'max_memory_reserved',return_value=0):
            train_recovery.run(root)
        trained=read(root/'viamed/trained.json')
        trace=[json.loads(line) for line in (root/'viamed/training.jsonl').read_text().splitlines()]
        assert trained['opportunities']==128 and len(trace)==128
        assert [row['opportunities_done'] for row in trace]==list(range(1,129))
        assert Counter(row['branch'] for row in trace)==Counter(item['branch'] for item in read(OUT/'schedule.json'))
        assert all(len(row['pair_states'])<=4 for row in trace)
        original_loader=runner.historical.module
        observed={}
        def evaluation_loader(name,path):
            module=original_loader(name,path)
            if name=='frozen_evaluation':
                def fake_run():
                    release=read(module.OUT/'release.json')
                    manifest=read(module.OUT/'task_manifest.json')
                    assert release['checkpoint']==str(root/'viamed/checkpoint')
                    assert release['manifest_sha256']==sha(module.OUT/'task_manifest.json')
                    assert Counter(item['family'] for item in manifest['tasks'])==Counter(clean=300,simple_recovery=900)
                    assert all(sha(Path(path))==expected for path,expected in release['checkpoint_files'].items())
                    observed['evaluation_tasks']=len(manifest['tasks'])
                module.run=fake_run
            return module
        with patch.object(runner.historical,'module',side_effect=evaluation_loader):
            runner.evaluate(root)
        assert observed['evaluation_tasks']==1200
        # Test the actual summary entrypoint on the existing historical traces.
        summary_root=root/'summary_test'
        summary_root.mkdir()
        save(summary_root/'evaluation_source_release.json',read(OUT/'evaluation_source_release.json'))
        original=root/'historical_attempt'
        original.mkdir()
        (original/'viamed').symlink_to(ROOT/'outputs/viamed_crosscomplaint_action_policy_v1/viamed',target_is_directory=True)
        with patch.object(runner,'OUT',summary_root),redirect_stdout(io.StringIO()):
            runner.summarize(original)
        result=read(summary_root/'comparison.json')['methods']
        assert result['viamed']['clean']['qualified']==253 and result['viamed']['simple_recovery']['qualified']==31
        assert result['boundary']['clean']['qualified']==242 and result['boundary']['simple_recovery']['qualified']==32
        return {'cpu_stub_training_updates':128,'evaluation_manifest_tasks':observed['evaluation_tasks'],
                'historical_summary_recomputed':True,'actual_gpu_forward_backward_tested':False}

if __name__=='__main__':
    verify()
    report={'stage':'PASS','selection':selection_checks(),'entrypoints':entrypoint_checks()}
    save(OUT/'regression_checks.json',report)
    print(json.dumps(report,indent=2))
