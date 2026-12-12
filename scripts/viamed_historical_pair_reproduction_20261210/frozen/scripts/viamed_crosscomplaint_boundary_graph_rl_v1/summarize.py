"""Aggregate the four frozen development evaluations, preserving method budgets."""
import json
from fast import ROOT,OUT,save,sha


def main():
    old=ROOT/'outputs/viamed_crosscomplaint_basic_flow_rl_fast_v1'
    paths={'sft':ROOT/'outputs/viamed_crosscomplaint_basic_flow_rl_v1/sft/evaluation',
           'terminal':old/'terminal/evaluation','boundary':old/'boundary/evaluation',
           'viamed':OUT/'viamed/evaluation'}
    summary={}
    for name,path in paths.items():
        result=json.loads((path/'results.json').read_text())
        assert result['stage']=='COMPLETE' and not result['test_used']
        assert sha(path/'traces.jsonl.gz')==result['trace_sha256']
        summary[name]=dict(result_sha256=sha(path/'results.json'),by_family=result['by_family'],
                           opportunities=0 if name=='sft' else 128)
    save(OUT/'comparison.json',dict(stage='COMPLETE',release_sha256=sha(OUT/'release.json'),
                                  summary=summary,test_used=False,extra_graph_compute_reported=True))


if __name__=='__main__':main()
