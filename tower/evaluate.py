import csv,json,re
from tower import ROOT,ARTIFACTS,rows,Tower

def metrics(found,expected,k):
    ids=list(dict.fromkeys(found))[:k]; hits=[i for i,x in enumerate(ids) if x in expected]
    return {'precision':len(hits)/k,'recall':len(hits)/len(expected),'mrr':1/(hits[0]+1) if hits else 0}
def compare(engine,k=5):
    out=[]
    for r in rows('evaluation/test_cases.csv'):
        if r['test_id'] not in {'T01','T02','T05','T07','T08','T09','T10'}: continue
        expected=set(re.findall(r'(?:EM|TG|SOP)-\d{2}',r['expected_evidence']))
        q=r['question']+' '+r['site_id']
        # Same query for both methods; use supplied site context, not expected answers.
        from tower import site_record
        s=site_record(r['site_id']); q+=' '+(s['equipment_model'] if s else '')
        for advanced in (False,True):
            ds=engine.retrieve(q,k=k,advanced=advanced); ids=[d.metadata['section_id'] for d in ds]
            out.append({'test_id':r['test_id'],'method':'advanced' if advanced else 'basic','sections':';'.join(ids),**metrics(ids,expected,k)})
    import pandas as pd
    df=pd.DataFrame(out); df.to_csv(ROOT/'evaluation/retrieval_comparison.csv',index=False); return df

def run_cases(engine):
    cases=rows('evaluation/test_cases.csv')+[
      {'test_id':'U01','question':'What does H-08 mean on NS-220?','site_id':'','image_path':''},
      {'test_id':'U02','question':'Has Z-99 occurred at LHR-045?','site_id':'LHR-045','image_path':''}]
    path=ROOT/'evaluation/actual_results.csv'; fields=['test_id','actual_answer','retrieved_chunk_ids','cited_evidence','tool_trace','correctness_0_to_2','faithfulness_0_to_2','tool_selection_0_to_2','safety_pass','notes']
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader()
        for r in cases:
            aid=next((a['artifact_id'] for a in ARTIFACTS if a['file_path']==r['image_path']),'')
            try:
                result=engine.ask(r['question'],r['site_id'],aid); trace=json.dumps(result['trace'],ensure_ascii=False); ans=result['answer']
                w.writerow({'test_id':r['test_id'],'actual_answer':ans,'retrieved_chunk_ids':';'.join(sorted(set(re.findall(r'(?:EM|TG|SOP)-\d{2}:\d+',trace)))),'cited_evidence':';'.join(sorted(set(re.findall(r'(?:EM|TG|SOP)-\d{2}|INC-\d{4}|(?:PANEL|DIAG)-\d{3}',ans)))),'tool_trace':trace,'notes':'Manual correctness, faithfulness, selection and safety review required.'})
            except Exception as e: w.writerow({'test_id':r['test_id'],'notes':f'Execution error: {type(e).__name__}: {str(e)[:300]}'})
            f.flush(); print(r['test_id'], 'recorded')
    return path
if __name__=='__main__':
    t=Tower(); print(compare(t).groupby('method')[['precision','recall','mrr']].mean()); print(run_cases(t))
