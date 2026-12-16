"""Run on laptop CPU after copying models/ and parity_reference.json from Colab."""
import json, platform
from pathlib import Path
from app import app,MODEL_ROOT

reference=json.loads(Path('parity_reference.json').read_text())
client=app.test_client(); report={'platform':platform.platform(),'processor':platform.processor(),'parity':[],'unseen':[]}
for case in reference:
    res=client.post('/api/extract',json={'text':case['text'],'model':case['model']})
    assert res.status_code==200,res.get_json()
    actual=res.get_json(); expected=case['result']
    assert actual['words']==expected['words'] and actual['labels']==expected['labels']
    errors=[abs(a-b) for p,q in zip(actual['probabilities'],expected['probabilities']) for a,b in zip(p,q)]
    assert len(actual['probabilities'])==len(expected['probabilities'])
    delta=max(errors,default=0)
    equal_2=all(round(a,2)==round(b,2) for p,q in zip(actual['probabilities'],expected['probabilities']) for a,b in zip(p,q))
    equal_3=all(round(a,3)==round(b,3) for p,q in zip(actual['probabilities'],expected['probabilities']) for a,b in zip(p,q))
    report['parity'].append({'model':case['model'],'text':case['text'],'max_abs_probability_error':delta,'rounded_2dp_equal':equal_2,'rounded_3dp_equal':equal_3,'pass':delta<=0.0005 and equal_2})
for text in ['In our hypothetical cohort, naproxen exposure preceded transient gastritis in two participants.',
             'The synthetic case described metformin treatment during an episode of viral pneumonia.',
             'A fictional laboratory report recorded doxorubicin exposure and subsequent cardiomyopathy.']:
    res=client.post('/api/extract',json={'text':text,'model':'pubmedbert'}); assert res.status_code==200,res.get_json()
    result=res.get_json(); report['unseen'].append({'text':text,'entities':result['entities'],'elapsed_ms':result['elapsed_ms']})
res=client.post('/api/extract',json={'text':' ','model':'pubmedbert'}); assert res.status_code==400
report['invalid']={'status':res.status_code,'message':res.get_json()['error']}
report['cpu_prediction_ms']=report['unseen'][-1]['elapsed_ms']
Path('evidence').mkdir(exist_ok=True); Path('evidence/application_tests.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
assert all(row['pass'] for row in report['parity']), 'Parity failed; inspect the recorded differences.'
