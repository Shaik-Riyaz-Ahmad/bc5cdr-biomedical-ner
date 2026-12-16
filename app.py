"""Local Flask interface. No external API or model downloads at inference time."""
import os
from pathlib import Path
from time import perf_counter
from flask import Flask, render_template, request, jsonify
from ner_core import MODELS, load_local_model, predict_text
app=Flask(__name__)
app.config['MAX_CONTENT_LENGTH']=128*1024
MODEL_ROOT=Path(os.environ.get('MODEL_ROOT',Path(__file__).parent/'models')).resolve()

@app.get('/')
def index():
    available=[k for k in MODELS if (MODEL_ROOT/k/'config.json').exists()]
    return render_template('index.html',models=available)

@app.post('/api/extract')
def extract():
    body=request.get_json(silent=True)
    if not isinstance(body,dict): return jsonify(error='Send a JSON object containing text and model.'),400
    text=body.get('text'); name=body.get('model','pubmedbert')
    if not isinstance(name,str) or name not in MODELS: return jsonify(error='Unknown model.'),400
    if not isinstance(text,str) or not text.strip(): return jsonify(error='Enter a non-empty abstract.'),400
    try:
        model,tokenizer=load_local_model(str(MODEL_ROOT/name))
        t=perf_counter(); result=predict_text(model,tokenizer,text); result['elapsed_ms']=(perf_counter()-t)*1000
        result['model']=name
        return jsonify(result)
    except ValueError as exc: return jsonify(error=str(exc)),400
    except (OSError,FileNotFoundError): return jsonify(error='Model not available. Export the trained checkpoint first.'),503

@app.errorhandler(413)
def too_large(_): return jsonify(error='Request too large.'),413

if __name__=='__main__': app.run(host='127.0.0.1',port=5000,debug=False)
