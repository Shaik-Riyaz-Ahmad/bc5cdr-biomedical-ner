# Chemical and Disease Extraction from Biomedical Abstracts
University of Roehampton — Deep Learning Applications. Based on Milestone 1: BERT-base-cased vs BioBERT vs PubMedBERT on BC5CDR.

## Milestone 2: train in Google Colab
1. Upload `BC5CDR_Milestone2.ipynb` to https://colab.research.google.com/.
2. Runtime → Change runtime type → GPU. Run all. Authorize Google Drive (default); checkpoints and output tables are saved in `MyDrive/bc5cdr_project`. For a local Colab session set `USE_DRIVE=False` before running the data cell.
3. The full run trains 3 encoders × 3 seeds and one alternate PubMedBERT learning rate (10 total). It requires substantial GPU time and Drive space. Each finished run can be reused; interrupted runs resume at an epoch boundary. Use a new output root if you change data, code or settings. The notebook has no precomputed results. Review actual output before submission.
4. Keep `RUN_FINAL_TEST=False` for Milestone 2; enable only after the final comparison is frozen. Download the notebook with actual cell outputs retained; share the Colab link as Anyone with the link → Viewer. Submit the `.ipynb` and link in Moodle.
5. Download `deployment.zip` from the project output folder once the export cell completes. It contains trained models and CPU parity reference (not included in this source package). Extract the ZIP into this project directory so `models/bert/config.json`, `models/biobert/config.json`, `models/pubmedbert/config.json`, `parity_reference.json`, and `export_config.json` are present. Expect roughly 1.3 GB of weights total. 

## Download the trained models (required)
The trained model weights (about 1.2 GB) are too large for GitHub. They are stored in Google Drive:

**https://drive.google.com/drive/folders/1X4M1bDAaGg5hvRtz3k2wbjpDGOqH-FHk?usp=sharing**

1. Open the link and download the folder. Google Drive gives you one or more `.zip` files. Extract all of them.
2. Put the three model folders inside a `models/` folder in this project, so the layout is exactly:
```
biomedical_ner/
├── app.py
├── models/
│   ├── bert/          config.json, model.safetensors, tokenizer.json, tokenizer_config.json, special_tokens_map.json, vocab.txt
│   ├── biobert/       (same six files)
│   └── pubmedbert/    (same six files)
└── ...
```
3. Check that `models/bert/config.json`, `models/biobert/config.json` and `models/pubmedbert/config.json` exist. If the files ended up one level deeper (for example `models/models/bert/`), move them up.

Optional command-line download (instead of steps 1–2):
```bash
pip install gdown
gdown --folder "https://drive.google.com/drive/folders/1X4M1bDAaGg5hvRtz3k2wbjpDGOqH-FHk" -O models
```
Then check the layout as in step 3.

The app only lists models whose `config.json` it finds. To keep the models somewhere else, set the `MODEL_ROOT` environment variable to that folder. `parity_reference.json` and `export_config.json` are already included in this repository.

## Milestone 3: run the local CPU Flask app
First download the trained models (section above). Use Python 3.11. From this directory, with internet available for one-time package installation:

Windows PowerShell:
```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe app.py
```
macOS/Linux:
```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python app.py
```
Open http://127.0.0.1:5000. Paste text, choose a model, select Extract, then review chemical/disease highlighting, entity confidence and CSV/JSON exports. BERT/PubMedBERT comparison appears when both are exported. After dependencies and exported weights are installed, inference works offline; there are no API calls. Input is limited to 12,000 characters and split into word-aligned windows. CPU latency excludes initial model loading. This is a research prototype, not a clinical decision tool. Confidence is an uncalibrated mean of selected first-subword probabilities.

### Architecture
```
Browser (HTML/JS)
    -> POST /api/extract (Flask, app.py)
    -> predict_text (ner_core.py; fixed surface words, tokenizer, windows)
    -> local fine-tuned BERT-family model (CPU)
    -> BIO decoding + confidence + character offsets
    -> JSON response -> highlighting, table and export
```

### Test evidence (run on your laptop)
Windows: `.venv\Scripts\python.exe check_application.py`  
macOS/Linux: `.venv/bin/python check_application.py`

This generates `evidence/application_tests.json` with three parity inputs per model (all word-level probability vectors compared, rounding to 2 and 3 decimals recorded), three newly authored unseen examples, an invalid empty input check and CPU prediction latency. A parity pass requires 2-decimal agreement and maximum absolute probability error ≤0.0005; cross-machine floating-point rounding can differ, so inspect any failed cases. The new examples are fictional, not intentionally taken from BC5CDR; predictions are not prefilled or asserted to be correct. Capture actual browser input and result screenshots yourself. Record device/CPU and the exact test conditions. Report failures honestly.

### Milestone 3 PDF (3–5 pages; not included)
1. Export: describe weights, tokenizer, config and label mapping, and notebook export code.
2. Design: include the architecture diagram above and module responsibilities.
3. Interface: screenshots of real input and output, confidence and purpose.
4. Testing: use actual parity results, three unseen inputs, invalid input, CPU timing.
5. How to run: exact commands from this README; include your GitHub link.

### Repository and final submission
Push the source, notebook (with outputs) and README to your own repository. Do not commit the dataset, temporary runs, private data or secrets. Model weights exceed GitHub's normal per-file limit; include a reproducible download mechanism (e.g. a permitted GitHub release or accessible model archive) and record exact download/extraction instructions so a clean clone can start after one-time setup, then run offline. Check marker access in a private browser window. This source package does not host weights or create a GitHub repository. Add your actual results to the report and video, cite all sources, and attach the required AI-use declaration. For the final portfolio enable test evaluation once, then report means and sample SD across three seeds.

## Sources and assumptions
- Corpus: Li et al. (2016), *BioCreative V CDR task corpus*, https://doi.org/10.1093/database/baw068; archive mirror https://huggingface.co/datasets/bigbio/bc5cdr. BigBio lists Public Domain Mark 1.0; confirm original corpus and redistribution terms before publishing.
- BERT: Devlin et al. (2019), https://aclanthology.org/N19-1423/; checkpoint https://huggingface.co/bert-base-cased.
- BioBERT: Lee et al. (2020), https://doi.org/10.1093/bioinformatics/btz682; checkpoint https://huggingface.co/dmis-lab/biobert-base-cased-v1.2.
- PubMedBERT: Gu et al. (2021), https://doi.org/10.1145/3458754; checkpoint https://huggingface.co/microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract.
- Implementation uses fixed regex surface words, first-subword supervision, original document spans for exact scoring and seqeval for projected labels. Overlaps/unaligned gold spans are counted; no silent dataset truncation. The supplied hyperparameters and 0.70 review threshold are design defaults, not validated optimal values.
- Code generated with AI assistance; check your university's rules and disclose appropriately. No model training, real corpus run, or application test results are claimed in this package.
