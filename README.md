# Malaysian English-Malay Code-Switch Detector

Malaysian social-media writing often moves fluidly between English and Malay
within the same sentence. This project detects that behaviour as a three-way
classification task: English-only (`EN`), Malay-only (`MS`), or code-switched
English-Malay (`CS`). It refactors an NLP coursework notebook into a reproducible
pipeline with two TF-IDF baselines, multilingual BERT fine-tuning, a real-life
dataset extracted correctly from PDF, tests, and a free Gradio demo.

## Results

Every result below comes from an actual stratified 80/20 run with random seed
42. Per-class cells show precision / recall / F1.

| Model | Dataset | EN P/R/F1 | MS P/R/F1 | CS P/R/F1 | Accuracy |
|---|---|---:|---:|---:|---:|
| TF-IDF + Logistic Regression | Synthetic | 1.000/1.000/1.000 | 1.000/1.000/1.000 | 1.000/1.000/1.000 | 1.000 |
| TF-IDF + Logistic Regression | Real | 0.905/0.950/0.927 | 0.919/0.950/0.934 | 0.891/0.817/0.852 | 0.906 |
| TF-IDF + Linear SVM | Synthetic | 1.000/1.000/1.000 | 1.000/1.000/1.000 | 1.000/1.000/1.000 | 1.000 |
| TF-IDF + Linear SVM | Real | 0.915/0.900/0.908 | 0.934/0.950/0.942 | 0.850/0.850/0.850 | 0.900 |
| mBERT | Synthetic | 1.000/1.000/1.000 | 1.000/1.000/1.000 | 1.000/1.000/1.000 | 1.000 |
| mBERT | Real | 0.982/0.933/0.957 | 0.984/1.000/0.992 | 0.935/0.967/0.951 | 0.967 |

All models perfectly separate the clean synthetic test set, a warning sign that
it is easier than real usage. On noisy real-life text, mBERT improves accuracy
from roughly 90% to 96.7% and raises code-switched F1 from about 0.85 to 0.94.
The complete generated report is in
[`results/metrics_summary.md`](results/metrics_summary.md).

### Confusion matrices (real-life dataset)

| Logistic Regression | Linear SVM | mBERT |
|---|---|---|
| ![Logistic Regression confusion matrix](results/confusion_matrix_logreg.png) | ![Linear SVM confusion matrix](results/confusion_matrix_svm.png) | ![mBERT confusion matrix](results/confusion_matrix_mbert.png) |

Dataset-specific plots for both synthetic and real-life experiments are also
kept in `results/`.

## Try it live

🔗 **[Live demo](https://codeswitch-detector.streamlit.app/)** — type any English, Malay, or code-switched sentence and see it classified in real time.

The demo runs on [Streamlit Community Cloud](https://streamlit.io/cloud) (free
tier) and loads the fine-tuned mBERT model in fp16 directly from the
[Hugging Face Hub](https://huggingface.co/NysaaB/codeswitch-mbert-real) on
startup. The Gradio app (`app.py`) included in this repo works the same way
locally — see below — but is not deployed publicly, since Hugging Face Spaces
now requires a paid plan to run Gradio apps on their compute. Streamlit
Community Cloud remains free for apps like this one.

## Setup and local demo

Python 3.9+ is supported.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Open the local URL printed by Gradio. This runs the app locally only — the
public live demo linked above uses Streamlit instead (`streamlit_app.py`),
since it does not require a paid Hugging Face plan to host. To run that
version locally as well:

```bash
pip install streamlit
streamlit run streamlit_app.py
```

## Data

Both datasets have 900 rows and are balanced at 300 examples per class.

- `data/synthetic_codeswitch_dataset.csv`: manually constructed examples.
- `data/real_life_codeswitch_dataset.csv`: social-platform examples extracted
  from the source PDF's `id / text / label / Source` table.

Rebuild the real-life CSV and print its validation report with:

```bash
python scripts/extract_real_dataset.py "/path/to/Real-Life Code-switch Dataset - All.pdf"
```

## Training

Each command uses a fixed, stratified 80/20 split and writes a dataset-specific
model plus confusion matrix. Run from the repository root:

```bash
python -m src.baseline_tfidf --dataset synthetic
python -m src.baseline_tfidf --dataset real
python -m src.baseline_svm --dataset synthetic
python -m src.baseline_svm --dataset real
python -m src.bert_finetune --dataset synthetic
python -m src.bert_finetune --dataset real
```

The baselines use TF-IDF unigrams and bigrams with at most 5,000 features.
mBERT uses `bert-base-multilingual-cased`, sequence length 64, learning rate
`2e-5`, batch size 8, and three epochs. Its local checkpoints are gitignored.

Run the fast baseline tests with:

```bash
pytest -q
```

## Publish mBERT to the free Hugging Face Hub

No credentials are stored in this repository. After training one checkpoint:

```bash
huggingface-cli login
python scripts/push_to_hub.py models/mbert_real \
  --repo-id YOUR_HF_USERNAME/codeswitch-mbert-msmy
```

Then set `HF_MODEL_ID` to that public repository ID when running the app.

## Deploy the live demo (free, via Streamlit Community Cloud)

Hugging Face Spaces changed its pricing after this project was built: running
a Gradio app on their compute now requires a paid plan (their free tier is
limited to Static Spaces or a capped ZeroGPU allowance). This repo instead
deploys via Streamlit Community Cloud, which remains free for apps like this:

1. Push `streamlit_app.py` and an updated `requirements.txt` (including
   `streamlit`) to this GitHub repository.
2. Go to [share.streamlit.io](https://share.streamlit.io), sign in with
   GitHub, and click **New app**.
3. Point it at this repository, branch `main`, main file `streamlit_app.py`.
4. Deploy. The app loads the mBERT model from the Hugging Face Hub
   (`HF_MODEL_ID` env var, defaulting to `NysaaB/codeswitch-mbert-real`) in
   fp16 on startup, to fit Streamlit's free-tier ~1GB memory limit.

No paid API, GPU, hosted training, or scheduled CI job is required.

## Limitations

- Synthetic examples may overstate generalization, as their perfect scores show.
- Nine hundred examples per dataset is small for diverse Malaysian language use.
- Slang, abbreviations, typos, borrowed words, and very short posts remain hard.
- The combined real-life set is class-balanced, but its individual social
  platforms are not evenly represented and may introduce platform-specific bias.
- Confidence values describe model certainty, not calibrated probabilities of
  linguistic truth.

## Author and license

Built by [Nysa (Nisa Nabilah)](https://github.com/NisaNabilah) as a Data Science
and AI portfolio project. Released under the [MIT License](LICENSE).
