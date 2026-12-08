# Multi-channel phishing detection with KAN experts

Training and evaluation code for a unified detector that covers four phishing channels (SMS, URL, e-mail and voice-call transcripts). Each channel has its own expert. The experts are projected into one shared space, weighted by a KAN-based gate and combined with cross-channel KAN attention.

## Files

| File | Purpose |
|---|---|
| `data_prep.py` | Reads the seven public corpora, builds the stratified 70/10/20 splits (seed 42) and caches the frozen-encoder embeddings and token ids |
| `train.py` | Trains a standalone expert or the unified model and its ablation variants; writes per-epoch logs, test predictions, metrics and a GPU memory trace |
| `eval_b.py` | Constructed multi-channel scenarios, the rule-based mitigation engine and single-sample latency |

## Data

Set `DATA_DIR` (default `./data`) and place the public corpora under `$DATA_DIR/raw/`:

```
raw/smishing/SMS Spam Collection Dataset.zip
raw/smishing/SMS PHISHING DATASET FOR MACHINE LEARNING AND PATTERN RECOGNITION/Dataset_5971.csv
raw/phishing/dataset_full.csv                      # Comprehensive Phishing Websites Dataset (DATA1)
raw/phishing/PhiUSIIL_Phishing_URL_Dataset.csv     # PhiUSIIL (DATA2)
raw/nazario/phishing0.mbox ... phishing3.mbox      # Nazario phishing corpus
raw/enron/enron_mail_20150507.tar.gz               # Enron e-mail dataset
raw/vishing/arabic_scam_dataset_complete.xlsx      # Arabic vishing corpus (ASLC-448)
raw/korccvi/KorCCVi_v2.csv                         # Korean KorCCVi v2
```

The datasets are not redistributed here; obtain them from their original sources.

## Usage

```
pip install -r requirements.txt
python data_prep.py
python train.py expert sms_phish          # one standalone expert (sms_phish, sms_spam, url1, url2, email, voice_ar, voice_ko)
python train.py unified full              # unified model
python train.py unified linear_gate       # ablations: linear_gate, no_ccka, no_kan
python eval_b.py full linear_gate no_ccka no_kan
```

Optional environment variables: `LR`, `DROP`, `URLW` (URL expert width) and `TAG` (suffix of the run folder). Outputs are written to `$DATA_DIR/runs/<run>/`.

All runs use PyTorch with CUDA, FP16 mixed precision and a single GPU with 8 GB of memory; `train.py` caps PyTorch at 90% of the card.

## Author

Dr. Mohammed Tawfik — ORCID [0000-0002-1227-387X](https://orcid.org/0000-0002-1227-387X)

## License

MIT
