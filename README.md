# VoC Insight

Aspect-based sentiment analysis for Vietnamese customer reviews (UIT-ViSFD, 10 aspects × 3 sentiments).
Work in progress.

## Quick start
```bash
py -3.13 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python scripts/download_data.py   # train 7786 / dev 1112 / test 2224 -> data/raw/
pytest -q
```

## Data
UIT-ViSFD (Hugging Face `visolex/ViSFD`, original: https://github.com/LuongPhan/UIT-ViSFD),
free for research use. Phan et al., "SA2SL: From Aspect-Based Sentiment Analysis to Social Listening
System for Business Intelligence", 2021, arXiv:2105.15079.
