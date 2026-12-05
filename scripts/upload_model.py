"""Upload the deployable model (ONNX fp32 + int8 + tokenizer) to a Hugging Face model repo for the online demo.

One-time setup (by the repo owner):  hf auth login   (token with write access)
Usage:  python scripts/upload_model.py <hf-username>/voc-insight-phobert
Then set the Streamlit secret VOC_MODEL_REPO = "<hf-username>/voc-insight-phobert".
"""

from __future__ import annotations

import sys
from pathlib import Path

from huggingface_hub import HfApi

SRC = Path("models/phobert-onnx")
FILES = ["model.onnx", "model.int8.onnx", "voc_config.json", "tokenizer_config.json", "vocab.txt", "bpe.codes",
         "special_tokens_map.json", "added_tokens.json", "tokenizer.json"]

CARD = """---
license: agpl-3.0
language: vi
base_model: vinai/phobert-base-v2
tags: [aspect-based-sentiment-analysis, onnx, vietnamese]
---
# VoC Insight – PhoBERT ABSA (ONNX)

`vinai/phobert-base-v2` fine-tuned on UIT-ViSFD (10 aspects × 3 sentiments), exported to ONNX
(`model.onnx`, fp32) plus a dynamically quantized int8 copy (`model.int8.onnx`). Input must be word-segmented with pyvi (see `voc.preprocess.segment`).
Code, metrics and license notes: https://github.com/Cuong2505/voc-insight
UIT-ViSFD is for research use only (Phan et al., 2021, arXiv:2105.15079).
"""


def main(repo_id: str) -> None:
    api = HfApi()
    api.create_repo(repo_id, repo_type="model", exist_ok=True)
    (SRC / "README.md").write_text(CARD, encoding="utf-8")
    patterns = [f for f in FILES if (SRC / f).exists()] + ["README.md"]
    api.upload_folder(folder_path=str(SRC), repo_id=repo_id, allow_patterns=patterns)
    print(f"uploaded {patterns} -> https://huggingface.co/{repo_id}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
