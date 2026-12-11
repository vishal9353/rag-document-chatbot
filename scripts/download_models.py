"""Download the embedding model ONCE (needs internet), then everything works offline.

    python -m scripts.download_models
    python -m scripts.download_models --cross-encoder     # optional reranker model too
"""

from __future__ import annotations

import argparse
import sys

from config.settings import get_settings


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cross-encoder", action="store_true", help="also download the optional reranker")
    args = parser.parse_args()
    settings = get_settings()

    print(f"Downloading/loading embedding model '{settings.embedding_model_name}' ...")
    try:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(settings.embedding_model_name, device="cpu")
        vector = model.encode(["hello world"], normalize_embeddings=True)[0]
        print(f"[OK] Embedding model ready. Vector size: {len(vector)}")
    except Exception as exc:
        print(f"[FAIL] Could not load the embedding model: {exc}")
        print("Check your internet connection for this one-time download and run the command again.")
        return 1

    if args.cross_encoder:
        print(f"Downloading reranker '{settings.cross_encoder_model}' ...")
        try:
            from sentence_transformers import CrossEncoder

            CrossEncoder(settings.cross_encoder_model, device="cpu")
            print("[OK] Reranker ready.")
        except Exception as exc:
            print(f"[FAIL] Could not load the reranker: {exc}")
            return 1

    print("Done. You can now work offline (set embedding_offline=True in config/settings.py if you like).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
