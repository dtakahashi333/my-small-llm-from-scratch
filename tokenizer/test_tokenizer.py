# tokenizer/test_tokenizer.py

from pathlib import Path
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent

tokenizer = Tokenizer.from_file(str(ROOT / "tokenizer/tokenizer.json"))

samples = [
    "Hello, how are you?",
    "The Transformer architecture is powerful.",
    "こんにちは。元気ですか？",
    "今日は人工知能について勉強します。",
    "日本語とEnglishを混ぜて使います。",
    "東京でAIを研究しています。",
]

for text in samples:
    encoded = tokenizer.encode(text)

    decoded = tokenizer.decode(encoded.ids)

    print("=" * 60)
    print("Original:", text)
    print("Tokens:", encoded.tokens)
    print("IDs:", encoded.ids)
    print("Token count:", len(encoded.ids))
    print("Decoded:", decoded)

    assert decoded == text, f"Round-trip mismatch: {text!r} != {decoded!r}"

print("\nAll tokenizer tests passed!")
