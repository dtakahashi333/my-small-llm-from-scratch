# tokenizer/train_tokenizer.py

from pathlib import Path

from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.processors import TemplateProcessing

# Project root
ROOT = Path(__file__).resolve().parent.parent

ENGLISH = ROOT / "data/raw/english.txt"
JAPANESE = ROOT / "data/raw/japanese.txt"

OUTPUT = ROOT / "tokenizer/tokenizer.json"

VOCAB_SIZE = 16000

# Check input files
for path in [ENGLISH, JAPANESE]:
    if not path.exists():
        raise FileNotFoundError(path)

# Initialize BPE
tokenizer = Tokenizer(BPE(unk_token="<unk>"))

# Byte-level processing
tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)

tokenizer.decoder = ByteLevelDecoder()

# Special tokens
special_tokens = ["<pad>", "<unk>", "<bos>", "<eos>"]

trainer = BpeTrainer(
    vocab_size=VOCAB_SIZE,
    min_frequency=2,
    special_tokens=special_tokens,
    initial_alphabet=ByteLevel.alphabet(),
    show_progress=True,
)

# Train using both languages
tokenizer.train(files=[str(ENGLISH), str(JAPANESE)], trainer=trainer)

# Add beginning and ending tokens
bos_id = tokenizer.token_to_id("<bos>")
eos_id = tokenizer.token_to_id("<eos>")

tokenizer.post_processor = TemplateProcessing(
    single="<bos> $A <eos>", special_tokens=[("<bos>", bos_id), ("<eos>", eos_id)]
)

# Save
tokenizer.save(str(OUTPUT))

print("Tokenizer training completed!")
print("Vocabulary size:", tokenizer.get_vocab_size())
print("Saved to:", OUTPUT)

# Test both languages
samples = [
    "Hello! How are you today?",
    "こんにちは！今日は元気ですか？",
    "I am learning artificial intelligence.",
    "人工知能について勉強しています。",
]

for text in samples:
    encoded = tokenizer.encode(text)
    decoded = tokenizer.decode(encoded.ids)

    print("\nOriginal:", text)
    print("Token IDs:", encoded.ids)
    print("Tokens:", encoded.tokens)
    print("Decoded:", decoded)
