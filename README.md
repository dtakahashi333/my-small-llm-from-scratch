# My Small LLM From Scratch

## Project Structure

```text
my-bilingual-slm/
│
├── data/
│   ├── raw/
│   │   ├── english.txt
│   │   └── japanese.txt
│   └── processed/
│
├── tokenizer/
│   ├── train_tokenizer.py
│   └── tokenizer.json
│
├── model/
│   ├── config.py
│   ├── attention.py
│   ├── transformer.py
│   └── gpt.py
│
├── training/
│   ├── dataset.py
│   ├── train.py
│   └── evaluate.py
│
├── inference/
│   └── generate.py
│
├── checkpoints/
├── logs/
├── check_mlx.py
└── requirements.txt
```

## MacBook Air optimization strategy

| Setting | Initial value |
| ------- | ------------- |
| Model precision | FP32 initially |
| Batch size | 4 |
| Sequence length | 256 |
| Vocabulary | 16,000 |
| Gradient accumulation | 4 steps |
| Checkpoint frequency | Every 500 steps |
| Dataset loading | Memory-mapped files |
| Training device | MLX GPU |

## Tokenizer

### Byte-Level BPE (Byte Pair Encoding)

| Setting | Value |
| ------- | ----- |
| Algorithm | BPE |
| Vocabulary | 16,000 |
| Special tokens | 4 |
| Unknown token | <unk> |
| Beginning token | <bos> |
| Ending token | <eos> |
| Padding token | <pad> |