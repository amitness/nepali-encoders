# nepali-encoders

A collection of state-of-the-art pretrained transformer encoders for the Nepali language.

## modernbert-base-ne

`modernbert-base-ne` is a **state-of-the-art monolingual** 149.7M-parameter ModernBERT-base encoder for Nepali (Devanagari) with an 8,192-token context window and a custom 50,368-token Nepali tokenizer, pretrained on ~1.97B tokens. It outperforms the previous state of the art (IRIIS RoBERTa and IRIIS BERT) on 10 of 11 scored NLUE tasks.

Model: [`amitness/modernbert-base-ne`](https://huggingface.co/amitness/modernbert-base-ne)

The training code is in [`train.py`](./train.py).

### Usage

#### Masked language modeling (`fill-mask`)

```python
from transformers import pipeline

pipe = pipeline(
    "fill-mask",
    model="amitness/modernbert-base-ne",
    top_k=5,
)

for prediction in pipe("नेपाल एक सुन्दर [MASK] हो ।"):
    print(f"{prediction['score']:.4f}\t{prediction['token_str']}\t{prediction['sequence']}")
```

Example output on CPU:

| Token | Score | Filled sentence |
| :--- | ---: | :--- |
| देश | 0.6814 | नेपाल एक सुन्दर **देश** हो । |
| मुलुक | 0.0497 | नेपाल एक सुन्दर **मुलुक** हो । |
| ठाउँ | 0.0402 | नेपाल एक सुन्दर **ठाउँ** हो । |
| भूमि | 0.0360 | नेपाल एक सुन्दर **भूमि** हो । |
| राष्ट्र | 0.0203 | नेपाल एक सुन्दर **राष्ट्र** हो । |

#### More fill-mask examples

| Prompt | Top prediction |
| :--- | :--- |
| नेपाल एक सुन्दर [MASK] हो । | देश (0.6814) |
| काठमाडौं नेपालको सबैभन्दा ठूलो [MASK] हो । | सहर (0.3801) |
| सगरमाथा संसारको सबैभन्दा अग्लो [MASK] हो । | हिमाल (0.5093) |
| हिमाल नेपालको गौरव [MASK] । | हो (0.9494) |
| आज मौसम [MASK] छ । | सफा (0.5774) |
| म आज स्कुल [MASK] । | जान्छु (0.8219) |

### Methodology

#### Architecture

We used the standard ModernBERT-base architecture as-is, with no architectural modifications.

| Property | Value |
| :--- | :--- |
| Architecture | ModernBERT (`ModernBertForMaskedLM`) |
| Parameters | 149.7M (tied input/output embeddings) |
| Layers | 22 |
| Hidden size | 768 |
| Attention heads | 12 |
| Intermediate size | 1152 |
| Attention | Alternating full/sliding attention (local window 128, global every 3rd layer), RoPE θ = 160,000 |
| Max sequence length | 8,192 (training blocks: 512) |
| Vocabulary | 50,368-token Nepali tokenizer (Unicode BPE with byte fallback, NFC normalization) |
| Weights precision | `float32` (can be loaded in `float16` / `bfloat16`) |
| Transformers version | `5.27.1` |

#### Tokenizer

We trained a custom 50,368-token Nepali tokenizer from scratch instead of reusing mmBERT's English-centric vocabulary. mmBERT's tokenizer is optimized primarily for English/multilingual text and tends to fragment Devanagari words and split matras/vowel signs from their consonants, hurting token efficiency and Nepali morphology. The custom tokenizer addresses this with the following changes:

- **Devanagari-aware pre-tokenization:** groups Unicode combining marks (`\p{M}`) with letters (`\p{L}`), so matras, vowel signs, and halant stay attached to consonants instead of being split into separate tokens.
- **Unicode NFC normalization:** normalizes Nepali text before tokenization for consistent handling of composed and decomposed characters.
- **Byte-level BPE with byte fallback:** uses a full 256-byte alphabet to preserve arbitrary UTF-8 text losslessly, including emoji, Latin text, numbers, and mixed-script inputs.
- **ModernBERT special tokens:** maps `[UNK]`, `[CLS]`, `[SEP]`, `[PAD]`, and `[MASK]` to ModernBERT conventions, with `[CLS] $A [SEP]` / `[CLS] $A [SEP] $B [SEP]` post-processing and an 8,192-token maximum length.
- **Tokenizer validation:** 1.209 tokens/word fertility, 100% exact round-trip decoding, 0% unknown tokens, 0% broken UTF-8, and 83.4% vocabulary utilization on Nepali probes.

#### Corpus

The pretraining corpus is 85% [`IRIIS-RESEARCH/Nepali-Text-Corpus`](https://huggingface.co/datasets/IRIIS-RESEARCH/Nepali-Text-Corpus) (Nepali news, MIT license) + 15% [`himalaya-ai/cc100-nepali`](https://huggingface.co/datasets/himalaya-ai/cc100-nepali) replay. A balanced 1,500-block validation set (750 IRIIS + 750 CC-100) is held out for evaluation.

#### Pretraining

- **Initialization:** warm-started from `jhu-clsp/mmBERT-base` with a mean-subtoken vocabulary transfer (exact special-token mapping + 6,842 exact token copies + 43,521 mean-subtoken copies).
- **Objective:** masked language modeling with `mlm_probability=0.30` and `sparse_prediction=True`.
- **Scaling:** we applied Chinchilla scaling laws to set the training budget to ~2B tokens.
- **Training setup:** 2× Tesla T4 on free Kaggle GPUs, 65,536 tokens/step (128 sequences × 512 tokens), `adamw_torch_fused`, `fp16`, `sdpa`, `torch.compile`, `lr=3e-4`, `β1=0.9`, `β2=0.98`, `weight_decay=0.01`, warmup 500 steps, warmup-stable-decay schedule with 15% cosine decay.
- **Final checkpoint:** 30,000 steps = ~1.97B tokens; validation MLM loss `2.0217` (perplexity `7.55`).

### Training

Set up the environment with [uv](https://docs.astral.sh/uv/) (Python 3.11 is pinned in `.python-version`):

```bash
uv sync
source .venv/bin/activate
```

Then run the training script from the repository root:

```bash
python train.py
```

Alternatively, run it directly without activating the environment:

```bash
uv run train.py
```

The script loads its default configuration from `configs/modernbert-base-ne.yaml`. Pass `--config` to use another YAML file, and any CLI arguments override values from the config:

```bash
python train.py --config configs/modernbert-base-ne.yaml --max-steps 1000 --tokenizer-path tokenizer-v2-50k
```

Run `python train.py --help` to see all options. If the default tokenizer repository is private, authenticate with `hf auth login` first.

### Evaluation

Official [NLUE benchmark](https://aclanthology.org/2025.findings-ijcnlp.119.pdf) [Nyachhyon et al., 2025] results with identical hyperparameters across all models (`lr=3e-5`, `weight_decay=0.01`, `seed=42`, 10% linear warmup, `fp16`, max sequence length ≤ 256):

| Category | Task | Metric | `modernbert-base-ne` | `IRIIS/RoBERTa_Nepali_125M` | `IRIIS/BERT_Nepali_110M` |
| :--- | :--- | :--- | ---: | ---: | ---: |
| Single-Sentence | SA | Macro-F1 | **88.96** | 88.25 | 88.06 |
| | CoLA | Macro-F1 | **86.91** | 82.35 | 79.34 |
| | WG | Macro-F1 | **75.34** | 66.85 | 63.91 |
| Similarity & Paraphrase | QQP | Macro-F1 | **83.64** | 81.64 | 82.21 |
| | MRPC | Macro-F1 | **81.29** | 77.59 | 76.61 |
| | STS-B | Spearman ×100 | **88.30** | 85.69 | 84.44 |
| | QADSM | Macro-F1 | **66.05** | 63.21 | 64.28 |
| Inference | MNLI | Macro-F1 | **78.08** | 72.97 | 71.56 |
| | QNLI | Macro-F1 | **85.97** | 82.42 | 81.99 |
| | RTE | Macro-F1 | **61.83** | 54.71 | 52.44 |
| | CR | Macro-F1 | 21.80 | **21.84** | 19.94 |

## roberta-base-ne

`roberta-base-ne` is an older Nepali RoBERTa model trained from scratch in January 2021 on the Nepali subset of [CC-100](http://data.statmt.org/cc-100/). A lot of subsequent work has used it as a baseline and improved upon it (see [Citations](#citations)). The training code and requirements are in the [`roberta-base-ne`](./roberta-base-ne) folder.

<details>
<summary>Training</summary>

To start the training with default settings, run:
```shell
python roberta-base-ne/train.py
```

To view all available configuration options, use the `--help` command:
```shell
python roberta-base-ne/train.py --help
```

You can override any default configuration from the command line. For example, to train for 1 epoch using 50% of the data, run:
```shell
python roberta-base-ne/train.py --dataset-portion "50%" --epochs 1
```

All default values are defined in the script's argparse configuration.

</details>

## Citations

Our model has been featured in the following papers and work:

[1] Karki, S., Regmi, A., Subedi, A., & Lamichhane, N. (2026). [NepGradeQA: A Pilot Dataset and Benchmarking System for Nepali Automated Short-Answer Grading](https://ieeexplore.ieee.org/abstract/document/11485310). In *2026 International Conference on ICT and Photonics (ICTP)*. Kathmandu, Nepal. IEEE.

[2] Poudel, S., Rauniyar, K., Acharya, A., Rashid, J., Adhikari, S., Naseem, U., & Thapa, S. (2025). [NepAES: Exploring the promise of automated essay scoring for Nepali essays](https://peerj.com/articles/cs-3253/). *PeerJ Computer Science*, 11, e3253.

[3] Khadka, P., Bk, A., Acharya, A., K.c., B., Shrestha, S., & Thapa, R. (2025). [Nepali Transformers@NLU of Devanagari Script Languages 2025: Detection of Language, Hate Speech and Targets](https://aclanthology.org/2025.chipsal-1.36/). In *Proceedings of the First Workshop on Challenges in Processing South Asian Languages (CHiPSAL 2025)* (pp. 314-319). Abu Dhabi, UAE.

[4] Paudel, A., Puri, A., & Sigdel, Y. (2024). [TrOCR Devanagari - Handwritten Text Recognition](https://huggingface.co/paudelanil/trocr-devanagari-2). *Hugging Face Model Card*.

[5] Pande, B. D., Hettiarachchi, H., & Premasiri, D. (2023). [Named Entity Recognition for Nepali Using BERT Based Models](https://link.springer.com/chapter/10.1007/978-3-031-36822-6_8). In *International Conference on Industrial, Engineering and Other Applications of Applied Intelligent Systems* (pp. 123-132). Springer Nature Switzerland.

[6] Niraula, N., & Chapagain, J. (2023). [DanfeNER - Named Entity Recognition in Nepali Tweets](https://journals.flvc.org/FLAIRS/article/view/133384). *The International FLAIRS Conference Proceedings*, 36(1).

[7] Timilsina, S., Gautam, M., & Bhattarai, B. (2022). [NepBERTa: Nepali language model trained in a large corpus](https://aura.abdn.ac.uk/bitstream/handle/2164/21465/Timilsina_etal_ACLA_NepNERTa_VOR.pdf?sequence=1). In *Proceedings of the 2nd Conference of the Asia-Pacific Chapter of the Association for Computational Linguistics and the 12th International Joint Conference on Natural Language Processing* (pp. 1463-1472). Association for Computational Linguistics.

[8] Tamrakar, S. R., & Silpasuwanchai, C. (2022). [Comparative Evaluation of Transformer-Based Nepali Language Models](https://www.researchsquare.com/article/rs-2289743/v1). *Research Square Preprint*.
