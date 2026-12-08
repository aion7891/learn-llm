# learn-llm

A lightweight, from-scratch Python project for learning foundational language modeling concepts using **Bigram** and **Trigram** statistical n-gram models—built with zero external runtime dependencies.

## Overview

`learn-llm` demonstrates the core building blocks of probabilistic next-word prediction and text generation:

- **Corpus Loading** (`data_io/corpus_loader.py`): Reads UTF-8 text files line by line, trims whitespace, skips blank lines, and validates non-empty corpora.
- **Tokenization** (`tokenization/whitespace.py`): Splits sentences into word tokens using whitespace tokenization.
- **Bigram Language Model** (`models/bigram.py`): `NextWordPredict` models $P(w_t \mid w_{t-1})$ using a single previous word as context, supporting greedy prediction (`predict`), weighted probabilistic sampling (`sample_next_word`), and autoregressive generation (`generate_next_word`).
- **Trigram Language Model** (`models/trigram.py`): `TrigramLanguageModel` models $P(w_t \mid w_{t-2}, w_{t-1})$ using a two-word context window, supporting greedy prediction (`predict`), weighted sampling (`sample_next_word`), and text generation (`generate_text`).

## Project Structure

```text
learn-llm/
├── data/
│   └── sentences.txt          # Sample training corpus (243 sentences)
├── data_io/
│   ├── __init__.py
│   └── corpus_loader.py       # CorpusLoader for reading sentence files
├── models/
│   ├── __init__.py
│   ├── bigram.py              # NextWordPredict (Bigram language model)
│   └── trigram.py             # TrigramLanguageModel (Trigram language model)
├── tokenization/
│   ├── __init__.py
│   └── whitespace.py          # WhitespaceTokenizer
├── main.py                    # Entry point running Bigram & Trigram demos
├── pyproject.toml             # Project metadata (Python >= 3.14)
├── uv.lock                    # uv lockfile
└── README.md
```

## Prerequisites

- **Python 3.14+** (see `.python-version`)
- **[uv](https://docs.astral.sh/uv/)** (recommended) or standard `python3`

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/nishant5790/learn-llm.git
cd learn-llm
```

### 2. Run the demo

Using `uv`:

```bash
uv run main.py
```

Or using Python directly:

```bash
python3 main.py
```

### Example Output

```text
=========== Bigram Demo ===========

I like testing programs
=========== Trigram Demo ===========

I like learning mathematics
you like
I like python
```

*(Output varies between runs because next-word generation uses weighted random sampling.)*

## Usage in Python

### Bigram Model

```python
from pathlib import Path
from data_io.corpus_loader import CorpusLoader
from models.bigram import NextWordPredict

sentences = CorpusLoader(Path("data/sentences.txt")).load_sentences()
bigram = NextWordPredict(sentences)

# Most likely next word
word, prob = bigram.predict("I")

# Sample a next word based on learned probabilities
sampled_word, sampled_prob = bigram.sample_next_word("like")

# Generate text from a prompt
text = bigram.generate_next_word("I like", max_new_words=10)
print(text)
```

### Trigram Model

```python
from pathlib import Path
from data_io.corpus_loader import CorpusLoader
from models.trigram import TrigramLanguageModel

sentences = CorpusLoader(Path("data/sentences.txt")).load_sentences()
trigram = TrigramLanguageModel(sentences)

# Most likely next word given a 2-word context
word, prob = trigram.predict("I", "like")

# Generate text from a prompt (requires at least 2 words)
text = trigram.generate_text("I like", max_new_words=10)
print(text)
```

## Customizing the Corpus

Edit `data/sentences.txt` (one sentence per line) or point `CorpusLoader` to any UTF-8 text file to train the models on your own sentences.
