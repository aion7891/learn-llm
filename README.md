# learn-llm

A from-scratch Python project for learning statistical language modeling. The bigram and trigram demos use only the Python standard library.

## Overview

`learn-llm` demonstrates the core building blocks of probabilistic next-word prediction and text generation:

- **Corpus Loading** (`data_io/corpus_loader.py`): Reads UTF-8 text files line by line, trims whitespace, skips blank lines, and validates non-empty corpora.
- **Tokenization** (`tokenization/whitespace.py`): Splits sentences into word tokens using whitespace tokenization.
- **Bigram Language Model** (`models/bigram.py`): `NextWordPredict` models $P(w_t \mid w_{t-1})$ using a single previous word as context, supporting greedy prediction (`predict`), weighted probabilistic sampling (`sample_next_word`), and autoregressive generation (`generate_next_word`).
- **Trigram Language Model** (`models/trigram.py`): `TrigramLanguageModel` models $P(w_t \mid w_{t-2}, w_{t-1})$ using a two-word context window, supporting greedy prediction (`predict`), weighted sampling (`sample_next_word`), and text generation (`generate_text`).
- **Smoothed Trigram Model** (`models/smoothed_trigram.py`): Uses add-one smoothing to give every vocabulary token a nonzero probability for a known two-word context.
- **Backoff and Generation** (`strategies/backoff.py`, `generation/text_generator.py`): Backoff tries the trigram model first and falls back to the bigram model when the two-word context has no prediction. The generator applies that strategy until it reaches the end token, runs out of predictions, or reaches the word limit.

## Project Structure

```text
learn-llm/
├── main.py                    # N-gram demos
├── data/sentences.txt         # Training corpus
├── data_io/corpus_loader.py   # UTF-8 sentence loading
├── models/                   # Bigram, trigram, and smoothed trigram
├── strategies/backoff.py     # Trigram-to-bigram backoff
├── generation/text_generator.py
└── tokenization/whitespace.py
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

By default `main.py` runs the smoothed trigram with bigram backoff. To try another demo, change the call at the end of `main()` to `run_bigram_demo(sentences)`, `run_trigram_demo(sentences)`, `run_backoff_test(sentences)`, or `run_smoothed_trigram_demo(sentences)`.

### Example Output

```text
=========== Smoothed Trigram with Backoff Demo ===========

Generated text: I like pipeline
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
