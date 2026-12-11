from pathlib import Path

from data_io.corpus_loader import CorpusLoader
from generation.text_generator import TextGenerator
from models.bigram import NextWordPredict
from models.smoothed_trigram import SmoothedTrigramLanguageModel
from models.trigram import TrigramLanguageModel
from strategies.backoff import BackoffStrategy
from tokenization.whitespace import WhitespaceTokenizer


def run_bigram_demo(sentences):
    nwp = NextWordPredict(sentences)
    generated_words = nwp.generate_next_word("I like")
    print(generated_words)


def run_trigram_demo(sentences):
    model = TrigramLanguageModel(sentences)
    print(model.generate_text("I like "))
    print(model.generate_text("you like"))
    try:
        print(model.generate_text("I "))
    except ValueError:
        print(model.generate_text("I like python "))


def run_backoff_test(sentences):
    bigram_model = NextWordPredict(sentences)
    trigram_model = TrigramLanguageModel(sentences)

    strategy = BackoffStrategy(bigram_model, trigram_model)

    word, probability, model_name = strategy.sample_next_word("I", "love")
    print("Selected word:", word)
    print("Probability:", probability)
    print("Model used:", model_name)
    print('------------------\n')

    print("""
    Loaded sentences
    ↓
    Bigram model + Trigram model
    ↓
    BackoffStrategy ──────┐
        ├──→ TextGenerator → completed text
    WhitespaceTokenizer ─┘
    
    """)

    tokenizer = WhitespaceTokenizer()

    generator = TextGenerator(
        strategy=strategy,
        tokenizer=tokenizer,
        end_token=trigram_model.end_token,
    )
    generated_text = generator.generate_next_word(prompt="I like", max_new_words=10)
    print("Generated text:", generated_text)


def run_smoothed_trigram_demo(sentences):
    smoothed_model = SmoothedTrigramLanguageModel(sentences)
    print(f"Vocab size : {len(smoothed_model.vocabulary)}")
    print(f"Vocabulary : {sorted(smoothed_model.vocabulary)}")

    probabilities = smoothed_model.get_probabilities()
    followers = probabilities[("I", "like")]

    for token, probability in followers.items():
        print(token, "->", probability)


def run_smoothed_backoff_demo(sentences):
    bigram_model = NextWordPredict(sentences)
    trigram_model = SmoothedTrigramLanguageModel(sentences)

    strategy = BackoffStrategy(
        bigram_model=bigram_model,
        trigram_model=trigram_model,
    )

    tokenizer = WhitespaceTokenizer()

    generator = TextGenerator(
        strategy=strategy,
        tokenizer=tokenizer,
        end_token=trigram_model.end_token,
    )

    generated_text = generator.generate_next_word(
        prompt="I like",
        max_new_words=10,
    )

    print("Generated text:", generated_text)

def main():
    project_dir = Path(__file__).resolve().parent
    corpus_path = project_dir / "data" / "sentences.txt"

    loader = CorpusLoader(corpus_path)
    sentences = loader.load_sentences()

    print("=========== Smoothed Trigram with Backoff Demo ===========\n")
    run_smoothed_backoff_demo(sentences)


if __name__ == "__main__":
    main()
