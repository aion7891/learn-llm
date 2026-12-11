from sympy.stats.rv import probability

from models.bigram import NextWordPredict
from models.trigram import TrigramLanguageModel
from strategies.backoff import BackoffStrategy
from pathlib import Path
from data_io.corpus_loader import CorpusLoader
from generation.text_generator import TextGenerator
from tokenization.whitespace import WhitespaceTokenizer


def run_bigram_demo(sentences):
    nwp = NextWordPredict(sentences)
    # nwp.get_words()
    # print(nwp.tokenize())
    # output = nwp.sample_next_word("I")

    generated_words = nwp.generate_next_word("I like")

    print(generated_words)


def run_trigram_demo(sentences):
    model = TrigramLanguageModel(sentences)
    counts = model.count_trigrams()

    # for context, followers in counts.items():
    #     print(context, "->", followers)
    #
    # probabilities = model.get_probabilities()
    # for context,followings in probabilities.items():
    #     print(context, "->", followings)
    #
    # print(model.predict("I","like"))
    #
    # print(model .sample_next_word("I","like"))
    # print(model .sample_next_word("you","like"))

    print(model.generate_text("I like "))
    print(model.generate_text("you like"))
    try:
        print(model.generate_text("I "))
    except ValueError:
        pass
        print(model.generate_text("I like python "))


def run_backoff_test(sentences):

    bigram_model = NextWordPredict(sentences)
    trigram_model = TrigramLanguageModel(sentences)

    strategy = BackoffStrategy(bigram_model, trigram_model)

    word , probability, model_name = strategy.sample_next_word("I","love")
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

    generator = TextGenerator(strategy=strategy, tokenizer=tokenizer , end_token=trigram_model.end_token)

    generator_text = generator.generate_next_word(
        prompt="I like",
        max_new_words=10)
    print("Generated text:", generator_text)


if __name__ == "__main__":
    project_dir = Path(__file__).resolve().parent
    corpus_path = project_dir/"data"/"sentences.txt"

    loader = CorpusLoader(corpus_path)
    sentences = loader.load_sentences()
    print("=========== Bigram Demo ===========\n")
    run_bigram_demo(sentences)

    print("=========== Trigram Demo ===========\n")
    run_trigram_demo(sentences)

    print("=========== Backoff Demo ===========\n")
    run_backoff_test(sentences)
