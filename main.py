from models.bigram import NextWordPredict
from models.trigram import TrigramLanguageModel
from pathlib import Path
from data_io.corpus_loader import CorpusLoader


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



if __name__ == "__main__":
    project_dir = Path(__file__).resolve().parent
    corpus_path = project_dir/"data"/"sentences.txt"

    loader = CorpusLoader(corpus_path)
    sentences = loader.load_sentences()
    print("=========== Bigram Demo ===========\n")
    run_bigram_demo(sentences)

    print("=========== Trigram Demo ===========\n")
    run_trigram_demo(sentences)

