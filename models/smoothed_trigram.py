
from models.trigram import TrigramLanguageModel

class SmoothedTrigramLanguageModel(TrigramLanguageModel):

    def __init__(self, sentences):
        super().__init__(sentences)
        self.vocabulary = self.build_vocabulary()

    def build_vocabulary(self):
        vocab = set()

        for tokens in self.tokenize():
            for token in tokens:
                vocab.add(token)
        return vocab

    def get_probabilities(self):
        trigram_counts = self.count_trigrams()
        vocabulary_size = len(self.vocabulary)
        probabilities = {}

        for context, following_counts in trigram_counts.items():
            total_count = sum(following_counts.values())
            smoothed_total = total_count + vocabulary_size

            probabilities[context] = {}

            for token in sorted(self.vocabulary):
                count = following_counts.get(token, 0)
                probability = (count + 1) / smoothed_total

                probabilities[context][token] = probability

        return probabilities