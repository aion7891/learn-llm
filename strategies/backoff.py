class BackoffStrategy:
    """Try the trigram model first, then fall back to the bigram model."""

    def __init__(self, bigram_model, trigram_model):
        self.bigram_model = bigram_model
        self.trigram_model = trigram_model

    def sample_next_word(self, first_word, second_word):
        word, probability = self.trigram_model.sample_next_word(first_word, second_word)

        if word is not None:
            return word, probability, "trigram"

        word, probability = self.bigram_model.sample_next_word(second_word)

        if word is None:
            return None, 0.0, None

        return word, probability, "bigram"
