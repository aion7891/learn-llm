from compression.zstd import Strategy

from sympy.stats.rv import probability

from models.bigram import  NextWordPredict as bigram_model
from models.trigram import TrigramLanguageModel as trigram_model

class BackoffStrategy:
    """ back off strategy """

    def __init__(self, bigram_model , trigram_model):
        self.bigram_model = bigram_model
        self.trigram_model = trigram_model


    def sample_next_word(self,first_word, second_word):

        word , probability = self.trigram_model.sample_next_word(first_word, second_word)
        #
        # print(f" trigram : {word} , probability: {probability} ")

        if word is not None:
            return word , probability , "trigram"

        word , probability = self.bigram_model.sample_next_word(second_word)

        # print(f" bigram : {word} , probability: {probability} ")

        if word is None:
            return None, 0.0 , None

        return word , probability , "bigram"


