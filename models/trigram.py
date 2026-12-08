import random

from tokenization.whitespace import WhitespaceTokenizer


class TrigramLanguageModel:
    def __init__(self, sentence_list):
        self.sentence_list = sentence_list
        self.tokenizer = WhitespaceTokenizer()
        self.end_token = "<END>"

    def tokenize(self,):
        tokenized_sentence = []

        for sentence in self.sentence_list:
            words = self.tokenizer.tokenize(sentence)

            if  not words:
                continue

            words.append(self.end_token)
            tokenized_sentence.append(words)
        return tokenized_sentence

    def count_trigrams(self,):
        tokenized_sentence = self.tokenize()
        trigram_counts = {}

        for words in tokenized_sentence:
            for first, second , following in zip(words, words[1:], words[2:]):
                context = (first, second)

                trigram_counts.setdefault(context,{})

                following_counts = trigram_counts[context]

                following_counts[following] = ( following_counts.get(following, 0) + 1 )
        return trigram_counts

    def get_probabilities(self):
        trigram_counts = self.count_trigrams()

        probabilities = {}

        for context,following_counts in trigram_counts.items():

            total_count = sum(following_counts.values())

            probabilities[context] = {}

            for following_word,count in following_counts.items():
                probability = count/total_count

                probabilities[context][following_word] = probability

        return probabilities

    def predict(self, first_word, second_word):
        probabilities = self.get_probabilities()

        context = (first_word, second_word)

        following_words = probabilities.get(context,{})

        predicted_word = None
        highest_probability = 0.0

        for following_word,probability in following_words.items():
            if probability > highest_probability:
                highest_probability = probability
                predicted_word = following_word

        return predicted_word , highest_probability

    def sample_next_word(self, first_word, second_word):
        probabilities = self.get_probabilities()
        context = (first_word, second_word)
        following_words = probabilities.get(context,{})

        if not following_words:
            return None, 0.0
        words = []
        weights = []

        for following_word,probability in following_words.items():
            words.append(following_word)
            weights.append(probability)

        sampled_word = random.choices(words,weights=weights, k=1)[0]
        sampled_probability = following_words[sampled_word]
        return sampled_word, sampled_probability


    def generate_text(self, prompt , max_new_words=10):

        words = self.tokenizer.tokenize(prompt)

        if len(words) <2:
            raise ValueError(' the prompt must have at least 2 words')

        for _ in range(max_new_words):
            first_word , second_words = words[-2] , words[-1]
            next_word, probability = self.sample_next_word(first_word, second_words)

            if next_word is None or next_word == self.end_token:
                break

            words.append(next_word)
        return ' '.join(words)
