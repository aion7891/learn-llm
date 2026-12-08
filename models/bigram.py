# from enum import unique
import random
from tokenization.whitespace import WhitespaceTokenizer

class NextWordPredict:
    def __init__(self , sentence_lists):
        self.sentence_lists = sentence_lists
        self.end_token = "<END>"
        self.tokenizer = WhitespaceTokenizer()

    def tokenize(self):
        wordList = []
        for sentence in self.sentence_lists:
            words = self.tokenizer.tokenize(sentence)

            if not words:
                continue
            words.append(self.end_token)
            wordList.append(words)
        return wordList

    def get_words(self):
        next_word = {}
        for sentence in self.tokenize():
            for word in sentence:

                next_word.setdefault(word, set())

            for current, following  in zip(sentence, sentence[1:]):
                next_word[current].add(following)

        return next_word

    def count_next_words(self):

        next_word = {}
        for sentence in self.tokenize():
            for current, following in zip(sentence, sentence[1:]):
                next_word.setdefault(current, {})
                counts = next_word[current]
                counts[following] = counts.get(following, 0) + 1
        return next_word

    def get_probabilities(self):
        word_counts = self.count_next_words()
        probabilities = {}

        for current_word , followings_counts in word_counts.items():
            total_count = sum(followings_counts.values())

            probabilities[current_word] = {}

            for following_word , count in followings_counts.items():
                probability = count / total_count
                probabilities[current_word][following_word] = probability
        return probabilities

    def predict(self, current_word):
        probabilities = self.get_probabilities()
        following_words = probabilities.get(current_word, {})

        predicted_word = None
        highest_probability = 0.0

        for following_word, probability in following_words.items():
            if probability > highest_probability:
                highest_probability = probability
                predicted_word = following_word

        return predicted_word , highest_probability

    def sample_next_word(self,current_word):
        probabilities = self.get_probabilities()
        following_words = probabilities.get(current_word, {})

        if not following_words:
            return None , 0.0

        words = []
        weights = []

        for following_word, probability in following_words.items():
            words.append(following_word)
            weights.append(probability)

        sampled_word = random.choices(words, weights=weights, k=1)[0]
        sampled_probability = following_words[sampled_word]

        return sampled_word, sampled_probability

    def generate_next_word(self,prompt, max_new_words=10):
        words = self.tokenizer.tokenize(prompt)
        if not words:
            return ""
        # words = [start_word]
        current_word = words[-1]

        for _ in range(max_new_words):
            next_word, probability = self.sample_next_word(current_word)

            if next_word is None:
                break
            if next_word == self.end_token:
                break
            words.append(next_word)

            current_word = next_word

        return " ".join(words)
