
class TextGenerator:
    def __init__(self, strategy, tokenizer , end_token= "<END>"):
        self.strategy = strategy
        self.tokenizer = tokenizer
        self.end_token = end_token

    def generate_next_word(self, prompt , max_new_words=10):
        words = self.tokenizer.tokenize(prompt)

        if len(words) < 2:
            raise ValueError("The prompt must contain at least two words.")

        for _ in range(max_new_words):
            first_word = words[-2]
            second_word = words[-1]

            next_word,probability,source = self.strategy.sample_next_word(first_word, second_word)

            if next_word is None or next_word == self.end_token:
                break

            words.append(next_word)
        return " ".join(words)