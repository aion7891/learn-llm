from whitespace import WhitespaceTokenizer
class SimpleTokenizer:
    def __init__(self):
        self.word_to_id = {}
        self.id_to_word = {}
        self.whitespace = WhitespaceTokenizer()

    def fit(self, sentences):
        for sentence in sentences:
            words = self.whitespace.tokenize(sentence)
            for word in words:
                if word not in self.word_to_id:
                    new_id = len(self.word_to_id)
                    self.word_to_id[word] = new_id
                    self.id_to_word[new_id] = word
                    
    def encode(self, sentence):
        words = self.whitespace.tokenize(sentence)
        return [self.word_to_id[word] for word in words]

    def decode(self, token_ids):
        words =  [self.id_to_word[token_id] for token_id in token_ids]
        return ' '.join(words)