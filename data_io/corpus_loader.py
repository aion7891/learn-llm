
class CorpusLoader:
    def __init__(self,filename):
        self.filename = filename

    def load_sentences(self):
        sentences = []
        with open(self.filename, "r", encoding="utf-8") as file:
            for line in file:
                # Remove surrounding spaces and the newline.
                sentence = line.strip()

                # Skip empty or whitespace-only lines.
                if not sentence:
                    continue

                sentences.append(sentence)

        # Reject a file with no usable sentences.
        if not sentences:
            raise ValueError("The corpus file contains no sentences.")

        return sentences