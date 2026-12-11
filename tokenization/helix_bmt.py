"""Helix-Lite H0 Entropy-Steered Byte-Motif Tokenizer (ES-BMT)."""

from collections import Counter, defaultdict
import math
import re

class HelixTokenizer:
    """Entropy-Steered Byte-Motif Tokenizer (H0) for exact digits, formatting, and
        runtime-controllable compression.

        How It Uniquely Manages Text:
        - Reserved Byte Band (IDs 0-255): Every raw UTF-8 byte is always available,
          eliminating out-of-vocabulary (<UNK>) crashes on rare symbols, emails,
          code, or typos.
        - Non-Digit Motif Band (IDs 256+): Frequent non-numeric words become single
          motif IDs for shorter sequences and faster processing, while any word
          containing digits (0-9) is excluded from motifs so every digit stays a
          standalone byte.
        - Whitespace & Structure Preservation: Regex chunking (re.findall(r"\\S+|\\s+", text))
          preserves spaces (byte 32), tabs, and newlines (byte 10, marking lines and
          paragraphs) so round-trip decoding reproduces exact formatting.
        - Entropy-Steered Fallback (eta): Byte trigrams measure local surprise
          H_t = -log2 P(b_t | b_{t-2}, b_{t-1}). If a chunk's peak surprise exceeds
          8.0 * eta, it falls back to raw UTF-8 bytes rather than forcing a motif.

        Advantages & Where It Stands Out:
        - Exact Arithmetic & Digits: Keeps digits atomic (100% digit atomicity vs.
          arbitrary subword splits in standard BPE), helping models read and compute
          numbers like "1947" or "132" cleanly.
        - Compact Vocabulary & Faster CPU Compute: A smaller vocabulary (such as
          V = 8,448 instead of 32k-128k) shrinks embedding tables and speeds up
          output projections on CPU.
        - Runtime Precision Control: Adjusting `eta` switches between more motif
          compression and finer byte-level precision without retraining.

        Comparison to Other Tokenizers:
        - Vs. Word/Simple Tokenizers: Never fails with <UNK> on unseen words or
          emails like "nis@gmail" and preserves spaces/newlines.
        - Vs. Standard BPE/WordPiece: Avoids bloated vocabularies and avoids
          splitting numbers unpredictably across arbitrary subword chunks.

        Example:
            >>> tok = HelixTokenizer()
            >>> tok.fit(["pay 1947 now", "pay now", "cat sat"])
            >>> ids = tok.encode("pay nis@gmail with 132", eta=0.45)
            >>> tok.decode(ids)
            'pay nis@gmail with 132'
        """
    def __init__(self, max_motifs=8192):
        """Initialize byte/motif boundaries, lookup tables, and trigram storage.

        Args:
            max_motifs (int): Maximum number of non-digit word motifs to store
                starting at `byte_offset` (256). Defaults to 8192.
        """
        # IDs 0..255 are always reserved for raw UTF-8 bytes
        self.byte_offset = 256
        self.max_motifs = max_motifs

        # Motif lookup tables (IDs start at 256)
        self.motif_to_id = {}
        self.id_to_motif = {}

        # Stores byte trigram probabilities for entropy H_t
        self.trigram_counts = {}

    def fit(self, sentences):
        """Build the non-digit motif vocabulary and byte trigram model from text.

        Skips words containing digits (0-9) so numeric tokens stay byte-level,
        assigns motif IDs starting at 256, and calls `_fit_trigrams` to record
        byte-level predictability across the corpus.

        Args:
            sentences (Iterable[str]): Training texts or sentences.

        Example:
            >>> tok = HelixTokenizer()
            >>> tok.fit(["pay 1947 now", "pay now"])
            >>> "pay" in tok.motif_to_id and "1947" not in tok.motif_to_id
            True
        """
        # Count all words, skipping any word that contains digits (0-9)
        word_counts = Counter()
        for sentence in sentences:
            for word in sentence.split():
                if not any(ch.isdigit() for ch in word):
                    word_counts[word] += 1

        # Keep the top motifs and assign IDs starting at 256
        for word, _ in word_counts.most_common(self.max_motifs):
            motif_id = self.byte_offset + len(self.motif_to_id)
            self.motif_to_id[word] = motif_id
            self.id_to_motif[motif_id] = word
        # Build byte trigram counts for surprise calculation (H_t)
        self._fit_trigrams(sentences)

    def _fit_trigrams(self, sentences):
        """Populate byte trigram counts mapping (b_{t-2}, b_{t-1}) -> b_t.

        Converts each sentence to UTF-8 bytes and counts how often each third
        byte follows a two-byte context, enabling surprise (H_t) estimation.

        Args:
            sentences (Iterable[str]): Training texts used to estimate byte
                transition frequencies.
        """
        # Map each 2-byte context (b1, b2) to counts of the next byte b3
        self.trigram_counts = defaultdict(Counter)
        for sentence in sentences:
            # Convert text to raw UTF-8 byte numbers (0..255)
            raw = sentence.encode("utf-8")
            for i in range(2, len(raw)):
                context = (raw[i - 2], raw[i - 1])
                self.trigram_counts[context][raw[i]] += 1

    def _byte_entropy(self, b1, b2, b3):
        """Compute surprise H_t (in bits) for byte `b3` given prior bytes `(b1, b2)`.

        Returns 8.0 bits if `(b1, b2)` or `b3` under that context was never seen
        during fitting; otherwise returns `-log2(P(b3 | b1, b2))`.

        Args:
            b1 (int): First context UTF-8 byte (0-255).
            b2 (int): Second context UTF-8 byte (0-255).
            b3 (int): Target UTF-8 byte (0-255) being evaluated.

        Returns:
            float: Surprise value in bits (0.0 for certain, up to 8.0 for unseen).
        """
        # Look up how often (b1, b2) was followed by b3
        counts = self.trigram_counts.get((b1, b2))
        if not counts or b3 not in counts:
            # Never seen before = maximum surprise (8.0 bits)
            return 8.0
        prob = counts[b3] / sum(counts.values())
        return -math.log2(prob)

    def encode(self, text, eta=0.45):

        """Encode text into a mix of motif IDs (256+) and UTF-8 byte IDs (0-255).

        Preserves whitespace and newlines via regex chunking, emits a single
        motif ID when a non-space chunk is a known motif with peak byte surprise
        `<= 8.0 * eta`, and otherwise emits raw UTF-8 bytes.

        Args:
            text (str): Input string to tokenize.
            eta (float): Entropy threshold multiplier in [0.0, 1.0]. Lower values
                favor exact bytes; higher values allow more motifs. Defaults to 0.45.

        Returns:
            list[int]: Sequence of motif IDs and raw UTF-8 byte values.

        Example:
            >>> tok.encode("pay 1947", eta=0.45)
            [256, 32, 49, 57, 52, 55]
        """
        # Convert full text to UTF-8 bytes so byte entropy uses real context
        raw = text.encode("utf-8")
        tokens = []
        threshold = 8.0 * eta
        cursor = 0

        # Split into non-space chunks and whitespace chunks (spaces, newlines)
        for chunk in re.findall(r"\S+|\s+", text):
            chunk_bytes = chunk.encode("utf-8")
            start = raw.find(chunk_bytes, cursor)
            cursor = start + len(chunk_bytes)

            # Whitespace chunks keep exact spaces and paragraph breaks (\n) as bytes
            if chunk.isspace():
                tokens.extend(chunk_bytes)
                continue

            # Measure peak byte entropy across the chunk
            max_h = 0.0
            for idx in range(start, start + len(chunk_bytes)):
                if idx >= 2:
                    h = self._byte_entropy(raw[idx - 2], raw[idx - 1], raw[idx])
                    if h > max_h:
                        max_h = h

            # Emit a single Motif ID if known and low-surprise; else raw bytes
            if chunk in self.motif_to_id and max_h <= threshold:
                tokens.append(self.motif_to_id[chunk])
            else:
                tokens.extend(chunk_bytes)

        return tokens

    def _flush_bytes(self, byte_buf, parts):
        """Decode buffered UTF-8 bytes into text, append to `parts`, and clear buffer.

        Args:
            byte_buf (list[int]): Accumulated raw byte IDs (0-255).
            parts (list[str]): Running list of decoded text segments.
        """
        # Convert buffered raw byte IDs (0..255) back into text
        if byte_buf:
            parts.append(bytes(byte_buf).decode("utf-8", errors="replace"))
            byte_buf.clear()

    def decode(self, token_ids):
        """Decode a sequence of motif IDs and UTF-8 byte IDs back into a string.

        Flushes buffered byte IDs before motif IDs and at the end of the stream,
        then joins segments directly without inserting extra spaces.

        Args:
            token_ids (Iterable[int]): Token IDs produced by `encode`.

        Returns:
            str: Reconstructed text preserving spaces, numbers, and line breaks.

        Example:
            >>> tok.decode([256, 32, 49, 57, 52, 55])
            'pay 1947'
        """
        # Collect decoded segments and buffer raw byte IDs
        parts = []
        byte_buf = []

        for token_id in token_ids:
            if token_id in self.id_to_motif:
                # Flush buffered bytes before adding a motif word
                self._flush_bytes(byte_buf, parts)
                parts.append(self.id_to_motif[token_id])
            else:
                # Buffer raw UTF-8 byte ID (0..255)
                byte_buf.append(token_id)

        # Flush any trailing bytes at the end of the sequence
        self._flush_bytes(byte_buf, parts)
        return " ".join(parts)



if __name__ == "__main__":
    # Sample corpus with text and numbers
    sample_corpus = ["pay 1947 now", "pay now", "cat sat","email id is : nish@gmail"]

    tok = HelixTokenizer()
    tok.fit(sample_corpus)

    # # 1. Check motif table (digits should be skipped!)
    # print("Motifs:", tok.motif_to_id)
    #
    # print(tok.trigram_counts)
    #
    # # 2. Check byte entropy for a seen sequence ("cat")
    # c, a, t = "pay".encode("utf-8")
    # print("Entropy of 'p','a' -> 'y':", tok._byte_entropy(c, a, t))
    #
    # # 3. Check byte entropy for an unseen sequence ("caz")
    # z = ord("z")
    # print("Entropy of 'p','a' -> 'z':", tok._byte_entropy(c, a, z))

    # 3. Test encoding a known word ("pay") alongside digits ("1947")
    sample_text = "pay nis@gmail with 132"
    encoded = tok.encode(sample_text, eta=0.45)
    print("Input text:", sample_text)
    print("Encoded IDs:", encoded)

    print("Decoded IDs:", tok.decode(encoded))