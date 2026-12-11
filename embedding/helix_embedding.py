"""Helix-Lite H1 Multi-Band Embedding Module."""

import hashlib


class HelixEmbedding:
    """Multi-band embedding table for byte IDs (0-255) and motif IDs (256+)."""

    def __init__(self, vocab_size: int = 8448, embed_dim: int = 64, bottleneck_dim: int = 16):
        """Initialize bottleneck lookup parameters and embedding dimensions."""
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.bottleneck_dim = bottleneck_dim

        # Compact bottleneck table: (vocab_size, bottleneck_dim) stored as nested lists
        self.bottleneck = [
            [0.01 * ((token_id + dim_idx) % 7 - 3) for dim_idx in range(bottleneck_dim)]
            for token_id in range(vocab_size)
        ]

    def _byte_hash_band(self, token_id: int, band_size: int = 8):
        """Build a deterministic zero-parameter hash band for raw bytes (0-255)."""
        if not (0 <= token_id < 256):
            return [0.0] * band_size

        digest = hashlib.sha256(str(token_id).encode("utf-8")).digest()
        return [(digest[i % len(digest)] / 127.5) - 1.0 for i in range(band_size)]

    def _compute_band_slices(self):
        """Compute (start, end) index pairs for semantic, syntax, byte_hash, and control."""
        sem_len = self.embed_dim // 2
        syn_len = self.embed_dim // 4
        hash_len = self.embed_dim // 8
        ctrl_len = self.embed_dim - (sem_len + syn_len + hash_len)

        sem_slice = (0, sem_len)
        syn_slice = (sem_len, sem_len + syn_len)
        hash_slice = (sem_len + syn_len, sem_len + syn_len + hash_len)
        ctrl_slice = (sem_len + syn_len + hash_len, sem_len + syn_len + hash_len + ctrl_len)

        return {
            "semantic": sem_slice,
            "syntax": syn_slice,
            "byte_hash": hash_slice,
            "control": ctrl_slice,
        }

    def embed_token(self, token_id, control_value=0.0):
        """Assemble a 4-band embedding vector placed at each band's slice."""
        slices = self._compute_band_slices()
        vector = [0.0] * self.embed_dim
        latent = self.bottleneck[token_id]

        # 1. Semantic band (50% of embed_dim)
        sem_start, sem_end = slices["semantic"]
        for i in range(sem_start, sem_end):
            vector[i] = latent[i % self.bottleneck_dim]

        # 2. Syntax band (25% of embed_dim)
        syn_start, syn_end = slices["syntax"]
        for i in range(syn_start, syn_end):
            vector[i] = 0.5 * latent[i % self.bottleneck_dim]

        # 3. Byte-hash band (12.5% of embed_dim, active only for bytes 0..255)
        hash_start, hash_end = slices["byte_hash"]
        hash_band = self._byte_hash_band(token_id, band_size=hash_end - hash_start)
        for offset, val in enumerate(hash_band):
            vector[hash_start + offset] = val

        # 4. Control band (12.5% of embed_dim, runtime steering signal)
        ctrl_start, ctrl_end = slices["control"]
        for i in range(ctrl_start, ctrl_end):
            vector[i] = control_value

        return vector

    def embed_sequence(self, token_ids, control_value=0.0):
        """Embed a sequence of token IDs into a list of 4-band embedding vectors."""
        return [
            self.embed_token(token_id, control_value=control_value)
            for token_id in token_ids
        ]


if __name__ == "__main__":
    emb = HelixEmbedding(vocab_size=8448, embed_dim=2048, bottleneck_dim=256)
    slices = emb._compute_band_slices()
    print("Band slices (64-dim):", slices)

    # Inspect raw byte 49 ('1') vs motif 256 with a non-zero control signal
    vec_49 = emb.embed_token(49, control_value=0.25)
    vec_256 = emb.embed_token(256, control_value=0.25)

    h_start, h_end = slices["byte_hash"]
    c_start, c_end = slices["control"]
    print("Byte 49 hash slice:", [round(x, 3) for x in vec_49[h_start:h_end]])
    print("Motif 256 hash slice:", vec_256[h_start:h_end])
    print("Byte 49 control slice:", vec_49[c_start:c_end])

    sample_ids = [256, 32, 49, 51, 50]
    seq_vecs = emb.embed_sequence(sample_ids, control_value=0.1)
    print("Sequence length:", len(seq_vecs), "Vector dim:", len(seq_vecs[0]))
