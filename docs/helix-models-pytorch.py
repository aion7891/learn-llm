import hashlib
import torch
import torch.nn as nn


class PyTorchHelixEmbedding(nn.Module):
    """PyTorch 4-band bottleneck embedding layer for large corpora."""

    def __init__(self, vocab_size=8448, embed_dim=2048, bottleneck_dim=256):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.bottleneck_dim = bottleneck_dim

        sem_len = embed_dim // 2
        syn_len = embed_dim // 4
        hash_len = embed_dim // 8
        ctrl_len = embed_dim - (sem_len + syn_len + hash_len)

        self.slices = {
            "semantic": (0, sem_len),
            "syntax": (sem_len, sem_len + syn_len),
            "byte_hash": (sem_len + syn_len, sem_len + syn_len + hash_len),
            "control": (sem_len + syn_len + hash_len, embed_dim),
        }

        self.bottleneck = nn.Embedding(vocab_size, bottleneck_dim)
        self.semantic_proj = nn.Linear(bottleneck_dim, sem_len, bias=False)
        self.syntax_proj = nn.Linear(bottleneck_dim, syn_len, bias=False)

        # Precompute fixed byte-hash table for IDs 0..255; motifs (256+) stay 0.0
        hash_table = torch.zeros(vocab_size, hash_len, dtype=torch.float32)
        for tid in range(min(256, vocab_size)):
            digest = hashlib.sha256(str(tid).encode("utf-8")).digest()
            vals = [(digest[i % len(digest)] / 127.5) - 1.0 for i in range(hash_len)]
            hash_table[tid] = torch.tensor(vals, dtype=torch.float32)
        self.register_buffer("byte_hash_table", hash_table)

    def forward(self, token_ids, control_value=0.0):
        # token_ids shape: [batch, seq_len]
        latent = self.bottleneck(token_ids)
        sem_vec = self.semantic_proj(latent)
        syn_vec = self.syntax_proj(latent)
        hash_vec = self.byte_hash_table[token_ids]

        ctrl_start, ctrl_end = self.slices["control"]
        ctrl_len = ctrl_end - ctrl_start
        ctrl_vec = torch.full(
            (*token_ids.shape, ctrl_len),
            float(control_value),
            device=token_ids.device,
            dtype=sem_vec.dtype,
        )
        return torch.cat([sem_vec, syn_vec, hash_vec, ctrl_vec], dim=-1)


def run_h0_to_h1(tokenizer, text, embed_dim=64, bottleneck_dim=16, control_value=0.25):
    """End-to-end bridge from H0 token IDs to H1 4-band tensor embeddings."""
    ids = tokenizer.encode(text)
    id_tensor = torch.tensor([ids], dtype=torch.long)  # [1, seq_len]
    model = PyTorchHelixEmbedding(
        vocab_size=tokenizer.byte_offset + len(tokenizer.motif_to_id),
        embed_dim=embed_dim,
        bottleneck_dim=bottleneck_dim,
    )
    out = model(id_tensor, control_value=control_value)
    return ids, out
