from embedding.helix_embedding import HelixEmbedding
from tokenization.helix_bmt import HelixTokenizer


def run_h0_to_h1_pure_python(text, eta=0.45, embed_dim=2048, bottleneck_dim=256, control_value=0.25):
    """Encode text with H0 and map resulting token IDs into H1 multi-band vectors."""
    tokenizer = HelixTokenizer()
    tokenizer.fit([text, "pay 1947 now", "email id is : nish@gmail"])

    token_ids = tokenizer.encode(text, eta=eta)
    vocab_size = tokenizer.byte_offset + len(tokenizer.motif_to_id)

    embedder = HelixEmbedding(
        vocab_size=vocab_size,
        embed_dim=embed_dim,
        bottleneck_dim=bottleneck_dim,
    )
    vectors = embedder.embed_sequence(token_ids, control_value=control_value)
    return token_ids, vectors


if __name__ == "__main__":
    sample_text = "pay nis@gmail with 132"
    ids, seq_vectors = run_h0_to_h1_pure_python(sample_text)

    print("🔢 Token IDs:", ids)

    for ids , vec in zip(ids ,seq_vectors):
        print(ids ,"-->" ,vec[:8],'....' ,vec[-3:])
    print("📐 Sequence count:", len(seq_vectors), "| Vector width:", len(seq_vectors[0]))
