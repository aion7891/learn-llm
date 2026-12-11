# Helix-Lite H1: Multi-Band Bottleneck Embeddings 🧠

## 1. Vocabulary & Explicit Dimensions 📐
- **Total Vocabulary (`V`):** `8,448` token IDs (`0–255` reserved for raw UTF-8 bytes; `256–8,447` for up to `8,192` non-digit word motifs).
- **Bottleneck Rank (`d_b`):** `256` latent dimensions per token (used in the prototype with `vocab_size=8448`, `embed_dim=64`, `bottleneck_dim=16` for fast inspection).
- **Full Embedding Width (`D`):** `2,048` dimensions per token, organized into **4 bands**:
  1. **Semantic Band:** `1,024` dims (`0..1023`) — learned word/motif meaning.
  2. **Syntax / Structure Band:** `512` dims (`1024..1535`) — structural and grammatical/code cues.
  3. **Byte-Hash Band:** `256` dims (`1536..1791`) — deterministic SHA-256 byte fingerprint for `0–255` (`0` stored parameters; zeroed `[0.0]` for motifs `256+`).
  4. **Control Band:** `256` dims (`1792..2047`) — runtime task/mode/steering signals.
  - *Check:* `1,024 + 512 + 256 + 256 = 2,048` total dimensions.

## 2. How Embedding Works 🔄
1. **Tokenization (H0):** `HelixTokenizer.encode()` outputs motif IDs (`256+`) and raw byte IDs (`0–255`), preserving spaces (`32`), newlines (`10`), and standalone digits (`48–57`).
2. **Bottleneck Lookup:** Each `token_id` indexes a compact `(8,448 x 256)` latent table instead of a giant direct table.
3. **Band Assembly:** Latent features project into the learned bands while raw bytes (`0–255`) also receive their deterministic byte-hash values in the byte-hash band.
4. **Sequence Output:** `embed_sequence(token_ids)` maps a token ID list of length `T` into `T` vectors of width `D`.

## 3. Key Advantages ⚡
- **Parameter Savings:** A naive `32,000 x 2,048` table holds `65,536,000` (`65.5M`) parameters, whereas an `8,448 x 256` bottleneck (`2,162,688` entries) plus band projections stays around `~2.56M–2.62M` parameters.
- **Digit & Byte Distinctness:** Because digits like `'1'` (`49`), `'3'` (`51`), and `'2'` (`50`) stay separate bytes and receive distinct byte-hash signals, numeric tokens remain distinguishable from the start.
- **Modular Band Control:** Separating semantic, syntax, byte-hash, and control slices lets each band specialize without clobbering other signals.
