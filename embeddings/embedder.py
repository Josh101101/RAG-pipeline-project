from sentence_transformers import SentenceTransformer

class HFEmbedder:
    def __init__(self, model_name="Qwen/Qwen3-Embedding-0.6B"):
        self.model = SentenceTransformer(
            model_name,
            trust_remote_code=True
        )

    def embed_texts(self, texts, batch_size=16):
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
            normalize_embeddings=True
        )
        return embeddings
