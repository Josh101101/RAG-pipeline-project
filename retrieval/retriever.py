class Retriever:
    def __init__(self, vector_store, embedder, top_k=5):
        self.vector_store = vector_store
        self.embedder = embedder
        self.top_k = top_k

    def retrieve(self, query):
        query_embedding = self.embedder.embed_texts([query])
        results = self.vector_store.search(query_embedding, self.top_k)
        return results
