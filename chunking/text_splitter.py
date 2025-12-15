

def split_text_into_chunks(
    documents,
    chunk_size=500,
    overlap=100
):

    chunks = []
    chunk_id = 0

    for doc in documents:
        words = doc["text"].split()
        total_words = len(words)

        start = 0
        while start < total_words:
            end = start + chunk_size
            chunk_words = words[start:end]

            chunk_text = " ".join(chunk_words)

            chunks.append(
                {
                    "text": chunk_text,
                    "source": doc["source"],
                    "page": doc["page"],
                    "chunk_id": chunk_id,
                }
            )

            chunk_id += 1
            start += chunk_size - overlap

    return chunks
