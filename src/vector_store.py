import faiss
import numpy as np


class VectorStore:
    def __init__(self, dimension):
        self.index = faiss.IndexFlatL2(dimension)
        self.text_chunks = []

    def add_embeddings(self, embeddings, texts):
        embeddings_array = np.array(embeddings).astype('float32')
        self.index.add(embeddings_array)
        self.text_chunks.extend(texts)

    def search(self, query_embedding, top_k=3):
        query_array = np.array([query_embedding]).astype('float32')

        distances, indices = self.index.search(query_array, top_k)

        results = []

        for idx in indices[0]:
            results.append(self.text_chunks[idx])

        return results