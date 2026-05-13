import json

from embedding import EmbeddingModel
from vector_store import VectorStore
from query_expansion import QueryExpansion


# Load dataset
with open("../data/dataset.txt", "r", encoding="utf-8") as file:
    dataset = file.read()

text_chunks = dataset.split("\n\n")

# Initialize models
embedding_model = EmbeddingModel()
query_expander = QueryExpansion()

# Generate embeddings
embeddings = []

for chunk in text_chunks:
    embedding = embedding_model.generate_embedding(chunk)
    embeddings.append(embedding)

# Create vector store
dimension = len(embeddings[0])

vector_store = VectorStore(dimension)

vector_store.add_embeddings(embeddings, text_chunks)

# Benchmark Queries
queries = [
    "How does the system handle peak load?",
    "How is API security managed?",
    "How does the platform ensure reliability?"
]

benchmark_results = []

for query in queries:

    # Strategy A
    query_embedding_a = embedding_model.generate_embedding(query)

    results_a = vector_store.search(query_embedding_a)

    # Strategy B
    expanded_query = query_expander.expand_query(query)

    query_embedding_b = embedding_model.generate_embedding(expanded_query)

    results_b = vector_store.search(query_embedding_b)

    benchmark_results.append({
        "query": query,
        "expanded_query": expanded_query,
        "strategy_a": results_a,
        "strategy_b": results_b
    })

# Print formatted JSON
print(json.dumps(benchmark_results, indent=4))