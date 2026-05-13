from embedding import EmbeddingModel
from vector_store import VectorStore
from query_expansion import QueryExpansion


# Load dataset
with open("../data/dataset.txt", "r", encoding="utf-8") as file:
    dataset = file.read()

# Split into chunks
text_chunks = dataset.split("\n\n")

# Initialize embedding model
embedding_model = EmbeddingModel()

# Generate embeddings
embeddings = []

for chunk in text_chunks:
    embedding = embedding_model.generate_embedding(chunk)
    embeddings.append(embedding)

# Create vector store
dimension = len(embeddings[0])

vector_store = VectorStore(dimension)

vector_store.add_embeddings(embeddings, text_chunks)

# Original Query
query = "How does the system handle peak load?"

# -----------------------------
# Strategy A: Raw Vector Search
# -----------------------------
query_embedding_a = embedding_model.generate_embedding(query)

results_a = vector_store.search(query_embedding_a)

# -----------------------------
# Strategy B: Query Expansion
# -----------------------------
query_expander = QueryExpansion()

expanded_query = query_expander.expand_query(query)

print("\nExpanded Query:")
print(expanded_query)

query_embedding_b = embedding_model.generate_embedding(expanded_query)

results_b = vector_store.search(query_embedding_b)

# -----------------------------
# Print Results
# -----------------------------

print("\n==============================")
print("Strategy A - Raw Vector Search")
print("==============================\n")

for i, result in enumerate(results_a, 1):
    print(f"{i}. {result}\n")

print("\n===================================")
print("Strategy B - AI Enhanced Retrieval")
print("===================================\n")

for i, result in enumerate(results_b, 1):
    print(f"{i}. {result}\n")