import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))

from embedding import EmbeddingModel
from query_expansion import QueryExpansion


def test_embedding_generation():

    model = EmbeddingModel()

    embedding = model.generate_embedding("test query")

    assert len(embedding) > 0


def test_query_expansion():

    expander = QueryExpansion()

    expanded_query = expander.expand_query(
        "How does the system handle peak load?"
    )

    assert "scalability" in expanded_query


def test_query_expansion_returns_string():

    expander = QueryExpansion()

    expanded_query = expander.expand_query(
        "API security"
    )

    assert isinstance(expanded_query, str)