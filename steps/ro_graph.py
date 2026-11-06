"""FalkorDBGraph that only sends GRAPH.RO_QUERY, for model-written Cypher."""
from langchain_falkordb import FalkorDBGraph


class Row(dict):
    """A result row with column names. row[0] still works (the schema refresh reads rows by position)."""
    def __getitem__(self, key):
        return list(self.values())[key] if isinstance(key, int) else super().__getitem__(key)


class ReadOnlyFalkorDBGraph(FalkorDBGraph):
    def query(self, query, params=None):
        res = self._graph.ro_query(query, params or {})
        # Name each column. The stock class returns bare rows like [[1]], and the QA chain's
        # answer step then says "I don't know" (seen 2026-11-06).
        cols = [h[1] for h in res.header]
        return [Row(zip(cols, row)) for row in res.result_set]
