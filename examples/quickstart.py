"""A guided tour of the library API in one runnable file.

Run with:  python examples/quickstart.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from vectorlens import HashingEmbedder, SearchEngine

SOURCE = '''
"""Order processing for the storefront."""

from decimal import Decimal


def applyDiscountCode(subtotal: Decimal, code: str) -> Decimal:
    """Reduce a subtotal according to a promotional code."""
    table = {"WELCOME10": Decimal("0.10"), "SUMMER25": Decimal("0.25")}
    return subtotal * (1 - table.get(code, Decimal(0)))


class ShipmentRouter:
    """Chooses a carrier for each shipment."""

    def __init__(self, carriers: list[str]) -> None:
        self.carriers = carriers

    def route(self, weight_kg: float, express: bool) -> str:
        """Pick the cheapest carrier that can meet the delivery window."""
        if express:
            return self.carriers[0]
        return self.carriers[-1]

    def estimate_cost(self, weight_kg: float, distance_km: float) -> float:
        """Rough shipping cost before carrier-specific surcharges."""
        return 2.50 + weight_kg * 0.40 + distance_km * 0.02
'''


def main() -> None:
    with tempfile.TemporaryDirectory() as workspace:
        project = Path(workspace) / "storefront"
        project.mkdir()
        (project / "orders.py").write_text(SOURCE, encoding="utf-8")

        # 1. Index. The embedder is explicit so the example is reproducible.
        engine = SearchEngine(HashingEmbedder(256), seed=42)
        stats = engine.index_paths(project)
        print(f"Indexed {stats.chunks} chunks from {stats.files} file(s)\n")

        # 2. Search. Queries are phrases, not symbol names.
        for query in (
            "how is a promotional code applied",
            "choose a carrier for a shipment",
            "estimate the shipping price",
        ):
            print(f"query: {query!r}")
            for hit in engine.search(query, limit=2):
                print(f"   {hit.score:.4f}  {hit.chunk.qualname:38s} {hit.chunk.location}")
                print(f"           {hit.explain()}")
            print()

        # 3. Compare retrievers. Each mode isolates one half of the hybrid.
        print("same query, three retrievers:")
        for mode in ("lexical", "semantic", "hybrid"):
            top = engine.search("shipping cost estimate", limit=1, mode=mode)
            name = top[0].chunk.qualname if top else "(nothing)"
            print(f"   {mode:>9}: {name}")
        print()

        # 4. Persist and reload. Rankings must be identical afterwards.
        index_dir = Path(workspace) / "index"
        engine.save(index_dir)
        reloaded = SearchEngine.load(index_dir)
        before = [hit.chunk.chunk_id for hit in engine.search("carrier", 5)]
        after = [hit.chunk.chunk_id for hit in reloaded.search("carrier", 5)]
        print(f"round trip preserves ranking: {before == after}")

        # 5. Measure the approximate index against exact search.
        print(f"recall@5 of the vector index:  {reloaded.measure_recall(sample=10, limit=5):.0%}")


if __name__ == "__main__":
    main()
