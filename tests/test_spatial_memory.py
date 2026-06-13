from project_adam.memory.spatial import SpatialMemory


class TestSpatialMemory:
    def test_init_empty(self):
        sm = SpatialMemory()
        assert sm._triples == []
        assert sm._conflicts == []

    def test_add_valid_relation(self):
        sm = SpatialMemory()
        sm.add("Cat", "above", "Mat")
        results = sm.query("Cat")
        assert len(results) >= 1
        assert ("above", "mat") in results or ("above", "mat") in [r[:2] for r in results]

    def test_add_invalid_relation_ignored(self):
        sm = SpatialMemory()
        sm.add("Cat", "loves", "Mat")
        assert sm._triples == []

    def test_add_stores_inverse(self):
        sm = SpatialMemory()
        sm.add("Cat", "above", "Mat")
        q = sm.query("mat")
        assert len(q) >= 1

    def test_add_creates_conflict(self):
        sm = SpatialMemory()
        sm.add("Cat", "above", "Mat")
        sm.add("Cat", "below", "Mat")
        assert len(sm._conflicts) == 1

    def test_conflicts_returns_copy(self):
        sm = SpatialMemory()
        sm.add("A", "above", "B")
        sm.add("A", "below", "B")
        c = sm.conflicts()
        c.clear()
        assert len(sm.conflicts()) == 1

    def test_query_by_entity(self):
        sm = SpatialMemory()
        sm.add("A", "above", "B")
        sm.add("A", "left", "C")
        results = sm.query("A")
        # Each add stores 2 triples (original + inverse)
        assert len(results) == 4

    def test_query_by_relation(self):
        sm = SpatialMemory()
        sm.add("A", "above", "B")
        sm.add("C", "above", "D")
        results = sm.query("A", "above")
        # ("a", "above", "b") matches; inverse ("b", "below", "a") does not match "above"
        assert len(results) == 1

    def test_query_empty(self):
        sm = SpatialMemory()
        assert sm.query("Ghost") == []

    def test_traverse_one_hop(self):
        sm = SpatialMemory()
        sm.add("Room", "contains", "Table")
        sm.add("Table", "above", "Floor")
        results = sm.traverse("Table", "above")
        assert len(results) >= 1

    def test_traverse_max_hops_limits_depth(self):
        sm = SpatialMemory()
        sm.add("A", "near", "B")
        sm.add("B", "near", "C")
        results = sm.traverse("A", "near", max_hops=1)
        # depth 0: A→B, depth 1: B→A (inverse through near) and B→C
        assert len(results) >= 2

    def test_traverse_no_results(self):
        sm = SpatialMemory()
        assert sm.traverse("Ghost", "near") == []

    def test_extract_from_text_parses_triple(self):
        sm = SpatialMemory()
        result = sm.extract_from_text("The cat is above the mat")
        assert len(result) >= 1

    def test_extract_from_text_returns_rels_when_no_triple(self):
        sm = SpatialMemory()
        result = sm.extract_from_text("above and below and near")
        assert isinstance(result, list)

    def test_consolidate_prunes_too_many(self):
        sm = SpatialMemory()
        for i in range(250):
            sm.add(f"E{i}", "near", f"E{i+1}")
        sm.consolidate()
        assert len(sm._triples) <= 200

    def test_no_false_contradiction_symmetric(self):
        sm = SpatialMemory()
        sm.add("A", "near", "B")
        sm.add("B", "near", "A")
        assert len(sm._conflicts) == 0
