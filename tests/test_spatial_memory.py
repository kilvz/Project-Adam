from project_adam.memory.spatial import SpatialMemory, GridCellLayer, PlaceCellField


class TestGridCellLayer:
    def test_init_defaults(self):
        gcl = GridCellLayer()
        assert gcl.n_modules == 8
        assert gcl.cells_per_module == 12
        assert gcl.n_cells == 96

    def test_encode_returns_correct_length(self):
        gcl = GridCellLayer()
        rates = gcl.encode(0.5, 0.5)
        assert len(rates) == 96

    def test_encode_returns_bounded_range(self):
        gcl = GridCellLayer()
        for x in (0.0, 0.5, 1.0, -0.5, 2.0):
            for y in (0.0, 0.5, 1.0, -0.5, 2.0):
                rates = gcl.encode(x, y)
                assert all(0.0 <= r <= 1.0 for r in rates)

    def test_encode_different_positions_different(self):
        gcl = GridCellLayer()
        r1 = gcl.encode(0.0, 0.0)
        r2 = gcl.encode(1.0, 1.0)
        assert r1 != r2

    def test_scales_monotonic(self):
        gcl = GridCellLayer(min_scale=0.3, max_scale=3.0)
        for i in range(1, len(gcl.scales)):
            assert gcl.scales[i] > gcl.scales[i - 1]


class TestPlaceCellField:
    def test_init_defaults(self):
        pcf = PlaceCellField()
        assert pcf.n_cells == 64
        assert pcf.sigma == 0.3

    def test_encode_returns_correct_length(self):
        pcf = PlaceCellField(n_cells=32)
        rates = pcf.encode(0.5, 0.5)
        assert len(rates) == 32

    def test_encode_peak_at_centre(self):
        pcf = PlaceCellField(n_cells=1, sigma=1.0)
        pcf._centres = [(0.5, 0.5)]
        r_centre = pcf.encode(0.5, 0.5)[0]
        r_far = pcf.encode(10.0, 10.0)[0]
        assert r_centre > r_far

    def test_add_landmark_stores_position(self):
        pcf = PlaceCellField()
        pcf.add_landmark("kitchen", 1.0, 2.0)
        assert pcf.get_landmark("kitchen") == (1.0, 2.0)

    def test_get_landmark_nonexistent(self):
        pcf = PlaceCellField()
        assert pcf.get_landmark("ghost") is None

    def test_add_landmark_case_insensitive(self):
        pcf = PlaceCellField()
        pcf.add_landmark("Kitchen", 1.0, 2.0)
        assert pcf.get_landmark("kitchen") == (1.0, 2.0)

    def test_decode_returns_centre_for_point_activity(self):
        pcf = PlaceCellField(n_cells=3, sigma=0.5)
        pcf._centres = [(0.0, 0.0), (1.0, 0.0), (0.5, 0.5)]
        activity = [0.0, 1.0, 0.0]
        x, y = pcf.decode(activity)
        assert abs(x - 1.0) < 0.01
        assert abs(y - 0.0) < 0.01

    def test_decode_all_zero_returns_origin(self):
        pcf = PlaceCellField()
        x, y = pcf.decode([0.0] * 64)
        assert x == 0.0
        assert y == 0.0

    def test_closest_landmark(self):
        pcf = PlaceCellField()
        pcf.add_landmark("a", 0.0, 0.0)
        pcf.add_landmark("b", 5.0, 5.0)
        name, pos = pcf.closest_landmark(0.1, 0.1)
        assert name == "a"

    def test_all_landmarks(self):
        pcf = PlaceCellField()
        pcf.add_landmark("a", 1.0, 2.0)
        pcf.add_landmark("b", 3.0, 4.0)
        lm = pcf.all_landmarks()
        assert lm == {"a": (1.0, 2.0), "b": (3.0, 4.0)}


class TestMetricSpatialMemory:
    def test_init_has_metric_layers(self):
        sm = SpatialMemory()
        assert hasattr(sm, "grid_cells")
        assert hasattr(sm, "place_cells")
        assert hasattr(sm, "_estimated_position")
        assert sm.get_position() == (0.0, 0.0)

    def test_set_position(self):
        sm = SpatialMemory()
        sm.set_position(1.0, 2.0)
        assert sm.get_position() == (1.0, 2.0)

    def test_path_integrate(self):
        sm = SpatialMemory()
        sm.set_position(0.0, 0.0)
        sm.path_integrate(1.5, -0.5)
        x, y = sm.get_position()
        assert abs(x - 1.5) < 0.01
        assert abs(y + 0.5) < 0.01

    def test_path_integrate_accumulates(self):
        sm = SpatialMemory()
        sm.set_position(0.0, 0.0)
        sm.path_integrate(1.0, 0.0)
        sm.path_integrate(0.0, 2.0)
        x, y = sm.get_position()
        assert abs(x - 1.0) < 0.01
        assert abs(y - 2.0) < 0.01

    def test_get_position_encoding_returns_dict(self):
        sm = SpatialMemory()
        sm.set_position(0.3, 0.7)
        enc = sm.get_position_encoding()
        assert "grid" in enc
        assert "place" in enc
        assert "position" in enc
        assert len(enc["grid"]) == 96
        assert len(enc["place"]) == 64
        assert enc["position"] == (0.3, 0.7)

    def test_add_landmark_uses_current_position(self):
        sm = SpatialMemory()
        sm.set_position(2.0, 3.0)
        sm.add_landmark("office")
        assert sm.place_cells.get_landmark("office") == (2.0, 3.0)

    def test_add_landmark_explicit_position(self):
        sm = SpatialMemory()
        sm.add_landmark("office", x=5.0, y=6.0)
        assert sm.place_cells.get_landmark("office") == (5.0, 6.0)

    def test_decode_position_from_place_cells(self):
        sm = SpatialMemory()
        activity = [0.0] * 64
        x, y = sm.decode_position_from_place_cells(activity)
        assert x == 0.0
        assert y == 0.0

    def test_metric_and_symbolic_coexist(self):
        """Metric layer does not interfere with symbolic triple store."""
        sm = SpatialMemory()
        sm.set_position(1.0, 1.0)
        sm.add("Cat", "above", "Mat")
        assert sm.get_position() == (1.0, 1.0)
        assert len(sm.query("Cat")) >= 1

    def test_consolidate_replays_trajectories(self):
        sm = SpatialMemory()
        for i in range(5):
            sm.path_integrate(0.1, 0.2)
        sm.consolidate()
        # Should not crash — trajectory replay is best-effort

    def test_consolidate_without_history_is_noop(self):
        sm = SpatialMemory()
        sm.consolidate()  # No position history — should be noop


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
