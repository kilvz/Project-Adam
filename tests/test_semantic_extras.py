from project_adam.memory.semantic import SemanticMemory


class TestSemanticGraph:
    def test_add_edge(self):
        sm = SemanticMemory()
        aid = sm.add("person", "Alice is friendly")
        bid = sm.add("person", "Bob is kind")
        sm.add_edge(aid, "knows", bid)
        related = sm.get_related(aid)
        assert len(related) >= 1

    def test_get_related_empty(self):
        sm = SemanticMemory()
        assert sm.get_related("999") == []

    def test_get_related_by_relation(self):
        sm = SemanticMemory()
        a = sm.add("fruit", "Apple is sweet")
        b = sm.add("fruit", "Banana is yellow")
        c = sm.add("fruit", "Cherry is red")
        sm.add_edge(a, "similar", b)
        sm.add_edge(a, "similar", c)
        related = sm.get_related(a, "similar")
        assert len(related) == 2

    def test_get_related_reverse(self):
        sm = SemanticMemory()
        a = sm.add("a", "Entity A")
        b = sm.add("b", "Entity B")
        sm.add_edge(a, "contains", b)
        related = sm.get_related(b)
        assert len(related) >= 1


class TestSemanticExtractFacts:
    def test_extract_name(self):
        sm = SemanticMemory()
        facts = sm.extract_facts("my name is Alice")
        assert ("name", "my name is alice") in facts

    def test_extract_location(self):
        sm = SemanticMemory()
        facts = sm.extract_facts("i live in New York")
        assert len(facts) >= 1
        assert facts[0][0] == "location"

    def test_extract_age(self):
        sm = SemanticMemory()
        facts = sm.extract_facts("i am 25 years old")
        assert ("age", "i am 25 years old") in facts

    def test_extract_preference(self):
        sm = SemanticMemory()
        facts = sm.extract_facts("my favorite color is blue")
        assert len(facts) >= 1

    def test_extract_likes(self):
        sm = SemanticMemory()
        facts = sm.extract_facts("i like pizza")
        assert len(facts) >= 1

    def test_extract_dislikes(self):
        sm = SemanticMemory()
        facts = sm.extract_facts("i don't like spiders")
        assert len(facts) >= 1

    def test_extract_returns_empty_for_questions(self):
        sm = SemanticMemory()
        facts = sm.extract_facts("What is your name?")
        assert facts == []

    def test_extract_returns_empty_for_empty(self):
        sm = SemanticMemory()
        assert sm.extract_facts("") == []


class TestSemanticExtractTopics:
    def test_extract_topics_no_embedder(self):
        sm = SemanticMemory()
        sm.embedder = None
        topics = sm.extract_topics("Alice loves gardening and cooking")
        assert isinstance(topics, list)
        assert len(topics) > 0

    def test_extract_topics_removes_stopwords(self):
        sm = SemanticMemory()
        sm.embedder = None
        topics = sm.extract_topics("the and is a for")
        assert topics == []

    def test_extract_topics_short_words_removed(self):
        sm = SemanticMemory()
        sm.embedder = None
        topics = sm.extract_topics("hi go no")
        assert topics == []


class TestSemanticCrossUserDistill:
    def test_distill_cross_user(self):
        sm = SemanticMemory()
        profiles = {
            "alice": {"topics": {"gardening": 5, "cooking": 3}},
            "bob": {"topics": {"gardening": 2, "sports": 4}},
        }
        result = sm.cross_user_distill(profiles)
        assert len(result) >= 1
        assert result[0][0] == "gardening"

    def test_distill_no_common_topics(self):
        sm = SemanticMemory()
        profiles = {
            "alice": {"topics": {"a": 1}},
            "bob": {"topics": {"b": 1}},
        }
        result = sm.cross_user_distill(profiles)
        assert result == []


class TestSemanticPhraseCluster:
    def test_phrase_cluster_no_embedder(self):
        sm = SemanticMemory()
        sm.embedder = None
        phrases = ["hello", "world", "test"]
        result = sm.phrase_cluster(phrases)
        assert result == phrases[:10]

    def test_phrase_cluster_empty(self):
        sm = SemanticMemory()
        result = sm.phrase_cluster([])
        assert result == []


class TestSemanticConsolidate:
    def test_consolidate_removes_low_count(self):
        sm = SemanticMemory()
        aid = sm.add("test", "Single observation")
        # Change to low count
        sm.schemas[aid]["observed_count"] = 1
        sm.schemas[aid]["facts"] = ["Single observation"]
        sm.consolidate()
        assert aid not in sm.schemas

    def test_consolidate_keeps_high_count(self):
        sm = SemanticMemory()
        sm.embedder = None
        aid = sm.add("test", "First observation")
        # Consolidation prunes schemas that were observed only once; this one
        # was observed twice and must survive.
        sm.schemas[aid]["facts"] = ["First observation", "Second observation"]
        sm.schemas[aid]["observed_count"] = 2
        sm.consolidate()
        assert aid in sm.schemas


class TestSemanticTraverse:
    def test_traverse_basic(self):
        sm = SemanticMemory()
        a = sm.add("animal", "Dog is loyal")
        b = sm.add("animal", "Cat is independent")
        sm.add_edge(a, "similar", b)
        results = sm.traverse(a, "similar")
        assert len(results) >= 1
        assert results[0][0] == b

    def test_traverse_no_relation(self):
        sm = SemanticMemory()
        aid = sm.add("test", "Something")
        results = sm.traverse(aid, "nonexistent")
        assert results == []

    def test_traverse_max_hops_limits_depth(self):
        sm = SemanticMemory()
        a = sm.add("x", "X")
        b = sm.add("y", "Y")
        sm.add_edge(a, "link", b)
        results = sm.traverse(a, "link", max_hops=0)
        # At depth=0 the check `depth > max_hops` is False (0 > 0),
        # so the start node is processed — direct hops are included.
        assert len(results) == 1
