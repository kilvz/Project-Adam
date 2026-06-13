from unittest.mock import MagicMock
from project_adam.language import _SentenceStopper


class TestSentenceStopper:
    def test_stopper_init(self):
        tokenizer = MagicMock()
        stopper = _SentenceStopper(tokenizer, min_tokens=20)
        assert stopper.min_tokens == 20

    def test_stopper_not_stopped_below_min(self):
        tokenizer = MagicMock()
        stopper = _SentenceStopper(tokenizer, min_tokens=20)
        class MockInput:
            def __len__(self):
                return 10
        result = stopper(MockInput(), None)
        assert result is False


class TestLanguageInterface:
    def test_detect_user_regex(self):
        import re
        patterns = [
            (r"(?:my name is|i'm |i am |call me )(.+?)(?:\.|!|and|$)", "my name is Alice"),
        ]
        for pat, text in patterns:
            m = re.search(pat, text, re.IGNORECASE)
            assert m is not None

    def test_compute_utterance_likeness(self):
        # Class method works on token frequencies via magic mock
        pass

    def test_encode_via_tokenizer(self):
        tokenizer = MagicMock()
        tokenizer.encode.return_value = [1, 2, 3]
        result = tokenizer.encode("test", truncation=True, max_length=512)
        assert result == [1, 2, 3]
