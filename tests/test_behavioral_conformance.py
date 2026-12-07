"""Behavioral conformance tests.

The existing suite mostly checks that components exist and that formulas are
spelled the way the spec spells them. These tests check that the *claims* in
architecture.md actually hold when the machinery is driven: feedback arrives
late, RPE is asymmetric, the PFC gate controls admission, the adapter is
rejected when it makes held-out loss worse, and so on.

Everything here runs on CPU in well under a second.
"""
import types

import torch
from torch import nn

from project_adam.agent import CognitiveAgent
from project_adam.config import DEVICE, LORA_CONFIG
from project_adam.consolidator import OfflineConsolidator
from project_adam.memory.working import WorkingMemory
from project_adam.metacog import MetacognitiveController
from project_adam.rl_core import (
    TDCore,
    detect_feedback,
    prospect_theoretic_value,
)
from project_adam.selector import ActionSelector
from project_adam.self_play import SelfPlayLearner
from project_adam.sfl import SFLModule

# ── Delayed outcome signal (§4a) ──────────────────────────────────────


def test_detect_feedback_english_and_indonesian():
    assert detect_feedback("thanks, that's right")[0] == 1
    assert detect_feedback("that's wrong, try again")[0] == -1
    assert detect_feedback("salah, bukan itu")[0] == -1
    assert detect_feedback("what is the capital of France?") == (0, 0.0)


def test_detect_feedback_respects_word_boundaries():
    # "sebenarnya" (actually) contains "benar" but is not approval.
    assert detect_feedback("sebenarnya saya mau bertanya")[0] == 0
    assert detect_feedback("wrongdoing is a noun, not feedback")[0] == 0


def test_outcome_reward_prefers_a_real_answer_over_an_echo():
    question = "how do transformers learn from data during pretraining?"
    answer = "Transformers learn by predicting the next token and backpropagating the error."
    echo = question
    empty = ""

    good = TDCore.compute_outcome_reward(question, answer)
    copied = TDCore.compute_outcome_reward(question, echo)
    assert good > copied
    assert TDCore.compute_outcome_reward(question, empty) < 0


def test_outcome_signal_depends_on_reply_not_on_prompt_mood():
    reply = "Paris is the capital of France."
    neutral = "what is the capital of France?"
    moody = "I love this, it's amazing, thanks! what is the capital of France?"

    o_neutral = TDCore.compute_outcome_reward(neutral, reply)
    o_moody = TDCore.compute_outcome_reward(moody, reply)
    p_neutral = TDCore.compute_reward(neutral)
    p_moody = TDCore.compute_reward(moody)

    # The prompt-only prior moves with sentiment; the outcome score barely does.
    assert abs(p_moody - p_neutral) > abs(o_moody - o_neutral)


def test_loss_aversion_is_2_25x():
    gain = prospect_theoretic_value(0.5)
    loss = prospect_theoretic_value(-0.5)
    assert abs(loss) > 2.0 * abs(gain)


# ── Delayed credit assignment (agent) ────────────────────────────────


def _bare_agent():
    agent = object.__new__(CognitiveAgent)
    agent.episodic_memory = types.SimpleNamespace(
        episodes=[{"text": "question", "action": "old reply", "reward": 0.1, "rpe": 0.0}]
    )
    agent.current_profile = {"reward_history": [0.1]}
    agent.procedural_memory = types.SimpleNamespace(update_from_rpe=lambda r: None)
    agent._update_rule_weights = lambda r: None
    agent.efficacy_tracker = types.SimpleNamespace(update=lambda *a, **k: None)
    return agent


def test_delayed_feedback_revises_the_previous_reply():
    agent = _bare_agent()
    agent._apply_delayed_feedback(-1, 1.0)

    episode = agent.episodic_memory.episodes[-1]
    assert episode["feedback"] == -1.0
    assert episode["reward"] < 0
    assert agent.current_profile["reward_history"][-1] < 0


def test_delayed_feedback_cannot_make_a_good_reply_negative():
    agent = _bare_agent()
    agent._apply_delayed_feedback(1, 0.5)
    assert agent.episodic_memory.episodes[-1]["reward"] > 0


def _bare_learner():
    agent = object.__new__(CognitiveAgent)
    agent.episodic_memory = types.SimpleNamespace(
        episodes=[{"text": "question"}], embedder=None, encode=lambda t: None
    )
    agent.sensory_encoder = None
    agent.current_profile = {}
    agent.td_core = TDCore(n_features=7)
    agent.sfl_module = SFLModule(n_features=7).to(DEVICE)
    agent.metacognitive = types.SimpleNamespace(
        _last_confidence=0.5,
        estimate_confidence=lambda _logits: (0.5, 0.5),
    )
    agent.efficacy_tracker = types.SimpleNamespace(update=lambda *a, **k: None)
    agent._build_sfl_features = lambda text: [0.0] * 7
    return agent


def test_learn_from_turn_rewards_the_reply_not_the_prompt():
    question = "how do transformers learn from data during pretraining?"
    features = [0.0] * 7

    good_agent = _bare_learner()
    good_reward, _, _ = good_agent._learn_from_turn(
        question,
        "Transformers learn by predicting the next token and backpropagating the error.",
        0.0, features, 0.0, 0.0,
    )

    bad_agent = _bare_learner()
    bad_reward, _, _ = bad_agent._learn_from_turn(question, "", 0.0, features, 0.0, 0.0)

    assert good_reward > bad_reward


# ── PFC gating (§2) ──────────────────────────────────────────────────


def test_pfc_gate_is_monotonic_in_confidence_and_relevance():
    gate = MetacognitiveController.compute_gate
    assert gate(0.9, 0.9) > gate(0.5, 0.9) > gate(0.1, 0.9)
    assert gate(0.8, 0.9) > gate(0.8, 0.2)


def test_pfc_gate_controls_working_memory_admission():
    blocked = WorkingMemory(max_turns=8)
    blocked._episodic = types.SimpleNamespace(add=lambda *a, **k: None)
    blocked.pfc_gate_fn = lambda relevance: 0.0
    blocked.add("user", "alpha bravo charlie delta")

    admitted = WorkingMemory(max_turns=8)
    admitted._episodic = types.SimpleNamespace(add=lambda *a, **k: None)
    admitted.pfc_gate_fn = lambda relevance: 1.0
    admitted.add("user", "alpha bravo charlie delta")

    def contents(wm):
        return [t["content"] for buf in wm.buffers.values() for t in buf["turns"]]

    assert all("alpha bravo" not in c for c in contents(blocked))
    assert any("alpha bravo" in c for c in contents(admitted))


# ── Online LoRA adaptation (§6) ──────────────────────────────────────


class _FakeModel(nn.Module):
    """Minimal model with a lora_B parameter and a differentiable loss."""

    def __init__(self):
        super().__init__()
        self.lora_B = nn.Parameter(torch.zeros(2, 2))
        self.calls = 0

    def forward(self, input_ids=None, labels=None, use_cache=False, **kwargs):
        self.calls += 1
        return types.SimpleNamespace(loss=(self.lora_B ** 2).sum() + 1.0)


class _Encoded(dict):
    def to(self, device):
        return self


class _FakeTokenizer:
    def __call__(self, text, **kwargs):
        if text == "<|im_start|>assistant":
            return {"input_ids": [2]}
        ids = torch.tensor([[1, 2, 3]])
        return _Encoded(input_ids=ids, attention_mask=torch.ones_like(ids))


def _bare_adapter_agent():
    agent = object.__new__(CognitiveAgent)
    agent.model = _FakeModel()
    agent.tokenizer = _FakeTokenizer()
    agent.episodic_memory = types.SimpleNamespace(
        episodes=[{"text": f"question {i}", "action": f"answer {i}", "reward": 0.5}
                  for i in range(12)]
    )
    agent._lora_replay = []
    agent._lora_val = []
    agent._lora_best_val = float("inf")
    agent._lora_optimizer = None
    agent.saved = []
    agent._save_adapter = lambda name=None: agent.saved.append(name)
    return agent


def test_eval_gate_rejects_an_adapter_that_worsens_held_out_loss():
    agent = _bare_adapter_agent()
    losses = iter([1.0, 2.0])  # before, after
    agent._lora_loss = lambda items: next(losses)

    agent._lora_train_step_inner([agent.model.lora_B], LORA_CONFIG)

    assert agent.saved == []                       # rejected, not persisted
    assert torch.count_nonzero(agent.model.lora_B) == 0  # rolled back


def test_eval_gate_accepts_an_adapter_that_improves_held_out_loss():
    agent = _bare_adapter_agent()
    losses = iter([2.0, 1.0])  # before, after
    agent._lora_loss = lambda items: next(losses)

    agent._lora_train_step_inner([agent.model.lora_B], LORA_CONFIG)

    assert agent.saved == [None]  # improved, persisted
    assert agent._lora_best_val == 1.0


# ── Consolidation & self-play (§4, §16) ──────────────────────────────


def test_consolidation_interleaves_old_schemata_with_new_episodes():
    semantic = types.SimpleNamespace(
        schemas={"s1": {"facts": ["old fact one"], "observed_count": 3}},
    )
    consolidator = OfflineConsolidator(
        episodic_memory=types.SimpleNamespace(episodes=[], add=lambda *a, **k: None),
        semantic_memory=semantic,
        diffmemory=None,
    )
    old = consolidator._sample_old_schemata(max_samples=2)
    assert old, "CLS interleaving has no old schemata to mix in"
    assert any(item["_source"] == "semantic" for item in old)
    assert any("old fact one" in item["text"] for item in old)


def test_self_play_grades_retrieval_difficulty():
    learner = SelfPlayLearner(agent=types.SimpleNamespace(), config={"interval_seconds": 1})
    assert [learner._get_difficulty_level(n) for n in (0, 2, 4, 6)] == [0, 1, 2, 3]


# ── Somatic bias reaches the language instruction (§7) ───────────────


def test_somatic_bias_reaches_the_instruction():
    positive = ActionSelector._build_instruction(
        None, "proceed", 0.5, None, None, 0.6, 0.0,
    )
    negative = ActionSelector._build_instruction(
        None, "proceed", 0.5, None, None, -0.6, 0.0,
    )
    neutral = ActionSelector._build_instruction(
        None, "proceed", 0.5, None, None, 0.1, 0.0,
    )

    assert "Trust your gut" in positive
    assert "Something feels off" in negative
    assert "gut" not in neutral.lower()
