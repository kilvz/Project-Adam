# Training

Adam trains on every interaction through multiple learning signals.

## LoRA Adapters (Local Model)

Each user gets their own adapter at `agent_memory/adapters/{user}/adapter_model.safetensors`.

### Configuration

```python
LoraConfig(
    r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
)
```

| Model | Trainable Params |
|-------|-----------------|
| Qwen2.5-3B (NF4) | 1,843,200 |
| Qwen2.5-1.5B (NF4) | 1,089,536 |

### When Training Happens

Every **10 interactions** (configurable), `_lora_train_step()` runs one
adaptation step on this user's own episodes:

| Knob | Default | Effect |
|---|---|---|
| `every_n_interactions` | 10 | how often a step runs |
| `lr` | 5e-5 | adapter learning rate |
| `max_length` | 512 | token window (was 64) |
| `batch_size` | 4 | examples per step |
| `replay_size` | 256 | bounded replay buffer |
| `val_size` | 16 | held-out examples for the gate |
| `anchor_weight` | 1e-3 | L2 pull on `lora_B` (anti-drift) |
| `improvement_threshold` | 0.0 | tolerance before the gate rejects |

Per step:

1. **Mix on-policy and replay examples** — half from the last few turns, half
   sampled from the replay buffer, so the adapter does not collapse onto the
   most recent conversation.
2. **Weight by outcome** — `0.5 + 0.5·(reward+1)`, i.e. [0.5, 1.5]. Negative
   outcomes are down-weighted, not skipped.
3. **Anchor** — `||lora_B||²` keeps the adapter small.
4. **Eval gate** — measure held-out loss before and after. If it gets worse by
   more than 2%, restore the previous adapter and do not save. Otherwise save
   only when the held-out loss is a new best.

The adapter is per-user (`agent_memory/adapters/{user}/`) and reset to identity
when switching to a user with no saved adapter.

### Online Distillation

If **both** a local model and `backend.mode: api` are configured, replies from
the remote API are stored as episodes and the adapter trains on them — the local
model distils the teacher. If only the API is available (`self.model is None`),
weight updates are impossible; the agent logs this once and continues learning
in memory/policies only.

## RL Core (TD(λ))

`TDCore` trains a value network and an actor network each turn:

```
δ = R + γ·V(s') - V(s)
RPE broadcast → SFL, encoder, metacog, procedural memory
```

- **ValueNetwork**: 8→64→1 MLP. Learned via TD(λ) with eligibility traces (`λ=0.8`)
- **ActorNetwork**: 8→64→5 MLP. Policy gradient with RPE.
- **Features**: sentiment, engagement, interaction_norm, topic_count, reward, sfl_q, enc_sparsity, sem_confidence

## SFL Module

7 social features learned via Rescorla-Wagner:

```
Features: [sentiment, engagement, interaction_norm, topic_novelty,
           majority_opinion, expert_endorsement, popularity]
Q(f) ← Q(f) + α · (RPE - Q(f))
temperature ← 0.7 - Q · 0.2 → [0.4, 0.9]
```

Higher Q → lower temperature → more deterministic responses.

## Sensory Encoder (β-VAE)

`SensoryEncoder` trains each turn on the user input embedding:
- Learned prior (Gaussian, `prior_mu`/`prior_logvar` parameters)
- Top-10% sparsity on latent code `z` (information bottleneck)
- Loss: `L_total = L_task + λ · Complexity(z)`
- Task loss weighted by metacognitive confidence
- Latent `z` stored in episodic memory for future retrieval

## Metacognitive Controller

`MetacogPolicy` (5→32→16→5 MLP) trained via REINFORCE:
- Features: [confidence, uncertainty, sfl_q, consecutive_low, learning_progress]
- Reward signal: same turn-level reward as all other components
- Mixes learned policy with rule-based baseline (epsilon-greedy)

## Reward Signal

Reward is assembled from the reply's outcome plus a small engagement prior.
The prior is `TDCore.compute_reward()`:
- Positive/negative word counting (sentiment lexicon)
- Optional embedding-based NLU refinement (cosine similarity to reference phrases)
- `prior = sentiment * 0.6 + engagement * 0.3`

and the reward actually learned from is:

```
reward = 0.7 * outcome(reply) + 0.3 * prior
outcome = relevance - echo - repetition + informativeness (length-sane)
```

`outcome` is `TDCore.compute_outcome_reward()`: it only looks at the reply, so a
praise-filled prompt cannot by itself make a bad answer look good. Explicit
feedback ("that's wrong", "salah", "thanks") is detected on the *next* turn and
credited to the previous reply with 75% weight (`_apply_delayed_feedback`).
- Reward range: [-1.0, 1.0]

## Consolidation Cycle

Every `REPLAY` meta-action triggers `OfflineConsolidator.merge_episodes()`:

1. **Replay + Prioritize** — sample episodes, sort by |RPE| descending, re-run TD on top 10
2. **Abstract** — cluster high-reward episodes by embedding similarity >0.7, record as procedural skills
3. **DiffMemory update** — encode high-reward episodes through differentiable memory MLP via gradient descent
4. **Prune** — remove low-reward episodes via `episodic.prune(threshold=0.2)`
5. **Update world model** — Bayesian update from high-reward episodes
6. **Update procedural** — offline RL from prioritized experiences, record as skills with Q-value update
7. **Bonus** — cross-user distillation, phrase clustering, TD core reset, semantic consolidation
