# adam_consolidate

Run the full 8-step cognitive consolidation cycle on all accumulated episodes (human + MCP-taught).

## Input Schema

```json
{
  "type": "object",
  "properties": {
    "rpe": {"type": "number", "description": "Reward prediction error weight (default 1.0)"}
  }
}
```

## Returns

```json
{
  "status": "string",
  "episodes_before": "int",
  "episodes_after": "int",
  "skills": {"num_skills": "int", "num_chunks": "int", "avg_q_value": "float", "avg_success_rate": "float"},
  "schemas": "int",
  "world_entities": "int"
}
```

## Architecture Path

`OfflineConsolidator.merge_episodes(rpe)` — identical to the metacog's REPLAY action at `agent.py:273`.

### The 8 steps:

1. **Prioritized replay**: sample episodes weighted by |RPE|, interleave old + new schemata
2. **TD feature extraction**: learn value/advantage from replay data
3. **Abstract + noise + Hebbian**: abstract repeated patterns → schemata; developmental noise N(0, σ²) on DiffMemory; gradient descent + Hebbian + STDP
4. **Selectionist pruning**: surprise-weighted retention scoring + adaptive re-encode prune + degenerate ensemble fallback
5. **Reentry**: DiffMemory patterns → re-activate originating episodic traces
6. **Bayesian world model update**: posterior from consolidated experiences
7. **Procedural policy update**: offline RL from episodic experiences
8. **Re-encode prune**: drop DiffMemory patterns with low retention score or high reconstruction error

After this, `_lora_train_step()` picks up high-reward episodes from episodic memory and trains the LoRA adapter.

## Example

```python
result = await call_tool("adam_consolidate", {"rpe": 1.0})
print(f"Episodes: {result['episodes_before']} → {result['episodes_after']}")
print(f"Skills: {result['skills']}")
```
