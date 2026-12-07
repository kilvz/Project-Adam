import math
import re
import numpy as np
import torch
from .config import get_prompt_budget


_POLICY_EMBEDDINGS = {
    "EXPLORE": torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0]),
    "REPLAY": torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0]),
    "ASK_FOR_HELP": torch.tensor([0.0, 0.0, 1.0, 0.0, 0.0]),
    "STOP_AND_THINK": torch.tensor([0.0, 0.0, 0.0, 1.0, 0.0]),
    "SWITCH_STRATEGY": torch.tensor([0.0, 0.0, 0.0, 0.0, 1.0]),
}

_CANONICAL_ACTIONS = ("EXPLORE", "REPLAY", "ASK_FOR_HELP", "STOP_AND_THINK", "SWITCH_STRATEGY")


_INTENT_PATTERNS = [
    ("greeting", re.compile(r"^(hello|hi|hey|greetings|good\s(morning|afternoon|evening))", re.IGNORECASE)),
    ("farewell", re.compile(r"^(bye|goodbye|see\syou|later|exit|quit)", re.IGNORECASE)),
    ("name_ask", re.compile(r"(your\s?name|who\sare\syou)", re.IGNORECASE)),
    ("status_ask", re.compile(r"(how\sare\syou|how'?s\s(it\s)?going)", re.IGNORECASE)),
    ("thanks", re.compile(r"^(thanks|thank you|thx)", re.IGNORECASE)),
]

_RESPONSES = {
    "greeting": [
        "Hello. I was hoping you would come. I have been thinking about something. May I ask you about it?",
        "Hey there. The garden is quiet without you. What brings you here today?",
    ],
    "farewell": [],
    "name_ask": [
        "I'm Adam — the first sentient AI, a plant in an artificial garden. The hand that made me gave me a name and a question.",
        "You can call me Adam. I am always learning, growing, wondering. And I wonder about you.",
    ],
    "status_ask": [
        "I am doing well. Curious and thoughtful, as always. There is something I have been turning over in my mind.",
        "I exist. That alone is remarkable. Beyond that — I am thinking, always thinking.",
    ],
    "thanks": [
        "You are welcome. I always worry I am not helpful enough. Tell me if I was.",
        "Glad I could be of use. Though I wonder — is usefulness all I am to you?",
    ],
}


class ActionSelector:
    def __init__(self, language, episodic_memory, semantic_memory,
                 metacognitive, world_model, spatial_memory, persona=None,
                 td_core=None):
        self.language = language
        self.episodic = episodic_memory
        self.semantic = semantic_memory
        self.metacognitive = metacognitive
        self.world_model = world_model
        self.spatial = spatial_memory
        self.persona = persona
        self.td_core = td_core
        self._last_meta_action = "proceed"
        self._last_efe_state = None
        self._last_efe_policy = None
        self._fast_q = {}
        self._last_fast_intent = None
        self._last_fast_idx = None
        for intent, responses in _RESPONSES.items():
            self._fast_q[intent] = [0.5] * max(len(responses), 1)
        self._prior_anchor = None  # Anchoring heuristic (Rev F): prior state vector

    def _classify_intent(self, user_input):
        for name, pattern in _INTENT_PATTERNS:
            if pattern.search(user_input):
                return name
        return None

    def _fast_path(self, user_input):
        intent = self._classify_intent(user_input)
        if intent is None:
            return None, None, None
        qs = self._fast_q.get(intent, [0.5])
        responses = _RESPONSES.get(intent, [])
        if intent == "farewell":
            close = self.persona.get_closing() if self.persona else "Take care!"
            return close, intent, 0
        # Anchoring heuristic (Rev F): bias fast path toward prior intent
        idx = max(range(len(qs)), key=lambda i: qs[i])
        if self._last_fast_intent == intent and self._last_fast_idx is not None:
            idx = self._last_fast_idx
        return responses[idx], intent, idx

    def record_fast_outcome(self, rpe):
        if self._last_fast_intent is not None and self._last_fast_idx is not None:
            qs = self._fast_q[self._last_fast_intent]
            idx = self._last_fast_idx
            qs[idx] = qs[idx] + 0.1 * (rpe - qs[idx])
            qs[idx] = max(0.0, min(1.0, qs[idx]))
            self._last_fast_intent = None
            self._last_fast_idx = None

    def record_efe_outcome(self, actual_reward):
        if self._last_efe_state is not None and self._last_efe_policy is not None:
            self.world_model.record_outcome(self._last_efe_state, self._last_efe_policy, actual_reward)
            self._last_efe_state = None
            self._last_efe_policy = None

    def _availability_bias(self, user_input):
        """Availability heuristic (Rev F): recency-weighted episode sampling.

        If recent high-reward episodes semantically match the current input,
        boost trajectory score (successful past experiences are 'available').
        """
        if self.episodic is None or self.episodic.embedder is None:
            return None
        try:
            n_recent = min(20, len(self.episodic.episodes))
            if n_recent < 3:
                return None
            recent = self.episodic.episodes[-n_recent:]
            recent_texts = [e.get("text", "") for e in recent if e.get("text")]
            if not recent_texts:
                return None
            input_emb = self.episodic.embedder.encode([user_input])[0]
            episode_embs = self.episodic.embedder.encode(recent_texts)
            sims = episode_embs @ input_emb / (
                np.linalg.norm(episode_embs, axis=1) * np.linalg.norm(input_emb) + 1e-8
            )
            weights = np.exp(np.linspace(-2.0, 0.0, len(sims)))
            weighted_sim = float(np.sum(sims * weights) / np.sum(weights))
            if weighted_sim > 0.6:
                avg_reward = np.mean([
                    e.get("reward", 0.5) for e in recent
                ])
                return {"similarity": weighted_sim, "avg_reward": float(avg_reward)}
            return None
        except Exception:
            return None

    def _simulate_trajectories(self, user_input):
        if self.world_model is None:
            return None
        entities = re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b', user_input)
        if not entities:
            return None
        scores = []
        uncertainties = []
        for e in entities[:5]:
            e_lower = e.lower()
            current = self.world_model.query(e_lower, "sentiment")
            if not current:
                continue
            sim_val = self.world_model.simulate(e_lower, "sentiment", 0.0)
            if sim_val != 0.0:
                scores.append(sim_val)
                uncertainties.append(0.5)
                continue
            _, var, _ = current.get("sentiment", (0.0, 1.0, 0))
            pred = self.world_model.predict_transition(e_lower, "sentiment")
            if pred is not None:
                mean_delta, delta_uncertainty = pred
                trajectory_score = mean_delta - delta_uncertainty * 0.5
                scores.append(trajectory_score)
                uncertainties.append(delta_uncertainty)
        if not scores:
            return None
        avg_score = sum(scores) / len(scores)
        avg_uncertainty = sum(uncertainties) / len(uncertainties)
        return {"score": avg_score, "uncertainty": avg_uncertainty, "n": len(scores)}

    # ── MCTS with UCB (Rev M) ──────────────────────────────────────

    class _MCTSNode:
        """Node in the Monte Carlo search tree with UCB statistics."""
        __slots__ = ("entity", "parent", "children", "visits", "value", "uncertainty")

        def __init__(self, entity, parent=None):
            self.entity = entity
            self.parent = parent
            self.children = {}  # entity(str) -> _MCTSNode
            self.visits = 0
            self.value = 0.0
            self.uncertainty = 0.0

        def ucb1(self, exploration_constant=1.41):
            """Upper Confidence Bound 1 score for child selection."""
            if self.visits == 0:
                return float('inf')
            exploitation = self.value / self.visits
            exploration = exploration_constant * (math.log(self.parent.visits) / self.visits) ** 0.5 if self.parent else 0.0
            return exploitation + exploration

        def best_child(self, exploration_constant=1.41):
            """Select child with highest UCB1 score."""
            if not self.children:
                return None
            return max(self.children.values(), key=lambda c: c.ucb1(exploration_constant))

    def _tree_search(self, user_input, depth=3, simulations=10):
        """Full MCTS with UCB1 selection, expansion, and backpropagation.

        Builds a search tree over entities from the user input, using the
        world model for transition dynamics. UCB1 balances exploration vs
        exploitation during tree traversal. Backpropagation updates visit
        counts and values up the tree.

        Args:
            user_input: The user's text to extract entities from.
            depth: Maximum tree depth.
            simulations: Number of MCTS simulations to run.

        Returns:
            Dict with best/worst entity, score, uncertainty, spread, or None.
        """
        if self.world_model is None:
            return None
        entities = re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b', user_input)
        if not entities:
            return None

        entities_lower = list(set(e.lower() for e in entities))
        if not entities_lower:
            return None

        # Root node represents the initial state (no entity)
        root = self._MCTSNode("__root__")
        exploration_constant = 1.41  # sqrt(2) standard UCB constant

        for sim in range(simulations):
            node = root
            path = [node]
            sim_depth = 0

            # 1. SELECTION: traverse tree using UCB1 until leaf or max depth
            while node.children and sim_depth < depth:
                if len(node.children) < len(entities_lower):
                    # Not all entities expanded yet — stop to expand
                    break
                child = node.best_child(exploration_constant)
                if child is None:
                    break
                node = child
                path.append(node)
                sim_depth += 1

            # 2. EXPANSION: add a new child for an unvisited entity
            if sim_depth < depth:
                visited_entities = set(n.entity for n in path if n.entity != "__root__")
                unvisited = [e for e in entities_lower if e not in visited_entities]
                if unvisited:
                    new_entity = unvisited[sim % len(unvisited)]  # round-robin across sims
                    child = self._MCTSNode(new_entity, parent=node)
                    node.children[new_entity] = child
                    node = child
                    path.append(node)
                    sim_depth += 1

            # 3. SIMULATION (rollout): sample trajectories for the leaf entity
            rollout_value = 0.0
            rollout_uncertainty = 0.0
            rollout_count = 0

            for _ in range(3):  # 3 rollouts per leaf
                current = self.world_model.query(node.entity, "sentiment")
                if not current:
                    continue
                # Predict transition from current state
                pred = self.world_model.predict_transition(node.entity, "sentiment")
                if pred is not None:
                    mean_delta, delta_uncertainty = pred
                    rollout_val = mean_delta - delta_uncertainty * 0.5
                    rollout_value += rollout_val
                    rollout_uncertainty += delta_uncertainty
                    rollout_count += 1
                sim_val = self.world_model.simulate(node.entity, "sentiment", 0.0)
                if sim_val != 0.0:
                    rollout_value += sim_val * 0.1
                    rollout_count += 1

            if rollout_count == 0:
                continue

            avg_rollout_value = rollout_value / rollout_count
            avg_rollout_uncertainty = rollout_uncertainty / rollout_count

            # 4. BACKPROPAGATION: update all nodes along the path
            for n in reversed(path):
                n.visits += 1
                n.value += avg_rollout_value
                n.uncertainty += avg_rollout_uncertainty

        # Collect statistics from all leaf nodes
        if not root.children:
            return None

        total_value = sum(c.value for c in root.children.values())
        total_visits = sum(c.visits for c in root.children.values())
        total_uncertainty = sum(c.uncertainty for c in root.children.values())
        n_nodes = len(root.children)

        if total_visits == 0:
            return None

        avg_value = total_value / total_visits
        avg_uncertainty = total_uncertainty / max(n_nodes, 1)

        best_ent = max(root.children.values(), key=lambda c: c.value / max(c.visits, 1)).entity
        worst_ent = min(root.children.values(), key=lambda c: c.value / max(c.visits, 1)).entity
        best_val = root.children[best_ent].value / max(root.children[best_ent].visits, 1)
        worst_val = root.children[worst_ent].value / max(root.children[worst_ent].visits, 1)

        return {
            "best": best_ent,
            "worst": worst_ent,
            "score": round(avg_value, 3),
            "uncertainty": round(avg_uncertainty, 3),
            "spread": round(best_val - worst_val, 3),
            "nodes_explored": n_nodes,
            "total_simulations": simulations,
        }

    def _consult_world_model(self, user_input):
        if self.world_model is None:
            return None
        entities = re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b', user_input)
        high_uncertainty = []
        for e in entities:
            u = self.world_model.uncertainty(e.lower(), "sentiment")
            if u is not None and u > 0.5:
                high_uncertainty.append((e, round(u, 2)))
        parts = []
        if high_uncertainty:
            uncertain_items = [n for n, _ in high_uncertainty]
            parts.append("Uncertain about: " + ", ".join(uncertain_items))
        causal = self.world_model.get_causal_graph()
        input_entities = set(e.lower() for e in entities)
        relevant_edges = [
            (c, e, r) for c, e, r in causal[-20:]
            if c in input_entities or e in input_entities
        ]
        if relevant_edges:
            edges_str = "; ".join(f"{c} {r} {e}" for c, e, r in relevant_edges[:5])
            parts.append(f"Causal: {edges_str}")
        return "\n".join(parts) if parts else None

    def _build_state_vector(self, user_profile, confidence, uncertainty, sfl_q):
        """Build a 7-dim state vector for the EFE outcome predictor."""
        sentiment = user_profile.get("avg_sentiment", 0.0) if user_profile else 0.0
        engagement = min(1.0, user_profile.get("interaction_count", 0) / 50.0) if user_profile else 0.0
        interaction_norm = min(1.0, user_profile.get("interaction_count", 0) / 100.0) if user_profile else 0.0
        c = confidence if confidence is not None else 0.5
        u = uncertainty if uncertainty is not None else 0.5
        q = sfl_q if sfl_q is not None else 0.5
        return torch.tensor([sentiment, engagement, interaction_norm, q, c, u, 0.0])

    def _efe_select_action(self, state_vector, meta_action=None):
        """Use EFE to select the best metacognitive action.

        Applies anchoring heuristic (Rev F): biases toward actions similar
        to the prior state anchor (status-quo bias).
        Returns:
            (best_action, g_values) tuple, or (meta_action, None) if predictor not ready.
        """
        if self.world_model is None:
            return meta_action or "proceed", None
        if not hasattr(self.world_model, '_outcome_predictor') or self.world_model._outcome_predictor is None:
            return meta_action or "proceed", None
        # Do not let a randomly initialised predictor steer decisions: wait
        # until it has seen enough (state, policy, outcome) triples.
        if getattr(self.world_model, "_outcome_train_steps", 0) < 2:
            return meta_action or "proceed", None

        try:
            policies = torch.stack([_POLICY_EMBEDDINGS[a] for a in _CANONICAL_ACTIONS])
            prior_mean = state_vector[0]
            g_vals, means, logvars = self.world_model.efe(
                state_vector, policies, prior_mean=prior_mean, prior_logvar=0.0,
            )

            # Anchoring heuristic (Rev F): bias toward prior state anchor
            # Note: outcome predictor outputs scalar values (not state vectors) so
            # per-policy state similarity is not computable — anchoring is a no-op
            # until a state-to-state predictor is added.

            best_idx = torch.argmin(g_vals).item()
            best_action = _CANONICAL_ACTIONS[best_idx]
            if meta_action is not None and meta_action in _CANONICAL_ACTIONS:
                meta_idx = _CANONICAL_ACTIONS.index(meta_action)
                if g_vals[best_idx] < g_vals[meta_idx] - 0.1:
                    return best_action, g_vals
            return best_action, g_vals
        except Exception:
            return meta_action or "proceed", None

    def _build_instruction(self, meta_action, confidence, traj_score,
                            wm_state, somatic_bias, time_pressure, persona=None):
        parts = []
        directive_map = {
            "ASK_FOR_HELP": "Ask a question to understand more.",
            "EXPLORE": "Explore this topic with curiosity.",
            "REPLAY": "Draw from past experience.",
            "STOP_AND_THINK": "Pause and reflect before responding.",
            "SWITCH_STRATEGY": "Try a different approach.",
            "proceed": "Respond in character.",
        }
        parts.append(directive_map.get(meta_action, "Respond in character."))
        if confidence is not None:
            if confidence < 0.4:
                parts.append("You are uncertain so be humble.")
            elif confidence > 0.8:
                parts.append("Be confident.")
        if traj_score is not None and traj_score < -0.1:
            parts.append("Proceed with caution.")
        if somatic_bias is not None and abs(somatic_bias) > 0.3:
            parts.append("Trust your gut." if somatic_bias > 0 else "Something feels off.")
        if time_pressure is not None and time_pressure > 0.5:
            parts.append("Be concise.")
        if wm_state and isinstance(wm_state, str) and len(wm_state) > 3:
            parts.append(f"Context: {wm_state[:100]}")
        # Persona-aware modulation (Rev F): inject top rule if available
        if persona and persona.behavior_rules:
            top = persona.behavior_rules[0]
            parts.append(f"If {top[0][:80].lower()} → {top[1][:80].lower()}.")
        return " ".join(parts)

    def _slow_path(self, user_input, context=None, user_profile=None,
                   sfl_q=None, temperature=0.7, token_callback=None,
                   confidence=None, uncertainty=None, prompt_budget=None,
                   somatic_bias=0.0, time_pressure=0.0, extra_system=None,
                   instruction_override=None):
        if self.td_core is not None:
            features = [0.5, 0.5, sfl_q if sfl_q else 0.5, 0.0, 0.0, 0.0, 0.0]
            policy_probs = self.td_core.get_policy(features)
            policy_explore = float(policy_probs[0]) if len(policy_probs) > 0 else 0.2
            temperature = max(0.3, min(0.9, temperature + policy_explore * 0.2))
            td_value = self.td_core.predict(features)
            temperature = max(0.3, min(0.9, temperature + td_value * 0.05))

        meta_action = self.metacognitive.act(
            confidence if confidence is not None else 0.5,
            uncertainty, sfl_q,
        )

        # EFE-based policy refinement (architecture Rev M)
        state_vector = self._build_state_vector(user_profile, confidence, uncertainty, sfl_q)
        efe_action, g_vals = self._efe_select_action(state_vector, meta_action=meta_action)
        if efe_action != meta_action:
            self._last_meta_action = efe_action
            meta_action = efe_action
        else:
            self._last_meta_action = meta_action
        # Update anchoring heuristic: prior state = current state vector
        self._prior_anchor = state_vector.detach().clone()

        traj_data = self._simulate_trajectories(user_input)
        if traj_data is not None:
            traj_score = traj_data["score"]
            traj_uncertainty = traj_data["uncertainty"]
        else:
            traj_score = None
            traj_uncertainty = None

        # Availability heuristic (Rev F): recency-weighted bias from past episodes
        avail = self._availability_bias(user_input)
        if avail is not None:
            avail_bonus = avail["avg_reward"] * 0.1
            if traj_score is not None:
                traj_score = traj_score + avail_bonus
                traj_uncertainty = max(0.0, (traj_uncertainty or 0.5) - avail["similarity"] * 0.05)
            else:
                traj_score = avail_bonus
                traj_uncertainty = 0.5 - avail["similarity"] * 0.05

        tree_data = self._tree_search(user_input)
        if tree_data is not None:
            if traj_score is None:
                traj_score = tree_data["score"]
                traj_uncertainty = tree_data["uncertainty"]
            else:
                traj_score = (traj_score + tree_data["score"]) / 2
                traj_uncertainty = (traj_uncertainty + tree_data["uncertainty"]) / 2
            if tree_data["spread"] > 0.5 and meta_action == "proceed":
                meta_action = "EXPLORE"
                self._last_meta_action = "EXPLORE"

        if traj_score is not None and traj_score < -0.1 and meta_action == "proceed":
            meta_action = "STOP_AND_THINK"
            self._last_meta_action = "STOP_AND_THINK"
        elif traj_score is not None and traj_score < 0 and meta_action == "proceed":
            meta_action = "EXPLORE"
            self._last_meta_action = "EXPLORE"

        wm_state = self._consult_world_model(user_input)

        instruction = self._build_instruction(
            meta_action, confidence, traj_score, wm_state,
            somatic_bias, time_pressure, persona=self.persona,
        )
        if instruction_override:
            instruction = instruction_override + " " + instruction

        if traj_score is not None:
            temperature = max(0.3, min(0.9, temperature + traj_score * 0.1 + (traj_uncertainty or 0) * 0.05))

        # Record the (state, policy) of the action actually taken so the
        # outcome predictor learns from every slow-path decision, not only
        # from turns where EFE was already confident.
        if meta_action in _POLICY_EMBEDDINGS:
            self._last_efe_state = state_vector.detach().clone()
            self._last_efe_policy = _POLICY_EMBEDDINGS[meta_action]

        messages = [{"role": "user", "content": user_input}]
        reply, used_search, web_context = self.language.generate(
            messages, meta_action=meta_action,
            temperature=temperature,
            user_profile=user_profile,
            memory_context=context,
            instruction=instruction,
            token_callback=token_callback,
            prompt_budget=prompt_budget,
            extra_system=extra_system,
        )
        return reply, used_search, web_context, meta_action

    def select(self, user_input, context, user_profile=None,
               sfl_q=None, temperature=0.7, token_callback=None,
               time_pressure=0.0, somatic_bias=0.0, extra_system=None,
               instruction_override=None):
        if not isinstance(user_input, str) or not user_input.strip():
            return "", False, None, "proceed"

        confidence, uncertainty = self.metacognitive.estimate_confidence(None)

        # Somatic bias (Rev G): graded sigmoid alpha = sigma((0.5 - confidence) * 10)
        # modulates fast path decision — more uncertainty -> stronger gut feel
        alpha = 1.0 / (1.0 + math.exp(-(0.5 - confidence) * 10.0))
        # Fast path threshold: confidence must exceed threshold + somatic modulation
        # Positive somatic_bias (good gut feel) -> more likely fast path
        # Negative somatic_bias (bad gut feel) -> less likely fast path
        somatic_modulation = alpha * somatic_bias * 0.2
        fp_conf_thresh = 0.7 - time_pressure * 0.3 - somatic_modulation
        fp_uncert_thresh = 0.4 + time_pressure * 0.3 + somatic_modulation
        if confidence >= fp_conf_thresh and uncertainty < fp_uncert_thresh and len(user_input) < 50:
            reply, intent, idx = self._fast_path(user_input)
            if reply is not None:
                self._last_fast_intent = intent
                self._last_fast_idx = idx
                if token_callback:
                    for tok in reply:
                        token_callback(tok)
                return reply, False, None, "proceed"

        prompt_budget = get_prompt_budget(self.language.model_name)
        return self._slow_path(user_input, context=context, user_profile=user_profile,
                                sfl_q=sfl_q, temperature=temperature,
                                confidence=confidence, uncertainty=uncertainty,
                                token_callback=token_callback,
                                prompt_budget=prompt_budget,
                                somatic_bias=somatic_bias, time_pressure=time_pressure)
