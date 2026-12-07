import logging

logger = logging.getLogger(__name__)

# Consolidation weights for the 8-step cycle (architecture Rev N)
_REPLAY_WEIGHT = 0.25       # 1. Prioritized replay (RPE-weighted, interleave new+old)
_ABSTRACT_WEIGHT = 0.15     # 3a. Abstract patterns → schemata
_PRUNE_WEIGHT = 0.10        # 4. Selectionist pruning (surprise-weighted retention + degenerate)
_WM_WEIGHT = 0.10           # 6. Bayesian world model update
_PROCEDURAL_WEIGHT = 0.05   # 7. Procedural policy update


class OfflineConsolidator:
    """
    Implements the 8-step offline consolidation cycle (architecture Rev N):
    1.  Prioritized replay (|RPE|-weighted, interleave new + old schemata)
    2.  TD feature extraction
    3a. Abstract repeated patterns → schemata (semantic memory)
    3b. Developmental noise N(0, σ²) for structural variation
    3c. DiffMemory update (gradient descent + Hebbian plasticity)
    4.  Selectionist pruning (surprise-weighted retention + degenerate ensemble)
    5.  Reentry (patterns re-activate originating episodic traces)
    6.  Bayesian world model update
    7.  Procedural policy update
    8.  Re-encode prune
    """
    
    def __init__(self, episodic_memory, semantic_memory, world_model=None,
                 embedder=None, td_core=None, procedural_memory=None,
                 diffmemory=None):
        self.episodic = episodic_memory
        self.semantic = semantic_memory
        self.world_model = world_model
        self.embedder = embedder
        self.td_core = td_core
        self.procedural = procedural_memory
        self.diffmemory = diffmemory
        self.user_profiles = None
        self._consolidation_count = 0

    # ========== STEP 1 & 2: REPLAY + PRIORITIZE ==========
    def _sample_old_schemata(self, max_samples=5):
        """Sample consolidated schemata for CLS interleaving (Rev N, step 1).

        Retrieves old patterns from DiffMemory and semantic memory and
        converts them to pseudo-episode format for interleaved replay.
        """
        schemata = []

        if self.diffmemory is not None:
            for p in self.diffmemory.patterns[-max_samples:]:
                text = p.get("text", "")
                if text:
                    schemata.append({
                        "text": text,
                        "reward": 0.5,
                        "rpe": 0.0,
                        "td_features": None,
                        "sfl_q": 0.5,
                        "enc_sparsity": 0.0,
                        "_source": "diffmemory",
                    })

        if self.semantic is not None:
            for sid, schema in list(self.semantic.schemas.items())[-max_samples:]:
                text = " ".join(schema.get("facts", []))[:200]
                if text:
                    schemata.append({
                        "text": text,
                        "reward": 0.4 + 0.2 * schema.get("observed_count", 1),
                        "rpe": 0.0,
                        "td_features": None,
                        "sfl_q": 0.5,
                        "enc_sparsity": 0.0,
                        "_source": "semantic",
                    })

        return schemata

    def _td_replay_prioritized(self, episodes):
        """
        STEP 1 & 2 (combined): Prioritized experience replay (Rev N, step 1).

        Interleaves new high-RPE episodes with old consolidated schemata
        to prevent catastrophic forgetting (CLS). The replay mixture is
        ~50% new, ~50% old by default.
        """
        if self.td_core is None or not episodes:
            return

        replay_candidates = [
            e for e in episodes
            if e.get("rpe") is not None and e.get("reward") is not None
        ]

        if not replay_candidates:
            return

        replay_candidates.sort(
            key=lambda e: abs(e.get("rpe", 0)),
            reverse=True
        )

        top_k = min(10, len(replay_candidates))

        # CLS interleaving: mix new episodes with old schemata
        old_schemata = self._sample_old_schemata(max_samples=top_k)
        interleaved = []
        new_idx, old_idx = 0, 0
        while new_idx < top_k or old_idx < len(old_schemata):
            if new_idx < top_k:
                interleaved.append(replay_candidates[new_idx])
                new_idx += 1
            if old_idx < len(old_schemata):
                interleaved.append(old_schemata[old_idx])
                old_idx += 1

        total_rpe = 0.0
        for ep in interleaved:
            features = self._extract_td_features(ep)
            reward = ep.get("reward", 0.0) * _REPLAY_WEIGHT
            rpe = self.td_core.update(reward, features)
            total_rpe += abs(rpe)
            logger.debug(
                f"[consolidate-replay] src={ep.get('_source', 'new')} "
                f"text={ep.get('text', '')[:50]}... "
                f"reward={reward:.3f} rpe={rpe:.3f}"
            )

        avg_rpe = total_rpe / max(len(interleaved), 1)
        logger.info(
            f"[consolidate] Replayed {len(interleaved)} items "
            f"({top_k} new + {len(old_schemata)} old) avg_rpe={avg_rpe:.3f}"
        )
    
    def _extract_td_features(self, episode):
        """Extract TD-learnable features from an episode for replay.

        Uses stored td_features from live chat when available (C1 fix).
        Falls back to reconstruction for episodes stored before the fix.
        """
        stored = episode.get("td_features")
        if stored is not None and len(stored) >= 7:
            return list(stored[:7])

        text = episode.get("text", "")
        
        # Fallback: reconstruct features from available episode data
        sentiment = 0.0
        engagement = min(1.0, len(text) / 100.0)
        interaction_norm = 0.0
        topic_count = 0.0
        
        if self.embedder:
            try:
                emb = self.embedder.encode(text, convert_to_numpy=True)
                pos_refs = ["wonderful", "great", "love"]
                neg_refs = ["terrible", "awful", "hate"]
                pos_sims = [
                    emb @ self.embedder.encode(p, convert_to_numpy=True) 
                    for p in pos_refs
                ]
                neg_sims = [
                    emb @ self.embedder.encode(n, convert_to_numpy=True) 
                    for n in neg_refs
                ]
                sentiment = (max(pos_sims, default=0) - max(neg_sims, default=0)) * 0.5
                sentiment = max(-1.0, min(1.0, sentiment))
            except Exception:
                pass
        
        sfl_q = episode.get("sfl_q", 0.5)
        enc_sparsity = episode.get("enc_sparsity", 0.0)
        # Fallback sem_confidence: 0.5 neutral (was incorrectly rpe before C1 fix)
        sem_confidence = 0.5
        
        return [sentiment, engagement, interaction_norm, topic_count,
                sfl_q, enc_sparsity, sem_confidence]

    # ========== STEP 3: ABSTRACT (Schema + Skill Generation) ==========
    def _abstract_to_skills(self, episodes):
        """
        STEP 3: Abstract repeated patterns into generalizable skills.
        
        Find common action sequences and context patterns,
        then store them as reusable procedural skills.
        """
        if self.procedural is None or not episodes:
            return
        
        # Group episodes by high reward
        high_reward_eps = [
            e for e in episodes
            if e.get("reward", 0) * _ABSTRACT_WEIGHT > 0.4 * _ABSTRACT_WEIGHT
        ]
        
        if len(high_reward_eps) < 3:
            return
        
        # Find repeated (context, action) pairs
        context_action_pairs = []
        for ep in high_reward_eps:
            text = ep.get("text", "")
            action = ep.get("action", "")
            if text and action:
                context_action_pairs.append((text[:100], action[:100], ep.get("reward", 0)))
        
        # Cluster similar contexts
        if self.embedder and len(context_action_pairs) > 2:
            try:
                contexts = [c[0] for c in context_action_pairs]
                embs = self.embedder.encode(contexts, convert_to_numpy=True)
                
                # Simple clustering: group by high similarity (>0.7)
                clusters = []
                used = set()
                for i in range(len(embs)):
                    if i in used:
                        continue
                    cluster = [context_action_pairs[i]]
                    used.add(i)
                    for j in range(i + 1, len(embs)):
                        if j not in used:
                            sim = float(embs[i] @ embs[j] / (
                                (embs[i] ** 2).sum() ** 0.5 * 
                                (embs[j] ** 2).sum() ** 0.5 + 1e-8
                            ))
                            if sim > 0.7:
                                cluster.append(context_action_pairs[j])
                                used.add(j)
                    clusters.append(cluster)
                
                # Abstract each cluster into a semantic schema (outside outer loop)
                for cluster_id, cluster in enumerate(clusters):
                    if len(cluster) >= 2:
                        context_example = cluster[0][0]
                        category = f"pattern_{cluster_id}"
                        self.semantic.add(category, context_example[:200])
                        logger.debug(
                            f"[consolidate-abstract] Cluster {cluster_id}: "
                            f"{len(cluster)} examples → schema '{category}'"
                        )
            except Exception as e:
                logger.warning(f"[consolidate-abstract] Error: {e}")

    # ========== STEP 3b: DIFFMEMORY UPDATE ==========
    def _update_diffmemory(self, episodes):
        """Update differentiable memory with high-reward episode patterns.

        Encodes high-reward episodes through DiffMemory.store() which
        runs gradient descent on the memory MLP for novel patterns.
        Uses enc_complexity and latent_z reconstruction loss as novelty
        weighting signals (H3). Episodes with high complexity or high
        latent loss are prioritized for storage.
        """
        if self.diffmemory is None or not episodes:
            return
        candidates = [
            e for e in episodes
            if len(e.get("text", "")) > 10
        ]
        if not candidates:
            return
        # Score each candidate by novelty (enc_complexity + latent loss)
        scored = []
        for e in candidates:
            reward = e.get("reward", 0)
            if reward <= 0.4:
                continue
            enc_c = e.get("enc_complexity", 0.0)
            latent_loss = e.get("latent_loss", 0.0)
            # Novelty boost: high complexity or high latent loss = surprising
            novelty = enc_c * 0.5 + min(1.0, latent_loss * 10.0) * 0.5
            scored.append((novelty, reward, e))
        if not scored:
            return
        # Sort by novelty descending, take top 10
        scored.sort(key=lambda x: x[0], reverse=True)
        high_novelty = [e for _, _, e in scored[:10]]
        texts = [e["text"][:200] for e in high_novelty]
        # Cross-index: episode texts for reentry (Rev N step 5)
        episode_ids = [[e.get("text", "")[:100]] for e in high_novelty]
        if self.embedder:
            try:
                embs = self.embedder.encode(texts, convert_to_numpy=True)
                self.diffmemory.store(embs, texts=texts, episode_ids=episode_ids)
                logger.debug(
                    "[consolidate-diffmemory] Stored %d patterns (novelty-weighted)",
                    len(texts),
                )
            except Exception as e:
                logger.warning("[consolidate-diffmemory] Error: %s", e)

    # ========== STEP 4: PRUNE ==========
    def _prune_memories(self):
        """
        STEP 4: Remove redundant/low-quality episodes.
        Keep high-reward, high-RPE, and diverse experiences.
        """
        if self.episodic is None:
            return
        
        # Let episodic memory prune itself (uses reward threshold, weighted by _PRUNE_WEIGHT)
        self.episodic.prune(threshold=0.2 * (1 - _PRUNE_WEIGHT))
        if self.diffmemory is not None:
            self.diffmemory.prune()
        logger.debug("[consolidate] Pruned episodic memory and diffmemory")

    # ========== STEP 6: UPDATE WORLD MODEL ==========
    def _update_world_model(self, episodes):
        """
        STEP 6: Update Bayesian world model from consolidated experiences.
        """
        if self.world_model is None:
            return
        
        # Prioritize high-reward episodes
        high_reward = [e for e in episodes if e.get("reward", 0) * _WM_WEIGHT > 0.3 * _WM_WEIGHT]

        for ep in high_reward[-10:]:
            text = ep.get("text", "")
            if len(text) > 10:
                # Update world model with confidence = reward
                confidence = ep.get("reward", 0.5)
                self.world_model.observe_from_text(text, confidence=confidence)
        
        self.world_model.consolidate()
        # Offline training of the EFE outcome predictor (Rev M) alongside the
        # Bayesian updates, so the selector has a calibrated predictor even
        # after a quiet period.
        if hasattr(self.world_model, "train_outcome_predictor"):
            try:
                self.world_model.train_outcome_predictor()
            except Exception:
                logger.debug("[consolidate] outcome predictor training failed", exc_info=True)

        logger.debug("[consolidate] Updated world model")

    # ========== STEP 7: UPDATE PROCEDURAL POLICIES ==========
    def _update_procedural_policies(self, episodes):
        """
        STEP 7: Consolidate episodic experiences into procedural skills.
        
        This is the offline RL step: we update procedural memory
        from batches of high-reward, high-RPE episodes.
        """
        if self.procedural is None:
            return
        
        # Filter high-confidence episodes (weighted by _PROCEDURAL_WEIGHT)
        thresh = 0.3 * (1 + _PROCEDURAL_WEIGHT)
        candidates = [
            e for e in episodes
            if e.get("reward", 0) > thresh and e.get("action")
        ]
        
        if not candidates:
            return
        
        # Sort by reward (prioritize successful experiences)
        candidates.sort(key=lambda e: e.get("reward", 0), reverse=True)
        
        for ep in candidates[:20]:
            text = ep.get("text", "")
            action = ep.get("action", "")
            reward = ep.get("reward", 0)
            
            if len(text) > 10 and action:
                # Record skill
                self.procedural.record(text[:200], action[:200], reward)
        
        logger.debug(f"[consolidate] Updated procedural memory from {len(candidates)} episodes")

    # ========== DISTILLATION & CLUSTERING ==========
    def _distill_cross_user_patterns(self):
        """Extract patterns common across multiple users (multi-agent learning)."""
        if self.user_profiles is None:
            return
        patterns = self.semantic.cross_user_distill(self.user_profiles.profiles)
        for keyword, users in patterns:
            msg = f"[distilled] '{keyword}' mentioned by {', '.join(users)}"
            self.episodic.add(msg, reward=0.6)
        
        if patterns:
            logger.debug(f"[consolidate] Distilled {len(patterns)} cross-user patterns")

    def _cluster_patterns(self, episodes):
        """Cluster text patterns into semantic categories."""
        texts = [e.get("text", "") for e in episodes[-20:]
                 if len(e.get("text", "")) > 10]
        if len(texts) < 3:
            return
        try:
            clusters = self.semantic.phrase_cluster(texts) or []
            for phrase in clusters[:5]:
                self.semantic.add("pattern", phrase[:200])
            logger.debug(f"[consolidate] Clustered {len(clusters)} patterns")
        except Exception:
            pass

    # ========== MAIN CONSOLIDATION ENTRY POINT ==========
    def merge_episodes(self):
        """
        Execute the full 8-step offline consolidation cycle (architecture Rev N).

        This should be triggered when:
        - Metacognitive controller decides it's time (e.g., confidence low)
        - After N interactions (e.g., every 50)
        - During idle time
        """
        episodes = list(self.episodic.episodes)
        if not episodes:
            return

        self._consolidation_count += 1
        logger.info(f"\n{'='*60}")
        logger.info(f"[CONSOLIDATION #{self._consolidation_count}] Starting 8-step cycle")
        logger.info(f"{'='*60}")

        # ===== STEP 1 & 2: REPLAY + PRIORITIZE + TD =====
        logger.info("[Step 1-2] Prioritized experience replay (|RPE|-weighted)...")
        self._td_replay_prioritized(episodes)

        # ===== STEP 3a: ABSTRACT → SCHEMATA =====
        logger.info("[Step 3a] Abstracting repeated patterns into schemata...")
        self._abstract_to_skills(episodes)

        # ===== STEP 3b: DEVELOPMENTAL NOISE (Rev N) =====
        logger.info("[Step 3b] Applying developmental noise...")
        self._apply_developmental_noise()

        # ===== STEP 3c: DIFFMEMORY UPDATE (gradient + Hebbian) =====
        logger.info("[Step 3c] Updating DiffMemory (gradient + Hebbian)...")
        self._update_diffmemory(episodes)
        if self.diffmemory is not None:
            self.diffmemory.consolidate()

        # ===== STEP 4: SELECTIONIST PRUNING =====
        logger.info("[Step 4] Selectionist pruning (surprise-weighted retention + degenerate)...")
        self._prune_memories()
        compressed = self.episodic.compress_sequences()
        if compressed:
            logger.info("[Step 4b] Temporal compression: merged %d repeated sequences", compressed)
        episodes = list(self.episodic.episodes)

        # ===== STEP 5: REENTRY (Rev N) =====
        logger.info("[Step 5] Reentry: DiffMemory patterns → re-activate episodic traces...")
        self._reentry_step(episodes)

        # ===== STEP 6: BAYESIAN WORLD MODEL UPDATE =====
        logger.info("[Step 6] Updating world model...")
        self._update_world_model(episodes)

        # ===== STEP 7: PROCEDURAL POLICY UPDATE =====
        logger.info("[Step 7] Updating procedural policies...")
        self._update_procedural_policies(episodes)

        # ===== STEP 8: RE-ENCODE PRUNE =====
        logger.info("[Step 8] Re-encode prune...")
        if self.diffmemory is not None:
            self.diffmemory.reencode_prune()

        # ===== BONUS: DISTILLATION, CLUSTERING & PREDICTOR TRAINING =====
        logger.info("[Bonus] Distilling cross-user patterns...")
        self._distill_cross_user_patterns()
        self._cluster_patterns(episodes)
        if self.world_model is not None:
            loss = self.world_model.train_outcome_predictor()
            if loss > 0:
                logger.debug("[bonus] Outcome predictor trained: loss=%.4f", loss)

        # ===== CLEANUP =====
        if self.td_core is not None:
            self.td_core.reset()

        self.semantic.consolidate()

        logger.info(f"[CONSOLIDATION #{self._consolidation_count}] Complete!")
        logger.info(f"{'='*60}\n")

    def _apply_developmental_noise(self):
        """Step 3b: N(0, σ²) perturbations to create structural variation.
        
        Applied to all neural components that support noise injection.
        Creates degenerate trajectories that are then pruned in step 4.
        """
        if self.diffmemory is not None:
            self.diffmemory._add_developmental_noise(std=0.005)

    def _reentry_step(self, episodes):
        """Step 5: DiffMemory patterns re-activate originating episodic traces.

        Uses episode_ids cross-index (Rev N) for precise re-activation.
        Falls back to text-similarity search for patterns stored before
        the cross-index was added.
        """
        if self.diffmemory is None or not episodes:
            return
        if not self.diffmemory.patterns:
            return
        try:
            reentry_count = 0
            for pattern in self.diffmemory.patterns[-10:]:
                ep_ids = pattern.get("episode_ids", []) or []
                if ep_ids:
                    for ep_id in ep_ids:
                        for ep in episodes:
                            ep_text = ep.get("text", "")
                            if ep_text and ep_text.startswith(ep_id):
                                self.episodic.add(
                                    f"[reentry] {ep_text[:100]}",
                                    reward=min(1.0, ep.get("reward", 0.5) * 1.1),
                                )
                                reentry_count += 1
                                break
                else:
                    # Fallback: text-similarity search for legacy patterns
                    query_text = pattern.get("text", "")
                    if not query_text or self.embedder is None:
                        continue
                    similar = self.episodic.search(query_text, k=3)
                    for text, sim, reward in similar:
                        if sim > 0.6:
                            self.episodic.add(
                                f"[reentry] {text[:100]}",
                                reward=min(1.0, reward * 1.1),
                            )
                            reentry_count += 1
            if reentry_count:
                logger.debug("[reentry] Re-activated %d episodic traces", reentry_count)
        except Exception:
            logger.debug("[reentry] Error during reentry", exc_info=True)
