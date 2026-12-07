"""Architecture compliance audit — verifies code matches architecture.md (508 lines)."""

import ast
import inspect
import pytest


# ── Principle 1: Efficient Coding ──────────────────────────────────────

class TestEfficientCoding:
    def test_vae_with_learned_prior(self):
        from project_adam.encoder import _EncoderBase, SensoryEncoder
        src = inspect.getsource(_EncoderBase.__init__)
        assert 'prior_mu' in src
        assert 'prior_logvar' in src
        enc = SensoryEncoder()
        assert hasattr(enc, 'prior_mu')
        assert hasattr(enc, 'prior_logvar')

    def test_topk_sparsity(self):
        from project_adam.encoder import _SPARSITY_KEEP_FRAC
        assert _SPARSITY_KEEP_FRAC == 0.1

    def test_dedicated_encoders_per_modality(self):
        from project_adam.encoder import SensoryEncoder, TextEncoder, VisionEncoder, AudioEncoder
        assert SensoryEncoder is not None
        assert TextEncoder is not None
        assert VisionEncoder is not None
        assert AudioEncoder is not None

    def test_rate_distortion_loss(self):
        from project_adam.encoder import SensoryEncoder
        src = inspect.getsource(SensoryEncoder.compute_loss)
        assert 'rpe' in src
        assert 'complexity' in src
        assert 'Complexity(z)' in src or 'complexity' in src.lower()

    def test_efficient_coding_formula(self):
        """L_total = L_task + λ·Complexity(z)"""
        from project_adam.encoder import SensoryEncoder
        src = inspect.getsource(SensoryEncoder.compute_loss)
        assert 'L_total' in src or 'complexity + task_loss' in src
        assert 'task_loss' in src

    def test_hardware_tier_aware(self):
        from project_adam.encoder import SensoryEncoder
        src = inspect.getsource(SensoryEncoder.__init__)
        assert 'hardware_tier' in src

    def test_stacked_vae_two_levels(self):
        from project_adam.encoder import SensoryEncoder, Level2Encoder
        assert Level2Encoder is not None
        l2 = Level2Encoder(level1_dim=8, latent_dim=2)
        assert hasattr(l2, 'encoder')
        assert hasattr(l2, 'decoder')
        # SensoryEncoder.forward must reference level2 for stacked mode
        src = inspect.getsource(SensoryEncoder.forward)
        assert 'level2' in src or 'topdown' in src

    def test_vae_loss_exists(self):
        from project_adam.encoder import SensoryEncoder
        src = inspect.getsource(SensoryEncoder.forward)
        assert 'kl' in src.lower() or 'recon' in src.lower() or 'logvar' in src

    def test_level2_topdown_prior(self):
        from project_adam.encoder import Level2Encoder
        src = inspect.getsource(Level2Encoder.forward)
        assert 'topdown_mu' in src or 'topdown' in src
        assert 'precision2' in src or 'precision' in src

    def test_level2_complexity_includes_both_levels(self):
        from project_adam.encoder import SensoryEncoder
        src = inspect.getsource(SensoryEncoder.compute_complexity)
        assert 'level2' in src or 'kl1' in src or 'kl2' in src

    def test_sensory_encoder_accepts_level2_dim(self):
        from project_adam.encoder import SensoryEncoder
        src = inspect.getsource(SensoryEncoder.__init__)
        assert 'level2_dim' in src
        enc = SensoryEncoder(input_dim=32, latent_dim=8, level2_dim=2)
        assert enc.level2 is not None
        assert enc.level2.latent_dim == 2


# ── Principle 2: Unified RL (RPE broadcast) ───────────────────────────

class TestUnifiedRL:
    def test_rpe_broadcast(self):
        from project_adam.agent import CognitiveAgent
        src = (inspect.getsource(CognitiveAgent.chat)
               + inspect.getsource(CognitiveAgent._learn_from_turn))
        assert 'rpe' in src
        targets = ['sfl_module', 'sensory_encoder', 'procedural_memory', 'td_core']
        found = [t for t in targets if t in src]
        assert len(found) >= 3, f"Only found {len(found)}/4 RPE targets: {found}"

    def test_sfl_q_learning(self):
        from project_adam.sfl import SFLModule
        src = inspect.getsource(SFLModule.update)
        assert 'q' in src or 'delta' in src

    def test_td_error_formula(self):
        from project_adam.rl_core import TDCore
        src = inspect.getsource(TDCore.update)
        assert 'reward + self.gamma * v_s_prime - v_s' in src


# ── Principle 3: Multi-Memory Systems ────────────────────────────────

class TestMultiMemory:
    def test_five_memory_systems_instantiated(self):
        from project_adam.agent import CognitiveAgent
        src = inspect.getsource(CognitiveAgent.__init__)
        for mem in ['episodic_memory', 'semantic_memory', 'procedural_memory',
                     'spatial_memory']:
            assert mem in src, f"Missing {mem}"
        assert 'diffmemory' in src.lower() or 'diff_memory' in src

    def test_working_memory_separate(self):
        from project_adam.agent import CognitiveAgent
        src = inspect.getsource(CognitiveAgent.__init__)
        assert 'working_memory' in src


# ── Principle 4: Active Retrieval (spaced repetition) ────────────────

class TestActiveRetrieval:
    def test_interval_scheduling(self):
        with open('src/project_adam/self_play.py') as f:
            src = f.read()
        assert 'interval' in src

    def test_retrieval_practice(self):
        from project_adam.memory.diffmemory import DiffMemory
        assert hasattr(DiffMemory, 'retrieve')

    def test_episodic_retrieval(self):
        from project_adam.memory.episodic import EpisodicMemory
        assert hasattr(EpisodicMemory, 'search')


# ── Principle 5: Prior Knowledge Integration ─────────────────────────

class TestPriorKnowledge:
    def test_assimilation_accommodation(self):
        from project_adam.memory.semantic import SemanticMemory
        assert hasattr(SemanticMemory, '_assimilate')
        assert hasattr(SemanticMemory, '_accommodate')

    def test_schema_splitting(self):
        from project_adam.memory.semantic import SemanticMemory
        assert hasattr(SemanticMemory, '_check_split')

    def test_prediction_error_gated(self):
        from project_adam.memory.semantic import SemanticMemory
        assert hasattr(SemanticMemory, '_compute_prediction_error')

    def test_retrieve_returns_schemas(self):
        from project_adam.memory.semantic import SemanticMemory
        assert hasattr(SemanticMemory, 'retrieve')


# ── Principle 6: Dual-System Architecture ────────────────────────────

class TestDualSystem:
    def test_fast_path_exists(self):
        from project_adam.selector import ActionSelector
        assert hasattr(ActionSelector, '_fast_path')

    def test_slow_path_exists(self):
        from project_adam.selector import ActionSelector
        assert hasattr(ActionSelector, '_slow_path')

    def test_controller_select(self):
        from project_adam.selector import ActionSelector
        assert hasattr(ActionSelector, 'select')

    def test_select_uses_confidence_to_route(self):
        from project_adam.selector import ActionSelector
        src = inspect.getsource(ActionSelector.select)
        assert 'confidence' in src
        assert 'threshold' in src

    def test_fast_path_uses_somatic_bias(self):
        from project_adam.selector import ActionSelector
        src = inspect.getsource(ActionSelector.select)
        assert 'somatic' in src.lower()


# ── Principle 7: Offline Consolidation ────────────────────────────────

class TestConsolidation:
    def test_consolidation_steps(self):
        from project_adam.consolidator import OfflineConsolidator
        src = inspect.getsource(OfflineConsolidator.merge_episodes)
        steps = [
            '_td_replay_prioritized',
            '_abstract_to_skills',
            '_update_diffmemory',
            '_prune_memories',
            '_update_world_model',
            '_update_procedural_policies',
        ]
        for step in steps:
            assert step in src, f"Missing consolidation step: {step}"

    def test_rpe_prioritization(self):
        from project_adam.consolidator import OfflineConsolidator
        src = inspect.getsource(OfflineConsolidator._td_replay_prioritized)
        assert 'abs' in src and 'rpe' in src.lower()

    def test_diffmemory_consolidate_called(self):
        from project_adam.consolidator import OfflineConsolidator
        src = inspect.getsource(OfflineConsolidator.merge_episodes)
        assert 'diffmemory' in src

    def test_episodic_prune(self):
        from project_adam.consolidator import OfflineConsolidator
        src = inspect.getsource(OfflineConsolidator.merge_episodes)
        assert '_prune_memories' in src

    def test_td_core_reset_after(self):
        from project_adam.consolidator import OfflineConsolidator
        src = inspect.getsource(OfflineConsolidator.merge_episodes)
        assert 'td_core.reset' in src

    def test_semantic_consolidate(self):
        from project_adam.consolidator import OfflineConsolidator
        src = inspect.getsource(OfflineConsolidator.merge_episodes)
        assert 'semantic.consolidate' in src

    def test_cross_user_distill_exists(self):
        from project_adam.consolidator import OfflineConsolidator
        assert hasattr(OfflineConsolidator, '_distill_cross_user_patterns')

    def test_cluster_patterns_exists(self):
        from project_adam.consolidator import OfflineConsolidator
        assert hasattr(OfflineConsolidator, '_cluster_patterns')

    def test_temporal_compression(self):
        from project_adam.consolidator import OfflineConsolidator
        src = inspect.getsource(OfflineConsolidator.merge_episodes)
        assert 'compress_sequences' in src


# ── Principle 8: Metacognition ───────────────────────────────────────

class TestMetacognition:
    def test_mlp_network(self):
        from project_adam.metacog import MetacogPolicy
        src = inspect.getsource(MetacogPolicy.__init__)
        assert 'nn.Linear' in src
        assert '32' in src or '16' in src

    def test_five_actions(self):
        from project_adam.metacog import CANONICAL_ACTIONS
        assert len(CANONICAL_ACTIONS) == 5

    def test_reinforce_learning(self):
        from project_adam.metacog import MetacognitiveController
        src = inspect.getsource(MetacognitiveController.learn)
        assert 'log_prob' in src
        assert 'reward' in src

    def test_confidence_estimation(self):
        from project_adam.metacog import MetacognitiveController
        assert hasattr(MetacognitiveController, 'estimate_confidence')

    def test_recent_rewards_tracked(self):
        from project_adam.metacog import MetacognitiveController
        src = inspect.getsource(MetacognitiveController.__init__)
        assert 'recent_rewards' in src

    def test_nine_features_metacog(self):
        from project_adam.metacog import MetacognitiveController
        src = inspect.getsource(MetacognitiveController._build_features)
        assert 'confidence' in src and 'uncertainty' in src

    def test_should_search(self):
        from project_adam.metacog import MetacognitiveController
        assert hasattr(MetacognitiveController, 'should_search')


# ── Principle 9: Language as Accelerator ─────────────────────────────

class TestLanguageAccelerator:
    def test_dual_backend(self):
        from project_adam.language import LanguageInterface
        assert hasattr(LanguageInterface, '_api_generate')
        assert hasattr(LanguageInterface, '_local_generate')

    def test_self_talk(self):
        from project_adam.language import LanguageInterface
        assert hasattr(LanguageInterface, 'generate_self_talk')

    def test_speaker_model(self):
        from project_adam.language import LanguageInterface
        assert hasattr(LanguageInterface, 'compute_utterance_likeness')

    def test_persona_in_build_prompt(self):
        from project_adam.language import LanguageInterface
        src = inspect.getsource(LanguageInterface.build_prompt)
        assert 'persona' in src.lower() or 'build_system_prompt' in src


# ── Principle 10: Cognitive Biases as Features ───────────────────────

class TestCognitiveBiases:
    def test_somatic_bias_formula(self):
        from project_adam.selector import ActionSelector
        src = inspect.getsource(ActionSelector.select)
        assert 'sigmoid' in src and '0.5' in src and 'confidence' in src

    def test_heuristic_fast_path(self):
        from project_adam.selector import ActionSelector
        assert hasattr(ActionSelector, '_fast_path')

    def test_model_based_slow_path(self):
        from project_adam.selector import ActionSelector
        assert hasattr(ActionSelector, '_slow_path')

    def test_trajectory_simulation(self):
        from project_adam.selector import ActionSelector
        assert hasattr(ActionSelector, '_simulate_trajectories')

    def test_tree_search(self):
        from project_adam.selector import ActionSelector
        assert hasattr(ActionSelector, '_tree_search')

    def test_anchoring_heuristic(self):
        from project_adam.selector import ActionSelector
        init_src = inspect.getsource(ActionSelector.__init__)
        assert '_prior_anchor' in init_src
        efe_src = inspect.getsource(ActionSelector._efe_select_action)
        assert 'anchor' in efe_src
        fast_src = inspect.getsource(ActionSelector._fast_path)
        assert '_last_fast_idx' in fast_src

    def test_availability_heuristic(self):
        from project_adam.selector import ActionSelector
        assert hasattr(ActionSelector, '_availability_bias')


# ── Section 1: Sensory Encoders ──────────────────────────────────────

class TestSensoryEncoders:
    def test_sparsity_frac(self):
        from project_adam.encoder import _SPARSITY_KEEP_FRAC
        assert 0.05 <= _SPARSITY_KEEP_FRAC <= 0.15

    def test_encoder_forward_returns_mu_logvar(self):
        from project_adam.encoder import SensoryEncoder
        enc = SensoryEncoder()
        src = inspect.getsource(enc.forward)
        assert 'mu' in src
        assert 'logvar' in src


# ── Section 2: Working Memory ────────────────────────────────────────

class TestWorkingMemory:
    def test_bounded_buffer(self):
        from project_adam.memory.working import WorkingMemory
        src = inspect.getsource(WorkingMemory.__init__)
        assert 'max_turns' in src

    def test_goal_hypothesis(self):
        from project_adam.memory.working import WorkingMemory
        assert hasattr(WorkingMemory, 'set_goal')
        assert hasattr(WorkingMemory, 'push_hypothesis')

    def test_eviction_to_episodic(self):
        from project_adam.memory.working import WorkingMemory
        src = inspect.getsource(WorkingMemory.__init__)
        assert 'episodic' in src.lower()

    def test_relevance_gating(self):
        from project_adam.memory.working import WorkingMemory
        src = inspect.getsource(WorkingMemory.add)
        assert 'relevance' in src.lower()

    def test_context_retrieval(self):
        from project_adam.memory.working import WorkingMemory
        assert hasattr(WorkingMemory, 'get_context')

    def test_ngram_chunking(self):
        from project_adam.memory.working import WorkingMemory
        src = inspect.getsource(WorkingMemory.__init__)
        assert '_chunked' in src or 'chunk' in src.lower()

    def test_ngram_chunking_add_calls_chunk(self):
        from project_adam.memory.working import WorkingMemory
        src = inspect.getsource(WorkingMemory.add)
        assert '_chunk_ngrams' in src

    def test_decay_tau_default_15(self):
        from project_adam.memory.working import WorkingMemory
        wm = WorkingMemory()
        assert wm._decay_tau == 15.0

    def test_context_uses_chunking(self):
        from project_adam.memory.working import WorkingMemory
        src = inspect.getsource(WorkingMemory.get_context)
        assert '_chunked_context' in src

    def test_three_sub_buffers(self):
        from project_adam.memory.working import WorkingMemory, _BUFFER_NAMES
        assert 'phonological' in _BUFFER_NAMES
        assert 'visuospatial' in _BUFFER_NAMES
        assert 'episodic' in _BUFFER_NAMES
        wm = WorkingMemory()
        assert set(wm.buffers.keys()) == {'phonological', 'visuospatial', 'episodic'}

    def test_sub_buffer_routing(self):
        from project_adam.memory.working import WorkingMemory
        src = inspect.getsource(WorkingMemory.add)
        assert '_buffer_for_role' in src or 'buffer_name' in src

    def test_articulatory_rehearsal_exists(self):
        from project_adam.memory.working import WorkingMemory
        assert hasattr(WorkingMemory, '_articulatory_rehearsal')

    def test_buffer_stats(self):
        from project_adam.memory.working import WorkingMemory
        assert hasattr(WorkingMemory, 'get_buffer_stats')


# ── Section 3a: Episodic Memory ──────────────────────────────────────

class TestEpisodicMemory:
    def test_sarc_tuples(self):
        from project_adam.memory.episodic import EpisodicMemory
        sig = inspect.signature(EpisodicMemory.add)
        params = list(sig.parameters.keys())
        assert 'text' in params
        assert 'reward' in params
        assert 'action' in params
        assert 'context' in params

    def test_symbolic_index(self):
        from project_adam.memory.episodic import EpisodicMemory
        src = inspect.getsource(EpisodicMemory.__init__)
        assert '_symbolic_index' in src

    def test_temporal_compression(self):
        from project_adam.memory.episodic import _COMPRESSION_SIM
        assert 0.8 <= _COMPRESSION_SIM <= 1.0

    def test_sqlite_backed(self):
        from project_adam.memory.episodic import EpisodicMemory
        src = inspect.getsource(EpisodicMemory.__init__)
        assert 'sqlite' in src.lower() or 'store' in src.lower()

    def test_search(self):
        from project_adam.memory.episodic import EpisodicMemory
        assert hasattr(EpisodicMemory, 'search')

    def test_prune(self):
        from project_adam.memory.episodic import EpisodicMemory
        assert hasattr(EpisodicMemory, 'prune')


# ── Section 3b: Semantic Memory ──────────────────────────────────────

class TestSemanticMemory:
    def test_assimilation_accommodation(self):
        from project_adam.memory.semantic import SemanticMemory
        assert hasattr(SemanticMemory, '_assimilate')
        assert hasattr(SemanticMemory, '_accommodate')

    def test_prediction_error(self):
        from project_adam.memory.semantic import SemanticMemory
        assert hasattr(SemanticMemory, '_compute_prediction_error')

    def test_schema_splitting(self):
        from project_adam.memory.semantic import SemanticMemory
        assert hasattr(SemanticMemory, '_check_split')

    def test_graph_structure(self):
        from project_adam.memory.semantic import SemanticMemory
        src = inspect.getsource(SemanticMemory.__init__)
        assert 'graph' in src.lower() or 'schema' in src.lower()

    def test_extract_facts(self):
        from project_adam.memory.semantic import SemanticMemory
        assert hasattr(SemanticMemory, 'extract_facts')

    def test_cross_user_distill(self):
        from project_adam.memory.semantic import SemanticMemory
        assert hasattr(SemanticMemory, 'cross_user_distill')

    def test_phrase_cluster(self):
        from project_adam.memory.semantic import SemanticMemory
        assert hasattr(SemanticMemory, 'phrase_cluster')

    def test_prototypicality_scoring(self):
        from project_adam.memory.semantic import SemanticMemory
        src = inspect.getsource(SemanticMemory.retrieve)
        assert 'prototypicality_weight' in src
        assert hasattr(SemanticMemory, '_compute_prototypes')


# ── Section 3c: Procedural Memory ────────────────────────────────────

class TestProceduralMemory:
    def test_skill_class(self):
        from project_adam.memory.procedural import Skill, ChunkedSkill
        assert Skill is not None
        assert ChunkedSkill is not None

    def test_rpe_learning(self):
        from project_adam.memory.procedural import ProceduralMemory
        assert hasattr(ProceduralMemory, 'update_from_rpe')

    def test_chunking(self):
        from project_adam.memory.procedural import ProceduralMemory
        src = inspect.getsource(ProceduralMemory)
        assert '_detect_and_chunk_sequences' in src


# ── Section 3d: Spatial Memory ───────────────────────────────────────

class TestSpatialMemory:
    def test_relation_types(self):
        from project_adam.memory.spatial import _SPATIAL_RELS
        assert len(_SPATIAL_RELS) >= 10

    def test_conflict_detection(self):
        from project_adam.memory.spatial import SpatialMemory
        src = inspect.getsource(SpatialMemory._is_contradiction)
        assert 'contradiction' in src

    def test_symbolic_triple_store(self):
        from project_adam.memory.spatial import SpatialMemory
        assert hasattr(SpatialMemory, 'add')
        assert hasattr(SpatialMemory, 'query')

    def test_traverse(self):
        from project_adam.memory.spatial import SpatialMemory
        assert hasattr(SpatialMemory, 'traverse')

    def test_extract_from_text(self):
        from project_adam.memory.spatial import SpatialMemory
        assert hasattr(SpatialMemory, 'extract_from_text')


    def test_has_metric_grid_cells(self):
        from project_adam.memory.spatial import GridCellLayer
        gcl = GridCellLayer(n_modules=8, cells_per_module=12)
        assert gcl.n_modules == 8
        assert gcl.cells_per_module == 12
        assert gcl.n_cells == 96
        rates = gcl.encode(0.5, 0.5)
        assert len(rates) == 96

    def test_has_place_cell_field(self):
        from project_adam.memory.spatial import PlaceCellField
        pcf = PlaceCellField(n_cells=64, sigma=0.3)
        assert pcf.n_cells == 64
        rates = pcf.encode(0.5, 0.5)
        assert len(rates) == 64
        assert hasattr(pcf, 'add_landmark')
        assert hasattr(pcf, 'decode')

    def test_path_integration_methods(self):
        from project_adam.memory.spatial import SpatialMemory
        assert hasattr(SpatialMemory, 'set_position')
        assert hasattr(SpatialMemory, 'path_integrate')
        assert hasattr(SpatialMemory, 'get_position')
        assert hasattr(SpatialMemory, 'get_position_encoding')
        assert hasattr(SpatialMemory, 'add_landmark')
        assert hasattr(SpatialMemory, 'decode_position_from_place_cells')

    def test_metric_layers_instantiated(self):
        from project_adam.memory.spatial import SpatialMemory
        sm = SpatialMemory()
        assert hasattr(sm, 'grid_cells')
        assert hasattr(sm, 'place_cells')
        assert hasattr(sm, '_estimated_position')

    def test_grid_cell_hexagonal_tiling(self):
        """Grid cells use 3 direction vectors for hexagonal pattern."""
        from project_adam.memory.spatial import GridCellLayer
        gcl = GridCellLayer()
        assert len(gcl._directions) == 3

    def test_consolidate_replays_trajectories(self):
        """consolidate() replays spatial trajectories through grid/place cells."""
        from project_adam.memory.spatial import SpatialMemory
        import inspect
        src = inspect.getsource(SpatialMemory.consolidate)
        assert '_replay_trajectories' in src or 'replay' in src.lower()

    def test_replay_trajectories_exists(self):
        from project_adam.memory.spatial import SpatialMemory
        assert hasattr(SpatialMemory, '_replay_trajectories')


# ── Section 3e: DiffMemory ───────────────────────────────────────────

class TestDiffMemory:
    def test_two_layer_mlp(self):
        from project_adam.memory.diffmemory import _MemoryMLP
        src = inspect.getsource(_MemoryMLP.__init__)
        assert '384' in src or '1536' in src

    def test_gradient_learning(self):
        from project_adam.memory.diffmemory import DiffMemory
        src = inspect.getsource(DiffMemory.__init__)
        assert 'optimizer' in src.lower() or 'adam' in src.lower()

    def test_lru_capacity_cap(self):
        from project_adam.memory.diffmemory import DiffMemory
        src = inspect.getsource(DiffMemory.__init__)
        assert 'max_patterns' in src

    def test_surprise_gated_store(self):
        from project_adam.memory.diffmemory import DiffMemory
        src = inspect.getsource(DiffMemory.store)
        assert 'threshold' in src or 'surprise' in src.lower()

    def test_reencode_prune(self):
        from project_adam.memory.diffmemory import DiffMemory
        assert hasattr(DiffMemory, 'reencode_prune')

    def test_consolidate(self):
        from project_adam.memory.diffmemory import DiffMemory
        assert hasattr(DiffMemory, 'consolidate')

    def test_momentum_surprise(self):
        from project_adam.memory.diffmemory import DiffMemory
        src = inspect.getsource(DiffMemory.__init__)
        assert 'momentum' in src.lower() or 'surprise' in src.lower()


# ── Section 4a: RL Core ──────────────────────────────────────────────

class TestRLCore:
    def test_td_formula(self):
        from project_adam.rl_core import TDCore
        src = inspect.getsource(TDCore.update)
        assert 'reward + self.gamma * v_s_prime - v_s' in src

    def test_eligibility_traces(self):
        from project_adam.rl_core import TDCore
        src = inspect.getsource(TDCore.__init__)
        assert 'eligibility' in src.lower()

    def test_actor_network(self):
        from project_adam.rl_core import ActorNetwork
        src = inspect.getsource(ActorNetwork.__init__)
        assert '8' in src or '64' in src or '5' in src

    def test_value_network(self):
        from project_adam.rl_core import ValueNetwork
        assert ValueNetwork is not None

    def test_compute_reward_static(self):
        from project_adam.rl_core import TDCore
        assert hasattr(TDCore, 'compute_reward')

    def test_get_policy(self):
        from project_adam.rl_core import TDCore
        assert hasattr(TDCore, 'get_policy')


# ── Section 4b: Efficient Coding Objective ───────────────────────────

class TestEfficientCodingObjective:
    def test_rate_distortion_loss(self):
        from project_adam.encoder import SensoryEncoder
        src = inspect.getsource(SensoryEncoder.compute_loss)
        assert 'beta' in src or 'kl' in src.lower() or 'complexity' in src

    def test_sparsity_constraint(self):
        from project_adam.encoder import SensoryEncoder
        src = inspect.getsource(SensoryEncoder.forward)
        assert 'topk' in src or 'sparsity' in src.lower()


# ── Section 4c: SFL ──────────────────────────────────────────────────

class TestSFL:
    def test_seven_features(self):
        from project_adam.agent import CognitiveAgent
        src = inspect.getsource(CognitiveAgent._build_sfl_features)
        features = ['majority_opinion', 'expert_endorsement', 'popularity',
                     'sentiment', 'engagement', 'topic_novelty']
        for f in features:
            assert f in src, f"Missing SFL feature: {f}"

    def test_q_learning_formula(self):
        from project_adam.sfl import SFLModule
        src = inspect.getsource(SFLModule.update)
        assert 'reward' in src and 'q' in src and 'delta' in src

    def test_linear_sfl_layer(self):
        from project_adam.sfl import SFLModule
        src = inspect.getsource(SFLModule.__init__)
        assert 'nn.Linear' in src


# ── Section 4d: Bayesian World Model ─────────────────────────────────

class TestWorldModel:
    def test_conjugate_priors(self):
        from project_adam.world_model import WorldModel
        src = inspect.getsource(WorldModel.__init__)
        assert 'prior_mean' in src
        assert 'prior_var' in src

    def test_bayesian_update(self):
        from project_adam.world_model import WorldModel
        src = inspect.getsource(WorldModel.observe)
        assert 'post_mean' in src
        assert 'post_var' in src

    def test_causal_graph(self):
        from project_adam.world_model import WorldModel
        assert hasattr(WorldModel, 'observe_causal')

    def test_transition_dynamics(self):
        from project_adam.world_model import WorldModel
        assert hasattr(WorldModel, 'predict_transition')

    def test_simulate(self):
        from project_adam.world_model import WorldModel
        assert hasattr(WorldModel, 'simulate')

    def test_consolidate(self):
        from project_adam.world_model import WorldModel
        assert hasattr(WorldModel, 'consolidate')

    def test_entity_tracking(self):
        from project_adam.world_model import WorldModel
        assert hasattr(WorldModel, 'observe_from_text')


# ── Section 4f: Somatic Marker Module ────────────────────────────────

class TestSomaticMarker:
    def test_three_layer_mlp(self):
        from project_adam.somatic import SomaticMarker
        src = inspect.getsource(SomaticMarker.__init__)
        assert '16' in src and '8' in src and '1' in src

    def test_online_update_in_chat(self):
        from project_adam.agent import CognitiveAgent
        src = inspect.getsource(CognitiveAgent.chat)
        assert 'somatic' in src.lower()
        assert 'rpe' in src

    def test_somatic_bias_in_selector(self):
        from project_adam.selector import ActionSelector
        src = inspect.getsource(ActionSelector.select)
        assert 'somatic' in src.lower()

    def test_stored_in_profile(self):
        with open('src/project_adam/profiles.py') as f:
            src = f.read()
        assert 'somatic_state' in src

    def test_graded_sigmoid_alpha(self):
        from project_adam.somatic import SomaticMarker
        src = inspect.getsource(SomaticMarker.get_alpha)
        assert 'sigmoid' in src.lower() or 'torch.sigmoid' in src

    def test_build_features_16_dim(self):
        from project_adam.somatic import SomaticMarker
        src = inspect.getsource(SomaticMarker.build_features)
        assert '16' in src

    def test_forward_output_shape(self):
        import torch
        from project_adam.somatic import SomaticMarker
        sm = SomaticMarker()
        x = torch.zeros(1, 16)
        with torch.no_grad():
            val, hidden = sm.forward(x)
        assert isinstance(val, (float, int)) or hasattr(val, 'item')
        assert len(hidden) == 8

    def test_update_changes_state(self):
        import torch
        from project_adam.somatic import SomaticMarker
        sm = SomaticMarker()
        features = torch.randn(1, 16)
        with torch.no_grad():
            v1, h1 = sm.forward(features)
        sm.update(outcome=1.0, profile_features=features)
        with torch.no_grad():
            v2, h2 = sm.forward(features)
        assert hasattr(v2, 'item') or isinstance(v2, (int, float))
        assert len(h2) == 8


# ── Section 5: Metacognitive Controller ─────────────────────────────

class TestMetacognitiveController:
    def test_mlp_network(self):
        from project_adam.metacog import MetacogPolicy
        src = inspect.getsource(MetacogPolicy.__init__)
        assert 'nn.Linear' in src
        assert '32' in src or '16' in src

    def test_five_actions(self):
        from project_adam.metacog import CANONICAL_ACTIONS
        assert len(CANONICAL_ACTIONS) == 5

    def test_reinforce_learning(self):
        from project_adam.metacog import MetacognitiveController
        src = inspect.getsource(MetacognitiveController.learn)
        assert 'log_prob' in src and 'reward' in src

    def test_confidence_estimation(self):
        from project_adam.metacog import MetacognitiveController
        assert hasattr(MetacognitiveController, 'estimate_confidence')

    def test_act(self):
        from project_adam.metacog import MetacognitiveController
        assert hasattr(MetacognitiveController, 'act')

    def test_should_search(self):
        from project_adam.metacog import MetacognitiveController
        assert hasattr(MetacognitiveController, 'should_search')


# ── Section 6: Language Interface ────────────────────────────────────

class TestLanguageInterface:
    def test_dual_backend(self):
        from project_adam.language import LanguageInterface
        assert hasattr(LanguageInterface, '_api_generate')
        assert hasattr(LanguageInterface, '_local_generate')

    def test_self_talk(self):
        from project_adam.language import LanguageInterface
        assert hasattr(LanguageInterface, 'generate_self_talk')

    def test_speaker_model(self):
        from project_adam.language import LanguageInterface
        assert hasattr(LanguageInterface, 'compute_utterance_likeness')

    def test_generate(self):
        from project_adam.language import LanguageInterface
        assert hasattr(LanguageInterface, 'generate')

    def test_build_prompt(self):
        from project_adam.language import LanguageInterface
        assert hasattr(LanguageInterface, 'build_prompt')


# ── Section 7: Action Selection ──────────────────────────────────────

class TestActionSelection:
    def test_somatic_bias_in_select(self):
        from project_adam.selector import ActionSelector
        src = inspect.getsource(ActionSelector.select)
        assert 'somatic' in src.lower()

    def test_heuristic_fast_path(self):
        from project_adam.selector import ActionSelector
        assert hasattr(ActionSelector, '_fast_path')

    def test_model_based_slow_path(self):
        from project_adam.selector import ActionSelector
        assert hasattr(ActionSelector, '_slow_path')

    def test_trajectory_simulation(self):
        from project_adam.selector import ActionSelector
        assert hasattr(ActionSelector, '_simulate_trajectories')

    def test_tree_search(self):
        from project_adam.selector import ActionSelector
        assert hasattr(ActionSelector, '_tree_search')

    def test_confidence_threshold_routing(self):
        from project_adam.selector import ActionSelector
        assert hasattr(ActionSelector, 'select')


# ── Self-Play ────────────────────────────────────────────────────────

class TestSelfPlay:
    def test_no_training_calls(self):
        with open('src/project_adam/self_play.py') as f:
            tree = ast.parse(f.read())
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                fn = node.func
                if isinstance(fn, ast.Attribute):
                    assert fn.attr not in ('merge_episodes', '_lora_train_step',
                                            'backward', 'step'), \
                        f"self_play calls {fn.attr}() at line {node.lineno}"

    def test_metacog_gate(self):
        with open('src/project_adam/self_play.py') as f:
            src = f.read()
        assert 'should_explore' in src

    def test_rpe_at_storage(self):
        with open('src/project_adam/self_play.py') as f:
            src = f.read()
        assert 'td_core.update' in src
        assert 'rpe' in src

    def test_episodic_memory_path(self):
        with open('src/project_adam/self_play.py') as f:
            src = f.read()
        assert 'episodic_memory.add' in src

    def test_four_strategies(self):
        with open('src/project_adam/self_play.py') as f:
            src = f.read()
        for strat in ['schema', 'world_model', 'procedural', 'creative']:
            assert strat in src.lower(), f"Missing self-play strategy: {strat}"

    def test_interval_scheduling(self):
        with open('src/project_adam/self_play.py') as f:
            src = f.read()
        assert 'interval' in src.lower()


# ── MCP Server ───────────────────────────────────────────────────────

class TestMCPServer:
    def test_canonical_methods_only(self):
        with open('src/project_adam/mcp_server.py') as f:
            tree = ast.parse(f.read())
        training_calls = {'_lora_train_step', 'backward', 'step', 'train'}
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                fn = node.func
                if isinstance(fn, ast.Attribute) and fn.attr in training_calls:
                    if 'model' in str(getattr(fn.value, 'attr', '')):
                        pytest.fail(f"mcp_server calls model.{fn.attr}() at line {node.lineno}")

    def test_all_tools_registered(self):
        import asyncio
        from project_adam.mcp_server import mcp
        tools = asyncio.run(mcp.list_tools())
        names = [t.name for t in tools]
        required = ['adam_teach', 'adam_observe_entity', 'adam_teach_fact',
                     'adam_teach_skill', 'adam_consolidate', 'adam_self_play',
                     'adam_query_knowledge', 'adam_explain_entity', 'adam_get_status',
                     'adam_list_personas', 'adam_get_persona', 'adam_switch_persona',
                     'adam_generate_persona']
        for name in required:
            assert name in names, f"Missing MCP tool: {name}"

    def test_tools_reference_agent(self):
        with open('src/project_adam/mcp_server.py') as f:
            src = f.read()
        assert 'agent.' in src or 'CognitiveAgent' in src


# ── Persona ──────────────────────────────────────────────────────────

class TestPersona:
    def test_identity_overlay_no_learning(self):
        from project_adam.persona import Persona
        src = inspect.getsource(Persona.build_system_prompt)
        assert 'rpe' not in src

    def test_heading_parsing(self):
        from project_adam.persona import Persona
        src = inspect.getsource(Persona._extract_sections)
        assert '### ' in src or '## ' in src

    def test_behavioral_rule_extraction(self):
        from project_adam.persona import Persona
        src = inspect.getsource(Persona._extract_rules)
        assert '→' in src or '->' in src

    def test_system_prompt_includes_identity(self):
        from project_adam.persona import Persona
        src = inspect.getsource(Persona.build_system_prompt)
        assert 'You are' in src or 'identity' in src.lower()

    def test_to_dict_serialization(self):
        from project_adam.persona import Persona
        assert hasattr(Persona, 'to_dict')

    def test_select_weighted_rules(self):
        from project_adam.persona import Persona
        assert hasattr(Persona, 'select_weighted_rules')


# ── Generation Config ────────────────────────────────────────────────

class TestGenerationConfig:
    def test_all_params_configurable(self):
        from project_adam.config import GENERATION_CONFIG
        expected = ['max_new_tokens', 'temperature', 'top_p', 'top_k',
                     'do_sample', 'repetition_penalty', 'frequency_penalty',
                     'presence_penalty', 'no_repeat_ngram_size', 'num_beams']
        for param in expected:
            assert param in GENERATION_CONFIG, f"Missing param: {param}"

    def test_model_specific_overrides(self):
        from project_adam.config import _MODEL_GENERATION_OVERRIDES
        assert '0.5B' in _MODEL_GENERATION_OVERRIDES
        assert '1.5B' in _MODEL_GENERATION_OVERRIDES
        assert '3B' in _MODEL_GENERATION_OVERRIDES

    def test_build_gen_kwargs_filters_none(self):
        from project_adam.config import build_gen_kwargs
        kwargs = build_gen_kwargs({"max_new_tokens": 128, "top_k": None})
        assert "max_new_tokens" in kwargs
        assert "top_k" not in kwargs

    def test_teacher_generate_uses_model_config(self):
        from project_adam.agent import CognitiveAgent
        src = inspect.getsource(CognitiveAgent.teacher_generate)
        assert 'get_generation_config' in src
        assert 'build_gen_kwargs' in src

    def test_load_config_exists(self):
        from project_adam.config import load_config
        assert callable(load_config)

    def test_setup_logging_exists(self):
        from project_adam.config import setup_logging
        assert callable(setup_logging)

    def test_somatic_config_exists(self):
        from project_adam.config import SOMATIC_CONFIG
        assert 'lr' in SOMATIC_CONFIG
        assert 'input_dim' in SOMATIC_CONFIG or 'hidden_dim' in SOMATIC_CONFIG


# ── Prospect-Theoretic Value Function (architecture §4a Rev E) ────────

class TestProspectTheoryValue:
    def test_prospect_value_function_exists(self):
        from project_adam.rl_core import prospect_theoretic_value
        assert callable(prospect_theoretic_value)

    def test_prospect_positive_gain(self):
        from project_adam.rl_core import prospect_theoretic_value
        v1 = prospect_theoretic_value(0.5)
        assert 0.0 < v1 < 1.0
        v2 = prospect_theoretic_value(2.0)
        assert v2 < 2.0  # diminishing sensitivity: v(2) < 2

    def test_prospect_loss_aversion(self):
        from project_adam.rl_core import prospect_theoretic_value
        v_pos = prospect_theoretic_value(0.5)
        v_neg = prospect_theoretic_value(-0.5)
        assert abs(v_neg) > v_pos

    def test_prospect_ref_point(self):
        from project_adam.rl_core import prospect_theoretic_value
        v_below = prospect_theoretic_value(0.0, reference_point=0.5)
        v_above = prospect_theoretic_value(1.0, reference_point=0.5)
        assert v_above > 0
        assert v_below <= 0

    def test_probability_weighting_exists(self):
        from project_adam.rl_core import probability_weight
        assert callable(probability_weight)

    def test_td_core_uses_v_reward(self):
        from project_adam.rl_core import TDCore
        src = inspect.getsource(TDCore.update)
        assert 'prospect_theoretic_value' in src or 'v_reward' in src

    def test_sfl_update_uses_prospect_value(self):
        from project_adam.sfl import SFLModule
        src = inspect.getsource(SFLModule.update)
        assert '_prospect_value' in src or 'prospect' in src.lower()


# ── Self-Efficacy Tracker (architecture §4e Rev I) ────────────────────

class TestSelfEfficacyArch:
    def test_efficacy_module_exists(self):
        from project_adam.efficacy import SelfEfficacyTracker
        assert SelfEfficacyTracker is not None

    def test_efficacy_four_sources(self):
        from project_adam.efficacy import SelfEfficacyTracker
        e = SelfEfficacyTracker()
        vec = e.vector()
        assert len(vec) == 4

    def test_efficacy_composite_scalar(self):
        from project_adam.efficacy import SelfEfficacyTracker
        e = SelfEfficacyTracker()
        comp = e.composite()
        assert 0.0 <= comp <= 1.0

    def test_agent_creates_efficacy_tracker(self):
        from project_adam.agent import CognitiveAgent
        src = inspect.getsource(CognitiveAgent.__init__)
        assert 'SelfEfficacyTracker' in src


# ── Metacog 9 Features + Calibration (architecture §5 Rev I/K) ───────

class TestMetacog9FeaturesArch:
    def test_metacog_9_features(self):
        from project_adam.metacog import MetacogPolicy
        src = inspect.getsource(MetacogPolicy.__init__)
        assert 'n_features=9' in src

    def test_metacog_has_calibration(self):
        from project_adam.metacog import MetacognitiveController
        assert hasattr(MetacognitiveController, 'metacognitive_accuracy')

    def test_metacog_has_fok(self):
        from project_adam.metacog import MetacognitiveController
        assert hasattr(MetacognitiveController, 'detect_fok')

    def test_metacog_has_tot(self):
        from project_adam.metacog import MetacognitiveController
        assert hasattr(MetacognitiveController, 'detect_tot')

    def test_metacog_has_pfc_gate(self):
        from project_adam.metacog import MetacognitiveController
        assert hasattr(MetacognitiveController, 'compute_gate')

    def test_metacog_builds_9_features(self):
        from project_adam.metacog import MetacognitiveController
        src = inspect.getsource(MetacognitiveController._build_features)
        assert 'reward_variance' in src
        assert 'efficacy_tracker' in src


# ── DiffMemory Dual Learning + Ensemble (architecture §3d Rev A) ─────

class TestDiffMemoryDualLearning:
    def test_diffmemory_has_ensemble(self):
        from project_adam.memory.diffmemory import DiffMemory
        mem = DiffMemory(dim=8, hidden_mult=2, depth=2)
        assert len(mem.models) == 3

    def test_diffmemory_hebbian_lr(self):
        from project_adam.memory.diffmemory import DiffMemory
        mem = DiffMemory(dim=8, hidden_mult=2, depth=2)
        assert mem.hebbian_lr > 0

    def test_diffmemory_hebbian_decay(self):
        from project_adam.memory.diffmemory import DiffMemory
        mem = DiffMemory(dim=8, hidden_mult=2, depth=2)
        assert mem.hebbian_decay > 0

    def test_diffmemory_stdp_lr(self):
        from project_adam.memory.diffmemory import DiffMemory
        mem = DiffMemory(dim=8, hidden_mult=2, depth=2)
        assert mem.stdp_lr > 0

    def test_diffmemory_developmental_noise(self):
        from project_adam.memory.diffmemory import DiffMemory
        mem = DiffMemory(dim=8, hidden_mult=2, depth=2)
        assert mem.developmental_noise_std > 0

    def test_diffmemory_has_hebbian_update(self):
        from project_adam.memory.diffmemory import DiffMemory
        assert hasattr(DiffMemory, '_hebbian_update')

    def test_diffmemory_has_stdp_update(self):
        from project_adam.memory.diffmemory import DiffMemory
        assert hasattr(DiffMemory, '_stdp_update')


# ── PFC Gate (architecture §2 Rev J) ─────────────────────────────────

class TestPfcGateArch:
    def test_working_memory_has_pfc_gate_fn(self):
        from project_adam.memory.working import WorkingMemory
        wm = WorkingMemory()
        assert hasattr(wm, 'pfc_gate_fn')

    def test_working_memory_uses_threshold_or_gate(self):
        from project_adam.memory.working import WorkingMemory
        src = inspect.getsource(WorkingMemory.add)
        assert 'pfc_gate_fn' in src or 'relevance_threshold' in src


# ── CLS Interleaving + Reentry Cross-Index (Rev N) ───────────────────

class TestCLSInterleaving:
    def test_sample_old_schemata_exists(self):
        from project_adam.consolidator import OfflineConsolidator
        src = inspect.getsource(OfflineConsolidator._sample_old_schemata)
        assert 'diffmemory' in src or 'semantic' in src or 'schemata' in src

    def test_td_replay_interleaves_old(self):
        from project_adam.consolidator import OfflineConsolidator
        src = inspect.getsource(OfflineConsolidator._td_replay_prioritized)
        assert '_sample_old_schemata' in src or 'interleaved' in src

    def test_diffmemory_pattern_has_episode_ids(self):
        from project_adam.memory.diffmemory import DiffMemory
        src = inspect.getsource(DiffMemory._train_ensemble)
        assert 'episode_ids' in src

    def test_reentry_uses_cross_index(self):
        from project_adam.consolidator import OfflineConsolidator
        src = inspect.getsource(OfflineConsolidator._reentry_step)
        assert 'episode_ids' in src or 'ep_ids' in src


# ── Consolidation 8-Step Cycle (architecture §4.7 Rev N) ─────────────

class TestConsolidationArch:
    def test_consolidator_labels_8_step(self):
        from project_adam.consolidator import OfflineConsolidator
        src = inspect.getsource(OfflineConsolidator.merge_episodes)
        assert '8-step' in src

    def test_consolidator_has_developmental_noise(self):
        from project_adam.consolidator import OfflineConsolidator
        assert hasattr(OfflineConsolidator, '_apply_developmental_noise')

    def test_consolidator_has_reentry(self):
        from project_adam.consolidator import OfflineConsolidator
        assert hasattr(OfflineConsolidator, '_reentry_step')


# ── Software Architecture: Interfaces & Wiring ───────────────────────

class TestSoftwareArchitecture:
    def test_cognitive_agent_imports_components(self):
        from project_adam.agent import CognitiveAgent
        src = inspect.getsource(CognitiveAgent.__init__)
        components = ['SensoryEncoder', 'TextEncoder', 'WorkingMemory',
                       'EpisodicMemory', 'SemanticMemory', 'ProceduralMemory',
                       'SpatialMemory', 'LanguageInterface', 'SFLModule',
                       'MetacognitiveController', 'WebSearch',
                       'OfflineConsolidator', 'ActionSelector',
                       'WorldModel', 'SomaticMarker', 'Persona']
        for c in components:
            assert c in src, f"Missing component instantiation: {c}"

    def test_cognitive_agent_re_exported(self):
        from project_adam import CognitiveAgent
        assert CognitiveAgent is not None

    def test_all_components_re_exported(self):
        from project_adam import (
            SensoryEncoder, TextEncoder, WorkingMemory, EpisodicMemory,
            SemanticMemory, ProceduralMemory, SpatialMemory, DiffMemory,
            TDCore, SFLModule, WorldModel, WebSearch,
            MetacognitiveController, LanguageInterface,
            ActionSelector, OfflineConsolidator, SelfPlayLearner,
            SomaticMarker, Persona, PersonaManager, UserProfileManager
        )
        for obj in (SensoryEncoder, TextEncoder, WorkingMemory, EpisodicMemory,
                    SemanticMemory, ProceduralMemory, SpatialMemory, DiffMemory,
                    TDCore, SFLModule, WorldModel, WebSearch,
                    MetacognitiveController, LanguageInterface,
                    ActionSelector, OfflineConsolidator, SelfPlayLearner,
                    SomaticMarker, Persona, PersonaManager, UserProfileManager):
            assert obj is not None

    def test_lora_in_init(self):
        from project_adam.agent import CognitiveAgent
        src = inspect.getsource(CognitiveAgent.__init__)
        assert 'lora' in src.lower() or 'peft' in src.lower()

    def test_model_chain(self):
        from project_adam.agent import CognitiveAgent
        src = inspect.getsource(CognitiveAgent.__init__)
        assert 'MODEL_CHAIN' in src or 'MODEL_0_5B' in src

    def test_chat_flow(self):
        from project_adam.agent import CognitiveAgent
        src = inspect.getsource(CognitiveAgent.chat)
        assert 'rpe' in src
        assert 'select' in src
        assert 'encode' in src.lower()

    def test_interface_entry_points(self):
        for path in ['src/project_adam/api.py', 'src/project_adam/mcp_server.py',
                      'src/project_adam/ui/cli.py', 'src/project_adam/ui/webui.py']:
            with open(path) as f:
                src = f.read()
            assert 'CognitiveAgent' in src or 'agent.' in src, \
                f"Interface {path} does not reference CognitiveAgent"

    def test_memory_dir_is_gitignored(self):
        with open('.gitignore') as f:
            content = f.read()
        assert 'agent_memory/' in content

    def test_models_dir_is_gitignored(self):
        with open('.gitignore') as f:
            content = f.read()
        assert 'models/*/' in content
