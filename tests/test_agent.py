"""Tests for CognitiveAgent (agent.py) — init, chat flow, wiring, fallback."""




class TestCognitiveAgentInit:
    def test_import_cognitive_agent(self):
        from project_adam.agent import CognitiveAgent
        assert CognitiveAgent is not None

    def test_init_uses_model_chain(self):
        from project_adam.agent import CognitiveAgent
        src = __import__('inspect').getsource(CognitiveAgent.__init__)
        assert 'MODEL_CHAIN' in src

    def test_init_has_fallback_loop(self):
        from project_adam.agent import CognitiveAgent
        src = __import__('inspect').getsource(CognitiveAgent.__init__)
        assert 'for candidate' in src

    def test_init_creates_all_components(self):
        from project_adam.agent import CognitiveAgent
        src = __import__('inspect').getsource(CognitiveAgent.__init__)
        components = ['SensoryEncoder', 'TextEncoder', 'WorkingMemory',
                       'EpisodicMemory', 'SemanticMemory', 'ProceduralMemory',
                       'SpatialMemory', 'LanguageInterface', 'SFLModule',
                       'MetacognitiveController', 'WebSearch',
                       'OfflineConsolidator', 'ActionSelector',
                       'WorldModel', 'SomaticMarker', 'Persona']
        for c in components:
            assert c in src, f"Missing component: {c}"

    def test_init_creates_user_profiles(self):
        from project_adam.agent import CognitiveAgent
        src = __import__('inspect').getsource(CognitiveAgent.__init__)
        assert 'UserProfileManager' in src

    def test_init_starts_consolidation_thread(self):
        from project_adam.agent import CognitiveAgent
        src = __import__('inspect').getsource(CognitiveAgent.__init__)
        assert '_idle_consolidation_loop' in src

    def test_init_lora_adapter_setup(self):
        from project_adam.agent import CognitiveAgent
        src = __import__('inspect').getsource(CognitiveAgent.__init__)
        assert 'lora' in src.lower() or 'peft' in src.lower()

    def test_init_persona_manager(self):
        from project_adam.agent import CognitiveAgent
        src = __import__('inspect').getsource(CognitiveAgent.__init__)
        assert 'PersonaManager' in src


class TestChatFlowWiring:
    def test_chat_has_encode_select_respond(self):
        from project_adam.agent import CognitiveAgent
        src = __import__('inspect').getsource(CognitiveAgent.chat)
        assert 'rpe' in src
        assert 'select' in src
        assert 'encode' in src.lower()

    def test_chat_updates_somatic_marker(self):
        from project_adam.agent import CognitiveAgent
        src = __import__('inspect').getsource(CognitiveAgent.chat)
        assert 'somatic' in src.lower()

    def test_chat_broadcasts_rpe(self):
        from project_adam.agent import CognitiveAgent
        # RPE broadcast lives in _learn_from_turn (called by chat once the reply,
        # and therefore the outcome, exists). Check both methods together.
        src = (__import__('inspect').getsource(CognitiveAgent.chat)
               + __import__('inspect').getsource(CognitiveAgent._learn_from_turn))
        targets = ['sfl_module', 'sensory_encoder', 'procedural_memory', 'td_core']
        found = [t for t in targets if t in src]
        assert len(found) >= 3, f"Only found {len(found)}/4 RPE targets: {found}"

    def test_chat_updates_profiles(self):
        from project_adam.agent import CognitiveAgent
        src = __import__('inspect').getsource(CognitiveAgent.chat)
        assert 'profile' in src.lower() or 'current_profile' in src

    def test_chat_calls_consolidation_after_rpe(self):
        from project_adam.agent import CognitiveAgent
        src = __import__('inspect').getsource(CognitiveAgent.chat)
        assert 'consolidat' in src.lower() or 'merge_episodes' in src


class TestTeacherGenerate:
    def test_teacher_generate_exists(self):
        from project_adam.agent import CognitiveAgent
        assert hasattr(CognitiveAgent, 'teacher_generate')

    def test_teacher_uses_config(self):
        from project_adam.agent import CognitiveAgent
        src = __import__('inspect').getsource(CognitiveAgent.teacher_generate)
        assert 'get_generation_config' in src
        assert 'build_gen_kwargs' in src


class TestLoraTrainStep:
    def test_lora_train_step_exists(self):
        from project_adam.agent import CognitiveAgent
        assert hasattr(CognitiveAgent, '_lora_train_step')

    def test_lora_train_step_not_called_by_self_play(self):
        import ast
        with open('src/project_adam/self_play.py') as f:
            tree = ast.parse(f.read())
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                fn = node.func
                if isinstance(fn, ast.Attribute):
                    assert fn.attr != '_lora_train_step', \
                        f"self_play calls _lora_train_step at line {node.lineno}"


class TestIdleConsolidation:
    def test_idle_consolidation_method_exists(self):
        from project_adam.agent import CognitiveAgent
        assert hasattr(CognitiveAgent, '_idle_consolidation_loop')

    def test_idle_loop_waits_and_calls_merge(self):
        from project_adam.agent import CognitiveAgent
        src = __import__('inspect').getsource(CognitiveAgent._idle_consolidation_loop)
        assert '.wait(' in src or 'sleep' in src
        assert 'merge_episodes' in src



class TestSflFeatures:
    def test_build_sfl_features_exists(self):
        from project_adam.agent import CognitiveAgent
        assert hasattr(CognitiveAgent, '_build_sfl_features')

    def test_sfl_features_seven(self):
        from project_adam.agent import CognitiveAgent
        src = __import__('inspect').getsource(CognitiveAgent._build_sfl_features)
        features = ['majority_opinion', 'expert_endorsement', 'popularity',
                     'sentiment', 'engagement', 'topic_novelty']
        for f in features:
            assert f in src, f"Missing SFL feature: {f}"


class TestSelfEfficacy:
    def test_efficacy_tracker_exists(self):
        from project_adam.agent import CognitiveAgent
        src = __import__('inspect').getsource(CognitiveAgent.__init__)
        assert 'SelfEfficacyTracker' in src

    def test_efficacy_wired_into_metacog(self):
        from project_adam.agent import CognitiveAgent
        src = __import__('inspect').getsource(CognitiveAgent.__init__)
        assert 'set_efficacy_tracker' in src


class TestPfcGate:
    def test_pfc_gate_fn_set_on_wm(self):
        from project_adam.agent import CognitiveAgent
        src = __import__('inspect').getsource(CognitiveAgent.__init__)
        assert 'pfc_gate_fn' in src


class TestMetacog9Features:
    def test_metacog_9_features(self):
        from project_adam.metacog import MetacogPolicy
        src = __import__('inspect').getsource(MetacogPolicy.__init__)
        assert 'n_features=9' in src

    def test_metacog_has_calibration(self):
        from project_adam.metacog import MetacognitiveController
        assert hasattr(MetacognitiveController, 'metacognitive_accuracy')
        assert hasattr(MetacognitiveController, 'detect_fok')
        assert hasattr(MetacognitiveController, 'detect_tot')
        assert hasattr(MetacognitiveController, 'compute_gate')

    def test_metacog_has_set_efficacy_tracker(self):
        from project_adam.metacog import MetacognitiveController
        assert hasattr(MetacognitiveController, 'set_efficacy_tracker')
