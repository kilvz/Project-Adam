"""Runtime tests for the MCP server — tool registration and agent routing."""

import pytest
import asyncio


class TestMCPToolRegistration:
    def test_at_least_15_tools_registered(self):
        from project_adam.mcp_server import mcp
        tools = asyncio.run(mcp.list_tools())
        assert len(tools) >= 15

    def test_all_required_tools_present(self):
        from project_adam.mcp_server import mcp
        tools = asyncio.run(mcp.list_tools())
        names = [t.name for t in tools]
        required = ['adam_teach', 'adam_observe_entity', 'adam_teach_fact',
                     'adam_teach_skill', 'adam_consolidate', 'adam_self_play',
                     'adam_query_knowledge', 'adam_explain_entity', 'adam_get_status',
                     'adam_list_personas', 'adam_get_persona', 'adam_switch_persona',
                     'adam_generate_persona', 'adam_load_model', 'adam_model_status']
        for name in required:
            assert name in names, f"Missing tool: {name}"

    def test_tool_has_description(self):
        from project_adam.mcp_server import mcp
        tools = asyncio.run(mcp.list_tools())
        for tool in tools:
            assert tool.description, f"Tool {tool.name} missing description"

    def test_tool_has_input_schema(self):
        from project_adam.mcp_server import mcp
        tools = asyncio.run(mcp.list_tools())
        for tool in tools:
            assert tool.inputSchema is not None, f"Tool {tool.name} missing inputSchema"


class TestMCPAgentRouting:
    def test_mcp_file_references_agent(self):
        with open('src/project_adam/mcp_server.py') as f:
            src = f.read()
        assert 'agent.' in src or 'CognitiveAgent' in src

    def test_mcp_no_direct_training_calls(self):
        import ast
        with open('src/project_adam/mcp_server.py') as f:
            tree = ast.parse(f.read())
        training_calls = {'_lora_train_step', 'backward', 'step', 'train'}
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                fn = node.func
                if isinstance(fn, ast.Attribute) and fn.attr in training_calls:
                    if 'model' in str(getattr(fn.value, 'attr', '')):
                        pytest.fail(f"mcp_server calls model.{fn.attr}() at line {node.lineno}")

    def test_mcp_write_tools_in_source(self):
        with open('src/project_adam/mcp_server.py') as f:
            src = f.read()
        write_tools = ['adam_teach', 'adam_teach_fact', 'adam_teach_skill',
                        'adam_consolidate', 'adam_self_play', 'adam_switch_persona',
                        'adam_load_model']
        for tool in write_tools:
            assert tool in src, f"Write tool {tool} not found in mcp_server.py"

    def test_mcp_read_tools_in_source(self):
        with open('src/project_adam/mcp_server.py') as f:
            src = f.read()
        read_tools = ['adam_query_knowledge', 'adam_explain_entity',
                       'adam_get_status', 'adam_list_personas',
                       'adam_get_persona', 'adam_generate_persona',
                       'adam_model_status']
        for tool in read_tools:
            assert tool in src, f"Read tool {tool} not found in mcp_server.py"
