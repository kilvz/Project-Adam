# Usage

## CLI Chat

```bash
python3 -m project_adam
```

Commands at the prompt:

| Command | Description |
|---------|-------------|
| `/dashboard` | SFL Q, reward, confidence, rule weights |
| `/profile` | Show current user profile |
| `/users` | List all users |
| `/persona` | Show current persona info |
| `/remove <name>` | Remove a user profile |
| `/memory` | Show recent episodes |
| `/schemas` | Show semantic schemas |
| `/search <q>` | Web search |
| `/stats` | Metacog stats |
| `/save` | Save memory to disk |
| `/exit` | Quit |

## Web UI (Gradio)

```bash
python3 -m project_adam --web
# → http://localhost:7860
```

Three tabs: Chat, Dashboard, Memory.

## Voice Mode

```bash
python3 -m project_adam --voice
```

Requires: `pip install faster-whisper edge-tts miniaudio sounddevice`

## Daemon Mode (Recommended)

```bash
python3 -m project_adam --daemon
# → http://localhost:8765
```

Starts a persistent API daemon with:
- FastAPI server on port 8765
- Background self-play learning loop (every 120s)
- Background idle consolidation (every 300s)
- MCP SSE transport at `/mcp/sse`

Custom model at startup:
```bash
python3 -m project_adam --daemon --load-model Qwen/Qwen2.5-1.5B-Instruct
```

## API Server

```bash
./start_adam.sh
# → http://localhost:8765
```

See [API docs](api.md) for endpoints.

## MCP Server

```bash
python3 -m project_adam --mcp
```

Starts an MCP stdio server exposing 17 tools for external AI integration:
query knowledge, teach episodes, consolidate, switch personas, control self-play,
load/switch models.
Requires: `pip install mcp>=1.27.0`

## Backend Modes

### Local Mode (default)

Uses Qwen2.5 model loaded on your GPU. Slower but runs entirely offline.

```yaml
backend:
  mode: "local"
```

Model size options in `config.yaml`:

| Model | VRAM | Speed | Quality |
|-------|------|-------|---------|
| Qwen2.5-3B 4-bit | ~2.1 GB | ~0.8 tok/s | Best |
| Qwen2.5-1.5B 4-bit | ~0.8 GB | ~5 tok/s | Good |
| Qwen2.5-0.5B fp16 | ~1 GB | ~10 tok/s | Okay |

The backend model can be switched at runtime via MCP:

```bash
# From any MCP client:
adam_load_model(model_name="Qwen/Qwen2.5-3B-Instruct")
adam_model_status()
# → {"model_name": "Qwen/Qwen2.5-3B-Instruct", "status": "ready", "error": null}
```

While loading, chat requests return `"My model is currently loading..."`.
Memory-only tools (teaching, querying, consolidation) work regardless of model state.

### API Mode

Routes generation through a remote API endpoint. ~2-5s response time. Falls back to local on network failure.

```yaml
backend:
  mode: "api"
```

A local model still loads for LoRA training (online distillation); API-only mode cannot update weights and logs this once.

## Generation Speed

| Backend | First Response | Subsequent |
|---------|---------------|------------|
| Local 1.5B 4-bit | ~15s (cold start) | ~5-15s |
| Local 0.5B fp16 | ~5s | ~2-5s |
| API (remote) | ~3s | ~3s |

## Data Locations

| Data | Path |
|------|------|
| SQLite database | `agent_memory/memory.db` |
| LoRA adapters | `agent_memory/adapters/{user}/` |
| Search cache | `agent_memory/search_cache.json` |
| Persona file | `personas/adam.md` |
