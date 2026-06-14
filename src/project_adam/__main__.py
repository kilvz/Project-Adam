import sys
import logging

from .config import setup_logging
setup_logging()

from .agent import CognitiveAgent  # noqa: E402 — must follow setup_logging()
from .ui.cli import run_cli  # noqa: E402
from .ui.webui import run_web_ui  # noqa: E402
from .ui.voice import VoiceMode  # noqa: E402

logger = logging.getLogger(__name__)


def _create_and_log_agent():
    agent = CognitiveAgent()
    if agent.persona and agent.persona.essence:
        logger.info("Adam — %s...", agent.persona.essence[:80])
        logger.info("%s behavioral rules loaded", len(agent.persona.behavior_rules))
    else:
        logger.warning("no persona file found, using generic assistant")
    return agent


def _daemon_mode():
    """Run Adam as a persistent API daemon with background self-play and consolidation."""
    from .config import SELF_PLAY_CONFIG

    SELF_PLAY_CONFIG["enabled"] = True
    logger.info("Daemon mode: self-play enabled")

    from . import get_cached_agent
    agent = get_cached_agent()
    if agent.persona and agent.persona.essence:
        logger.info("Adam — %s...", agent.persona.essence[:80])
        logger.info("%s behavioral rules loaded", len(agent.persona.behavior_rules))
    else:
        logger.warning("no persona file found, using generic assistant")

    import uvicorn
    from .api import app

    logger.info("Starting API daemon on http://0.0.0.0:8765")
    uvicorn.run(app, host="0.0.0.0", port=8765, log_level="info")


def main():
    if "--daemon" in sys.argv:
        _daemon_mode()
        return

    agent = _create_and_log_agent()
    if "--mcp" in sys.argv:
        from .mcp_server import run_stdio
        run_stdio()
    elif "--web" in sys.argv:
        run_web_ui(agent)
    elif "--voice" in sys.argv:
        vm = VoiceMode()
        vm.chat_voice_loop(agent)
    else:
        run_cli(agent)


if __name__ == "__main__":
    main()
