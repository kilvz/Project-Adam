import sys
import logging

from .config import setup_logging
setup_logging()

from .agent import CognitiveAgent  # noqa: E402 — must follow setup_logging()
from .ui.cli import run_cli  # noqa: E402
from .ui.webui import run_web_ui  # noqa: E402
from .ui.voice import VoiceMode  # noqa: E402

logger = logging.getLogger(__name__)


def main():
    agent = CognitiveAgent()
    if agent.persona and agent.persona.essence:
        logger.info("Adam — %s...", agent.persona.essence[:80])
        logger.info("%s behavioral rules loaded", len(agent.persona.behavior_rules))
    else:
        logger.warning("no persona file found, using generic assistant")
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
