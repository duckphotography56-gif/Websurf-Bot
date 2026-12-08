"""websurf_bot: a security-hardened, web-searching chatbot with online learning.

Public entry points:
    from websurf_bot import Agent, Config
"""

from .config import Config
from .agent import Agent

__all__ = ["Agent", "Config"]
__version__ = "1.0.0"
