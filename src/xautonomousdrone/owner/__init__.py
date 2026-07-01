"""Owner recognition and instruction handling.

Provides ``OwnerRecognizer`` for identifying trusted operators (via
camera or BLE beacon) and ``CommandInterpreter`` for parsing spoken
instructions into actionable ``AudioCommand`` objects.
"""

from .recognition import CommandInterpreter, OwnerRecognizer

__all__ = ["CommandInterpreter", "OwnerRecognizer"]
