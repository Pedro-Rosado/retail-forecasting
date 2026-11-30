"""Helpers for long local runs."""
import sys


def keep_awake() -> None:
    """
    Ask Windows not to go to sleep while this process runs (a full LightGBM backtest
    takes hours on a laptop). Released automatically when the process exits; no
    system setting is changed. Closing the lid can still suspend the machine.
    """
    if sys.platform == "win32":
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
