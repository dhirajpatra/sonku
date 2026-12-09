"""Local smart-home control: Google Cast TVs/speakers and Philips Hue lights.

Everything runs over the LAN, so voice commands work with no cloud account.
"""
from __future__ import annotations


class HomeError(Exception):
    """Anything that stops a smart-home operation (device offline, not paired, missing library)."""
