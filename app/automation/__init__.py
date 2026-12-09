"""Routines: scheduled and presence-triggered home automations.

A routine has triggers (daily time + weekdays, someone-arrives, everyone-left)
and actions (device control, announcements, speech, volume, pause/resume,
Drive backup, plain HTTP calls). They fire from the scheduler thread, from the
admin panel, or by voice ("run good night").
"""
from __future__ import annotations
