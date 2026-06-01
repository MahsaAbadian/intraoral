"""
DA3 fine-tuning utilities.

This subpackage lives separate from ``tooth3d.models`` because it has heavier
dependencies (``peft``, ``accelerate``, ``tensorboard``) that aren't needed
at inference time.
"""
