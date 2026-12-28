"""Read runtime settings shared by the notebook and deployment commands."""

import os


def runtime_setting(name, default=None):
    """Read the current environment variable, with support for earlier launchers."""
    current = os.environ.get(f"PREDICTIVE_MAINTENANCE_{name}")
    return current if current is not None else os.environ.get(f"PROJECT5_{name}", default)
