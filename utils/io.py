"""
utils/io.py
===========
Input/output helpers: config loading, result saving, and Q-table persistence.
"""

import json
import os


def load_config(path: str) -> dict:
    """Load a YAML configuration file.

    Falls back to an empty dict if the file does not exist.

    Parameters
    ----------
    path : str – path to the YAML file

    Returns
    -------
    dict
    """
    if not os.path.isfile(path):
        return {}
    try:
        import yaml  # pyyaml is optional
        with open(path, "r") as f:
            cfg = yaml.safe_load(f) or {}
        return cfg
    except ImportError:
        # pyyaml not installed – attempt a minimal key=value parser
        cfg = {}
        with open(path, "r") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                if ":" in line:
                    key, _, val = line.partition(":")
                    val = val.strip()
                    # Try to cast to int / float / bool
                    try:
                        val = int(val)
                    except ValueError:
                        try:
                            val = float(val)
                        except ValueError:
                            pass
                    cfg[key.strip()] = val
        return cfg


def save_results(results: list, path: str):
    """Save a list of result dicts to a JSON file.

    Parent directories are created automatically.

    Parameters
    ----------
    results : list of dict
    path    : str – destination file path (e.g., "results/sweep.json")
    """
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(results, f, indent=2)


def load_results(path: str) -> list:
    """Load results from a JSON file saved by ``save_results``.

    Parameters
    ----------
    path : str

    Returns
    -------
    list of dict
    """
    with open(path, "r") as f:
        return json.load(f)


def save_q_table(q_table: dict, path: str):
    """Persist a Q-table to a JSON file.

    Because Q-table keys are RepeaterState objects, they are converted to
    their string representation for serialisation.

    Parameters
    ----------
    q_table : dict  – Q[state][action] = float
    path    : str
    """
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    serialisable = {str(k): v for k, v in q_table.items()}
    with open(path, "w") as f:
        json.dump(serialisable, f, indent=2)


def load_q_table(path: str) -> dict:
    """Load a Q-table previously saved with ``save_q_table``.

    Note: keys will be returned as strings, not RepeaterState objects.
    For full type-safe loading you would need to re-parse the strings.

    Parameters
    ----------
    path : str

    Returns
    -------
    dict
    """
    with open(path, "r") as f:
        return json.load(f)
