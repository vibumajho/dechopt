"""Structural JSON result writer with validation, canonical bytes, atomic
writes, re-read validation and refusal on malformed documents.

The schema below is the single source of truth for the experiment's result
record; the pipeline cannot publish a result that omits or mis-types a
required field.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

from .mlformat import write_atomic

SCHEMA_V1 = "e1-ml-results-v1"
SCHEMA_V2 = "e1-ml-results-v2"
SCHEMA_V3 = "e1-ml-results-v3"
SCHEMA_NAME = SCHEMA_V1  # backwards-compatible alias for v1 documents

_ARM_KEYS = {
    "best_exact_size": int,
    "best_nonfloor_exact_size": int,  # -1 when every finalist ties the floor
    "best_proxy": int,
    "proxy_candidates": int,
    "finalists": int,
    "eval_seeds": list,
    "delta_vs_floor": int,
    "noise_mean_flip_prob": float,
    "noise_pairwise_jaccard": float,
    "noise_clear_fraction": float,
    "noise_fixed_mask_similarity": float,
}

_ARM_KEYS_V3 = {
    "best_exact_size": int,
    "best_nonfloor_exact_size": int,
    "best_proxy": int,
    "proxy_candidates": int,
    "finalists": int,
    "eval_seeds": list,
    "delta_vs_floor": int,
    "noise_mean_flip_prob": float,
    "noise_pairwise_jaccard": float,
    "noise_clear_fraction": float,
    "noise_fixed_mask_similarity": float,
    "stop_rate": float,
    "budget_histogram": list,
    "flips_per_action": float,
    "unique_states": int,
    "exact_evaluations": int,
}

_TYPE_CHECKS: dict[str, Any] = {
    "scorer.mode": (str, None),
    "scorer.exact": (bool, None),
    "scorer.binary": (str, None),
    "scorer.floor_size": (int, None),
    "font.glyph_count": (int, None),
    "font.raw_bin": (str, None),
    "font.fnv_hex": (str, None),
    "environment.device": (str, None),
    "environment.torch": (str, None),
    "environment.numpy": (str, None),
    "environment.python": (str, None),
    "environment.mps_available": (bool, None),
    "models.init.params": (int, None),
    "models.init.safetensors_bytes": (int, None),
    "models.init.path": (str, None),
    "models.noise.params": (int, None),
    "models.noise.safetensors_bytes": (int, None),
    "models.noise.path": (str, None),
    "dataset.initial_states": (int, None),
    "dataset.trajectories": (int, None),
    "dataset.states": (int, None),
    "dataset.transition_pairs": (int, None),
    "dataset.train_pairs": (int, None),
    "dataset.heldout_pairs": (int, None),
    "dataset.elites": (int, None),
    "dataset.heldout_elites": (int, None),
    "training.init_steps": (int, None),
    "training.noise_steps": (int, None),
    "training.init_final_loss": (float, None),
    "training.noise_final_loss": (float, None),
    "training.seconds": (float, None),
    "evaluation.eval_seeds": (list, None),
    "evaluation.starts_per_arm_seed": (int, None),
    "evaluation.steps_per_start": (int, None),
    "evaluation.proxy_states": (int, None),
    "evaluation.finalists": (int, None),
    "exact_evaluation.count": (int, None),
    "exact_evaluation.batches": (int, None),
    "exact_evaluation.seconds": (float, None),
    "exact_evaluation.exact": (bool, None),
    "collapse_check.heldout_states": (int, None),
    "collapse_check.mean_flip_prob": (float, None),
    "collapse_check.mean_pairwise_jaccard": (float, None),
    "collapse_check.random_mask_mean_jaccard": (float, None),
    "collapse_check.clear_fraction": (float, None),
    "collapse_check.ink_trend_final_vs_start": (float, None),
    "collapse_check.verdict": (str, None),
    "wall_seconds": (float, None),
}

#: Additional required fields for v2 documents (arch v2).
_V2_TYPE_CHECKS: dict[str, Any] = {
    "v2.arch": (str, "v2"),
    "v2.mixture_components": (int, None),
    "v2.perturb_prob": (float, None),
    "v2.budget_jitter": (bool, None),
    "v2.similarity_penalty_weight": (float, None),
    "v2.component_diversity_weight": (float, None),
    "v2.exact_transitions.scored": (int, None),
    "v2.exact_transitions.train": (int, None),
    "v2.exact_transitions.validation": (int, None),
    "v2.exact_transitions.train_improved": (int, None),
    "v2.exact_transitions.validation_improved": (int, None),
    "v2.exact_transitions.exact": (bool, None),
    "v2.exact_transitions.seconds": (float, None),
    "v2.exact_transitions.mean_p_improved": (float, None),
    "v2.exact_transitions.mean_p_degraded": (float, None),
    "v2.collapse.within_state_sample_jaccard": (float, None),
    "v2.collapse.samples_per_state": (int, None),
}

#: Additional required fields for v3 documents (actor-critic arch).
_V3_TYPE_CHECKS: dict[str, Any] = {
    "models.actor.params": (int, None),
    "models.actor.safetensors_bytes": (int, None),
    "models.actor.path": (str, None),
    "models.critic.params": (int, None),
    "models.critic.safetensors_bytes": (int, None),
    "models.critic.path": (str, None),
    "models.font_encoder.params": (int, None),
    "models.font_encoder.safetensors_bytes": (int, None),
    "models.font_encoder.path": (str, None),
    "models.initializer.params": (int, None),
    "models.initializer.safetensors_bytes": (int, None),
    "models.initializer.path": (str, None),
    "v3.arch": (str, "v3"),
    "v3.seeds": (list, None),
    "v3.budgets": (list, None),
    "v3.ink_budgets": (list, None),
    "v3.corpus.parents": (int, None),
    "v3.corpus.candidates": (int, None),
    "v3.corpus.scored": (int, None),
    "v3.corpus.exact": (bool, None),
    "v3.corpus.seconds": (float, None),
    "v3.corpus.train_pairs": (int, None),
    "v3.corpus.validation_pairs": (int, None),
    "v3.corpus.test_pairs": (int, None),
    "v3.corpus.train_positive": (int, None),
    "v3.corpus.validation_positive": (int, None),
    "v3.corpus.test_positive": (int, None),
    "v3.corpus.train_negative": (int, None),
    "v3.corpus.validation_negative": (int, None),
    "v3.corpus.test_negative": (int, None),
    "v3.corpus.train_neutral": (int, None),
    "v3.corpus.validation_neutral": (int, None),
    "v3.corpus.test_neutral": (int, None),
    "v3.critic.validation_spearman": (float, None),
    "v3.critic.validation_pairwise_accuracy": (float, None),
    "v3.critic.test_spearman": (float, None),
    "v3.critic.test_pairwise_accuracy": (float, None),
    "v3.pretraining.init_steps": (int, None),
    "v3.pretraining.critic_steps": (int, None),
    "v3.pretraining.actor_steps": (int, None),
    "v3.pretraining.seconds": (float, None),
    "v3.active_search.updates": (int, None),
    "v3.active_search.rollouts_per_update": (int, None),
    "v3.active_search.max_actions": (int, None),
    "v3.active_search.seconds": (float, None),
    "v3.active_search.mean_reward": (float, None),
    "v3.collapse.across_state_jaccard": (float, None),
    "v3.collapse.within_state_jaccard": (float, None),
    "v3.collapse.ink_trend": (float, None),
    "v3.collapse.stop_rate": (float, None),
    "v3.collapse.unique_states": (int, None),
    "v3.collapse.verdict": (str, None),
    "v3.winner_verified": (bool, None),
}


class ResultValidationError(ValueError):
    """Raised when a result document does not satisfy the schema."""


def _check_types(doc: dict[str, Any], checks: dict[str, Any],
                 arm_keys: dict[str, type] | None = None) -> None:
    arm_keys = arm_keys if arm_keys is not None else _ARM_KEYS
    for dotted, (ty, literal) in checks.items():
        node: Any = doc
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                raise ResultValidationError(f"missing required field: {dotted}")
            node = node[part]
        if literal is not None and node != literal:
            raise ResultValidationError(f"{dotted} must be {literal!r}, got {node!r}")
        if literal is None:
            if ty is int and (isinstance(node, bool) or not isinstance(node, int)):
                raise ResultValidationError(f"{dotted} must be int, got {type(node).__name__}")
            if ty is float:
                if isinstance(node, bool) or not isinstance(node, (int, float)):
                    raise ResultValidationError(
                        f"{dotted} must be float, got {type(node).__name__}"
                    )
                if isinstance(node, float) and not math.isfinite(node):
                    raise ResultValidationError(f"{dotted} must be finite")
            if ty is bool and not isinstance(node, bool):
                raise ResultValidationError(f"{dotted} must be bool")
            if ty is str and not isinstance(node, str):
                raise ResultValidationError(f"{dotted} must be str")
            if ty is list and not isinstance(node, list):
                raise ResultValidationError(f"{dotted} must be list")

    for name, counts in doc["arms"].items():
        if set(counts.keys()) != set(arm_keys):
            missing = set(arm_keys) - counts.keys()
            extra = counts.keys() - set(arm_keys)
            raise ResultValidationError(
                f"arm {name!r} key mismatch (missing {sorted(missing)}, "
                f"extra {sorted(extra)})"
            )
        for key, ty in arm_keys.items():
            value = counts[key]
            if ty is int and (isinstance(value, bool) or not isinstance(value, int)):
                raise ResultValidationError(f"arms.{name}.{key} must be int")
            if ty is float:
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise ResultValidationError(f"arms.{name}.{key} must be float")
                if isinstance(value, float) and not math.isfinite(value):
                    raise ResultValidationError(f"arms.{name}.{key} must be finite")
            if ty is list and not isinstance(value, list):
                raise ResultValidationError(f"arms.{name}.{key} must be list")
        if counts["best_exact_size"] < 0:
            raise ResultValidationError(f"arms.{name}.best_exact_size must be >= 0")
        if not 0.0 <= counts["noise_mean_flip_prob"] <= 1.0:
            raise ResultValidationError(f"arms.{name}.noise_mean_flip_prob in [0,1]")
        if not 0.0 <= counts["noise_clear_fraction"] <= 1.0:
            raise ResultValidationError(f"arms.{name}.noise_clear_fraction in [0,1]")
        if arm_keys is _ARM_KEYS_V3:
            if not 0.0 <= counts["stop_rate"] <= 1.0:
                raise ResultValidationError(f"arms.{name}.stop_rate in [0,1]")
            if counts["unique_states"] < 0:
                raise ResultValidationError(f"arms.{name}.unique_states must be >= 0")
            if counts["exact_evaluations"] < 0:
                raise ResultValidationError(f"arms.{name}.exact_evaluations >= 0")
            if not 0.0 <= counts["flips_per_action"] <= 4096.0:
                raise ResultValidationError(f"arms.{name}.flips_per_action in [0,4096]")


def canonical_bytes(doc: dict[str, Any]) -> bytes:
    """Canonical serialization: sorted keys, tight separators, trailing LF,
    JSON-safe (no NaN/Infinity)."""
    return (
        json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode("utf-8")


def validate(doc: dict[str, Any]) -> None:
    if not isinstance(doc, dict):
        raise ResultValidationError("result document must be an object")
    schema = doc.get("schema")
    if schema == SCHEMA_V1:
        checks = _TYPE_CHECKS
        arm_keys = _ARM_KEYS
    elif schema == SCHEMA_V2:
        checks = {**_TYPE_CHECKS, **_V2_TYPE_CHECKS}
        arm_keys = _ARM_KEYS
    elif schema == SCHEMA_V3:
        checks = {
            **{k: v for k, v in _TYPE_CHECKS.items()
               if not k.startswith("models.noise.")
               and k not in ("models.init.params", "models.init.safetensors_bytes",
                             "models.init.path")},
            **_V3_TYPE_CHECKS,
        }
        arm_keys = _ARM_KEYS_V3
    else:
        raise ResultValidationError(
            f"schema must be {SCHEMA_V1!r}, {SCHEMA_V2!r} or {SCHEMA_V3!r}, "
            f"got {schema!r}"
        )
    if not isinstance(doc.get("arms"), dict) or not doc["arms"]:
        raise ResultValidationError("arms must be a non-empty object")
    if set(doc.get("arms", {})) != {
        "random/random", "learned/random", "random/learned", "learned/learned"
    }:
        raise ResultValidationError(
            "arms must be exactly the four ablations (random|learned)/(random|learned)"
        )
    _check_types(doc, checks, arm_keys)


def write_results(path: str | os.PathLike[str], doc: dict[str, Any]) -> bytes:
    """Validate, serialize canonically, write atomically, re-read and
    re-validate. Returns the written bytes. Refuses to leave an invalid
    file behind."""
    validate(doc)
    data = canonical_bytes(doc)
    write_atomic(path, data)
    reread = json.loads(Path(path).read_text("utf-8"))
    validate(reread)
    if canonical_bytes(reread) != data:
        raise ResultValidationError(f"{path}: re-read canonical mismatch")
    return data


def assert_refusals() -> None:
    """Prove the writer's refusals (used by the unit tests)."""
    base = minimal_doc()

    def refuse(mutate_doc) -> None:
        bad = json.loads(json.dumps(base))  # deep copy
        mutate_doc(bad)
        try:
            validate(bad)
        except ResultValidationError:
            return
        raise AssertionError("expected ResultValidationError")

    refuse(lambda d: d.__setitem__("schema", "e1-ml-results-v2"))
    refuse(lambda d: d["arms"].pop("learned/learned"))
    refuse(lambda d: d["arms"].__setitem__("extra/arm", d["arms"]["random/random"]))
    refuse(lambda d: d["arms"]["random/random"].pop("best_exact_size"))
    refuse(lambda d: d["arms"]["random/random"].__setitem__("best_exact_size", "big"))
    refuse(lambda d: d["arms"]["random/random"].__setitem__("noise_mean_flip_prob", 2.0))
    refuse(lambda d: d["scorer"].__setitem__("floor_size", None))
    refuse(lambda d: d["dataset"].__setitem__("states", True))
    refuse(lambda d: d["environment"].__setitem__("mps_available", 1))
    refuse(lambda d: d.__setitem__("wall_seconds", float("nan")))

    # v2-specific refusals
    v2base = minimal_v2_doc()

    def refuse_v2(mutate_doc) -> None:
        bad = json.loads(json.dumps(v2base))
        mutate_doc(bad)
        try:
            validate(bad)
        except ResultValidationError:
            return
        raise AssertionError("expected ResultValidationError (v2)")

    refuse_v2(lambda d: d.pop("v2"))
    refuse_v2(lambda d: d["v2"].__setitem__("arch", "v3"))
    refuse_v2(lambda d: d["v2"].__setitem__("budget_jitter", 1))
    refuse_v2(lambda d: d["v2"]["exact_transitions"].pop("validation"))
    refuse_v2(lambda d: d["v2"].__setitem__("perturb_prob", float("inf")))

    # v3-specific refusals
    v3base = minimal_v3_doc()

    def refuse_v3(mutate_doc) -> None:
        bad = json.loads(json.dumps(v3base))
        mutate_doc(bad)
        try:
            validate(bad)
        except ResultValidationError:
            return
        raise AssertionError("expected ResultValidationError (v3)")

    refuse_v3(lambda d: d.pop("v3"))
    refuse_v3(lambda d: d["v3"].__setitem__("arch", "v2"))
    refuse_v3(lambda d: d["v3"]["corpus"].pop("test_positive"))
    refuse_v3(lambda d: d["v3"]["critic"].__setitem__("test_spearman", "hi"))
    refuse_v3(lambda d: d["arms"]["random/random"].pop("stop_rate"))
    refuse_v3(lambda d: d["arms"]["random/random"].__setitem__("stop_rate", 2.0))
    refuse_v3(lambda d: d["arms"]["random/random"].__setitem__(
        "budget_histogram", "k1"))
    refuse_v3(lambda d: d["v3"].__setitem__("winner_verified", 1))
    refuse_v3(lambda d: d["models"].pop("actor"))


def minimal_doc() -> dict[str, Any]:
    """A schema-valid v1 skeleton (used by tests and as scaffolding)."""
    return _skeleton(SCHEMA_V1, with_v2=False)


def minimal_v2_doc() -> dict[str, Any]:
    """A schema-valid v2 skeleton (arch-v2 documents with the extra
    ``v2`` section)."""
    return _skeleton(SCHEMA_V2, with_v2=True)


def minimal_v3_doc() -> dict[str, Any]:
    """A schema-valid v3 skeleton (actor-critic arch)."""
    doc = _skeleton(SCHEMA_V3, with_v2=False)
    doc["models"] = {
        "initializer": {"params": 0, "safetensors_bytes": 0, "path": ""},
        "actor": {"params": 0, "safetensors_bytes": 0, "path": ""},
        "critic": {"params": 0, "safetensors_bytes": 0, "path": ""},
        "font_encoder": {"params": 0, "safetensors_bytes": 0, "path": ""},
    }
    v3_arm = dict(next(iter(doc["arms"].values())))
    v3_arm.update({
        "stop_rate": 0.0,
        "budget_histogram": [],
        "flips_per_action": 0.0,
        "unique_states": 0,
        "exact_evaluations": 0,
    })
    doc["arms"] = {name: dict(v3_arm) for name in doc["arms"]}
    doc["v3"] = {
        "arch": "v3",
        "seeds": [],
        "budgets": [1, 2, 4, 8, 16, 32, 64, 128, 256],
        "ink_budgets": [64, 128, 256, 512, 1024, 1536, 2048, 3072],
        "corpus": {
            "parents": 0,
            "candidates": 0,
            "scored": 0,
            "exact": False,
            "seconds": 0.0,
            "train_pairs": 0,
            "validation_pairs": 0,
            "test_pairs": 0,
            "train_positive": 0,
            "validation_positive": 0,
            "test_positive": 0,
            "train_negative": 0,
            "validation_negative": 0,
            "test_negative": 0,
            "train_neutral": 0,
            "validation_neutral": 0,
            "test_neutral": 0,
        },
        "critic": {
            "validation_spearman": 0.0,
            "validation_pairwise_accuracy": 0.0,
            "test_spearman": 0.0,
            "test_pairwise_accuracy": 0.0,
        },
        "pretraining": {
            "init_steps": 0,
            "critic_steps": 0,
            "actor_steps": 0,
            "seconds": 0.0,
        },
        "active_search": {
            "updates": 0,
            "rollouts_per_update": 0,
            "max_actions": 0,
            "seconds": 0.0,
            "mean_reward": 0.0,
        },
        "collapse": {
            "across_state_jaccard": 0.0,
            "within_state_jaccard": 0.0,
            "ink_trend": 0.0,
            "stop_rate": 0.0,
            "unique_states": 0,
            "verdict": "unknown",
        },
        "winner_verified": False,
    }
    return doc


def _skeleton(schema: str, *, with_v2: bool) -> dict[str, Any]:
    arm = {
        "best_exact_size": 0,
        "best_nonfloor_exact_size": -1,
        "best_proxy": 0,
        "proxy_candidates": 0,
        "finalists": 0,
        "eval_seeds": [],
        "delta_vs_floor": 0,
        "noise_mean_flip_prob": 0.0,
        "noise_pairwise_jaccard": 0.0,
        "noise_clear_fraction": 0.0,
        "noise_fixed_mask_similarity": 0.0,
    }
    doc = {
        "schema": schema,
        "arms": {
            "random/random": dict(arm),
            "learned/random": dict(arm),
            "random/learned": dict(arm),
            "learned/learned": dict(arm),
        },
        "scorer": {
            "mode": "fake",
            "exact": False,
            "binary": "fake",
            "floor_size": 0,
        },
        "font": {"glyph_count": 0, "raw_bin": "", "fnv_hex": ""},
        "environment": {
            "device": "cpu",
            "torch": "",
            "numpy": "",
            "python": "",
            "mps_available": False,
        },
        "models": {
            "init": {"params": 0, "safetensors_bytes": 0, "path": ""},
            "noise": {"params": 0, "safetensors_bytes": 0, "path": ""},
        },
        "dataset": {
            "initial_states": 0,
            "trajectories": 0,
            "states": 0,
            "transition_pairs": 0,
            "train_pairs": 0,
            "heldout_pairs": 0,
            "elites": 0,
            "heldout_elites": 0,
        },
        "training": {
            "init_steps": 0,
            "noise_steps": 0,
            "init_final_loss": 0.0,
            "noise_final_loss": 0.0,
            "seconds": 0.0,
        },
        "evaluation": {
            "eval_seeds": [],
            "starts_per_arm_seed": 0,
            "steps_per_start": 0,
            "proxy_states": 0,
            "finalists": 0,
        },
        "exact_evaluation": {
            "count": 0,
            "batches": 0,
            "seconds": 0.0,
            "exact": False,
        },
        "collapse_check": {
            "heldout_states": 0,
            "mean_flip_prob": 0.0,
            "mean_pairwise_jaccard": 0.0,
            "random_mask_mean_jaccard": 0.0,
            "clear_fraction": 0.0,
            "ink_trend_final_vs_start": 0.0,
            "verdict": "unknown",
        },
        "wall_seconds": 0.0,
    }
    if with_v2:
        doc["v2"] = {
            "arch": "v2",
            "mixture_components": 4,
            "perturb_prob": 0.5,
            "budget_jitter": True,
            "similarity_penalty_weight": 0.0,
            "component_diversity_weight": 0.0,
            "exact_transitions": {
                "scored": 0,
                "train": 0,
                "validation": 0,
                "train_improved": 0,
                "validation_improved": 0,
                "exact": False,
                "seconds": 0.0,
                "mean_p_improved": 0.0,
                "mean_p_degraded": 0.0,
            },
            "collapse": {
                "within_state_sample_jaccard": 0.0,
                "samples_per_state": 1,
            },
        }
    return doc
