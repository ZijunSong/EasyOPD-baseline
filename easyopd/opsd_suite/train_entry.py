"""Shared ``train()`` classmethod for the 10 OPSD-suite methods."""

from __future__ import annotations

from typing import Any


def opsd_suite_train(
    cls,
    config: dict[str, Any],
    *,
    dry_run: bool = False,
    output_dir: str | None = None,
    extra_args: dict[str, Any] | None = None,
) -> Any:
    """Launch verl ``main_ppo`` for an OPSD-suite method.

    Original EasyOPD recipes for ``sdpo`` / ``opcd`` (``examples/sdpo``,
    ``examples/opcd``) are left unchanged: those configs do not carry the
    suite markers, so this entrypoint raises instead of hijacking them.
    """
    from easyopd.opsd_suite.trainer import is_opsd_suite_launch, launch_opsd_suite_train

    extra_args = extra_args or {}
    method_name = getattr(cls, "name", None)
    if method_name is None:
        raise TypeError(f"{cls!r} has no name")
    if method_name in ("sdpo", "opcd") and not is_opsd_suite_launch(method_name, config, extra_args):
        raise NotImplementedError(
            f"Method '{method_name}' was loaded without an OPSD-suite config. "
            f"Use easyopd/config/opsd_suite/{method_name}.yaml "
            f"(scripts/opsd_suite/run.py / run_method.sh), "
            f"or the original examples/{method_name} trainer."
        )
    return launch_opsd_suite_train(
        method_name,
        config,
        dry_run=dry_run,
        output_dir=output_dir,
        extra_args=extra_args,
    )
