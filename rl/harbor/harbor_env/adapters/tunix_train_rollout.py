"""Rollout-worker registry module for `tunix_train` runs.

Configure it in a Tunix YAML recipe with
`registry_module=harbor_env.adapters.tunix_train_rollout`,
`env_class_path=harbor_env`, and `agent_class_path=harbor_agent`. Importing it
registers `harbor_env` and `harbor_agent` (see `harbor_env.adapters.tunix`)
and copies the tasks of the mixture file named by `$TRELLIS_MIXTURE` to
`tunix_train.STAGE_ROOT`, where the orchestrator's requests point. The worker
imports this module once at start-up, so a missing mixture, task or image
stops the worker there rather than failing every episode later. It also makes
the worker's pod the owner of the sandboxes it creates (`owner_pod`), so they
are deleted with the pod.

The sandbox namespace defaults to the launcher's `NAMESPACE` when the mixture
leaves it out (see `tunix_recipe`).
"""

import os

# Imported to register harbor_env and harbor_agent.
from harbor_env.adapters import tunix
from harbor_env.adapters import tunix_recipe
from harbor_env.adapters import tunix_train

_mixture = tunix_recipe.with_environment_kwargs(
    tunix_train.load_mixture(os.environ[tunix_train.MIXTURE_ENV])
)
tunix_train.stage_tasks(_mixture)
# Always set owner_pod (even None) so an unverified owner_pod from the mixture
# or request cannot pass through to HarborEnv.
tunix.WORKER_ENVIRONMENT_KWARGS["owner_pod"] = tunix_train.worker_owner_pod(
    _mixture
)
