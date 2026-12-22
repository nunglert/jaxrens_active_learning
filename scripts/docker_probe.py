"""Install-verification probe run by the Dockerfile (both targets).

The run-side block is conditional: with [run] left
out, remote_handler + jaxrens are both absent and the run-side imports are
skipped rather than failing the build. When [run] IS installed, we
additionally check `import remote_handler` and `import jaxrens` directly --
jaxrens_al only imports remote_handler transitively and never imports
jaxrens at all (jaxrens runs on the cluster), so without explicit probes
those packages could be broken or missing and the build would still pass.
"""

import importlib.util
import jaxrens_al
print(f"jaxrens_al {jaxrens_al.__version__} OK")

run_side = all(
    importlib.util.find_spec(n) is not None
    for n in ("remote_handler", "jaxrens")
)
if not run_side:
    print("run-side ([run] extra) not installed; skipping its checks")
else:
    import remote_handler
    print(f"remote_handler {getattr(remote_handler, '__version__', '?')} OK")
    import jaxrens
    print(f"jaxrens {getattr(jaxrens, '__version__', '?')} OK")
    import torch_sim  # noqa: F401  (direct [run] dep; breaks on torch API drift)
    print("torch_sim import OK")
    from jaxrens_al.run.sampler import JaxrensNSSampler  # noqa: F401
    print("JaxrensNSSampler import OK")
