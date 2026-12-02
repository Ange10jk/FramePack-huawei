"""Generate the taylorseer group with the existing FramePack-F1 batch runner."""

from pathlib import Path
import sys


GROUP = "taylorseer"
# TaylorSeer settings for this entry point.
CONFIG = dict(
    backend="taylor", mode="TaylorSeer", steps=25,
    max_order=1, fresh_threshold=4, first_enhance=1,
)


CACHE_FIELDS = ("max_order", "fresh_threshold", "first_enhance")
BACKEND_DEFAULTS = dict(max_order=0, fresh_threshold=5, first_enhance=1)


def with_taylorseer_settings(load_models):
    def load(group, snapshots, device, scratch):
        # Let the shared runner validate the backend defaults before overriding them.
        models = load_models({**group, **BACKEND_DEFAULTS}, snapshots, device, scratch)
        initialize_cache = models.ns["cache_init"]

        def cache_init(*args, **kwargs):
            cache, current = initialize_cache(*args, **kwargs)
            cache.update({name: group[name] for name in CACHE_FIELDS})
            cache["projected_single_stream"] = True
            return cache, current

        models.ns["cache_init"] = cache_init
        models.group = group
        return models

    return load


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
    import run_f1_i2v as runner

    runner.GROUPS[GROUP] = CONFIG
    runner.load_models = with_taylorseer_settings(runner.load_models)
    sys.argv[1:] = ["run", *sys.argv[1:], "--group", GROUP]
    sys.exit(runner.main())
