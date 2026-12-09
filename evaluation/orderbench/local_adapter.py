"""Load a user-selected model adapter in its own inference environment."""
import importlib.util
from pathlib import Path
import sys


def load_adapter(args):
    """The module must export create_backend(args); the returned object implements generate."""
    path = Path(args.local_adapter).resolve()
    spec = importlib.util.spec_from_file_location("orderbench_user_adapter", path)
    if not path.is_file() or spec is None or spec.loader is None:
        raise ValueError(f"Expected a Python adapter file: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    directory = str(path.parent)
    added_directory = directory not in sys.path
    if added_directory:
        # Inference runs one adapter per process. Keep sibling modules available during generate().
        sys.path.insert(0, directory)
    try:
        spec.loader.exec_module(module)
        factory = getattr(module, "create_backend", None)
        if not callable(factory):
            raise ValueError("The adapter must define create_backend(args)")
        backend = factory(args)
        if not callable(getattr(backend, "generate", None)):
            raise ValueError("create_backend(args) must return an object with generate()")
        return backend
    except BaseException:
        if added_directory:
            sys.path.remove(directory)
        raise
