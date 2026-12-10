import pytest

# The most models the backend keeps loaded before it restarts its workers.
MAX_LOADED_MODELS = 2


class _BoundedBackend:
    """A SubprocessBackend that shuts its workers down once they hold
    MAX_LOADED_MODELS models, before loading another.

    The backend keeps every worker and every model it has loaded for the
    session. Each GRACE model is a TensorFlow graph, and the contracts load
    several per environment profile: in one session they outgrew the 8 GB of
    a CI runner, which was shut down partway through (2026-12-09).
    """

    def __init__(self, backend):
        self._backend = backend

    def _bound(self):
        if len(self._backend.prepared_models) >= MAX_LOADED_MODELS:
            self._backend.shutdown()

    def execute(self, *args, **kwargs):
        self._bound()
        return self._backend.execute(*args, **kwargs)

    def try_execute(self, *args, **kwargs):
        self._bound()
        return self._backend.try_execute(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._backend, name)


@pytest.fixture(scope="session")
def atomforge_backend():
    from atomforge.backend.subprocess import SubprocessBackend

    with SubprocessBackend() as backend:
        yield _BoundedBackend(backend)
