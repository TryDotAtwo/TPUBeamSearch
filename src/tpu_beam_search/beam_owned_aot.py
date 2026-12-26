"""Optional trusted AOT loading for the external owned consumer only.

JAX's executable serialization is experimental (local CPU 0.10.1; target
TPU 0.10.2). This is not a portable StableHLO or cross-runtime cache.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from importlib.metadata import version
import json
import os
from pathlib import Path
import pickle
import sys

import jax


_active_cache = ContextVar('owned_consumer_aot_cache', default=None)


@contextmanager
def owned_consumer_aot_cache(directory, execution_profile, *, write=False):
    """Opt in around the existing session/consumer factory, not each search.

    ``execution_profile`` must identify the exact source, runtime, topology,
    flags AND all resolved static consumer semantics: geometry, scoring mode,
    stop policy, service period, etc. Use the delivery execution_profile for
    its fixed notebook; a generic caller must include its additional static
    choices. A beam or argument shape alone is not semantic identity. Opaque
    Python closures are not automatically fingerprinted here.

    Only trusted private artifacts may be loaded: their PyTree metadata uses
    pickle. ``write=True`` exports on the first ordinary invocation. Reading
    never calls trace/lower to check a hit. Missing/unloadable artifacts can
    fall back to JIT before dispatch. A conflicting identity or argument ABI
    raises before dispatch; execution errors are never caught and retried.
    The wrapper survives the context as part of the prepared session.
    """
    profile = json.loads(json.dumps(execution_profile, sort_keys=True, allow_nan=False))
    required = ('source_sha256', 'runtime', 'topology', 'xla_flags')
    if not isinstance(profile, dict) or any(name not in profile for name in required):
        raise ValueError('AOT requires the complete explicit execution_profile, not just beam/shape')
    source = profile['source_sha256']
    if not isinstance(source, str) or len(source) != 64 or any(c not in '0123456789abcdef' for c in source):
        raise ValueError('AOT execution_profile requires its exact source_sha256')
    token = _active_cache.set((Path(directory), profile, bool(write)))
    try:
        yield
    finally:
        _active_cache.reset(token)


def _argument_signature(args, kwargs):
    leaves, tree = jax.tree.flatten((args, kwargs))
    arrays = []
    for value in leaves:
        aval = jax.typeof(value)
        shape = tuple(aval.shape)
        sharding = getattr(value, 'sharding', None)
        placement = None if sharding is None else (
            str(sharding), sharding.memory_kind,
            tuple((d.platform, d.id, d.process_index, str(index))
                  for d, index in sharding.devices_indices_map(shape).items()))
        arrays.append((shape, str(aval.dtype), bool(aval.weak_type), placement))
    return tree, tuple(arrays)


class _OwnedConsumerAOT:
    def __init__(self, jitted, mesh, width, config):
        self._jitted = jitted
        directory, profile, self._write = config
        self._path = directory / f'consumer-block-owned-w{width}.pkl'
        from .beam_hardware import location
        self._devices = tuple(mesh.devices.flat)
        self._identity = {
            'execution_profile': profile,
            'function': f'beam_frontier_scheduler.consumer_block.owned_call/width={width}',
            'runtime': (jax.__version__, version('jaxlib'), sys.version_info[:2]),
            'devices': tuple((d.platform, d.id, d.process_index, d.device_kind,
                              d.client.platform_version, location(d)) for d in self._devices),
            'flags': {name: os.environ.get(name, '') for name in profile['xla_flags']},
        }
        self._compiled = None
        self._signature = None
        self._fallback = False
        self.aot_status = 'pending'
        self.aot_error = None

    def __getattr__(self, name):
        return getattr(self._jitted, name)

    def __call__(self, *args, **kwargs):
        if self._fallback:
            return self._jitted(*args, **kwargs)
        signature = _argument_signature(args, kwargs)
        if self._signature is not None and signature != self._signature:
            raise ValueError('owned consumer AOT argument signature mismatch before dispatch')
        if self._compiled is None:
            from jax.experimental.serialize_executable import deserialize_and_load, serialize

            if self._path.is_file():
                # Identity and ABI validation precedes executable loading and
                # the first opportunity to dispatch/donate an argument.
                with self._path.open('rb') as stream:
                    artifact = pickle.load(stream)
                if artifact['identity'] != self._identity:
                    raise ValueError('owned consumer AOT execution identity mismatch before dispatch')
                if artifact['signature'] != signature:
                    raise ValueError('owned consumer AOT argument signature mismatch before dispatch')
                try:
                    self._compiled = deserialize_and_load(
                        *artifact['serialized'], backend=self._devices[0].client,
                        execution_devices=self._devices)
                except Exception as exc:
                    self.aot_status, self.aot_error = 'jit_fallback_load', str(exc)
                    self._fallback = True
                else:
                    self.aot_status = 'loaded'
            elif self._write:
                self._compiled = self._jitted.lower(*args, **kwargs).compile()
                try:
                    artifact = {'identity': self._identity, 'signature': signature,
                                'serialized': serialize(self._compiled)}
                    self._path.parent.mkdir(parents=True, exist_ok=True)
                    temporary = self._path.with_suffix('.tmp')
                    temporary.write_bytes(pickle.dumps(artifact, protocol=pickle.HIGHEST_PROTOCOL))
                    temporary.replace(self._path)
                    self.aot_status = 'written'
                except Exception as exc:
                    self.aot_status, self.aot_error = 'jit_fallback_export', str(exc)
                    self._compiled = None
                    self._fallback = True
            else:
                self.aot_status = 'jit_fallback_missing'
                self._fallback = True
            self._signature = signature
        # Deliberately outside every fallback handler: execution can consume
        # owned buffers even when its eventual result is an exception.
        call = self._jitted if self._fallback else self._compiled
        return call(*args, **kwargs)


def _optional_owned_consumer_aot(jitted, mesh, width):
    config = _active_cache.get()
    return jitted if config is None else _OwnedConsumerAOT(jitted, mesh, width, config)
