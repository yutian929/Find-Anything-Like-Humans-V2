"""Bounded asynchronous verification of immutable instance snapshots.

This module does not load a model or attach itself to the mapping pipeline.
``factory`` is called lazily, exclusively by one worker thread, and returns a
callable ``backend(query, payload)``. Payloads must already be owned immutable
snapshots (for example read-only RGB arrays); a reference token must change when
their content changes. The worker never reads a live instance registry.

Submit the same query/request_key on snapshot refreshes. Only an explicit new
request_key or changed query starts a new query generation. This lets an unchanged
reference finish even while other instances are added or updated. Failed results
remain unknown for that request and are not cached; a new request can retry them.
"""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass
import math
import threading
import time


@dataclass(frozen=True)
class _Item:
    gid: int
    ref_token: object
    payload: object
    revision: int


@dataclass(frozen=True)
class _Job:
    generation: int
    query: str
    item: _Item


class QueryVerificationWorker:
    """One lazy backend owner, a latest pending set, and a bounded result LRU.

    ``submit(query, items, request_key=None)`` takes dictionaries containing
    ``gid``, ``ref_token`` and ``payload``. Both tokens must be hashable. Large
    data are not copied under the lock. Duplicate IDs and oversized snapshots
    are rejected before changing the active request.

    Backend results contain ``decision`` (yes/no/uncertain), ``reason`` and
    optional ``elapsed_ms``. Scalar diagnostic fields such as raw_answer are
    retained; nested mutable model data are not exposed. Exceptions become unknown and
    never enter the LRU. Polling returns owned small dictionaries. A stale job
    cannot publish after a query change, reference replacement, deletion, clear
    or close. Close is bounded; an executing backend cannot be forcibly stopped.
    """

    def __init__(self, factory, max_cache=128, max_items=256):
        if not callable(factory):
            raise TypeError('factory must be callable')
        if int(max_cache) != max_cache or max_cache < 0:
            raise ValueError('max_cache must be a nonnegative integer')
        if int(max_items) != max_items or max_items < 1:
            raise ValueError('max_items must be a positive integer')
        self._factory = factory
        self._max_cache = int(max_cache)
        self._max_items = int(max_items)
        self._condition = threading.Condition()
        self._closed = False
        self._generation = 0
        self._query = ''
        self._request_key = None
        self._next_revision = 0
        self._items = {}
        self._results = {}
        self._pending = OrderedDict()
        self._inflight = None
        self._cache = OrderedDict()
        self._thread = threading.Thread(target=self._run, name='query-verification', daemon=True)
        self._thread.start()

    def submit(self, query, items, request_key=None):
        """Replace desired instances without waiting for backend work."""
        if not isinstance(query, str):
            raise TypeError('query must be a string')
        query = query.strip()
        hash(request_key)
        desired = {}
        for supplied in items:
            if len(desired) >= self._max_items:
                raise ValueError(f'At most {self._max_items} instance snapshots are allowed')
            gid, token = supplied['gid'], supplied['ref_token']
            if not isinstance(gid, int):
                raise TypeError('gid must be a Python int')
            hash(token)
            if gid in desired:
                raise ValueError('Duplicate instance ID')
            desired[gid] = (token, supplied['payload'])
        if not query:
            desired.clear()
        with self._condition:
            if self._closed:
                raise RuntimeError('Query verification worker is closed')
            if (query, request_key) != (self._query, self._request_key) or not query:
                self._generation += 1
                self._query, self._request_key = query, request_key
                self._items = {}
                self._results = {}
                self._pending.clear()
            previous = self._items
            self._items = {}
            for gid, (token, payload) in desired.items():
                old = previous.get(gid)
                if old is not None and old.ref_token == token:
                    self._items[gid] = old
                else:
                    self._next_revision += 1
                    self._items[gid] = _Item(gid, token, payload, self._next_revision)
                    self._results.pop(gid, None)
            self._results = {gid:value for gid,value in self._results.items() if gid in self._items}
            # Keep the order of still-valid queued work; frequent snapshots must
            # not repeatedly move the same unfinished instance to the back.
            self._pending = OrderedDict((gid, job) for gid, job in self._pending.items()
                                        if self._valid(job))
            for gid, item in self._items.items():
                busy = self._inflight
                if (gid not in self._results and gid not in self._pending
                        and not (busy is not None and busy.item.gid == gid and self._valid(busy))):
                    self._pending[gid] = _Job(self._generation, self._query, item)
            self._condition.notify()
            return self._generation

    def clear(self, request_key=None):
        """Invalidate current and in-flight results immediately."""
        return self.submit('', [], request_key=request_key)

    def poll(self):
        """Return a small owned snapshot without joining or waiting for inference."""
        with self._condition:
            results = {gid:dict(value) for gid,value in self._results.items()}
            pending = [gid for gid in self._items if gid not in results]
            errors = [value['error'] for value in results.values() if value.get('error')]
            return dict(generation=self._generation, request_key=self._request_key,
                        query=self._query, results=results, pending_ids=pending,
                        complete=not pending, error='; '.join(errors) if errors else None,
                        closed=self._closed)

    def close(self, timeout=.25):
        """Invalidate outputs and wait at most timeout seconds; return whether stopped."""
        if not math.isfinite(timeout) or timeout < 0:
            raise ValueError('timeout must be finite and nonnegative')
        with self._condition:
            self._closed = True
            self._generation += 1
            self._items = {}
            self._results = {}
            self._pending.clear()
            self._cache.clear()
            self._condition.notify()
        if threading.current_thread() is not self._thread:
            self._thread.join(timeout=timeout)
        return not self._thread.is_alive()

    def _valid(self, job):
        current = self._items.get(job.item.gid)
        return (not self._closed and job.generation == self._generation
                and current is not None and current.revision == job.item.revision)

    @staticmethod
    def _result(value, elapsed_ms):
        if not isinstance(value, Mapping) or value.get('decision') not in ('yes','no','uncertain'):
            raise ValueError('Backend must return decision yes, no or uncertain')
        supplied_ms = float(value.get('elapsed_ms', elapsed_ms))
        if not math.isfinite(supplied_ms) or supplied_ms < 0:
            supplied_ms = elapsed_ms
        diagnostics = {}
        reserved = {'decision','reason','elapsed_ms','error','ref_token','cached'}
        for key, field in value.items():
            if len(diagnostics) == 16:
                break
            if isinstance(key, str) and key not in reserved and isinstance(field, (str,int,float,bool,type(None))):
                diagnostics[key[:100]] = field[:2000] if isinstance(field, str) else field
        return dict(diagnostics, decision=value['decision'], reason=str(value.get('reason',''))[:2000],
                    elapsed_ms=supplied_ms, error=None)

    def _run(self):
        backend = None
        failed_factory_generation = None
        factory_error = None
        while True:
            with self._condition:
                while not self._closed and not self._pending:
                    self._condition.wait()
                if self._closed:
                    return
                _, job = self._pending.popitem(last=False)
                self._inflight = job
                key = (job.query, job.item.gid, job.item.ref_token)
                cached = self._cache.get(key)
                if cached is not None:
                    self._cache.move_to_end(key)
                    self._results[job.item.gid] = dict(cached, ref_token=job.item.ref_token, cached=True)
                    self._inflight = None
                    continue
            started = time.perf_counter()
            try:
                if backend is None:
                    if failed_factory_generation == job.generation:
                        raise RuntimeError(f'Backend initialization failed for this request: {factory_error}')
                    try:
                        backend = self._factory()
                        if not callable(backend):
                            backend = None
                            raise TypeError('factory must return a callable backend')
                    except Exception as exc:
                        # A failed multi-GB load must not be retried once per
                        # mapped instance. Only a new user request may retry it.
                        failed_factory_generation = job.generation
                        factory_error = f'{type(exc).__name__}: {exc}'[:2000]
                        raise
                    failed_factory_generation, factory_error = None, None
                # A request can be superseded while the lazy factory is loading.
                with self._condition:
                    valid = self._valid(job)
                if not valid:
                    with self._condition:
                        self._inflight = None
                    continue
                value = backend(job.query, job.item.payload)
                result = self._result(value, (time.perf_counter()-started)*1000.)
            except Exception as exc:
                error = f'{type(exc).__name__}: {exc}'[:2000]
                result = dict(decision='unknown', reason=error, error=error,
                              elapsed_ms=(time.perf_counter()-started)*1000.)
            with self._condition:
                if self._valid(job):
                    self._results[job.item.gid] = dict(result, ref_token=job.item.ref_token, cached=False)
                    if result['error'] is None and self._max_cache:
                        self._cache[key] = dict(result)
                        self._cache.move_to_end(key)
                        while len(self._cache) > self._max_cache:
                            self._cache.popitem(last=False)
                self._inflight = None
