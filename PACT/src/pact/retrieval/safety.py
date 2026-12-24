"""Restrict index construction to approved inputs and offline resources."""

from __future__ import annotations

import builtins
import io
import os
import posixpath
import re
import socket
import sqlite3
import urllib.request
from collections.abc import MutableMapping
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from pathlib import Path
from urllib.parse import unquote, urlparse, urlsplit

from pact.extraction.responses import offline_network_guard
from pact.graph.audit import check_input_path as check_graph_input_path
from pact.providers.client import BASE_URL, _NoRedirect

_score_paths = ContextVar('prediction_label_paths', default=frozenset())


def check_input_path(value, *, backup=False):
    """Preserve S11's firewall and deny outcome components at any location."""
    check_graph_input_path(value, backup=backup)
    if backup or isinstance(value, int) or value is None:
        return
    if isinstance(value, (list, tuple)):
        for item in value:
            check_input_path(item, backup=backup)
        return
    try:
        raw = os.fsdecode(os.fspath(value))
    except TypeError:
        return
    if raw.startswith('file:'):
        raw = unquote(urlparse(raw).path)
    candidates = [raw.replace('\\', '/'), posixpath.normpath(raw.replace('\\', '/'))]
    try:
        candidates.append(str(Path(raw).resolve(strict=False)).replace('\\', '/'))
    except (OSError, ValueError):
        pass
    for candidate in candidates:
        parts = (part.casefold().split(':', 1)[0].rstrip(' .') for part in candidate.split('/'))
        if any(part in ('labels', 'market_windows') for part in parts):
            raise PermissionError('S12 cannot access labels or market_windows')


class _CredentialEnvironment(MutableMapping):
    """Only direct reads by authorized paid commands can expose credentials."""

    def __init__(self, environment, *, network=False, dual=False):
        self.environment = environment
        self.network = network
        self.dual = dual

    @staticmethod
    def _name(key):
        return (key.decode('ascii', 'ignore') if isinstance(key, bytes) else str(key)).upper()

    @classmethod
    def _credential(cls, key):
        return cls._name(key).endswith(('_API_KEY', '_API_KEY_2', '_TOKEN', '_SECRET'))

    def __getitem__(self, key):
        if self._credential(key) and not (
            self.network
            and (
                self._name(key) == 'DASHSCOPE_API_KEY'
                or self.dual
                and self._name(key) == 'DASHSCOPE_API_KEY_2'
            )
        ):
            raise PermissionError('S12 credential access is forbidden for this command')
        return self.environment[key]

    def __setitem__(self, key, value):
        if self._credential(key):
            raise PermissionError('S12 cannot modify process credentials')
        self.environment[key] = value

    def __delitem__(self, key):
        if self._credential(key):
            raise PermissionError('S12 cannot modify process credentials')
        del self.environment[key]

    def __iter__(self):
        return (key for key in self.environment if not self._credential(key))

    def __len__(self):
        return sum(1 for _ in self)


def _check_batch_http(request):
    """Reject non-Batch URLs before urllib can resolve or connect to a host.

    BatchClient additionally validates IDs, response redirects and authentication
    boundaries. The signed OSS download is the sole unauthenticated exception.
    """
    value = request.full_url if isinstance(request, urllib.request.Request) else request
    if not isinstance(value, str):
        raise PermissionError('S12 permits only official Batch HTTP requests')
    parsed = urlsplit(value)
    official = urlsplit(BASE_URL)
    try:
        valid_port = parsed.port in (None, 443)
    except ValueError:
        valid_port = False
    if (
        parsed.scheme != 'https'
        or not valid_port
        or parsed.username
        or parsed.password
        or parsed.fragment
        or not parsed.hostname
    ):
        raise PermissionError('S12 permits only official HTTPS Batch requests')
    if parsed.hostname == official.hostname:
        tail = parsed.path.removeprefix(official.path + '/')
        if (
            not parsed.path.startswith(official.path + '/')
            or parsed.query
            or not re.fullmatch(
                r'(?:files(?:/[A-Za-z0-9_-]+(?:/content)?)?|batches(?:/[A-Za-z0-9_-]+)?)', tail
            )
        ):
            raise PermissionError('S12 HTTP path is outside the Batch API')
    elif parsed.hostname.endswith('.aliyuncs.com'):
        if (
            not isinstance(request, urllib.request.Request)
            or request.get_method() != 'GET'
            or any(key.casefold() == 'authorization' for key, _ in request.header_items())
        ):
            raise PermissionError('S12 signed downloads must be unauthenticated GET requests')
    else:
        raise PermissionError('S12 HTTP host is outside the official Batch whitelist')


@contextmanager
def embedding_runtime_guard(
    *, network=False, backup=False, scoring=False, realtime=False, dual=False
):
    """Apply the same file firewall in paid and offline entry points.

    Paid jobs have mutually exclusive transports. S14 r2 permits one exact POST URL.
    """
    if dual and not realtime:
        raise ValueError('Two slots are reserved for S17 realtime dispatch')
    if realtime and not network:
        raise ValueError('The realtime endpoint is reserved for paid jobs')
    if scoring and (network or backup):
        raise ValueError('Scoring requires offline isolation')
    if network and backup:
        raise ValueError('S12 backup is strictly offline')
    import pyarrow as pa
    import pyarrow.dataset as ds
    import pyarrow.parquet as pq

    environment = os.environ
    environment_b = getattr(os, 'environb', None)
    originals = []

    def replace(owner, name, value):
        originals.append((owner, name, getattr(owner, name)))
        setattr(owner, name, value)

    def wrap(owner, name, *, opaque=False):
        original = getattr(owner, name)

        def guarded(value, *args, **kwargs):
            if (
                scoring
                and _score_paths.get()
                and isinstance(value, (str, Path))
                and Path(value) in _score_paths.get()
                and Path(value).resolve() == Path(value)
            ):
                if (owner, name) in ((pq, 'read_table'), (ds, 'dataset')):
                    return original(value, *args, **kwargs)
                if (
                    owner in (builtins, io)
                    and name == 'open'
                    and (args[0] if args else kwargs.get('mode')) == 'rb'
                    and not kwargs.get('opener')
                ):
                    return original(value, *args, **kwargs)
            check_input_path(value, backup=backup and opaque)
            return original(value, *args, **kwargs)

        replace(owner, name, guarded)

    with nullcontext() if network else offline_network_guard():
        try:
            os.environ = _CredentialEnvironment(environment, network=network, dual=dual)
            if environment_b is not None:
                os.environb = _CredentialEnvironment(environment_b, network=network, dual=dual)
            for owner, name in ((builtins, 'open'), (io, 'open'), (os, 'open')):
                wrap(owner, name, opaque=True)
            for owner, name in (
                (sqlite3, 'connect'),
                (pq, 'read_table'),
                (pq, 'read_metadata'),
                (pq, 'read_schema'),
                (pq, 'ParquetFile'),
                (pa, 'memory_map'),
                (pa, 'OSFile'),
                (ds, 'dataset'),
            ):
                wrap(owner, name)
            for name in ('putenv', 'unsetenv'):
                original = getattr(os, name)

                def credential_guard(key, *args, _original=original):
                    if _CredentialEnvironment._credential(key):
                        raise PermissionError('S12 cannot modify process credentials')
                    return _original(key, *args)

                replace(os, name, credential_guard)
            if network:
                original_open = urllib.request.OpenerDirector.open
                if realtime:
                    build = urllib.request.build_opener

                    def direct_opener(*handlers):
                        if len(handlers) != 1 or not isinstance(handlers[0], _NoRedirect):
                            raise PermissionError(
                                'Realtime transport requires the no-redirect handler'
                            )
                        return build(urllib.request.ProxyHandler({}), *handlers)

                    replace(urllib.request, 'build_opener', direct_opener)

                def guarded_http(opener, request, *args, **kwargs):
                    if realtime:
                        if (
                            not isinstance(request, urllib.request.Request)
                            or request.full_url != BASE_URL + '/chat/completions'
                            or request.get_method() != 'POST'
                            or request.has_proxy()
                            or not any(isinstance(h, _NoRedirect) for h in opener.handlers)
                        ):
                            raise PermissionError('Only the direct Beijing chat POST is permitted')
                    else:
                        _check_batch_http(request)
                    return original_open(opener, request, *args, **kwargs)

                replace(urllib.request.OpenerDirector, 'open', guarded_http)
            else:

                def denied_network(*args, **kwargs):
                    raise PermissionError('Offline S12 forbids all network and DNS access')

                for name in ('gethostbyname', 'gethostbyname_ex', 'gethostbyaddr', 'getnameinfo'):
                    replace(socket, name, denied_network)
                if hasattr(socket.socket, 'sendmsg'):
                    replace(socket.socket, 'sendmsg', denied_network)
            yield
        finally:
            for owner, name, original in reversed(originals):
                setattr(owner, name, original)
            os.environ = environment
            if environment_b is not None:
                os.environb = environment_b
