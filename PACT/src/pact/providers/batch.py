"""Handle batch uploads, job state and immutable response files."""

from __future__ import annotations

import hashlib
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from pact.providers.client import (
    BASE_URL,
    CredentialExposureError,
    _check_credentials,
    _strict_json,
)


class BatchTransportError(RuntimeError):
    """The operation may have reached the server; POST must never be repeated."""


class BatchProtocolError(RuntimeError):
    pass


class _RejectRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


@dataclass(frozen=True)
class BatchResponse:
    status: int
    body: bytes
    headers: dict

    def json(self):
        value = _strict_json(self.body)
        if not isinstance(value, dict):
            raise BatchProtocolError('Batch response must be a JSON object')
        return value


def scan_bytes(payload, secret=None):
    """Scan raw and decoded JSON/JSONL before any asset is persisted."""
    if secret:
        _check_credentials(payload, secret)
        for line in payload.splitlines():
            if line.strip():
                _check_credentials(line, secret)


def immutable_write(path, payload, *, secret=None):
    scan_bytes(payload, secret)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != payload:
            raise BatchProtocolError('Immutable Batch cache differs from existing bytes')
    else:
        with path.open('xb') as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
    return hashlib.sha256(payload).hexdigest(), len(payload)


def remote_id(value):
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9_-]+', value):
        raise BatchProtocolError('Invalid remote Batch/file identifier')
    return value


class BatchClient:
    def __init__(self, base_url=BASE_URL, *, opener=None, timeout=180, secret=None):
        if base_url != BASE_URL:
            raise ValueError('Only the Beijing official compatible endpoint is allowed')
        self.base_url = base_url
        self.secret = os.environ.get('DASHSCOPE_API_KEY') if secret is None else secret
        if (
            not isinstance(self.secret, str)
            or not self.secret
            or self.secret.strip() != self.secret
            or any(c in self.secret for c in '\r\n')
        ):
            raise BatchTransportError('DASHSCOPE_API_KEY is missing or malformed')
        self.opener = opener or urllib.request.build_opener(
            urllib.request.ProxyHandler({}), _RejectRedirect()
        )
        self.timeout = timeout

    def _exchange(self, url, method='GET', body=None, content_type=None, *, authenticated=True):
        headers = {'Accept': 'application/json'}
        if authenticated:
            if not url.startswith(self.base_url + '/'):
                raise BatchProtocolError('Authentication cannot leave the official Batch endpoint')
            headers['Authorization'] = 'Bearer ' + self.secret
        if content_type:
            headers['Content-Type'] = content_type
        if body is not None:
            scan_bytes(body, self.secret)
        request = urllib.request.Request(url, data=body, headers=headers, method=method)
        try:
            try:
                response = self.opener.open(request, timeout=self.timeout)
            except urllib.error.HTTPError as error:
                response = error
            with response:
                status = response.status if hasattr(response, 'status') else response.code
                payload = response.read()
                safe_headers = {
                    name.lower(): value
                    for name, value in response.headers.items()
                    if name.lower() in ('location', 'content-type', 'x-request-id')
                }
            scan_bytes(payload, self.secret)
            for value in safe_headers.values():
                scan_bytes(value.encode('utf8'), self.secret)
            return BatchResponse(status, payload, safe_headers)
        except (BatchProtocolError,):
            raise
        except Exception as error:
            if isinstance(error, CredentialExposureError):
                raise
            raise BatchTransportError(
                f'{method} Batch transport failed ({type(error).__name__}); no retry'
            ) from None

    def upload(self, path):
        payload = Path(path).read_bytes()
        scan_bytes(payload, self.secret)
        boundary = 'pitkg_' + hashlib.sha256(payload).hexdigest()
        body = (
            (
                f'--{boundary}\r\nContent-Disposition: form-data; name="purpose"\r\n\r\nbatch\r\n'
                f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="input.jsonl"\r\n'
                'Content-Type: application/jsonl\r\n\r\n'
            ).encode()
            + payload
            + f'\r\n--{boundary}--\r\n'.encode()
        )
        return self._exchange(
            self.base_url + '/files', 'POST', body, 'multipart/form-data; boundary=' + boundary
        )

    def create(self, file_id, completion_window='24h', *, endpoint='/v1/chat/completions'):
        if not isinstance(endpoint, str) or endpoint not in (
            '/v1/chat/completions',
            '/v1/embeddings',
        ):
            raise BatchProtocolError('Batch endpoint is outside the permitted whitelist')
        if completion_window != '24h':
            raise BatchProtocolError('Frozen Batch completion window changed')
        body = json.dumps(
            {
                'input_file_id': remote_id(file_id),
                'endpoint': endpoint,
                'completion_window': completion_window,
            },
            separators=(',', ':'),
        ).encode()
        return self._exchange(self.base_url + '/batches', 'POST', body, 'application/json')

    def retrieve(self, batch_id):
        return self._exchange(self.base_url + '/batches/' + remote_id(batch_id))

    def download(self, file_id):
        response = self._exchange(self.base_url + '/files/' + remote_id(file_id) + '/content')
        if response.status != 302:
            return response
        location = response.headers.get('location', '')
        parsed = urllib.parse.urlsplit(location)
        if (
            parsed.scheme != 'https'
            or not parsed.hostname
            or not parsed.hostname.endswith('.aliyuncs.com')
            or parsed.username
            or parsed.password
            or parsed.port not in (None, 443)
            or parsed.fragment
        ):
            raise BatchProtocolError(
                'Signed content redirect is outside the permitted HTTPS aliyuncs.com domain'
            )
        return self._exchange(location, authenticated=False)
