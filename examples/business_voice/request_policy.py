"""Explicit browser-origin allowlist for the local Demo and its public tunnel."""
import os
from urllib.parse import urlsplit


def _origin(value):
    try:
        url = urlsplit(value)
        if (url.scheme not in ('http', 'https') or not url.hostname or url.username is not None or url.password is not None
                or url.path not in ('', '/') or url.query or url.fragment):
            return None
        authority = url.hostname.lower()
        port = url.port
        if port is not None and port != (443 if url.scheme == 'https' else 80):
            authority += ':' + str(port)
        return url.scheme + '://' + authority, authority
    except (TypeError, ValueError):
        return None


def allowed_request(headers, port, public_origins=None):
    local = {f'http://127.0.0.1:{port}', f'http://localhost:{port}'}
    allowed = {f'127.0.0.1:{port}': local, f'localhost:{port}': local}
    configured = os.environ.get('DEMO_PUBLIC_ORIGINS', '') if public_origins is None else public_origins
    for value in configured.split(','):
        parsed = _origin(value.strip())
        if parsed:
            origin, authority = parsed
            allowed.setdefault(authority, set()).add(origin)
    host = (headers.get('Host') or '').lower()
    if host not in allowed:
        return False
    origin = headers.get('Origin')
    if origin is None:
        return True
    parsed = _origin(origin)
    # Origin headers contain an origin, never a path (including a trailing slash).
    return bool(parsed and urlsplit(origin).path == '' and parsed[0] in allowed[host])
