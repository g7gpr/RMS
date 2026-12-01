"""Restricted SSH query service for the StarPipeline Query API.

The service authenticates clients using keys from an OpenSSH authorized_keys
file. It accepts only the StarPipeline query protocol over SSH session
channels; shell, exec, PTY, and SFTP requests are not enabled.
"""

import argparse
import base64
import json
import logging
import os
import socketserver
import struct
import threading
import zlib
from pathlib import Path

import paramiko


_LOG = logging.getLogger(__name__)
_MAX_MESSAGE_SIZE = 256 * 1024 * 1024
_REMOTE_METHODS = {
    "setDateRange",
    "selectReferenceStars",
    "applyReferenceStars",
    "setObservationLimit",
    "rawLightCurve",
    "referenceLightCurves",
    "usedReferenceLightCurves",
    "metadata",
    "differentialLightCurve",
    "timeProfile",
    "phaseFold",
    "phaseFoldDifferential",
}
_STATE_FIELDS = (
    "ra",
    "dec",
    "earliest_jd",
    "latest_jd",
    "archive_path",
    "target_name",
    "target_ra",
    "target_dec",
    "target_mag",
    "reference_names",
    "time_profile",
)


def _encode(value):
    import numpy as np

    if isinstance(value, np.ndarray):
        dtype = value.dtype.descr if value.dtype.fields else value.dtype.str
        data = zlib.compress(value.tobytes())
        return {
            "__type__": "ndarray",
            "dtype": dtype,
            "shape": value.shape,
            "data": base64.b64encode(data).decode("ascii"),
        }
    if isinstance(value, np.generic):
        return _encode(value.item())
    if isinstance(value, tuple):
        return {"__type__": "tuple", "items": [_encode(item) for item in value]}
    if isinstance(value, dict):
        return {str(key): _encode(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_encode(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"Cannot encode query value of type {type(value).__name__}")


def _decode(value):
    import numpy as np

    if isinstance(value, dict):
        if value.get("__type__") == "tuple":
            return tuple(_decode(item) for item in value["items"])
        if value.get("__type__") == "ndarray":
            dtype_spec = value["dtype"]
            if isinstance(dtype_spec, list):
                dtype_spec = [tuple(field) for field in dtype_spec]
            data = zlib.decompress(base64.b64decode(value["data"], validate=True))
            return np.frombuffer(data, dtype=np.dtype(dtype_spec)).reshape(value["shape"]).copy()
        return {key: _decode(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_decode(item) for item in value]
    return value


def _recv_exact(channel, size):
    chunks = []
    remaining = size
    while remaining:
        chunk = channel.recv(remaining)
        if not chunk:
            raise EOFError("SSH client closed the query channel")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _recv_message(channel):
    size = struct.unpack("!I", _recv_exact(channel, 4))[0]
    if size > _MAX_MESSAGE_SIZE:
        raise ValueError(f"Query protocol message exceeds {_MAX_MESSAGE_SIZE} bytes")
    return json.loads(_recv_exact(channel, size).decode("utf-8"))


def _send_message(channel, message):
    payload = json.dumps(message, separators=(",", ":")).encode("utf-8")
    if len(payload) > _MAX_MESSAGE_SIZE:
        raise ValueError(f"Query protocol message exceeds {_MAX_MESSAGE_SIZE} bytes")
    channel.sendall(struct.pack("!I", len(payload)) + payload)


def _key_classes():
    classes = {
        "ssh-rsa": paramiko.RSAKey,
        "ssh-ed25519": getattr(paramiko, "Ed25519Key", None),
        "ecdsa-sha2-nistp256": paramiko.ECDSAKey,
        "ecdsa-sha2-nistp384": paramiko.ECDSAKey,
        "ecdsa-sha2-nistp521": paramiko.ECDSAKey,
        "ssh-dss": getattr(paramiko, "DSSKey", None),
    }
    return {key_type: key_class for key_type, key_class in classes.items() if key_class}


def _load_authorized_keys(filename):
    keys = set()
    key_classes = _key_classes()
    with open(filename, "r", encoding="utf-8") as key_file:
        for line_number, line in enumerate(key_file, 1):
            parts = line.strip().split()
            if not parts or parts[0].startswith("#"):
                continue
            if parts[0] not in key_classes or len(parts) < 2:
                _LOG.warning("Ignoring unsupported authorized key on line %d", line_number)
                continue
            key_type = parts[0]
            try:
                key_data = base64.b64decode(parts[1], validate=True)
                key = key_classes[key_type](data=key_data)
            except (ValueError, paramiko.SSHException, TypeError) as error:
                _LOG.warning("Ignoring invalid authorized key on line %d: %s", line_number, error)
                continue
            keys.add((key.get_name(), key.asbytes()))
    if not keys:
        raise ValueError(f"No supported public keys found in {filename}")
    return keys


def _load_private_key(filename, passphrase=None):
    errors = []
    for key_class in dict.fromkeys(_key_classes().values()):
        try:
            return key_class.from_private_key_file(filename, password=passphrase)
        except (paramiko.SSHException, OSError, ValueError) as error:
            errors.append(error)
    raise ValueError(f"Unable to load SSH host private key {filename}: {errors[-1]}")


class _QuerySSHInterface(paramiko.ServerInterface):
    def __init__(self, authorized_keys):
        self.authorized_keys = authorized_keys

    def get_allowed_auths(self, username):
        return "publickey"

    def check_auth_publickey(self, username, key):
        if (key.get_name(), key.asbytes()) in self.authorized_keys:
            return paramiko.AUTH_SUCCESSFUL
        return paramiko.AUTH_FAILED

    def check_channel_request(self, kind, chanid):
        if kind == "session":
            return paramiko.OPEN_SUCCEEDED
        return paramiko.OPEN_FAILED_ADMINISTRATIVELY_PROHIBITED

    def check_channel_pty_request(self, channel, term, width, height, pixelwidth, pixelheight, modes):
        return False

    def check_channel_shell_request(self, channel):
        return False

    def check_channel_exec_request(self, channel, command):
        return False

    def check_channel_subsystem_request(self, channel, name):
        return False


class _QueryTCPServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 64

    def __init__(self, address, handler, query_server):
        self.query_server = query_server
        self._slots = threading.BoundedSemaphore(query_server.max_connections)
        super().__init__(address, handler)

    def process_request(self, request, client_address):
        if not self._slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except Exception:
            self._slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._slots.release()


class _QueryRequestHandler(socketserver.BaseRequestHandler):
    def handle(self):
        server = self.server.query_server
        transport = paramiko.Transport(self.request)
        transport.add_server_key(server.host_key)
        channel = None
        try:
            transport.start_server(
                server=_QuerySSHInterface(server.authorized_keys),
            )
            channel = transport.accept(timeout=server.auth_timeout)
            if channel is None:
                return
            channel.settimeout(server.idle_timeout)
            server._serve_channel(channel)
        except (EOFError, OSError, paramiko.SSHException, ValueError) as error:
            _LOG.info("Query SSH connection %s ended: %s", self.client_address, error)
        finally:
            if channel is not None:
                try:
                    channel.close()
                except (EOFError, OSError, paramiko.SSHException):
                    pass
            transport.close()


class QueryServer:
    """Serve Query API requests over restricted, public-key-authenticated SSH."""

    def __init__(
        self,
        host,
        port,
        host_key,
        authorized_keys,
        *,
        config_path=None,
        archive_path=None,
        auth_timeout=30,
        idle_timeout=300,
        max_connections=32,
        query_factory=None,
    ):
        self.host_key = host_key if isinstance(host_key, paramiko.PKey) else _load_private_key(host_key)
        if not self.host_key.can_sign():
            raise ValueError("host_key must be an SSH private key")
        self.authorized_keys = (
            authorized_keys
            if isinstance(authorized_keys, set)
            else _load_authorized_keys(authorized_keys)
        )
        if isinstance(max_connections, bool) or not isinstance(max_connections, int) or max_connections < 1:
            raise ValueError("max_connections must be a positive integer")
        if auth_timeout <= 0 or idle_timeout <= 0:
            raise ValueError("auth_timeout and idle_timeout must be positive")
        self.query_factory = query_factory
        self.config_path = config_path
        self.archive_path = archive_path
        self.config = None
        if self.query_factory is None:
            import RMS.ConfigReader as cr

            resolved_config_path = Path(config_path or ".config").expanduser().resolve()
            if not resolved_config_path.is_file():
                raise FileNotFoundError(
                    f"Query server config file does not exist: {resolved_config_path}"
                )
            if not os.access(str(resolved_config_path), os.R_OK):
                raise PermissionError(
                    f"Query server config file is not readable: {resolved_config_path}"
                )
            try:
                self.config = cr.parse(str(resolved_config_path))
            except Exception as error:
                raise RuntimeError(
                    f"Unable to load query server config {resolved_config_path}: {error}"
                ) from error
            self.config_path = str(resolved_config_path)
        self.auth_timeout = auth_timeout
        self.idle_timeout = idle_timeout
        self.max_connections = max_connections
        self._server = _QueryTCPServer((host, port), _QueryRequestHandler, self)
        self.host, self.port = self._server.server_address[:2]

    def _new_query(self, request):
        if self.query_factory is not None:
            return self.query_factory(
                request["ra"],
                request["dec"],
                earliest_jd=request.get("earliest_jd"),
                latest_jd=request.get("latest_jd"),
                archive_path=self.archive_path,
                target_name=request.get("target_name"),
            )

        from Utils.StarPipeline.Query import Query

        return Query(
            request["ra"],
            request["dec"],
            earliest_jd=request.get("earliest_jd"),
            latest_jd=request.get("latest_jd"),
            config=self.config,
            archive_path=self.archive_path,
            target_name=request.get("target_name"),
        )

    @staticmethod
    def _query_state(query):
        state = {field: getattr(query, field) for field in _STATE_FIELDS}
        state["archive_path"] = str(query.archive_path)
        return _encode(state)

    def _dispatch(self, query, request):
        method = request.get("method")
        if method not in _REMOTE_METHODS:
            raise ValueError(f"Unsupported query method: {method}")
        result = getattr(query, method)(
            *_decode(request.get("args", [])),
            **_decode(request.get("kwargs", {})),
        )
        return {"__type__": "query"} if result is query else result

    def _serve_channel(self, channel):
        query = None
        while True:
            try:
                request = _recv_message(channel)
            except EOFError:
                return

            try:
                if not isinstance(request, dict):
                    raise ValueError("Query request must be a JSON object")
                if request.get("method") == "__init__":
                    if query is not None:
                        raise ValueError("Query is already initialized")
                    query = self._new_query(_decode(request.get("kwargs", {})))
                    result = None
                else:
                    if query is None:
                        raise RuntimeError("Initialize a query before calling methods")
                    result = self._dispatch(query, request)
                response = {
                    "id": request.get("id"),
                    "ok": True,
                    "result": _encode(result),
                    "state": self._query_state(query),
                }
            except Exception as error:
                response = {
                    "id": request.get("id") if isinstance(request, dict) else None,
                    "ok": False,
                    "error_type": type(error).__name__,
                    "error": str(error),
                }
            _send_message(channel, response)

    def serve_forever(self, poll_interval=0.5):
        _LOG.info("Query SSH service listening on %s:%d", self.host, self.port)
        self._server.serve_forever(poll_interval=poll_interval)

    def shutdown(self):
        self._server.shutdown()

    def server_close(self):
        self._server.server_close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="0.0.0.0", help="Interface to bind (default: all interfaces)")
    parser.add_argument("--port", type=int, default=2222, help="TCP port to listen on")
    parser.add_argument("--host-key", required=True, help="SSH server private key file")
    parser.add_argument("--authorized-keys", required=True, help="OpenSSH authorized_keys file")
    parser.add_argument("--config", help="Query configuration file on this server")
    parser.add_argument("--archive-path", help="Light-curve archive root on this server")
    parser.add_argument("--auth-timeout", type=float, default=30)
    parser.add_argument("--idle-timeout", type=float, default=300)
    parser.add_argument("--max-connections", type=int, default=32)
    args = parser.parse_args(argv)
    if not 0 < args.port < 65536:
        parser.error("--port must be between 1 and 65535")
    if args.max_connections < 1:
        parser.error("--max-connections must be positive")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    service = QueryServer(
        args.host,
        args.port,
        args.host_key,
        args.authorized_keys,
        config_path=args.config,
        archive_path=args.archive_path,
        auth_timeout=args.auth_timeout,
        idle_timeout=args.idle_timeout,
        max_connections=args.max_connections,
    )
    try:
        service.serve_forever()
    except KeyboardInterrupt:
        _LOG.info("Stopping query SSH service")
    finally:
        service.server_close()


if __name__ == "__main__":
    main()
