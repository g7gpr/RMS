"""Client for the restricted StarPipeline SSH query service."""

import threading
from pathlib import Path

import paramiko

from Utils.StarPipeline.QueryServer import _decode, _encode, _recv_message, _send_message


class RemoteQueryError(RuntimeError):
    """Raised when a remote Query method fails."""

    def __init__(self, remote_type, message):
        self.remote_type = remote_type
        super().__init__(f"{remote_type}: {message}")


class _ObservationDtype:
    def __get__(self, instance, owner):
        from Utils.StarPipeline.Query import Query

        return Query.OBSERVATION_DTYPE


def _load_client_key(filename, passphrase):
    key_classes = (
        paramiko.RSAKey,
        getattr(paramiko, "DSSKey", None),
        paramiko.ECDSAKey,
        getattr(paramiko, "Ed25519Key", None),
    )
    errors = []
    for key_class in key_classes:
        if key_class is None:
            continue
        try:
            return key_class.from_private_key_file(filename, password=passphrase)
        except (paramiko.SSHException, OSError, ValueError) as error:
            errors.append(error)
    raise ValueError(f"Unable to load SSH client private key {filename}: {errors[-1]}")


class QueryClient:
    """Expose Query methods over a public-key-authenticated SSH connection.

    The server provides only the query protocol. This client does not request
    shell, command-execution, PTY, or SFTP access.
    """

    def __init__(
        self,
        ra,
        dec,
        earliest_jd=None,
        latest_jd=None,
        target_name=None,
        *,
        host,
        username,
        key_filename,
        port=2222,
        known_hosts=None,
        passphrase=None,
        connect_timeout=15,
        auth_timeout=15,
        channel_timeout=300,
    ):
        if not host:
            raise ValueError("host must be provided")
        if not username:
            raise ValueError("username must be provided")
        if not key_filename:
            raise ValueError("key_filename must be provided for public-key authentication")
        if isinstance(port, bool) or not isinstance(port, int) or not 0 < port < 65536:
            raise ValueError("port must be an integer between 1 and 65535")

        self.ra = float(ra)
        self.dec = float(dec)
        self.earliest_jd = earliest_jd
        self.latest_jd = latest_jd
        self.archive_path = None
        self.target_name = None
        self.target_ra = None
        self.target_dec = None
        self.target_mag = None
        self.reference_names = []
        self._request_id = 0
        self._lock = threading.Lock()
        self._closed = False
        self._client = paramiko.SSHClient()
        self._client.load_system_host_keys()
        if known_hosts is not None:
            self._client.load_host_keys(str(Path(known_hosts).expanduser()))
        self._client.set_missing_host_key_policy(paramiko.RejectPolicy())

        try:
            client_key = _load_client_key(
                str(Path(key_filename).expanduser()),
                passphrase,
            )
            self._client.connect(
                hostname=host,
                port=port,
                username=username,
                pkey=client_key,
                timeout=connect_timeout,
                banner_timeout=connect_timeout,
                auth_timeout=auth_timeout,
                look_for_keys=False,
                allow_agent=False,
            )
            transport = self._client.get_transport()
            if transport is None or not transport.is_active():
                raise paramiko.SSHException("SSH transport did not become active")
            transport.set_keepalive(30)
            self._channel = transport.open_session(timeout=connect_timeout)
            self._channel.settimeout(channel_timeout)
            self._request(
                "__init__",
                ra=self.ra,
                dec=self.dec,
                earliest_jd=earliest_jd,
                latest_jd=latest_jd,
                target_name=target_name,
            )
        except Exception:
            self.close()
            raise

    def _request(self, rpc_method, *args, **kwargs):
        with self._lock:
            if self._closed:
                raise RuntimeError("Query client is closed")
            self._request_id += 1
            request_id = self._request_id
            _send_message(
                self._channel,
                {
                    "id": request_id,
                    "method": rpc_method,
                    "args": _encode(args),
                    "kwargs": _encode(kwargs),
                },
            )
            response = _recv_message(self._channel)
            if response.get("id") != request_id:
                raise RuntimeError("Query server returned a mismatched response ID")
            if not response.get("ok"):
                error_type = response.get("error_type", "RemoteError")
                message = response.get("error", "Unknown remote query error")
                exception_type = {
                    "TypeError": TypeError,
                    "ValueError": ValueError,
                    "RuntimeError": RuntimeError,
                }.get(error_type, RemoteQueryError)
                if exception_type is RemoteQueryError:
                    raise RemoteQueryError(error_type, message)
                raise exception_type(message)

            for field, value in _decode(response.get("state", {})).items():
                if field == "archive_path" and value is not None:
                    value = Path(value)
                setattr(self, field, value)
            result = _decode(response.get("result"))
            if isinstance(result, dict) and result.get("__type__") == "query":
                return self
            return result

    def setDateRange(self, earliest_jd=None, latest_jd=None):
        return self._request(
            "setDateRange",
            earliest_jd=earliest_jd,
            latest_jd=latest_jd,
        )

    def selectReferenceStars(
        self,
        max_mag_difference=1.0,
        min_observations=0,
        radius_deg=10.0,
        n_brightest=100,
        n_references=None,
    ):
        return self._request(
            "selectReferenceStars",
            max_mag_difference=max_mag_difference,
            min_observations=min_observations,
            radius_deg=radius_deg,
            n_brightest=n_brightest,
            n_references=n_references,
        )

    def applyReferenceStars(self, reference_names):
        return self._request("applyReferenceStars", reference_names=reference_names)

    def setObservationLimit(self, max_observations=None):
        return self._request(
            "setObservationLimit",
            max_observations=max_observations,
        )

    def rawLightCurve(self):
        return self._request("rawLightCurve")

    def referenceLightCurves(self):
        return self._request("referenceLightCurves")

    def usedReferenceLightCurves(self):
        return self._request("usedReferenceLightCurves")

    def metadata(self):
        return self._request("metadata")

    def differentialLightCurve(self, method="ensemble_mean"):
        return self._request("differentialLightCurve", method=method)

    def timeProfile(self):
        return self._request("timeProfile")

    def phaseFold(self, period_days, epoch=None, n_periods=1):
        from Utils.StarPipeline.Query import Query

        Query._validate_n_periods(n_periods)
        options = {"epoch": epoch}
        if n_periods != 1:
            options["n_periods"] = n_periods
        return self._request("phaseFold", period_days, **options)

    def phaseFoldDifferential(self, period_days, method="ensemble_mean", epoch=None, n_periods=1):
        from Utils.StarPipeline.Query import Query

        Query._validate_n_periods(n_periods)
        options = {"method": method, "epoch": epoch}
        if n_periods != 1:
            options["n_periods"] = n_periods
        return self._request(
            "phaseFoldDifferential",
            period_days,
            **options,
        )

    OBSERVATION_DTYPE = _ObservationDtype()

    @staticmethod
    def loadObservationFile(filename):
        from Utils.StarPipeline.Query import Query

        return Query.loadObservationFile(filename)

    @staticmethod
    def differentialEnsemble(frame_dict, target_name, min_references=3):
        from Utils.StarPipeline.Query import Query

        return Query.differentialEnsemble(
            frame_dict,
            target_name,
            min_references=min_references,
        )

    @staticmethod
    def getQueryMetadata(frame_dict, target_name):
        from Utils.StarPipeline.Query import Query

        return Query.getQueryMetadata(frame_dict, target_name)

    def close(self):
        if self._closed:
            return
        self._closed = True
        channel = getattr(self, "_channel", None)
        if channel is not None:
            channel.close()
        self._client.close()

    def __enter__(self):
        if self._closed:
            raise RuntimeError("Query client is closed")
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


class QueryRemote(QueryClient):
    """Query-compatible remote implementation selected by ``Query``."""

    _DIFFERENTIAL_METHODS = (
        "ensemble_mean",
        "ensemble_median",
        "single_reference",
        "least_squares",
    )

    def __init__(
        self,
        ra,
        dec,
        earliest_jd=None,
        latest_jd=None,
        catalog=None,
        config=None,
        archive_path=None,
        target_name=None,
        *,
        host,
        port,
        username,
        key_filename,
        known_hosts=None,
        passphrase=None,
        connect_timeout=15,
        auth_timeout=15,
        channel_timeout=300,
    ):
        if config is not None or archive_path is not None:
            raise ValueError(
                "Remote Query uses the server's configured config and archive paths"
            )
        super().__init__(
            ra,
            dec,
            earliest_jd=earliest_jd,
            latest_jd=latest_jd,
            target_name=target_name,
            host=host,
            port=port,
            username=username,
            key_filename=key_filename,
            known_hosts=known_hosts,
            passphrase=passphrase,
            connect_timeout=connect_timeout,
            auth_timeout=auth_timeout,
            channel_timeout=channel_timeout,
        )
        self.catalog = catalog
