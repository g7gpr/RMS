import os
import posixpath
from types import SimpleNamespace

import pytest

import RMS.UploadPlatepar as upload


class FakeSSH:
    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True


class FakeSFTP(FakeSSH):
    def __init__(self):
        super().__init__()
        self.dirs = {"files"}
        self.files = {}
        self.fail_put = False
        self.fail_rename = False
        self.on_put = None

    def stat(self, path):
        if path not in self.dirs:
            raise FileNotFoundError(path)
        return object()

    def mkdir(self, path):
        if posixpath.dirname(path) and posixpath.dirname(path) not in self.dirs:
            raise FileNotFoundError(path)
        self.dirs.add(path)

    def open(self, path, mode):
        assert mode == "w"
        sftp = self

        class RemoteFile:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def write(self, text):
                sftp.files[path] = text.encode("utf-8")
                if sftp.on_put:
                    sftp.on_put()
                if sftp.fail_put:
                    raise OSError("upload failed")

        return RemoteFile()

    def posix_rename(self, source, target):
        if self.fail_rename:
            raise OSError("rename failed")
        self.files[target] = self.files.pop(source)

    def remove(self, path):
        del self.files[path]


@pytest.fixture
def setup(tmp_path, monkeypatch):
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    data_dir = tmp_path / "data"
    key = tmp_path / "key"
    key.write_text("test key")
    active = config_dir / "active.cal"
    active.write_bytes(b"first platepar")
    config = SimpleNamespace(
        config_file_path=str(config_dir), platepar_name="active.cal",
        data_dir=str(data_dir), last_uploaded_platepar="LastUploadedPlatepar",
        archived_dir="ArchivedFiles",
        rsa_private_key=str(key), hostname="example.test", host_port=22,
        stationID="AU001C", remote_dir="files/nested",
    )
    ssh, sftp = FakeSSH(), FakeSFTP()
    connections = []

    def connect(host, **kwargs):
        connections.append((host, kwargs))
        return ssh, sftp

    monkeypatch.setattr(upload, "getSSHAndSFTP", connect)
    return config, active, ssh, sftp, connections


def test_missing_copy_creates_directories_and_uploads(setup):
    config, active, ssh, sftp, connections = setup
    assert upload.uploadActivePlatepar(config)
    with open(os.path.join(config.data_dir, config.last_uploaded_platepar, config.platepar_name), "rb") as f:
        assert f.read() == active.read_bytes()
    assert sftp.files == {"files/nested/active_platepar/active.cal": b"first platepar"}
    assert "files/nested/active_platepar" in sftp.dirs
    assert connections[0][1]["username"] == "au001c"
    assert ssh.closed and sftp.closed


def test_matching_content_avoids_connection(setup):
    config, active, _, _, connections = setup
    directory = os.path.join(config.data_dir, config.last_uploaded_platepar)
    os.makedirs(directory)
    with open(os.path.join(directory, config.platepar_name), "wb") as file:
        file.write(active.read_bytes())
    assert upload.uploadActivePlatepar(config)
    assert connections == []


def test_force_uploads_matching_content(setup):
    config, active, ssh, sftp, connections = setup
    directory = os.path.join(config.data_dir, config.last_uploaded_platepar)
    os.makedirs(directory)
    with open(os.path.join(directory, config.platepar_name), "wb") as file:
        file.write(active.read_bytes())
    assert upload.uploadActivePlatepar(config, force=True)
    assert len(connections) == 1
    assert sftp.files["files/nested/active_platepar/active.cal"] == active.read_bytes()
    assert ssh.closed and sftp.closed


def test_latest_archive_matching_active_skips_all_writes(setup, tmp_path):
    config, active, _, _, connections = setup
    archive = tmp_path / "data" / "ArchivedFiles"
    older = archive / "AU0004_20261211_120300_844370"
    latest = archive / "AU0004_20261212_120346_796972"
    older.mkdir(parents=True)
    latest.mkdir()
    (older / "active.cal").write_text("different")
    (latest / "active.cal").write_bytes(active.read_bytes())
    assert upload.uploadActivePlatepar(config)
    assert not (tmp_path / "data" / "LastUploadedPlatepar").exists()
    assert connections == []


@pytest.mark.parametrize("latest_content", [None, "different"])
def test_latest_archive_missing_or_different_does_not_use_older_match(setup, tmp_path, latest_content):
    config, active, _, sftp, _ = setup
    archive = tmp_path / "data" / "ArchivedFiles"
    older = archive / "AU0004_20261211_120300_844370"
    latest = archive / "AU0004_20261212_120346_796972"
    older.mkdir(parents=True)
    latest.mkdir()
    (older / "active.cal").write_bytes(active.read_bytes())
    if latest_content is not None:
        (latest / "active.cal").write_text(latest_content)
    assert upload.uploadActivePlatepar(config)
    assert sftp.files["files/nested/active_platepar/active.cal"] == active.read_bytes()


def test_force_uploads_even_when_latest_archive_matches(setup, tmp_path):
    config, active, _, sftp, connections = setup
    latest = tmp_path / "data" / "ArchivedFiles" / "AU0004_20261212_120346_796972"
    latest.mkdir(parents=True)
    (latest / "active.cal").write_bytes(active.read_bytes())
    assert upload.uploadActivePlatepar(config, force=True)
    assert len(connections) == 1
    assert sftp.files["files/nested/active_platepar/active.cal"] == active.read_bytes()


def test_latest_archive_chosen_by_timestamp_not_station_name(setup, tmp_path):
    config, active, _, _, connections = setup
    archive = tmp_path / "data" / "ArchivedFiles"
    older = archive / "ZZ0001_20261211_120300_844370"
    latest = archive / "AU0004_20261212_120346_796972"
    older.mkdir(parents=True)
    latest.mkdir()
    (older / "active.cal").write_text("different")
    (latest / "active.cal").write_bytes(active.read_bytes())
    (archive / "ZZ0001_99999999_999999_999999").mkdir()
    assert upload.uploadActivePlatepar(config)
    assert connections == []
    assert not (tmp_path / "data" / "LastUploadedPlatepar").exists()


def test_latest_archive_accepts_station_ids_with_underscores(setup, tmp_path):
    config, active, _, _, connections = setup
    latest = tmp_path / "data" / "ArchivedFiles" / "station_example_20261212_120346_796972"
    latest.mkdir(parents=True)
    (latest / "active.cal").write_bytes(active.read_bytes())
    assert upload.uploadActivePlatepar(config)
    assert connections == []


def test_changed_content_same_size_is_uploaded(setup):
    config, active, _, sftp, _ = setup
    directory = os.path.join(config.data_dir, config.last_uploaded_platepar)
    os.makedirs(directory)
    last = os.path.join(directory, config.platepar_name)
    with open(last, "wb") as file:
        file.write(b"x" * len(active.read_bytes()))
    assert upload.uploadActivePlatepar(config)
    assert sftp.files["files/nested/active_platepar/active.cal"] == active.read_bytes()
    with open(last, "rb") as file:
        assert file.read() == active.read_bytes()


@pytest.mark.parametrize("failure", ["put", "rename", "directory", "connection", "cache"])
def test_failures_preserve_last_successful_copy(setup, monkeypatch, failure):
    config, _, ssh, sftp, _ = setup
    directory = os.path.join(config.data_dir, config.last_uploaded_platepar)
    os.makedirs(directory)
    last = os.path.join(directory, config.platepar_name)
    with open(last, "wb") as file:
        file.write(b"previous")
    if failure == "put":
        sftp.fail_put = True
    elif failure == "rename":
        sftp.fail_rename = True
    elif failure == "directory":
        monkeypatch.setattr(upload, "createRemoteDirectory", lambda *args: False)
    elif failure == "connection":
        monkeypatch.setattr(upload, "getSSHAndSFTP", lambda *args, **kwargs: (ssh, None))
    else:
        monkeypatch.setattr(upload.os, "replace",
            lambda *args: (_ for _ in ()).throw(OSError("cache failed")))
    assert not upload.uploadActivePlatepar(config)
    with open(last, "rb") as file:
        assert file.read() == b"previous"
    assert ssh.closed
    assert sftp.closed == (failure != "connection")
    assert not any(name.endswith(".tmp") for name in sftp.files)
    assert sorted(os.listdir(directory)) == [config.platepar_name]


def test_snapshot_survives_active_file_change_during_upload(setup):
    config, active, _, sftp, _ = setup
    sftp.on_put = lambda: active.write_bytes(b"changed during transfer")
    assert upload.uploadActivePlatepar(config)
    last = os.path.join(config.data_dir, config.last_uploaded_platepar, config.platepar_name)
    with open(last, "rb") as file:
        assert file.read() == b"first platepar"
    assert sftp.files["files/nested/active_platepar/active.cal"] == b"first platepar"
    assert upload.uploadActivePlatepar(config)
    assert sftp.files["files/nested/active_platepar/active.cal"] == b"changed during transfer"


def test_missing_active_or_key_are_reported(setup, caplog):
    config, active, _, _, connections = setup
    active.unlink()
    assert not upload.uploadActivePlatepar(config)
    assert "Could not upload active platepar" in caplog.text
    active.write_bytes(b"platepar")
    os.unlink(config.rsa_private_key)
    assert not upload.uploadActivePlatepar(config)
    assert "private key file not found" in caplog.text
    assert connections == []


def test_absolute_last_uploaded_directory_is_rejected(setup, tmp_path, caplog):
    config, _, _, _, connections = setup
    config.last_uploaded_platepar = str(tmp_path / "custom" / "last")
    assert not upload.uploadActivePlatepar(config)
    assert not (tmp_path / "custom").exists()
    assert not os.path.exists(config.data_dir)
    assert connections == []
    assert "must be relative" in caplog.text


@pytest.mark.parametrize("relative", ["../outside", "nested/../../outside"])
def test_parent_directory_escape_is_rejected(setup, tmp_path, caplog, relative):
    config, _, _, _, connections = setup
    config.last_uploaded_platepar = relative
    assert not upload.uploadActivePlatepar(config)
    assert not (tmp_path / "outside").exists()
    assert not os.path.exists(config.data_dir)
    assert connections == []
    assert "must be inside" in caplog.text


def test_symlink_directory_is_allowed(setup, tmp_path):
    config, _, _, _, _ = setup
    outside = tmp_path / "outside"
    outside.mkdir()
    os.makedirs(config.data_dir)
    (tmp_path / "data" / "link").symlink_to(outside, target_is_directory=True)
    config.last_uploaded_platepar = "link/nested"
    assert upload.uploadActivePlatepar(config)
    assert (outside / "nested" / "active.cal").read_bytes() == b"first platepar"


def test_relative_nested_last_uploaded_directory(setup, tmp_path):
    config, _, _, _, _ = setup
    config.last_uploaded_platepar = "nested/last"
    assert upload.uploadActivePlatepar(config)
    assert (tmp_path / "data" / "nested" / "last" / "active.cal").read_bytes() == b"first platepar"


def test_matching_last_uploaded_file_symlink_is_allowed(setup, tmp_path):
    config, active, _, _, connections = setup
    directory = tmp_path / "data" / "LastUploadedPlatepar"
    directory.mkdir(parents=True)
    (directory / "active.cal").symlink_to(active)
    assert upload.uploadActivePlatepar(config)
    assert connections == []
