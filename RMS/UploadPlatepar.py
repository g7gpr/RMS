"""Upload the active platepar when it differs from the last successful upload."""

import argparse
import datetime
import os
import posixpath
import tempfile
import uuid

import paramiko

import RMS.ConfigReader as cr
from RMS.Logger import LoggingManager, getLogger
from RMS.UploadManager import createRemoteDirectory, getSSHAndSFTP


log = getLogger("rmslogger")


def latestArchivedPlatepar(config):
    """ Find the platepar path in the latest dated archived observation directory.

    Arguments:
        config: [Config] RMS configuration containing the data and archive directories.

    Return:
        [str or None] Path to the platepar in the latest observation directory, or None if there are no
            dated archive directories. The path may not exist if the latest directory has no platepar.
    """

    archive_dir = os.path.join(os.path.expanduser(config.data_dir), config.archived_dir)
    latest = None

    try:
        entries = os.scandir(archive_dir)
    except FileNotFoundError:
        return None

    with entries:
        for entry in entries:
            parts = entry.name.rsplit("_", 3)
            if (len(parts) != 4 or not parts[0] or
                    tuple(map(len, parts[1:])) != (8, 6, 6) or
                    not all(part.isdigit() for part in parts[1:]) or not entry.is_dir()):
                continue
            try:
                date = datetime.datetime.strptime("_".join(parts[1:]), "%Y%m%d_%H%M%S_%f")
            except ValueError:
                continue
            if latest is None or (date, entry.name) > (latest[0], latest[1]):
                latest = date, entry.name

    if latest is None:
        return None
    return os.path.join(archive_dir, latest[1], os.path.basename(config.platepar_name))


def uploadActivePlatepar(config, *, force=False):
    """ Upload a changed active platepar and record the uploaded platepar locally.

        The active file is in config.config_file_path. The last uploaded copy is kept under
        config.data_dir/config.last_uploaded_platepar. The latter must be a relative path within data_dir.
        Symbolic links are permitted.
        The server copy is stored under config.remote_dir/active_platepar with the active platepar's filename.

        A platepar matching the latest dated archive is treated as already uploaded without creating a local copy.
        A failed upload never updates the local copy.

    Arguments:
        config: [Config] RMS configuration containing platepar paths and SSH connection settings.

    Keyword arguments:
        force: [bool] Upload even if the last uploaded copy or latest archived platepar matches. False by default.

    Return:
        [bool] True if a comparison copy matches or the upload succeeds; False on an error.
    """

    # Compute the path to the active platepar
    active_path = os.path.join(os.path.expanduser(config.config_file_path), config.platepar_name)


    # Compute the path to the last uploaded platepar, prohibiting escaping from config.data_dir to prevent confusion
    # on machines running multiple stations under a shared ownership scheme.
    last_relative = os.path.expanduser(config.last_uploaded_platepar)
    if os.path.isabs(last_relative):
        log.error("Invalid last_uploaded_platepar: the directory must be relative to data_dir")
        return False

    data_dir = os.path.abspath(os.path.expanduser(config.data_dir))
    last_dir = os.path.abspath(os.path.join(data_dir, last_relative))

    try:
        inside_data_dir = os.path.commonpath((data_dir, last_dir)) == data_dir
    except ValueError:
        inside_data_dir = False
    if not inside_data_dir:
        log.error("Invalid last_uploaded_platepar: the directory must be inside data_dir")
        return False


    # Get the platepar filename
    filename = os.path.basename(config.platepar_name)

    # Compute the path to the last uploaded platepar
    last_path = os.path.join(last_dir, filename)
    # Compute the path to the remote platepar and a temporary name for a working copy
    remote_dir = posixpath.join(config.remote_dir, "active_platepar")
    remote_path = posixpath.join(remote_dir, filename)
    remote_temp = posixpath.join(remote_dir, f".{filename}.{uuid.uuid4().hex}.tmp")


    # Initialise variables
    local_temp = None
    ssh = None
    sftp = None
    remote_pending = False


    # Compare the active platepar text against the latest archive and last uploaded copy unless an upload is forced
    # This makes the code resilient against platepar implementation changes.

    try:
        with open(active_path, "r", encoding="utf-8", newline="") as active_file:
            active_text = active_file.read()

        if not force:
            archived_path = latestArchivedPlatepar(config)
            if archived_path is not None:
                try:
                    with open(archived_path, "r", encoding="utf-8", newline="") as archived_file:
                        if archived_file.read() == active_text:
                            log.info("Active platepar matches the latest archived platepar: %s", archived_path)
                            return True
                except FileNotFoundError:
                    log.info("No platepar in latest archive: %s", archived_path)

            try:
                with open(last_path, "r", encoding="utf-8", newline="") as last_file:
                    if last_file.read() == active_text:
                        log.debug("Active platepar matches the last uploaded copy")
                        return True
            except FileNotFoundError:
                pass


        # Create the local directory for the last uploaded platepar
        os.makedirs(last_dir, exist_ok=True)

        # Check that the RSA private key file exists
        if not os.path.isfile(os.path.expanduser(config.rsa_private_key)):
            log.warning("Cannot upload platepar: RSA private key file not found")
            return False


        # Prepare to make a connection to the server
        ssh, sftp = getSSHAndSFTP(
            config.hostname,
            port=config.host_port,
            username=config.stationID.lower(),
            key_filename=os.path.expanduser(config.rsa_private_key),
            timeout=60,
            banner_timeout=60,
            auth_timeout=60,
        )


        # Check that the connection is valid
        if ssh is None or sftp is None:
            log.warning("Cannot upload platepar: SSH/SFTP connection failed")
            return False
        if not createRemoteDirectory(sftp, remote_dir):
            log.error(f"Cannot create remote platepar directory {remote_dir}")
            return False


        remote_pending = True

        # Make the upload to a temporary file
        with sftp.open(remote_temp, "w") as remote_file:
            remote_file.write(active_text)

        # Rename and update remote pending to false
        sftp.posix_rename(remote_temp, remote_path)
        remote_pending = False

        # Write the active platepar to the last uploaded copy, using a temporary file and rename
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=last_dir,
                prefix=".platepar-", suffix=".tmp", delete=False) as local_file:
            local_temp = local_file.name
            local_file.write(active_text)
            local_file.flush()
            os.fsync(local_file.fileno())
        os.replace(local_temp, last_path)
        local_temp = None
        log.info(f"Uploaded active platepar to {remote_path} and updated local copy {last_path}")

        # Return True to indicate success
        return True


    # Handle errors and clean up temporary files and connections
    except (OSError, EOFError, UnicodeError, paramiko.SSHException) as error:
        log.warning(f"Could not upload active platepar: {error}")
        return False
    finally:
        if local_temp is not None:
            try:
                os.unlink(local_temp)
            except OSError as error:
                log.warning(f"Could not remove temporary platepar {local_temp}: {error}")
        if remote_pending and sftp is not None:
            try:
                sftp.remove(remote_temp)
            except OSError as error:
                log.warning("Could not remove remote temporary platepar %s: %s", remote_temp, error)
        if sftp is not None:
            try:
                sftp.close()
            except (OSError, EOFError, paramiko.SSHException) as error:
                log.warning("Could not close platepar SFTP connection: %s", error)
        if ssh is not None:
            try:
                ssh.close()
            except (OSError, EOFError, paramiko.SSHException) as error:
                log.warning("Could not close platepar SSH connection: %s", error)


if __name__ == "__main__":

    ### COMMAND LINE ARGUMENTS

    # Init the command line arguments parser
    arg_parser = argparse.ArgumentParser(description="Upload the active platepar if it has changed.")

    arg_parser.add_argument('-c', '--config', nargs=1, metavar='CONFIG_PATH', type=str,
        help="Path to a config file which will be used instead of the default one.")

    arg_parser.add_argument('-f', '--force', action='store_true',
        help="Upload the active platepar even if it matches the local or latest archived copy.")

    # Parse the command line arguments
    cml_args = arg_parser.parse_args()

    #########################

    # Load the config file
    config = cr.loadConfigFromDirectory(cml_args.config, os.getcwd())

    # Init the logger
    log_manager = LoggingManager()
    log_manager.initLogging(config, 'upload_platepar_')

    # Check and upload the active platepar
    if not uploadActivePlatepar(config, force=cml_args.force):
        raise SystemExit(1)
