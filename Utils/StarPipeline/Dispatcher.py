# RPi Meteor Station
# Copyright (C) 2026 David Rollinson
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.

from __future__ import print_function, division, absolute_import

import os
import shutil
import datetime
import time

from Utils.StarPipeline.Cache import sortFilesByTime, parseFilename
from Utils.StarPipeline.Cache import LOCAL_PATH_TEMPLATE
from pathlib import Path


import uuid


# Constants



QUEUES = "/archive/dispatcher/lightcurve/queues/"
REGISTRATIONS = "/archive/dispatcher/lightcurve/registrations/"
PROCESSED_SESSIONS_FILE = "/archive/dispatcher/lightcurve/statusfiles/processed_sessions.txt"
LIGHT_CURVE_TEMPLATE_PATH = "/archive/lightcurves/data/stars/star"

def showQueueStatus(queues_dir=QUEUES):
    """Display the current status of all worker queues.

    Print the contents of each worker queue along with the age of
    queued and completed jobs.

    Arguments:
        queues_dir: [str or Path] Root directory containing worker queues.

    Return:
        None
    """
    print("\033[2J\033[H", end="")
    print("Queue Status")
    print("=" * 62)

    now = datetime.datetime.now(tz=datetime.timezone.utc)

    if not os.path.exists(queues_dir):
        print("Queue Directory does not exist")
        return

    for queue_dir in sorted(Path(queues_dir).iterdir()):

        if not queue_dir.is_dir():
            continue

        jobs = sorted(queue_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)
        print(f"{queue_dir.name:40s}")

        for item in jobs:
            age = (now.timestamp() - item.stat().st_mtime)
            age_minutes = int(age / 60)
            if item.name.endswith(".completed"):
                print(f"    [DONE] {item.name} {age_minutes}m")
            else:
                print(f"    [JOB ] {item.name} {age_minutes}m")

        print()

def getArchiveList(cache_path):
    """Retrieve the list of archives available for processing.

    Arguments:
        cache_path: [str]
            Path to the cache directory.

    Return:
        work_list: [list]
            List of archive paths sorted by observation time.
    """

    paths_to_files = Path(cache_path).rglob("*.tar.bz2")



    return sortFilesByTime([str(f) for f in paths_to_files])


def getWorkerID():
    """Generate a unique worker identifier.

    Return:
        worker_id: [str]
            Unique identifier for a worker process.
    """
    return str(uuid.uuid4())


def registerWorker(worker_id, registrations_dir=REGISTRATIONS):
    """Register a worker with the dispatcher.

    Arguments:
        worker_id: [str]
            Unique worker identifier.

    Keyword arguments:
        registrations_dir: [str or Path] Directory where worker registrations
            are stored.

    Return:
        None
    """

    registrations_dir = Path(registrations_dir)

    registrations_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    (registrations_dir / worker_id).touch()

def waitForQueue(worker_id, queues_dir=QUEUES):
    """Wait for a queue to be created for a worker.

    Arguments:
        worker_id: [str]
            Unique worker identifier.

    Keyword arguments:
        queues_dir: [str or Path] Root directory containing worker queues.

    Return:
        queue_dir: [Path]
            Path to the worker queue directory.
    """

    queue_dir = Path(queues_dir) / worker_id

    while not queue_dir.exists():
        print(f"Waiting for queue for {worker_id}")
        time.sleep(10)


    return queue_dir

def getJob(worker_id, queues_dir=QUEUES):
    """Retrieve the next available job for a worker.

    Arguments:
        worker_id: [str]
            Unique worker identifier.

    Keyword arguments:
        queues_dir: [str or Path] Root directory containing worker queues.

    Return:
        job_name: [str]
            Name of the next available job.

        None:
            Returned if no jobs are available.
    """

    queue_dir = Path(queues_dir) / worker_id

    jobs = []
    for job in queue_dir.iterdir():
        try:
            if (
                not job.is_file()
                or job.name.endswith(".completed")
                or (queue_dir / f"{job.name}.completed").exists()
            ):
                continue
            jobs.append((job.stat().st_mtime, job.name))
        except FileNotFoundError:
            # The dispatcher may remove a completed marker during this scan.
            continue

    if not jobs:
        return None

    return min(jobs)[1]

def createJobQueues(queues_dir=QUEUES, registrations_dir=REGISTRATIONS):
    """Create queues for all registered workers.

    Ensure a queue directory exists for every registered worker.

    Keyword arguments:
        queues_dir: [str or Path] Root directory for worker queues.
        registrations_dir: [str or Path] Root directory containing worker
            registrations.

    Return:
        None
    """

    registrations_dir = Path(registrations_dir)
    queues_dir = Path(queues_dir)

    queues_dir.mkdir(parents=True, exist_ok=True)
    registrations_dir.mkdir(parents=True, exist_ok=True)

    for registration in registrations_dir.iterdir():

        if not registration.is_file():
            continue

        worker_id = registration.stem

        queue_dir = queues_dir / worker_id

        queue_dir.mkdir(parents=True, exist_ok=True)


def populateJobQueues(work_list, processed_sessions, queue_depth=3, queues_dir=QUEUES):
    """Populate worker queues with available jobs.

    Assign unprocessed archives to worker queues until each queue
    reaches the configured depth.

    Arguments:
        work_list: [list]
            List of available archive files.

        processed_sessions: [set]
            Set of previously completed archive filenames.

    Keyword arguments:
        queue_depth: [int]
            Target number of jobs to maintain in each worker queue.
        queues_dir: [str or Path]
            Root directory containing worker queues.

    Return:
        waiting_jobs_count: [int]
            Number of available jobs that remain unqueued.

        jobs_added: [int]
            Number of jobs added to worker queues during this call.
    """

    queued_jobs = set()

    # Find every job currently queued
    for queue_dir in Path(queues_dir).iterdir():

        if not queue_dir.is_dir():
            continue

        for job in queue_dir.iterdir():

            if job.is_file():
                queued_jobs.add(job.name)

    # Filter out completed and already queued jobs
    available_jobs_list = [
        Path(job).name
        for job in work_list
        if Path(job).name not in processed_sessions
           and Path(job).name not in queued_jobs
    ]

    waiting_jobs_count = len(available_jobs_list)
    job_idx = 0

    jobs_added = 0
    jobs_added_list = []

    for queue_dir in Path(queues_dir).iterdir():

        if not queue_dir.is_dir():
            continue

        actual_queue_depth = len(list(queue_dir.iterdir()))



        while actual_queue_depth < queue_depth and job_idx < len(available_jobs_list):
            job_to_add = queue_dir / available_jobs_list[job_idx]
            job_to_add.touch()
            actual_queue_depth += 1
            job_idx += 1
            jobs_added += 1
            jobs_added_list.append(os.path.basename(job_to_add))
            print(job_to_add, jobs_added_list)

    if jobs_added > 0:
        waiting_jobs_count -= jobs_added

    return waiting_jobs_count, jobs_added, sortFilesByTime(jobs_added_list)



def jobCompleted(worker_id, job, queues_dir=QUEUES):
    """Mark a job as completed.

    Arguments:
        worker_id: [str]
            Unique worker identifier.

        job: [str]
            Job filename.

    Keyword arguments:
        queues_dir: [str or Path] Root directory containing worker queues.

    Return:
        None
    """

    queue_dir = Path(queues_dir) / worker_id
    (queue_dir / f"{job}.completed").touch()

def updateProcessedSessions(
    processed_sessions,
    queues_dir=QUEUES,
    processed_sessions_file=PROCESSED_SESSIONS_FILE,
):
    """Update the list of completed sessions.

    Scan worker queues for completed jobs and record them in the
    processed sessions file.

    Arguments:
        processed_sessions: [set]
            Set of completed session filenames.

    Keyword arguments:
        queues_dir: [str or Path] Root directory containing worker queues.
        processed_sessions_file: [str or Path] File where completed session
            names are recorded.

    Return:
        None
    """

    queues_dir = Path(queues_dir)

    for queue_dir in queues_dir.iterdir():

        if not queue_dir.is_dir():
            continue

        for completed_file in queue_dir.glob("*.completed"):

            job_name = completed_file.stem

            if job_name not in processed_sessions:

                processed_sessions.add(job_name)
                print(f"Completed {job_name}")

                Path(processed_sessions_file).parent.mkdir(
                    parents=True,
                    exist_ok=True,
                )
                with open(processed_sessions_file, "a") as f:
                    f.write(job_name + "\n")


            completed_file.unlink(missing_ok=True)


            job_file = queue_dir / job_name

            if job_file.exists():
                job_file.unlink()

    return

def cleanupQueues(last_queue_cleanup,
                  hours=12,
                  force=False,
                  queues_dir=QUEUES,
                  registrations_dir=REGISTRATIONS):
    """Remove stale worker registrations and queues.

    Arguments:
        last_queue_cleanup: [datetime]
            Timestamp of the previous cleanup operation.

    Keyword arguments:
        hours: [float]
            Maximum worker inactivity period before cleanup.

        force: [bool]
            Force cleanup regardless of elapsed time.

        queues_dir: [str or Path]
            Root directory containing worker queues.

        registrations_dir: [str or Path]
            Root directory containing worker registrations.

    Return:
        cleanup_time: [datetime]
            Timestamp of the last completed cleanup operation.
    """

    now = datetime.datetime.now(tz=datetime.timezone.utc)

    if (now - last_queue_cleanup) < datetime.timedelta(hours=hours) and not force:

        return last_queue_cleanup

    print("Running queue cleanup...")

    for registration in Path(registrations_dir).iterdir():

        if not registration.is_file():
            continue

        age = now.timestamp() - registration.stat().st_mtime
        worker_id = registration.name

        if age > hours * 3600:



            queue_dir = Path(queues_dir) / worker_id

            print(f"Worker {worker_id} stale {age/3600:.1f} hours")

            if queue_dir.exists():
                shutil.rmtree(queue_dir)

            registration.unlink()

        else:

            print(f"Worker {worker_id} is active {age/3600:.1f} hours")

    return now


if __name__ == "__main__":

    import argparse

    arg_parser = argparse.ArgumentParser(description="""Dispatch start curve processing jobs \
        """, formatter_class=argparse.RawTextHelpFormatter)

    arg_parser.add_argument("-r", "--reverse", action="store_true", help="Process newest jobs first")
    arg_parser.add_argument(
        "--local-path-template",
        default=LOCAL_PATH_TEMPLATE,
        help="Local archive path template; 'date' is replaced with the session date.",
    )
    arg_parser.add_argument("--queues-dir", default=QUEUES, help="Worker queue root directory.")
    arg_parser.add_argument(
        "--registrations-dir",
        default=REGISTRATIONS,
        help="Worker registration root directory.",
    )
    arg_parser.add_argument(
        "--processed-sessions-file",
        default=PROCESSED_SESSIONS_FILE,
        help="File recording completed archive sessions.",
    )

    cml_args = arg_parser.parse_args()

    cml_args.local_path_template = os.path.expanduser(cml_args.local_path_template)
    cml_args.queues_dir = os.path.expanduser(cml_args.queues_dir)
    cml_args.registrations_dir = os.path.expanduser(cml_args.registrations_dir)
    cml_args.processed_sessions_file = os.path.expanduser(
        cml_args.processed_sessions_file
    )
    cache_path = os.path.dirname(cml_args.local_path_template)
    processed_sessions_file = Path(cml_args.processed_sessions_file)

    os.makedirs(cache_path, exist_ok=True)
    processed_sessions_file.parent.mkdir(parents=True, exist_ok=True)
    Path(cml_args.queues_dir).mkdir(parents=True, exist_ok=True)
    Path(cml_args.registrations_dir).mkdir(parents=True, exist_ok=True)


    processed_sessions_file.touch(exist_ok=True)

    print("Reading processed sessions file...")
    with open(processed_sessions_file) as f:
        processed_sessions = {
            line.strip()
            for line in f
            if line.strip()
        }

    print("Getting archive list...")
    work_list = getArchiveList(cache_path)
    if cml_args.reverse:
        work_list.reverse()


    last_queue_cleanup = datetime.datetime.now(tz=datetime.timezone.utc)

    print("Starting dispatcher loop...")
    hours_behind = 0
    jobs_issued_so_far = False

    dispatcher_start_time = datetime.datetime.now(tz=datetime.timezone.utc)
    first_job_added_filename_time = None
    first_iteration = True
    filename_time_elapsed = datetime.timedelta(0)
    while True:
        createJobQueues(
            queues_dir=cml_args.queues_dir,
            registrations_dir=cml_args.registrations_dir,
        )
        last_queue_cleanup = cleanupQueues(
            last_queue_cleanup,
            queues_dir=cml_args.queues_dir,
            registrations_dir=cml_args.registrations_dir,
        )
        waiting_jobs, issued_jobs, jobs_added_list = populateJobQueues(
            work_list,
            processed_sessions,
            queue_depth=5,
            queues_dir=cml_args.queues_dir,
        )


        jobs_processed = len(work_list) - waiting_jobs
        print(f"Jobs added list {jobs_added_list}")
        if jobs_added_list:
            _, _, date_field, time_field, _, _ = parseFilename(jobs_added_list[-1])
            last_job_added_filename_time = datetime.datetime.strptime(f"{date_field}_{time_field}", "%Y%m%d_%H%M%S").astimezone(tz=datetime.timezone.utc)
            print(f"Last job added: {jobs_added_list[-1]} at {last_job_added_filename_time.isoformat()}")
            hours_behind = (datetime.datetime.now(tz=datetime.timezone.utc) - last_job_added_filename_time).total_seconds() / 3600
            if jobs_issued_so_far:
                print(f"Last job added: {jobs_added_list[-1]} at {last_job_added_filename_time.isoformat()}/{first_job_added_filename_time.isoformat()}")

            else:
                _, _, date_field, time_field, _, _ = parseFilename(jobs_added_list[-1])
                first_job_added_filename_time = datetime.datetime.strptime(f"{date_field}_{time_field}",
                                                                           "%Y%m%d_%H%M%S").astimezone(
                    tz=datetime.timezone.utc)
                jobs_issued_so_far = True
            filename_time_elapsed = last_job_added_filename_time - first_job_added_filename_time
        # If we have issued jobs to workers, or the work_list is empty, try and get more work
        if issued_jobs or waiting_jobs == 0:
            print("Checking for new work...")
            work_list = getArchiveList(cache_path)
            message = f"Found {len(work_list)} archives in cache, {jobs_processed} processed with {waiting_jobs} waiting jobs."
            if cml_args.reverse:
                work_list.reverse()
            if first_iteration:
                first_iteration = False
                initial_jobs_processed = jobs_processed
            else:
                clock_time_elapsed = datetime.datetime.now(tz=datetime.timezone.utc) - dispatcher_start_time
                seconds_per_job = clock_time_elapsed.total_seconds() / max(1, jobs_processed - initial_jobs_processed)
                completion_date = datetime.datetime.now(tz=datetime.timezone.utc) + datetime.timedelta(seconds=seconds_per_job * waiting_jobs)
                relative_speed = filename_time_elapsed.total_seconds() / clock_time_elapsed.total_seconds() if clock_time_elapsed.total_seconds() > 0 else 0

                message += f" {seconds_per_job:.0f} seconds per job. Completion {completion_date.isoformat()}. Running {hours_behind:.0f} hours behind real time. Relative speed {relative_speed:.2f}"
            print(message)
        updateProcessedSessions(
            processed_sessions,
            queues_dir=cml_args.queues_dir,
            processed_sessions_file=processed_sessions_file,
        )
        time.sleep(10)