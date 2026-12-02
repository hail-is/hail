import atexit
import io
import logging
import os
from typing import List, Optional

from hailtop.aiocloud.aiogoogle import GCSRequesterPaysConfiguration
from hailtop.utils.gcs_requester_pays import GCSRequesterPaysFSCache

from .router_fs import RouterFS
from .stat_result import FileListEntry

log = logging.getLogger('hailtop.fs')

_fses = GCSRequesterPaysFSCache(fs_constructor=RouterFS)
_inherited_fses: List[RouterFS] = []


def _close_fses() -> None:
    # Nothing else closes these FSes, and aiohttp warns about every session left open when the
    # interpreter exits. atexit handlers run before daemon threads stop, so the Hail event loop is
    # still running and can close them.
    for fs in _fses.pop_all():
        try:
            fs.close()
        except Exception:
            log.exception('failed to close a hailtop.fs filesystem at exit')


def _set_aside_fses_after_fork() -> None:
    # A forked child's FSes belong to the parent's event loop, so the child can neither use nor close
    # them. Keeping them referenced also stops their finalizers from running in a child that exits with
    # os._exit, as multiprocessing workers do; those finalizers warn about unclosed sessions and shut
    # down TLS connections the parent is still using.
    _inherited_fses.extend(_fses.pop_all())


atexit.register(_close_fses)
if hasattr(os, 'register_at_fork'):  # not on Windows
    os.register_at_fork(after_in_child=_set_aside_fses_after_fork)


def open(
    path: str,
    mode: str = 'r',
    buffer_size: int = 8192,
    *,
    requester_pays_config: Optional[GCSRequesterPaysConfiguration] = None,
) -> io.IOBase:
    """Open a file from the local filesystem or from blob storage. Supported
    blob storage providers are GCS, S3 and ABS.

    Examples
    --------
    Write a Pandas DataFrame as a CSV directly into Google Cloud Storage:

    >>> with hfs.open('gs://my-bucket/df.csv', 'w') as f: # doctest: +SKIP
    ...     pandas_df.to_csv(f)

    Read and print the lines of a text file stored in Google Cloud Storage:

    >>> with hfs.open('gs://my-bucket/notes.txt') as f: # doctest: +SKIP
    ...     for line in f:
    ...         print(line.strip())

    Access a text file stored in a Requester Pays Bucket in Google Cloud Storage:

    >>> with hfs.open( # doctest: +SKIP
    ...     'gs://my-bucket/notes.txt',
    ...     requester_pays_config='my-project'
    ... ) as f:
    ...     for line in f:
    ...         print(line.strip())

    Specify multiple Requester Pays Buckets within a project that are acceptable
    to access:

    >>> with hfs.open( # doctest: +SKIP
    ...     'gs://my-bucket/notes.txt',
    ...     requester_pays_config=('my-project', ['my-bucket', 'bucket-2'])
    ... ) as f:
    ...     for line in f:
    ...         print(line.strip())

    Write two lines directly to a file in Google Cloud Storage:

    >>> with hfs.open('gs://my-bucket/notes.txt', 'w') as f: # doctest: +SKIP
    ...     f.write('result1: %s\\n' % result1)
    ...     f.write('result2: %s\\n' % result2)

    Unpack a packed Python struct directly from a file in Google Cloud Storage:

    >>> from struct import unpack
    >>> with hfs.open('gs://my-bucket/notes.txt', 'rb') as f: # doctest: +SKIP
    ...     print(unpack('<f', bytearray(f.read())))

    Notes
    -----
    The supported modes are:

     - ``'r'`` -- Readable text file (:class:`io.TextIOWrapper`). Default behavior.
     - ``'w'`` -- Writable text file (:class:`io.TextIOWrapper`).
     - ``'x'`` -- Exclusive writable text file (:class:`io.TextIOWrapper`).
       Throws an error if a file already exists at the path.
     - ``'rb'`` -- Readable binary file (:class:`io.BufferedReader`).
     - ``'wb'`` -- Writable binary file (:class:`io.BufferedWriter`).
     - ``'xb'`` -- Exclusive writable binary file (:class:`io.BufferedWriter`).
       Throws an error if a file already exists at the path.

    The provided destination file path must be a URI (uniform resource identifier)
    or a path on the local filesystem.

    Parameters
    ----------
    path : :class:`str`
        Path to file.
    mode : :class:`str`
        File access mode.
    buffer_size : :obj:`int`
        Buffer size, in bytes.

    Returns
    -------
        Readable or writable file handle.
    """
    return _fses[requester_pays_config].open(path, mode, buffer_size)


def copy(src: str, dest: str, *, requester_pays_config: Optional[GCSRequesterPaysConfiguration] = None):
    """Copy a file between filesystems. Filesystems can be local filesystem
    or the blob storage providers GCS, S3 and ABS.

    Examples
    --------
    Copy a file from Google Cloud Storage to a local file:

    >>> hfs.copy('gs://hail-common/LCR.interval_list',
    ...          'file:///mnt/data/LCR.interval_list') # doctest: +SKIP

    Notes
    ----

    If you are copying a file just to then load it into Python, you can use
    :func:`.open` instead. For example:

    >>> with hfs.open('gs://my_bucket/results.csv', 'r') as f: #doctest: +SKIP
    ...     df = pandas_df.read_csv(f)

    The provided source and destination file paths must be URIs
    (uniform resource identifiers) or local filesystem paths.

    Parameters
    ----------
    src: :class:`str`
        Source file URI.
    dest: :class:`str`
        Destination file URI.
    """
    _fses[requester_pays_config].copy(src, dest)


def exists(path: str, *, requester_pays_config: Optional[GCSRequesterPaysConfiguration] = None) -> bool:
    """Returns ``True`` if `path` exists.

    Parameters
    ----------
    path : :class:`str`

    Returns
    -------
    :obj:`.bool`
    """
    return _fses[requester_pays_config].exists(path)


def is_file(path: str, *, requester_pays_config: Optional[GCSRequesterPaysConfiguration] = None) -> bool:
    """Returns ``True`` if `path` both exists and is a file.

    Parameters
    ----------
    path : :class:`str`

    Returns
    -------
    :obj:`.bool`
    """
    return _fses[requester_pays_config].is_file(path)


def is_dir(path: str, *, requester_pays_config: Optional[GCSRequesterPaysConfiguration] = None) -> bool:
    """Returns ``True`` if `path` both exists and is a directory.

    Parameters
    ----------
    path : :class:`str`

    Returns
    -------
    :obj:`.bool`
    """
    return _fses[requester_pays_config].is_dir(path)


def stat(path: str, *, requester_pays_config: Optional[GCSRequesterPaysConfiguration] = None) -> FileListEntry:
    """Returns information about the file or directory at a given path.

    Notes
    -----
    Raises an error if `path` does not exist.

    The resulting named tuple contains the following data:

    - is_dir (:obj:`bool`) -- Path is a directory.
    - size (:class:`int`) -- Size in bytes
    - modification_time (:class:`str`) -- Time of last file modification.
    - owner (:class:`str`) -- Owner.
    - path (:class:`str`) -- Path.

    Parameters
    ----------
    path : :class:`str`

    Returns
    -------
    :class:`.FileListEntry`
    """
    return _fses[requester_pays_config].stat(path)


def ls(path: str, *, requester_pays_config: Optional[GCSRequesterPaysConfiguration] = None) -> List[FileListEntry]:
    """Returns information about files at `path`.

    Notes
    -----
    Raises an error if `path` does not exist.

    If `path` is a file, returns a list with one element. If `path` is a
    directory, returns an element for each file contained in `path` (does not
    search recursively).

    Each element of the result list is a named tuple containing the following data:

    - is_dir (:obj:`bool`) -- Path is a directory.
    - size (:obj:`int`) -- Size in bytes.
    - modification_time (:obj:`float`) -- Time of last file modification.
    - owner (:class:`str`) -- Owner.
    - path (:class:`str`) -- Path.

    Parameters
    ----------
    path : :class:`str`

    Returns
    -------
    :obj:`list` [:class:`.FileListEntry`]
    """
    return _fses[requester_pays_config].ls(path)


def mkdir(path: str, *, requester_pays_config: Optional[GCSRequesterPaysConfiguration] = None):
    """Ensure files can be created whose dirname is `path`.

    Warning
    -------

    On file systems without a notion of directories, this function will do nothing. For example,
    on Google Cloud Storage, this operation does nothing.

    """
    _fses[requester_pays_config].mkdir(path)


def remove(path: str, *, requester_pays_config: Optional[GCSRequesterPaysConfiguration] = None):
    """Removes the file at `path`. If the file does not exist, this function does
    nothing. `path` must be a URI (uniform resource identifier) or a path on the
    local filesystem.

    Parameters
    ----------
    path : :class:`str`
    """
    _fses[requester_pays_config].remove(path)


def rmtree(path: str, *, requester_pays_config: Optional[GCSRequesterPaysConfiguration] = None):
    """Recursively remove all files under the given `path`. On a local filesystem,
    this removes the directory tree at `path`. On blob storage providers such as
    GCS, S3 and ABS, this removes all files whose name starts with `path`. As such,
    `path` must be a URI (uniform resource identifier) or a path on the local filesystem.

    Parameters
    ----------
    path : :class:`str`
    """
    _fses[requester_pays_config].rmtree(path)
