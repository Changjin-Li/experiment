"""Download NAVSIM v1 / v2 datasets from Hugging Face.

The script mirrors the official NAVSIM download helpers but writes directly
into the directory layout expected by ``dcrm.paths``::

    <dest>/navsim_logs/<split>/*.pkl
    <dest>/sensor_blobs/<split>/<log>/CAM_*/
    <dest>/navhard_two_stage/{sensor_blobs,synthetic_scene_pickles,openscene_meta_datas}
    <dest>/maps/

Only camera blobs are downloaded by default because the RF-WM pipeline disables
lidar; pass ``--with-lidar`` if another experiment needs it. Extraction can be
restricted to the cameras the pipeline actually reads (``--cameras cam_f0``),
which cuts both extraction time and disk usage by roughly 8x. Downloads support
resume through HTTP range requests. Three sources are available:

``--source hf``
    Official huggingface.co endpoint.
``--source hf-mirror``
    hf-mirror.com proxy of the official endpoint.
``--source modelscope``
    ModelScope mirror of the same repository, reachable from mainland China.

Examples::

    python data/download_navsim.py --list
    python data/download_navsim.py --split mini
    python data/download_navsim.py --split test navhard_two_stage --source modelscope
    python data/download_navsim.py --split trainval --cameras cam_f0 --jobs 8
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tarfile
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Iterable, Sequence
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

HF_HOST = "https://huggingface.co"
HF_MIRROR = "https://hf-mirror.com"
HF_REPO = "datasets/OpenDriveLab/OpenScene/resolve/main"
MODELSCOPE_REPO = "https://www.modelscope.cn/api/v1/datasets/OpenDriveLab/OpenScene/repo"
SOURCES = ("hf", "hf-mirror", "modelscope")
MAPS_URL = (
    "https://motional-nuplan.s3.amazonaws.com/public/"
    "nuplan-v1.1/nuplan-maps-v1.1.zip"
)

SPLITS = ("mini", "trainval", "test", "navtrain", "navhard_two_stage", "maps")
ESTIMATED_GB = {
    "mini": 151,
    "trainval": 2100,
    "test": 217,
    "navtrain": 445,
    "navhard_two_stage": 31,
    "maps": 2,
}


@dataclass(frozen=True)
class RemoteFile:
    name: str
    url: str


def hf_url(path: str, host: str = HF_HOST) -> str:
    return f"{host}/{HF_REPO}/{path}"


def modelscope_url(path: str) -> str:
    return f"{MODELSCOPE_REPO}?Revision=master&FilePath={quote(path, safe='/')}"


def remote_url(path: str, source: str = "hf", host: str = "") -> str:
    if source == "modelscope":
        return modelscope_url(path)
    if source == "hf-mirror":
        return hf_url(path, host or HF_MIRROR)
    if source == "hf":
        return hf_url(path, host or HF_HOST)
    raise ValueError(f"unknown source: {source}")


def plan_files(
    split: str,
    source: str = "hf",
    with_lidar: bool = False,
    host: str = "",
) -> list[RemoteFile]:
    """Return the remote archives required for one split."""
    if split == "maps":
        return [RemoteFile(name="nuplan-maps-v1.1.zip", url=MAPS_URL)]

    if split == "navhard_two_stage":
        return [
            RemoteFile(
                name=f"navsim_v2.2_navhard_two_stage_{kind}.tar.gz",
                url=remote_url(
                    f"navsim-v2/navsim_v2.2_navhard_two_stage_{kind}.tar.gz",
                    source=source,
                    host=host,
                ),
            )
            for kind in ("curr_sensors", "hist_sensors", "scene_pickles")
        ]

    if split == "navtrain":
        files = [
            RemoteFile(
                name="openscene_metadata_trainval.tgz",
                url=remote_url("openscene-v1.1/openscene_metadata_trainval.tgz", source, host),
            )
        ]
        for index in range(1, 33):
            files.append(
                RemoteFile(
                    name=f"navtrain_current_{index}.tgz",
                    url=remote_url(f"navsim/navtrain_current_{index}.tgz", source, host),
                )
            )
        for index in range(1, 33):
            files.append(
                RemoteFile(
                    name=f"navtrain_history_{index}.tgz",
                    url=remote_url(f"navsim/navtrain_history_{index}.tgz", source, host),
                )
            )
        return files

    parts = {
        "mini": 32,
        "test": 32,
        "trainval": 200,
    }
    if split not in parts:
        raise ValueError(f"unknown split: {split}")
    count = parts[split]
    files = [
        RemoteFile(
            name=f"openscene_metadata_{split}.tgz",
            url=remote_url(f"openscene-v1.1/openscene_metadata_{split}.tgz", source, host),
        )
    ]
    for index in range(count):
        files.append(
            RemoteFile(
                name=f"openscene_sensor_{split}_camera_{index}.tgz",
                url=remote_url(
                    f"openscene-v1.1/openscene_sensor_{split}_camera/"
                    f"openscene_sensor_{split}_camera_{index}.tgz",
                    source,
                    host,
                ),
            )
        )
    if with_lidar:
        for index in range(count):
            files.append(
                RemoteFile(
                    name=f"openscene_sensor_{split}_lidar_{index}.tgz",
                    url=remote_url(
                        f"openscene-v1.1/openscene_sensor_{split}_lidar/"
                        f"openscene_sensor_{split}_lidar_{index}.tgz",
                        source,
                        host,
                    ),
                )
            )
    return files


def _format_bytes(value: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024 or unit == "TB":
            return f"{value:.1f}{unit}"
        value /= 1024
    return f"{value:.1f}TB"


def download_file(
    remote: RemoteFile,
    download_dir: str,
    token: str | None = None,
    retries: int = 5,
    timeout: int = 120,
) -> str:
    target = os.path.join(download_dir, remote.name)
    if os.path.exists(target) and os.path.getsize(target) > 0:
        print(f"  skip {remote.name} ({_format_bytes(os.path.getsize(target))})")
        return target

    part = target + ".part"
    os.makedirs(download_dir, exist_ok=True)
    for attempt in range(1, retries + 1):
        resume = os.path.getsize(part) if os.path.exists(part) else 0
        headers = {"User-Agent": "rfwm-navsim-downloader/1.0"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        if resume:
            headers["Range"] = f"bytes={resume}-"
        try:
            request = Request(remote.url, headers=headers)
            with urlopen(request, timeout=timeout) as response:
                append = bool(resume) and response.status == 206
                if not append:
                    resume = 0
                total = int(response.headers.get("Content-Length") or 0) + resume
                done = resume
                started = time.time()
                with open(part, "ab" if append else "wb") as handle:
                    while True:
                        chunk = response.read(1024 * 1024)
                        if not chunk:
                            break
                        handle.write(chunk)
                        done += len(chunk)
                        if total and done % (256 * 1024 * 1024) < 1024 * 1024:
                            elapsed = max(time.time() - started, 1e-6)
                            print(
                                f"  {remote.name}: {_format_bytes(done)}/{_format_bytes(total)} "
                                f"({_format_bytes((done - resume) / elapsed)}/s)"
                            )
            os.replace(part, target)
            print(f"  downloaded {remote.name} ({_format_bytes(os.path.getsize(target))})")
            return target
        except HTTPError as exc:
            if exc.code in (401, 403):
                raise RuntimeError(
                    "access denied: accept the OpenScene license on Hugging Face "
                    "and pass a token via --token or HF_TOKEN"
                ) from exc
            if exc.code == 416 and os.path.exists(part):
                os.replace(part, target)
                return target
            print(f"  retry {remote.name} ({exc.code}) {attempt}/{retries}")
        except (URLError, TimeoutError, ConnectionError) as exc:
            print(f"  retry {remote.name} ({exc}) {attempt}/{retries}")
        time.sleep(min(2 ** attempt, 10))
    raise RuntimeError(f"failed to download {remote.name}")


def _member_allowed(name: str, cameras: Sequence[str] | None) -> bool:
    """Keep only files of the requested camera directories."""
    if cameras is None:
        return True
    for part in name.split("/"):
        if part.startswith("CAM_") and part not in cameras:
            return False
    return True


def _safe_extract_tar(
    path: str,
    destination: str,
    cameras: Sequence[str] | None = None,
) -> None:
    """Stream-extract an archive, skipping cameras that are not requested."""
    with tarfile.open(path, "r|*") as archive:
        for member in archive:
            if not _member_allowed(member.name, cameras):
                continue
            try:
                archive.extract(member, destination, filter="data")
            except TypeError:
                archive.extract(member, destination)


def _safe_extract_zip(path: str, destination: str) -> None:
    with zipfile.ZipFile(path) as archive:
        archive.extractall(destination)


def _move_tree(source: str, target: str) -> None:
    """Move ``source`` into ``target``, merging directories when needed."""
    if not os.path.exists(source):
        return
    if not os.path.exists(target):
        parent = os.path.dirname(target)
        if parent:
            os.makedirs(parent, exist_ok=True)
        try:
            os.replace(source, target)
            return
        except OSError:
            pass
    os.makedirs(target, exist_ok=True)
    for name in os.listdir(source):
        src = os.path.join(source, name)
        dst = os.path.join(target, name)
        if os.path.isdir(src):
            _move_tree(src, dst)
            try:
                os.rmdir(src)
            except OSError:
                pass
        else:
            if os.path.exists(dst):
                os.remove(dst)
            shutil.move(src, dst)


def _first_existing(root: str, names: Sequence[str]) -> str | None:
    for name in names:
        candidate = os.path.join(root, name)
        if os.path.exists(candidate):
            return candidate
    return None


def assemble(
    split: str,
    download_dir: str,
    dest: str,
    keep_tmp: bool,
    cameras: Sequence[str] | None = None,
    extract_jobs: int = 4,
) -> None:
    """Move extracted archives into the layout expected by dcrm.paths."""
    tmp_root = os.path.join(dest, ".navsim_download_tmp")
    tmp = os.path.join(tmp_root, f"{split}-{os.getpid()}")
    os.makedirs(tmp, exist_ok=True)

    tar_paths = []
    zip_paths = []
    for name in sorted(os.listdir(download_dir)):
        path = os.path.join(download_dir, name)
        if name.endswith(".tgz") or name.endswith(".tar.gz"):
            tar_paths.append(path)
        elif name.endswith(".zip") and split == "maps":
            zip_paths.append(path)

    if tar_paths:
        print(f"  extract {len(tar_paths)} archives with {extract_jobs} workers", flush=True)
        with ThreadPoolExecutor(max_workers=max(1, extract_jobs)) as pool:
            futures = [
                pool.submit(_safe_extract_tar, path, tmp, cameras) for path in tar_paths
            ]
            for future in as_completed(futures):
                future.result()
    for path in zip_paths:
        print(f"  extract {os.path.basename(path)}", flush=True)
        _safe_extract_zip(path, tmp)

    if split == "maps":
        source = _first_existing(tmp, ("nuplan-maps-v1.0", "nuplan-maps-v1.1"))
        if source is None:
            raise RuntimeError("maps archive does not contain nuplan-maps-v1.0")
        _move_tree(source, os.path.join(dest, "maps"))
    elif split == "navhard_two_stage":
        source = _first_existing(tmp, ("navhard_two_stage",))
        target = os.path.join(dest, "navhard_two_stage")
        if source is not None:
            _move_tree(source, target)
        else:
            os.makedirs(target, exist_ok=True)
            for name in ("sensor_blobs", "synthetic_scene_pickles", "openscene_meta_datas"):
                _move_tree(os.path.join(tmp, name), os.path.join(target, name))
    elif split == "navtrain":
        # The metadata archive is shared with trainval and keeps a split folder.
        openscene = os.path.join(tmp, "openscene-v1.1")
        _move_tree(
            os.path.join(openscene, "meta_datas", "trainval"),
            os.path.join(dest, "navsim_logs", "trainval"),
        )
        # Sensor archives wrap logs in navtrain_current_* / navtrain_history_*.
        for name in sorted(os.listdir(tmp)):
            if not name.startswith("navtrain_"):
                continue
            archive_root = os.path.join(tmp, name)
            for log in sorted(os.listdir(archive_root)):
                _move_tree(
                    os.path.join(archive_root, log),
                    os.path.join(dest, "sensor_blobs", "trainval", log),
                )
    else:
        openscene = os.path.join(tmp, "openscene-v1.1")
        if not os.path.isdir(openscene):
            raise RuntimeError(f"unexpected archive layout for split {split}")
        _move_tree(
            os.path.join(openscene, "meta_datas", split),
            os.path.join(dest, "navsim_logs", split),
        )
        _move_tree(
            os.path.join(openscene, "sensor_blobs", split),
            os.path.join(dest, "sensor_blobs", split),
        )

    if not keep_tmp:
        shutil.rmtree(tmp, ignore_errors=True)
        try:
            os.rmdir(tmp_root)
        except OSError:
            pass


def validate(split: str, dest: str) -> None:
    checks = {
        "mini": ("navsim_logs/mini", "sensor_blobs/mini"),
        "test": ("navsim_logs/test", "sensor_blobs/test"),
        "trainval": ("navsim_logs/trainval", "sensor_blobs/trainval"),
        "navtrain": ("navsim_logs/trainval", "sensor_blobs/trainval"),
        "navhard_two_stage": ("navhard_two_stage",),
        "maps": ("maps",),
    }[split]
    missing = [name for name in checks if not os.path.isdir(os.path.join(dest, name))]
    if missing:
        raise RuntimeError(f"missing directories after install: {', '.join(missing)}")
    print(f"  layout ok: {', '.join(checks)}")


def _acquire_lock(download_dir: str) -> str:
    """Create a per-split lock so two runs never write the same archives."""
    lock = os.path.join(download_dir, ".lock")
    for _ in range(2):
        try:
            handle = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(handle, str(os.getpid()).encode("ascii"))
            os.close(handle)
            return lock
        except FileExistsError:
            try:
                pid = int(open(lock, "r", encoding="ascii").read().strip() or 0)
            except (OSError, ValueError):
                pid = 0
            alive = False
            if pid:
                try:
                    os.kill(pid, 0)
                    alive = True
                except OSError:
                    alive = False
            if alive:
                raise RuntimeError(
                    f"another download (pid {pid}) already uses {download_dir}"
                )
            os.remove(lock)
    raise RuntimeError(f"could not acquire download lock: {lock}")


def install_split(
    split: str,
    dest: str,
    source: str,
    host: str,
    with_lidar: bool,
    jobs: int,
    token: str | None,
    keep_tmp: bool,
    force: bool,
    cameras: Sequence[str] | None = None,
    keep_downloads: bool = False,
    extract_jobs: int = 4,
) -> None:
    files = plan_files(split, source=source, with_lidar=with_lidar, host=host)
    origin = "s3" if split == "maps" else source
    if split == "maps":
        print(f"[{split}] {len(files)} archives from {origin} -> {dest}")
    else:
        camera_note = "all cameras" if cameras is None else "cameras " + ",".join(cameras)
        print(f"[{split}] {len(files)} archives from {origin} ({camera_note}) -> {dest}")
    download_dir = os.path.join(dest, ".downloads", split)
    if force and os.path.isdir(download_dir):
        shutil.rmtree(download_dir)
    os.makedirs(download_dir, exist_ok=True)

    lock = _acquire_lock(download_dir)
    try:
        with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
            futures = {
                pool.submit(download_file, remote, download_dir, token): remote
                for remote in files
            }
            for future in as_completed(futures):
                future.result()

        assemble(split, download_dir, dest, keep_tmp, cameras, extract_jobs)
        validate(split, dest)
    finally:
        try:
            os.remove(lock)
        except OSError:
            pass
        if not keep_downloads:
            shutil.rmtree(download_dir, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dest",
        default=os.environ.get(
            "OPENSCENE_DATA_ROOT", "/opt/data/private/navsim_workspace/dataset"
        ),
    )
    parser.add_argument("--split", nargs="+", choices=SPLITS, default=["mini"])
    parser.add_argument(
        "--source",
        choices=SOURCES,
        default="hf",
        help="download endpoint; use 'modelscope' on mainland China networks",
    )
    parser.add_argument("--hf-host", default="", help="override the Hugging Face host")
    parser.add_argument("--with-lidar", action="store_true")
    parser.add_argument(
        "--cameras",
        default="all",
        help="comma separated camera dirs to extract, e.g. 'cam_f0' or 'all'",
    )
    parser.add_argument(
        "--keep-downloads",
        action="store_true",
        help="keep the archives so other cameras can be extracted later",
    )
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument(
        "--extract-jobs",
        type=int,
        default=4,
        help="parallel workers used while unpacking archives",
    )
    parser.add_argument("--token", default=os.environ.get("HF_TOKEN", ""))
    parser.add_argument("--keep-tmp", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--list", action="store_true", help="print the download plan")
    args = parser.parse_args()

    token = args.token or None
    if args.cameras.strip().lower() in ("", "all", "*"):
        cameras = None
    else:
        cameras = [value.strip().upper() for value in args.cameras.split(",") if value.strip()]

    if args.list:
        for split in args.split:
            files = plan_files(
                split, source=args.source, with_lidar=args.with_lidar, host=args.hf_host
            )
            print(f"{split}: {len(files)} archives, about {ESTIMATED_GB[split]} GB extracted")
            for remote in files[:3]:
                print(f"  {remote.url}")
            if len(files) > 3:
                print(f"  ... ({len(files) - 3} more)")
        return

    os.makedirs(args.dest, exist_ok=True)
    failures = []
    for split in args.split:
        try:
            install_split(
                split,
                args.dest,
                args.source,
                args.hf_host,
                args.with_lidar,
                args.jobs,
                token,
                args.keep_tmp,
                args.force,
                cameras,
                args.keep_downloads,
                args.extract_jobs,
            )
        except Exception as exc:
            print(f"[{split}] failed: {exc}", flush=True)
            failures.append(split)
    if failures:
        raise SystemExit(f"failed splits: {', '.join(failures)}")
    print("all requested splits installed")


if __name__ == "__main__":
    main()
