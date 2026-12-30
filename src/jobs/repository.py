"""Modular, file-backed Job Repository.

Each UUID4 job is stored under ``<root>/<job_id>/`` with immutable request
metadata, atomically replaced state/lease/shard JSON, an append-only event log,
and immutable command envelopes.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any, Callable, Iterator, Mapping
from uuid import UUID, uuid4

from ..utils.file_lock import exclusive_file_lock as _exclusive_file_lock

from .io import (
    _fsync_directory,
    append_jsonl,
    atomic_write_json,
    iter_file_size,
    read_json,
)
from .io import read_jsonl_tolerant, repair_jsonl_tail
from .models import (
    ACTIVE_JOB_STATUSES,
    TERMINAL_JOB_STATUSES,
    CommandReceipt,
    JobCommand,
    JobEvent,
    JobLease,
    JobRequest,
    JobState,
    JobStatus,
    JobCounts,
    RecordStatus,
    PruneCandidate,
    PrunePreview,
    PruneResult,
    RecoveryDecision,
    ShardState,
    utc_timestamp,
)

DEFAULT_HEARTBEAT_SECONDS = 5.0
DEFAULT_LEASE_STALE_SECONDS = 30.0
_SECRET_OPTION_KEYS = frozenset(
    {
        "api_key",
        "apikey",
        "app_secret",
        "authorization",
        "credential",
        "credentials",
        "password",
        "passwd",
        "refresh_token",
        "secret",
        "token",
        "access_token",
    }
)


class JobRepositoryError(RuntimeError):
    """Base class for repository consistency errors."""


class JobNotFoundError(JobRepositoryError):
    """Raised when a requested Job directory does not exist."""


class RevisionConflictError(JobRepositoryError):
    """Raised when optimistic state revision validation fails."""


class LeaseConflictError(JobRepositoryError):
    """Raised when a fresh lease is already owned by another worker."""


class _RecoveryLeaseReadError(OSError):
    """恢复提交前读取租约失败，尚未写入状态或事件。"""


class SupervisorConflictError(JobRepositoryError):
    """同一个 Repository 只能有一个 active supervisor。"""


class ImmutableRecordError(JobRepositoryError):
    """Raised when immutable request or command metadata already exists."""


def compute_config_hash(config: Any) -> str:
    """Hash a config-like object using deterministic canonical JSON."""

    encoded = json.dumps(
        config,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def hash_config_file(path: Path | str) -> str:
    """Hash exact config-file bytes without parsing or exposing its contents."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_uuid4(value: str) -> bool:
    try:
        parsed = UUID(value)
    except (ValueError, AttributeError):
        return False
    return parsed.version == 4 and str(parsed) == value.lower()


def _assert_non_secret_options(value: Any, path: str = "options") -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            normalized = str(key).strip().lower().replace("-", "_")
            if normalized in _SECRET_OPTION_KEYS or normalized.endswith(
                ("_password", "_secret", "_access_token", "_refresh_token")
            ):
                raise ValueError(
                    f"secret-like Job request option is not allowed: {path}.{key}"
                )
            _assert_non_secret_options(item, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _assert_non_secret_options(item, f"{path}[{index}]")


class FileJobRepository:
    """Durable repository rooted at ``.dataflux/jobs`` by default."""

    def __init__(self, root: Path | str = Path(".dataflux/jobs")):
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self._writer_owner: str | None = None

    @contextmanager
    def supervisor_lock(self) -> Iterator[None]:
        lock = _exclusive_file_lock(self.root / ".supervisor.lock", timeout_seconds=0)
        try:
            lock.__enter__()
        except TimeoutError as error:
            raise SupervisorConflictError(
                "another supervisor owns this repository"
            ) from error
        try:
            yield
        finally:
            lock.__exit__(None, None, None)

    def for_worker(self, owner_id: str) -> "FileJobRepository":
        repository = FileJobRepository(self.root)
        repository._writer_owner = owner_id
        return repository

    def _check_writer(self, job_id: str) -> None:
        if self._writer_owner is None:
            return
        lease = self.get_lease(job_id)
        if lease is None or lease.owner_id != self._writer_owner or lease.is_stale():
            raise LeaseConflictError("worker no longer owns a fresh job lease")

    def job_dir(self, job_id: str) -> Path:
        self._validate_job_id(job_id)
        return self.root / job_id

    def request_path(self, job_id: str) -> Path:
        return self.job_dir(job_id) / "request.json"

    def state_path(self, job_id: str) -> Path:
        return self.job_dir(job_id) / "state.json"

    def events_path(self, job_id: str) -> Path:
        return self.job_dir(job_id) / "events.jsonl"

    def lease_path(self, job_id: str) -> Path:
        return self.job_dir(job_id) / "lease.json"

    def shards_dir(self, job_id: str) -> Path:
        return self.job_dir(job_id) / "shards"

    def prepared_dir(self, job_id: str) -> Path:
        path = self.job_dir(job_id) / "prepared"
        if path.is_symlink():
            raise JobRepositoryError("prepared directory must not be a symlink")
        return path

    def commands_dir(self, job_id: str) -> Path:
        return self.job_dir(job_id) / "commands"

    def prepared_result_path(self, job_id: str, commit_id: str) -> Path:
        if len(commit_id) != 32 or any(
            character not in "0123456789abcdef" for character in commit_id
        ):
            raise ValueError("commit_id must be a lowercase UUID hex value")
        return self.prepared_dir(job_id) / f"{commit_id}.json"

    @staticmethod
    def _validate_job_id(job_id: str) -> None:
        if not _is_uuid4(job_id):
            raise ValueError(f"job_id must be a canonical UUID4: {job_id!r}")

    def _require_job(self, job_id: str) -> Path:
        directory = self.job_dir(job_id)
        if not directory.is_dir() or directory.is_symlink():
            raise JobNotFoundError(job_id)
        return directory

    def _mutation_lock(self) -> Path:
        return self.root / ".repository.lock"

    def new_request(
        self,
        *,
        mode: str,
        config_path: str,
        config_sha256: str,
        options: Mapping[str, Any] | None = None,
        job_id: str | None = None,
        created_at: float | None = None,
    ) -> JobRequest:
        """Create request metadata without writing it."""

        actual_job_id = job_id or str(uuid4())
        self._validate_job_id(actual_job_id)
        if len(config_sha256) != 64 or any(
            char not in "0123456789abcdefABCDEF" for char in config_sha256
        ):
            raise ValueError("config_sha256 must be a 64-character hexadecimal hash")
        normalized_options = dict(options or {})
        _assert_non_secret_options(normalized_options)
        return JobRequest(
            job_id=actual_job_id,
            mode=mode,
            config_path=config_path,
            config_sha256=config_sha256.lower(),
            created_at=utc_timestamp() if created_at is None else created_at,
            options=normalized_options,
        )

    def create_job(self, request: JobRequest) -> JobState:
        """Create the complete Job directory and initial queued state."""

        self._validate_job_id(request.job_id)
        JobRequest.from_dict(request.to_dict())
        _assert_non_secret_options(request.options)
        directory = self.job_dir(request.job_id)
        with _exclusive_file_lock(self._mutation_lock()):
            if directory.exists() or directory.is_symlink():
                raise ImmutableRecordError(f"job already exists: {request.job_id}")
            staging = Path(
                tempfile.mkdtemp(prefix=f".creating-{request.job_id}-", dir=self.root)
            )
            try:
                for name in ("shards", "prepared", "commands"):
                    (staging / name).mkdir()
                atomic_write_json(staging / "request.json", request.to_dict())
                state = JobState.initial(request)
                atomic_write_json(staging / "state.json", state.to_storage_dict())
                append_jsonl(
                    staging / "events.jsonl",
                    JobEvent(
                        seq=1,
                        ts=utc_timestamp(),
                        type="job_created",
                        job_id=request.job_id,
                        payload={"mode": request.mode},
                    ).to_dict(),
                )
                _fsync_directory(staging)
                os.replace(staging, directory)
                _fsync_directory(self.root)
                return state
            finally:
                if staging.exists():
                    shutil.rmtree(staging)

    def get_request(self, job_id: str) -> JobRequest:
        self._require_job(job_id)
        request = JobRequest.from_dict(read_json(self.request_path(job_id)))
        if request.job_id != job_id:
            raise JobRepositoryError("job request identity does not match directory")
        return request

    def get_state(self, job_id: str) -> JobState:
        self._require_job(job_id)
        state = JobState.from_dict(read_json(self.state_path(job_id)))
        request = self.get_request(job_id)
        self._validate_state_identity(state, request)
        return state

    @staticmethod
    def _validate_state_identity(state: JobState, request: JobRequest) -> None:
        for name in ("job_id", "mode", "config_path", "config_sha256", "created_at"):
            if getattr(state, name) != getattr(request, name):
                raise JobRepositoryError(f"job state {name} does not match request")

    def save_state(
        self,
        state: JobState,
        *,
        expected_revision: int | None = None,
    ) -> JobState:
        """Persist state with optimistic revision checking and atomic replace."""

        return self.update_state(
            state.job_id,
            lambda current: state,
            expected_revision=(
                state.revision if expected_revision is None else expected_revision
            ),
        )

    def update_state(
        self,
        job_id: str,
        updater: Callable[[JobState], JobState],
        *,
        expected_revision: int | None = None,
    ) -> JobState:
        """Apply a pure state transform under the repository lock."""

        self._require_job(job_id)
        if expected_revision is not None and (
            type(expected_revision) is not int or expected_revision < 0
        ):
            raise ValueError("expected_revision must be a non-negative integer")
        with _exclusive_file_lock(self._mutation_lock()):
            current = self.get_state(job_id)
            self._check_writer(job_id)
            if expected_revision is not None and current.revision != expected_revision:
                raise RevisionConflictError(
                    f"expected revision {expected_revision}, found {current.revision}"
                )
            revision = current.revision
            candidate = updater(current)
            if candidate.job_id != job_id:
                raise ValueError("job state identity cannot change")
            JobState.from_dict(candidate.to_storage_dict())
            if candidate.revision != revision:
                raise RevisionConflictError(
                    "job state revision cannot change in updater"
                )
            self._validate_state_identity(candidate, self.get_request(job_id))
            persisted = replace(
                candidate,
                revision=revision + 1,
                updated_at=utc_timestamp(),
            )
            atomic_write_json(self.state_path(job_id), persisted.to_storage_dict())
            return persisted

    def transition(
        self,
        job_id: str,
        status: JobStatus,
        *,
        last_error: str | None = None,
        expected_revision: int | None = None,
    ) -> JobState:
        """Transition status and maintain start/finish timestamps."""

        return self._transition(
            job_id,
            status,
            last_error=last_error,
            expected_revision=expected_revision,
            check_lease=False,
        )

    def _transition(
        self,
        job_id: str,
        status: JobStatus,
        *,
        last_error: str | None,
        expected_revision: int | None,
        check_lease: bool,
    ) -> JobState:
        now = utc_timestamp()

        def apply(current: JobState) -> JobState:
            # 租约可单独续期，不会推进 state revision，须在同一把锁内复核。
            if check_lease:
                try:
                    lease = self.get_lease(job_id)
                except OSError as error:
                    raise _RecoveryLeaseReadError(
                        "cannot verify recovery lease"
                    ) from error
                if lease is not None and not lease.is_stale():
                    raise LeaseConflictError("a worker owns the job during recovery")
                # 四字段重建或手工构造的决策没有评估版本，不能据此撤销已接受的取消。
                if (
                    expected_revision is None
                    and current.status in {JobStatus.CANCELLING, JobStatus.CANCELLED}
                    and status not in {current.status, JobStatus.CANCELLED}
                ):
                    raise RevisionConflictError("recovery conflicts with cancellation")
            target = status
            if current.status == JobStatus.CANCELLING:
                if status in TERMINAL_JOB_STATUSES or status == JobStatus.BLOCKED:
                    target = JobStatus.CANCELLED
                elif status == JobStatus.INTERRUPTED:
                    target = JobStatus.CANCELLING
            started_at = current.started_at
            finished_at = current.finished_at
            if target == JobStatus.RUNNING and started_at is None:
                started_at = now
            if target in TERMINAL_JOB_STATUSES:
                finished_at = now
            elif target in {JobStatus.QUEUED, JobStatus.RUNNING, JobStatus.INTERRUPTED}:
                finished_at = None
            return replace(
                current,
                status=target,
                started_at=started_at,
                finished_at=finished_at,
                last_error=last_error,
            )

        state = self.update_state(job_id, apply, expected_revision=expected_revision)
        self.append_event(
            job_id,
            "status_changed",
            payload={"status": state.status.value, "revision": state.revision},
        )
        return state

    def append_event(
        self,
        job_id: str,
        event_type: str,
        *,
        record_id: Any | None = None,
        attempt: int | None = None,
        payload: Mapping[str, Any] | None = None,
        ts: float | None = None,
    ) -> JobEvent:
        self._require_job(job_id)
        with _exclusive_file_lock(self._mutation_lock()):
            self._require_job(job_id)
            self._check_writer(job_id)
            repair_jsonl_tail(self.events_path(job_id))
            existing = self.list_events(job_id)
            seq = existing[-1].seq + 1 if existing else 1
            event = JobEvent(
                seq=seq,
                ts=utc_timestamp() if ts is None else ts,
                type=event_type,
                job_id=job_id,
                record_id=record_id,
                attempt=attempt,
                payload=dict(payload or {}),
            )
            append_jsonl(self.events_path(job_id), event.to_dict())
            return event

    def list_events(self, job_id: str) -> list[JobEvent]:
        self._require_job(job_id)
        return [
            JobEvent.from_dict(item)
            for item in read_jsonl_tolerant(self.events_path(job_id))
        ]

    def get_lease(self, job_id: str) -> JobLease | None:
        self._require_job(job_id)
        path = self.lease_path(job_id)
        # exists() 可能掩盖 stat 的 I/O 错误。只有文件确实不存在才表示无租约。
        try:
            path.stat()
        except FileNotFoundError:
            return None
        return JobLease.from_dict(read_json(path))

    def acquire_lease(
        self,
        job_id: str,
        owner_id: str,
        *,
        now: float | None = None,
        heartbeat_interval_seconds: float = DEFAULT_HEARTBEAT_SECONDS,
        stale_after_seconds: float = DEFAULT_LEASE_STALE_SECONDS,
    ) -> JobLease:
        self._require_job(job_id)
        current_time = utc_timestamp() if now is None else now
        with _exclusive_file_lock(self._mutation_lock()):
            existing = self.get_lease(job_id)
            if (
                existing is not None
                and existing.owner_id != owner_id
                and not existing.is_stale(current_time)
            ):
                raise LeaseConflictError(
                    f"job {job_id} is leased by {existing.owner_id}"
                )
            acquired_at = (
                existing.acquired_at
                if existing is not None and existing.owner_id == owner_id
                else current_time
            )
            lease = JobLease(
                job_id=job_id,
                owner_id=owner_id,
                acquired_at=acquired_at,
                heartbeat_at=current_time,
                heartbeat_interval_seconds=heartbeat_interval_seconds,
                stale_after_seconds=stale_after_seconds,
            )
            atomic_write_json(self.lease_path(job_id), lease.to_dict())
            return lease

    def claim_job(
        self, job_id: str, owner_id: str, *, heartbeat_interval_seconds: float = 5.0
    ) -> JobState:
        """在同一 mutation 锁内校验队列状态、claim lease 并提交 running。"""
        with _exclusive_file_lock(self._mutation_lock()):
            state = self.get_state(job_id)
            if state.is_terminal:
                raise ValueError(f"job is already terminal: {state.status.value}")
            if state.status != JobStatus.QUEUED:
                raise LeaseConflictError(f"job is not queued: {state.status.value}")
            existing = self.get_lease(job_id)
            if existing is not None and not existing.is_stale():
                raise LeaseConflictError("job has an active claim")
            # 扫描后仍可能有取消命令落盘，状态和回执却未能一起提交。
            if any(
                command.type == "cancel"
                and state.command_receipts.get(command.command_id) is None
                for command in self.list_commands(job_id)
            ):
                raise LeaseConflictError("job has a pending cancel command")
            now = utc_timestamp()
            lease = JobLease(
                job_id=job_id,
                owner_id=owner_id,
                acquired_at=now,
                heartbeat_at=now,
                heartbeat_interval_seconds=heartbeat_interval_seconds,
                stale_after_seconds=max(
                    DEFAULT_LEASE_STALE_SECONDS, heartbeat_interval_seconds * 3
                ),
            )
            atomic_write_json(self.lease_path(job_id), lease.to_dict())
            running = replace(
                state,
                revision=state.revision + 1,
                status=JobStatus.RUNNING,
                started_at=state.started_at or now,
                finished_at=None,
                last_error=None,
                updated_at=now,
            )
            atomic_write_json(self.state_path(job_id), running.to_storage_dict())
            return running

    def heartbeat_lease(
        self, job_id: str, owner_id: str, *, now: float | None = None
    ) -> JobLease:
        self._require_job(job_id)
        current_time = utc_timestamp() if now is None else now
        with _exclusive_file_lock(self._mutation_lock()):
            existing = self.get_lease(job_id)
            if (
                existing is None
                or existing.owner_id != owner_id
                or existing.is_stale(current_time)
            ):
                raise LeaseConflictError(f"worker {owner_id} does not own job {job_id}")
            lease = replace(existing, heartbeat_at=current_time)
            atomic_write_json(self.lease_path(job_id), lease.to_dict())
            return lease

    def release_lease(self, job_id: str, owner_id: str) -> None:
        self._require_job(job_id)
        with _exclusive_file_lock(self._mutation_lock()):
            existing = self.get_lease(job_id)
            if existing is None:
                return
            if existing.owner_id != owner_id:
                raise LeaseConflictError(f"worker {owner_id} does not own job {job_id}")
            self.lease_path(job_id).unlink(missing_ok=True)

    def save_shard(self, shard: ShardState) -> None:
        self._require_job(shard.job_id)
        if not shard.shard_id or any(char in shard.shard_id for char in "/\\"):
            raise ValueError("shard_id must be a simple file name")
        with _exclusive_file_lock(self._mutation_lock()):
            self._require_job(shard.job_id)
            self._check_writer(shard.job_id)
            state = self.get_state(shard.job_id)
            checkpoints = {**state.checkpoints, shard.shard_id: shard.to_dict()}
            records = [
                record
                for payload in checkpoints.values()
                for record in ShardState.from_dict(payload).records
            ]
            keys = [json.dumps(record.record_id, sort_keys=True) for record in records]
            if len(set(keys)) != len(keys):
                raise JobRepositoryError("duplicate record in job checkpoints")
            counts = JobCounts(
                discovered=len(records),
                pending=sum(
                    record.status == RecordStatus.PENDING for record in records
                ),
                in_flight=sum(
                    record.status == RecordStatus.IN_FLIGHT for record in records
                ),
                ai_complete=sum(record.prepared_ref is not None for record in records),
                persisted=sum(
                    record.status == RecordStatus.PERSISTED for record in records
                ),
                unresolved_writes=sum(
                    record.status == RecordStatus.UNRESOLVED_WRITE for record in records
                ),
                failed=sum(record.status == RecordStatus.FAILED for record in records),
                cancelled=state.counts.cancelled,
                retries=sum(sum(record.retry_counts.values()) for record in records),
            )
            candidate = replace(
                state,
                checkpoints=checkpoints,
                counts=counts,
                revision=state.revision + 1,
                updated_at=utc_timestamp(),
            )
            JobState.from_dict(candidate.to_storage_dict())
            # shard 文件只作诊断副本；state 的原子替换才建立恢复提交点。
            atomic_write_json(
                self.shards_dir(shard.job_id) / f"{shard.shard_id}.json",
                shard.to_dict(),
            )
            atomic_write_json(
                self.state_path(shard.job_id), candidate.to_storage_dict()
            )

    def save_prepared_result(
        self,
        job_id: str,
        commit_id: str,
        payload: Mapping[str, Any],
    ) -> str:
        """Atomically persist one immutable PreparedResult blob."""

        self._require_job(job_id)
        if payload.get("commit_id") != commit_id:
            raise ValueError("prepared result commit_id does not match blob path")
        path = self.prepared_result_path(job_id, commit_id)
        reference = f"prepared/{commit_id}.json"
        with _exclusive_file_lock(self._mutation_lock()):
            self._require_job(job_id)
            self._check_writer(job_id)
            if path.exists() or path.is_symlink():
                if path.is_symlink() or not path.is_file():
                    raise ImmutableRecordError(
                        f"invalid prepared result blob: {commit_id}"
                    )
                if read_json(path) != dict(payload):
                    raise ImmutableRecordError(
                        f"prepared result commit_id collision: {commit_id}"
                    )
                return reference
            atomic_write_json(path, dict(payload))
        return reference

    def load_prepared_result(
        self,
        job_id: str,
        reference: str,
    ) -> dict[str, Any]:
        """Load one checkpoint-referenced blob without following arbitrary paths."""

        self._require_job(job_id)
        candidate = Path(reference)
        if (
            candidate.is_absolute()
            or candidate.parts[:1] != ("prepared",)
            or len(candidate.parts) != 2
            or candidate.suffix != ".json"
        ):
            raise JobRepositoryError(
                f"invalid prepared result reference: {reference!r}"
            )
        commit_id = candidate.stem
        path = self.prepared_result_path(job_id, commit_id)
        if path.is_symlink() or not path.is_file():
            raise JobRepositoryError(f"prepared result blob is missing: {reference!r}")
        return read_json(path)

    def get_shard(self, job_id: str, shard_id: str) -> ShardState:
        state = self.get_state(job_id)
        if shard_id not in state.checkpoints:
            raise FileNotFoundError(f"no committed checkpoint: {shard_id}")
        return ShardState.from_dict(state.checkpoints[shard_id])

    def list_shards(self, job_id: str) -> list[ShardState]:
        state = self.get_state(job_id)
        return [
            ShardState.from_dict(state.checkpoints[key])
            for key in sorted(state.checkpoints)
        ]

    def prune_orphan_prepared(
        self, job_id: str, *, confirm: bool = False
    ) -> tuple[str, ...]:
        """只选择 state 未引用的 blob；默认预览，显式确认后才删除。"""
        with _exclusive_file_lock(self._mutation_lock()):
            self._check_writer(job_id)
            referenced = {
                record.prepared_ref
                for shard in self.list_shards(job_id)
                for record in shard.records
                if record.prepared_ref is not None
            }
            candidates = tuple(
                path
                for path in sorted(self.prepared_dir(job_id).glob("*.json"))
                if not path.is_symlink()
                and path.is_file()
                and f"prepared/{path.name}" not in referenced
            )
            if confirm:
                for path in candidates:
                    path.unlink()
                _fsync_directory(self.prepared_dir(job_id))
            return tuple(f"prepared/{path.name}" for path in candidates)

    def add_command(self, command: JobCommand) -> None:
        self._require_job(command.job_id)
        if not command.command_id or any(char in command.command_id for char in "/\\"):
            raise ValueError("command_id must be a simple file name")
        path = self.commands_dir(command.job_id) / f"{command.command_id}.json"
        with _exclusive_file_lock(self._mutation_lock()):
            self._require_job(command.job_id)
            if path.exists():
                raise ImmutableRecordError(
                    f"command already exists: {command.command_id}"
                )
            atomic_write_json(path, command.to_dict())

    def list_commands(self, job_id: str) -> list[JobCommand]:
        self._require_job(job_id)
        return sorted(
            (
                JobCommand.from_dict(read_json(path))
                # glob 可能吞掉目录读取错误，导致未确认的取消命令被当成空列表。
                for path in self.commands_dir(job_id).iterdir()
                if path.match("*.json")
                and not path.name.endswith(".receipt.json")
                and not path.is_symlink()
            ),
            key=lambda command: (command.created_at, command.command_id),
        )

    def save_command_receipt(self, receipt: CommandReceipt) -> None:
        self._require_job(receipt.job_id)
        if not receipt.command_id or any(char in receipt.command_id for char in "/\\"):
            raise ValueError("command_id must be a simple file name")
        path = self.commands_dir(receipt.job_id) / f"{receipt.command_id}.receipt.json"
        with _exclusive_file_lock(self._mutation_lock()):
            self._require_job(receipt.job_id)
            state = self.get_state(receipt.job_id)
            if receipt.command_id in state.command_receipts:
                raise ImmutableRecordError(
                    f"command receipt already exists: {receipt.command_id}"
                )
            atomic_write_json(path, receipt.to_dict())
            updated = replace(
                state,
                command_receipts={
                    **state.command_receipts,
                    receipt.command_id: receipt.to_dict(),
                },
                revision=state.revision + 1,
                updated_at=utc_timestamp(),
            )
            atomic_write_json(
                self.state_path(receipt.job_id), updated.to_storage_dict()
            )

    def get_command_receipt(
        self, job_id: str, command_id: str
    ) -> CommandReceipt | None:
        self._require_job(job_id)
        payload = self.get_state(job_id).command_receipts.get(command_id)
        return CommandReceipt.from_dict(payload) if payload is not None else None

    def apply_command(
        self,
        command: JobCommand,
        *,
        target: JobStatus | None,
        expected_revision: int,
        message: str,
    ) -> tuple[JobState, CommandReceipt]:
        """command 先落盘，状态与 receipt 在同一 state 快照中提交。"""
        if not command.command_id or any(char in command.command_id for char in "/\\"):
            raise ValueError("command_id must be a simple file name")
        with _exclusive_file_lock(self._mutation_lock()):
            state = self.get_state(command.job_id)
            if command.command_id in state.command_receipts:
                return state, CommandReceipt.from_dict(
                    state.command_receipts[command.command_id]
                )
            if state.revision != expected_revision:
                raise RevisionConflictError("job changed while preparing command")
            if target == JobStatus.QUEUED:
                lease = self.get_lease(command.job_id)
                if lease is not None and not lease.is_stale():
                    raise LeaseConflictError(
                        "cannot resume while a worker owns the job"
                    )
            path = self.commands_dir(command.job_id) / f"{command.command_id}.json"
            if path.exists():
                if read_json(path) != command.to_dict():
                    raise ImmutableRecordError("command id collision")
            else:
                atomic_write_json(path, command.to_dict())
            status = target or state.status
            receipt = CommandReceipt(
                command.command_id,
                command.job_id,
                target is not None,
                message=message,
                resulting_status=status,
            )
            now = utc_timestamp()
            updated = replace(
                state,
                status=status,
                revision=state.revision + 1,
                updated_at=now,
                finished_at=(
                    state.finished_at
                    if target is None
                    else now if status in TERMINAL_JOB_STATUSES else None
                ),
                last_error=None if target is not None else state.last_error,
                command_receipts={
                    **state.command_receipts,
                    command.command_id: receipt.to_dict(),
                },
            )
            atomic_write_json(
                self.state_path(command.job_id), updated.to_storage_dict()
            )
            return updated, receipt

    def effective_config_hash(self, job_id: str) -> str:
        request = self.get_request(job_id)
        for command in reversed(self.list_commands(job_id)):
            receipt = self.get_command_receipt(job_id, command.command_id)
            if command.type == "resume" and receipt is not None and receipt.accepted:
                value = command.payload.get("accepted_config_sha256")
                if not isinstance(value, str) or len(value) != 64:
                    raise JobRepositoryError("accepted resume lacks config hash")
                return value
        return request.config_sha256

    def list_job_ids(self) -> list[str]:
        job_ids = [
            path.name
            for path in self.root.iterdir()
            if path.is_dir() and not path.is_symlink() and _is_uuid4(path.name)
        ]
        return sorted(job_ids, key=lambda job_id: self.get_state(job_id).created_at)

    def evaluate_recovery(
        self,
        job_id: str,
        is_resumable: bool | Callable[[JobState, JobRequest], bool],
        *,
        now: float | None = None,
    ) -> RecoveryDecision:
        """Decide recovery without importing or probing a datasource."""

        state = self.get_state(job_id)
        request = self.get_request(job_id)
        if state.is_terminal:
            return RecoveryDecision._from_state(state, False, state.status, "terminal")

        lease = self.get_lease(job_id)
        current_time = utc_timestamp() if now is None else now
        if (
            state.status in ACTIVE_JOB_STATUSES
            and lease is not None
            and not lease.is_stale(current_time)
        ):
            return RecoveryDecision._from_state(
                state, False, state.status, "lease_active"
            )
        if state.status == JobStatus.CANCELLING:
            return RecoveryDecision._from_state(
                state, False, JobStatus.CANCELLED, "cancel_converged"
            )

        resumable = (
            bool(is_resumable(state, request))
            if callable(is_resumable)
            else bool(is_resumable)
        )
        if resumable:
            return RecoveryDecision._from_state(
                state, True, JobStatus.QUEUED, "resumable"
            )
        return RecoveryDecision._from_state(
            state, False, JobStatus.BLOCKED, "not_resumable"
        )

    def apply_recovery_decision(self, decision: RecoveryDecision) -> JobState:
        """Persist a previously evaluated recovery decision."""

        state = self._transition(
            decision.job_id,
            decision.target_status,
            last_error=(
                None
                if decision.recover or decision.target_status == JobStatus.CANCELLED
                else decision.reason
            ),
            expected_revision=decision._expected_revision,
            check_lease=True,
        )
        self.append_event(
            decision.job_id,
            "recovery_decision",
            payload={
                "recover": decision.recover,
                "target_status": decision.target_status.value,
                "reason": decision.reason,
            },
        )
        return state

    def preview_prune(
        self,
        *,
        older_than: float,
        statuses: set[JobStatus] | frozenset[JobStatus] | None = None,
    ) -> PrunePreview:
        """Return a dry-run snapshot; this method never deletes files."""

        selected_statuses = frozenset(statuses or TERMINAL_JOB_STATUSES)
        candidates: list[PruneCandidate] = []
        for job_id in self.list_job_ids():
            state = self.get_state(job_id)
            if state.status not in selected_statuses or state.updated_at >= older_than:
                continue
            directory = self.job_dir(job_id)
            size = iter_file_size(directory.rglob("*"))
            candidates.append(
                PruneCandidate(
                    job_id=job_id,
                    status=state.status,
                    revision=state.revision,
                    updated_at=state.updated_at,
                    size_bytes=size,
                )
            )
        return PrunePreview(
            repository_root=str(self.root),
            created_at=utc_timestamp(),
            older_than=older_than,
            statuses=tuple(sorted(selected_statuses, key=lambda item: item.value)),
            candidates=tuple(candidates),
        )

    def prune(self, preview: PrunePreview, *, confirm: bool = False) -> PruneResult:
        """Delete only unchanged preview candidates and only with explicit confirm."""

        if Path(preview.repository_root).resolve() != self.root:
            raise ValueError("prune preview belongs to another repository")
        selected = tuple(candidate.job_id for candidate in preview.candidates)
        if not confirm:
            return PruneResult(False, selected, (), 0)

        deleted: list[str] = []
        reclaimed = 0
        for candidate in preview.candidates:
            directory = self.job_dir(candidate.job_id)
            if not directory.is_dir() or directory.is_symlink():
                continue
            with _exclusive_file_lock(self._mutation_lock()):
                state = self.get_state(candidate.job_id)
                if (
                    state.revision != candidate.revision
                    or state.status != candidate.status
                    or state.updated_at != candidate.updated_at
                    or state.updated_at >= preview.older_than
                ):
                    continue
                shutil.rmtree(directory)
                deleted.append(candidate.job_id)
                reclaimed += candidate.size_bytes
        return PruneResult(True, selected, tuple(deleted), reclaimed)
