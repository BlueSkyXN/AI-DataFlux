"""
SQLite 数据源任务池单元测试

被测模块: src/data/sqlite.py (SQLiteTaskPool, SQLiteConnectionManager)

测试 src/data/sqlite.py 的 SQLiteTaskPool 类功能，包括：
- SQLiteConnectionManager 连接管理
- 线程本地连接隔离
- WAL 模式配置
- 任务读取与批量写入

测试类/函数清单:
    TestSQLiteConnectionManager                    连接管理器测试
        test_set_db_path                           验证设置数据库路径
        test_get_connection_without_path_raises     验证未设置路径时抛 ValueError
        test_close_connection                      验证关闭连接
    TestSQLiteTaskPool                             任务池测试
        test_initialization                        验证初始化参数存储
        test_initialization_file_not_found         验证数据库文件不存在时抛异常
        test_initialization_table_not_found        验证表不存在时抛异常
        test_initialization_rejects_invalid_identifier  验证非法标识符被拒绝
        test_get_total_task_count                  验证未处理任务数
        test_get_processed_task_count              验证已处理任务数
        test_get_id_boundaries                     验证 ID 边界
        test_initialize_shard                      验证分片初始化
        test_get_task_batch                        验证获取任务批次
        test_update_task_results                   验证更新结果写入数据库
        test_update_task_results_skip_error        验证跳过带 _error 标记的结果
        test_reload_task_data                      验证重载任务数据
        test_reload_task_data_not_found            验证重载不存在记录返回 None
        test_sample_unprocessed_rows               验证采样未处理行
        test_sample_processed_rows                 验证采样已处理行
        test_fetch_all_rows                        验证获取所有行
        test_fetch_all_processed_rows              验证获取所有已处理行
    TestSQLiteTaskPoolWithRequireAny                require_all=False 测试
        test_require_any_input_field               验证任一输入列非空即可
"""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import threading

import pytest
import sqlite3
import time
from unittest.mock import MagicMock
from src.data.contracts import CommitDisposition
from src.data.sqlite import SQLiteTaskPool, SQLiteConnectionManager


@pytest.fixture
def tracked_sqlite(tmp_path, monkeypatch):
    path = tmp_path / "owned.db"
    connect = sqlite3.connect
    connection = connect(path)
    connection.execute(
        "CREATE TABLE tasks (id INTEGER PRIMARY KEY, input TEXT, output TEXT)"
    )
    connection.execute("INSERT INTO tasks VALUES (1, 'hello', NULL)")
    connection.commit()
    connection.close()
    opened = []

    def track(*args, **kwargs):
        connection = connect(*args, **kwargs)
        if args and str(args[0]) == str(path.resolve()):
            opened.append(connection)
        return connection

    monkeypatch.setattr(sqlite3, "connect", track)
    yield path, opened
    for connection in opened:
        connection.close()
    SQLiteConnectionManager.close_connection(str(path))


def assert_connections_closed(connections):
    assert connections
    for connection in connections:
        with pytest.raises(sqlite3.ProgrammingError, match="closed"):
            connection.execute("SELECT 1")


@pytest.mark.asyncio
async def test_sqlite_async_close_releases_connections_from_all_threads(tracked_sqlite):
    path, opened = tracked_sqlite
    pool = SQLiteTaskPool(path, "tasks", ["input"], {"answer": "output"})
    with ThreadPoolExecutor(max_workers=2) as executor:
        barrier = threading.Barrier(2)

        def read():
            barrier.wait(timeout=2)
            return pool.reload_task_data(1)

        futures = [executor.submit(read) for _ in range(2)]
        assert [future.result(timeout=3) for future in futures] == [
            {"input": "hello"}
        ] * 2
        await pool.aclose()
        assert_connections_closed(opened)


@pytest.mark.asyncio
async def test_sqlite_close_does_not_close_same_database_other_owner(tracked_sqlite):
    path, opened = tracked_sqlite
    first = SQLiteTaskPool(path, "tasks", ["input"], {"answer": "output"})
    first_connections = list(opened)
    second = SQLiteTaskPool(path, "tasks", ["input"], {"answer": "output"})
    second_connections = opened[len(first_connections) :]
    try:
        assert (
            second_connections
        ), "different task pools must not share an unowned connection"
        await first.aclose()
        first.close()
        assert_connections_closed(first_connections)
        assert all(
            connection.execute("SELECT 1").fetchone()[0] == 1
            for connection in second_connections
        )
        assert (
            await second.write_results("second", {1: {"answer": "done"}})
        ).committed_ids == (1,)
    finally:
        first.close()
        await second.aclose()
    assert_connections_closed(opened)


@pytest.mark.asyncio
async def test_sqlite_closed_pool_does_not_reopen_connections(tracked_sqlite):
    path, opened = tracked_sqlite
    pool = SQLiteTaskPool(path, "tasks", ["input"], {"answer": "output"})
    await pool.aclose()
    with pytest.raises(RuntimeError, match="closed"):
        await pool.reload([1])
    assert_connections_closed(opened)


def test_sqlite_failed_constructor_closes_allocated_connection(tracked_sqlite):
    path, opened = tracked_sqlite
    with pytest.raises(ValueError, match="不存在"):
        SQLiteTaskPool(path, "missing", ["input"], {"answer": "output"})
    assert_connections_closed(opened)


@pytest.mark.parametrize(
    "answer,missing_row,action",
    [
        pytest.param(7, False, sqlite3.SQLITE_DENY, id="commit-number"),
        pytest.param("7", False, sqlite3.SQLITE_DENY, id="commit-text"),
        pytest.param(7, True, sqlite3.SQLITE_DENY, id="statement-rollback"),
        pytest.param(7, False, sqlite3.SQLITE_IGNORE, id="ignored-commit"),
        pytest.param(7, True, sqlite3.SQLITE_IGNORE, id="ignored-rollback"),
    ],
)
def test_sqlite_open_transaction_cannot_confirm_write(
    tracked_sqlite, answer, missing_row, action
):
    path, opened = tracked_sqlite
    pool = SQLiteTaskPool(path, "tasks", ["input"], {"answer": "output"})
    writer = opened[0]
    results = {1: {"answer": answer}}
    if missing_row:
        results[2] = {"answer": "missing"}

    def interrupt_transaction_end(code, operation, *_):
        if code == sqlite3.SQLITE_TRANSACTION and operation in ("COMMIT", "ROLLBACK"):
            return action
        return sqlite3.SQLITE_OK

    query = "SELECT output FROM tasks WHERE id = 1"
    try:
        writer.set_authorizer(interrupt_transaction_end)
        write = pool.update_task_results("write", results)
        expected = "rollback_failed" if missing_row else "commit_outcome_unknown"
        assert all(item.code == expected for item in write.items)
        assert writer.in_transaction
        assert writer.execute(query).fetchone()[0] == "7"
        with closing(sqlite3.connect(path)) as reader:
            assert reader.execute(query).fetchone()[0] is None

        checked = pool.reconcile_task_results("check", results)
        for receipt in (write, checked):
            assert receipt.atomic
            assert [item.record_id for item in receipt.items] == list(results)
            assert all(
                item.disposition == CommitDisposition.INDETERMINATE
                for item in receipt.items
            )
    finally:
        pool.close()
    with closing(sqlite3.connect(path)) as reader:
        assert reader.execute(query).fetchone()[0] is None


def test_sqlite_next_batch_waits_for_previous_rollback(tracked_sqlite):
    path, opened = tracked_sqlite
    pool = SQLiteTaskPool(path, "tasks", ["input"], {"answer": "output"})
    writer = opened[0]

    def refuse_end(code, operation, *_):
        if code == sqlite3.SQLITE_TRANSACTION and operation in ("COMMIT", "ROLLBACK"):
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    try:
        writer.execute("INSERT INTO tasks VALUES (2, 'next', NULL)")
        writer.set_authorizer(refuse_end)
        first = pool.update_task_results("first", {1: {"answer": "uncommitted"}})
        assert first.items[0].disposition == CommitDisposition.INDETERMINATE
        second = {2: {"answer": "done"}}
        blocked = pool.update_task_results("blocked", second)
        assert blocked.items[0].disposition == CommitDisposition.INDETERMINATE
        query = "SELECT output FROM tasks WHERE id = 2"
        assert writer.execute(query).fetchone()[0] is None
        # Python 3.10 不支持用 None 移除授权回调，恢复时显式放行。
        writer.set_authorizer(lambda *_: sqlite3.SQLITE_OK)
        assert pool.update_task_results("next", second).committed_ids == (2,)
    finally:
        pool.close()
    with closing(sqlite3.connect(path)) as reader:
        assert reader.execute("SELECT output FROM tasks ORDER BY id").fetchall() == [
            (None,),
            ("done",),
        ]


@pytest.mark.parametrize(
    "method,args",
    [
        ("get_total_task_count", ()),
        ("get_processed_task_count", ()),
        ("get_id_boundaries", ()),
        ("initialize_shard", (0, 1, 2)),
        ("reload_task_data", (1,)),
        ("sample_unprocessed_rows", (2,)),
        ("sample_processed_rows", (2,)),
        ("fetch_all_rows", (["input"],)),
        ("fetch_all_processed_rows", (["output"],)),
    ],
)
def test_sqlite_reads_restore_committed_snapshot(tracked_sqlite, method, args):
    path, opened = tracked_sqlite
    pool = SQLiteTaskPool(path, "tasks", ["input"], {"answer": "output"})
    writer = opened[0]
    try:
        read = getattr(pool, method)
        expected = read(*args)
        writer.execute("BEGIN")
        writer.execute("UPDATE tasks SET input='pending', output='draft'")
        writer.execute("INSERT INTO tasks VALUES (2, 'extra', 'draft')")
        assert read(*args) == expected
        assert not writer.in_transaction
    finally:
        pool.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("action", [sqlite3.SQLITE_DENY, sqlite3.SQLITE_IGNORE])
async def test_sqlite_blocks_scan_and_reload_until_rollback(tracked_sqlite, action):
    path, opened = tracked_sqlite
    pool = SQLiteTaskPool(path, "tasks", ["input"], {"answer": "output"})
    writer = opened[0]

    def prevent_rollback(code, operation, *_):
        if code == sqlite3.SQLITE_TRANSACTION and operation == "ROLLBACK":
            return action
        return sqlite3.SQLITE_OK

    try:
        writer.execute("BEGIN")
        writer.execute("UPDATE tasks SET input='pending'")
        writer.set_authorizer(prevent_rollback)
        with pytest.raises(sqlite3.Error):
            await pool.scan(None, 1)
        with pytest.raises(sqlite3.Error):
            await pool.reload([1])
        assert writer.in_transaction
    finally:
        await pool.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_write", [False, True])
async def test_sqlite_async_close_drains_inflight_transaction(
    tracked_sqlite, monkeypatch, cancel_write
):
    path, opened = tracked_sqlite
    pool = SQLiteTaskPool(path, "tasks", ["input"], {"answer": "output"})
    started, close_started = asyncio.Event(), asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()

    def trace(statement):
        if statement.startswith("UPDATE"):
            loop.call_soon_threadsafe(started.set)
            release.wait(timeout=3)

    opened[0].set_trace_callback(trace)
    close = pool.close

    def observed_close():
        loop.call_soon_threadsafe(close_started.set)
        close()

    monkeypatch.setattr(pool, "close", observed_close)
    write = asyncio.create_task(pool.write_results("write", {1: {"answer": "done"}}))
    closing = None
    try:
        await asyncio.wait_for(started.wait(), timeout=2)
        if cancel_write:
            write.cancel()
        closing = asyncio.create_task(pool.aclose())
        await asyncio.wait_for(close_started.wait(), timeout=2)
        done, _ = await asyncio.wait({closing}, timeout=0.05)
        assert not done, "close must wait for the active transaction"
        release.set()
        if cancel_write:
            with pytest.raises(asyncio.CancelledError):
                await write
        else:
            assert (await write).committed_ids == (1,)
        await closing
        assert_connections_closed(opened)
        verification = sqlite3.connect(path)
        try:
            assert (
                verification.execute("SELECT output FROM tasks WHERE id=1").fetchone()[
                    0
                ]
                == "done"
            )
        finally:
            verification.close()
    finally:
        release.set()
        await asyncio.gather(
            write, *([closing] if closing else []), return_exceptions=True
        )
        monkeypatch.setattr(pool, "close", close)
        await pool.aclose()


def test_two_database_pools_keep_reads_writes_and_close_isolated(tmp_path):
    paths = [tmp_path / f"{name}.db" for name in ("a", "b")]
    for name, path in zip(("A", "B"), paths):
        with sqlite3.connect(path) as connection:
            connection.execute(
                "CREATE TABLE tasks (id INTEGER PRIMARY KEY, input TEXT, output TEXT)"
            )
            connection.execute("INSERT INTO tasks VALUES (1, ?, NULL)", (name,))
    pools = [
        SQLiteTaskPool(path, "tasks", ["input"], {"answer": "output"}) for path in paths
    ]
    try:
        assert pools[0].reload_task_data(1) == {"input": "A"}
        assert pools[1].reload_task_data(1) == {"input": "B"}
        receipt = pools[0].update_task_results("a-write", {1: {"answer": "answer-A"}})
        assert receipt.committed_ids == (1,)
        connection_b = pools[1]._get_connection()
        pools[0].close()
        assert connection_b.execute("SELECT input FROM tasks").fetchone()[0] == "B"
        for path, expected in zip(paths, ("answer-A", None)):
            with sqlite3.connect(path) as connection:
                assert (
                    connection.execute("SELECT output FROM tasks").fetchone()[0]
                    == expected
                )
    finally:
        for pool in pools:
            pool.close()


class TestSQLiteConnectionManager:
    """SQLite 连接管理器测试"""

    def test_set_db_path(self):
        """测试设置数据库路径"""
        SQLiteConnectionManager.set_db_path("/test/path.db")
        assert SQLiteConnectionManager._db_path == "/test/path.db"

    def test_get_connection_without_path_raises(self, monkeypatch):
        """测试未设置路径时获取连接抛出异常"""
        # 重置状态
        monkeypatch.setattr(SQLiteConnectionManager, "_db_path", None)

        with pytest.raises(ValueError, match="数据库路径未设置"):
            SQLiteConnectionManager.get_connection()

    def test_close_connection(self, monkeypatch):
        """测试关闭连接"""
        # 模拟已存在连接
        mock_conn = MagicMock()
        monkeypatch.setattr(
            SQLiteConnectionManager._thread_local,
            "connections",
            {"test": mock_conn},
            raising=False,
        )

        SQLiteConnectionManager.close_connection()

        mock_conn.close.assert_called_once()
        assert SQLiteConnectionManager._thread_local.connections == {}


class TestSQLiteTaskPool:
    """SQLite 任务池测试"""

    @pytest.fixture
    def temp_db(self, tmp_path):
        """创建临时 SQLite 数据库"""
        db_path = tmp_path / "test.db"
        conn = sqlite3.connect(str(db_path))
        cursor = conn.cursor()

        # 创建测试表
        cursor.execute(
            """
            CREATE TABLE tasks (
                id INTEGER PRIMARY KEY,
                input_text TEXT,
                context TEXT,
                output_result TEXT,
                output_summary TEXT
            )
        """
        )

        # 插入测试数据
        test_data = [
            (1, "输入文本1", "上下文1", None, None),
            (2, "输入文本2", "上下文2", None, None),
            (3, "输入文本3", "上下文3", "已处理", "摘要"),
            (4, "", "上下文4", None, None),  # 空输入
            (5, "输入文本5", "", None, None),  # 空上下文
        ]
        cursor.executemany("INSERT INTO tasks VALUES (?, ?, ?, ?, ?)", test_data)
        conn.commit()
        conn.close()

        yield db_path

        # 清理
        # 确保连接彻底关闭，避免 Windows 文件锁
        try:
            SQLiteConnectionManager.close_connection()
        finally:
            if db_path.exists():
                for _ in range(5):
                    try:
                        db_path.unlink()
                        break
                    except PermissionError:
                        SQLiteConnectionManager.close_connection()
                        time.sleep(0.1)

    @pytest.fixture
    def task_pool(self, temp_db):
        """创建任务池实例"""
        pool = SQLiteTaskPool(
            db_path=temp_db,
            table_name="tasks",
            columns_to_extract=["input_text", "context"],
            columns_to_write={"result": "output_result", "summary": "output_summary"},
            require_all_input_fields=True,
        )
        yield pool
        pool.close()

    def test_initialization(self, task_pool):
        """测试初始化"""
        assert task_pool.table_name == "tasks"
        assert task_pool.columns_to_extract == ["input_text", "context"]
        assert "output_result" in task_pool.write_colnames
        assert "output_summary" in task_pool.write_colnames

    def test_initialization_file_not_found(self, tmp_path):
        """测试数据库文件不存在时抛出异常"""
        with pytest.raises(FileNotFoundError, match="数据库文件不存在"):
            SQLiteTaskPool(
                db_path=tmp_path / "nonexistent.db",
                table_name="tasks",
                columns_to_extract=["input_text"],
                columns_to_write={"result": "output"},
            )

    def test_initialization_table_not_found(self, temp_db):
        """测试表不存在时抛出异常"""
        try:
            with pytest.raises(ValueError, match="不存在"):
                SQLiteTaskPool(
                    db_path=temp_db,
                    table_name="nonexistent_table",
                    columns_to_extract=["input_text"],
                    columns_to_write={"result": "output"},
                )
        finally:
            # 确保关闭连接，否则 Windows 下 fixture 清理文件会报 PermissionError
            SQLiteConnectionManager.close_connection()

    def test_initialization_rejects_invalid_identifier(self, temp_db):
        """测试非法标识符会被拒绝"""
        with pytest.raises(ValueError, match="非法标识符"):
            SQLiteTaskPool(
                db_path=temp_db,
                table_name="tasks;drop",
                columns_to_extract=["input_text"],
                columns_to_write={"result": "output_result"},
            )

    def test_get_total_task_count(self, task_pool):
        """测试获取未处理任务数"""
        # require_all_input_fields=True，只有 id=1,2 满足条件
        count = task_pool.get_total_task_count()
        assert count == 2  # id=1, id=2 (输入列都非空且输出列为空)

    def test_get_processed_task_count(self, task_pool):
        """测试获取已处理任务数"""
        count = task_pool.get_processed_task_count()
        assert count == 1  # id=3 已处理

    def test_get_id_boundaries(self, task_pool):
        """测试获取 ID 边界"""
        min_id, max_id = task_pool.get_id_boundaries()
        assert min_id == 1
        assert max_id == 5

    def test_initialize_shard(self, task_pool):
        """测试初始化分片"""
        loaded = task_pool.initialize_shard(0, 1, 3)
        assert loaded == 2  # id=1, id=2 (未处理且输入有效)

        # 验证任务队列
        assert task_pool.has_tasks()
        assert task_pool.get_remaining_count() == 2

    def test_get_task_batch(self, task_pool):
        """测试获取任务批次"""
        task_pool.initialize_shard(0, 1, 5)
        batch = task_pool.get_task_batch(1)

        assert len(batch) == 1
        task_id, data = batch[0]
        assert task_id in [1, 2]
        assert "input_text" in data
        assert "context" in data

    def test_update_task_results(self, task_pool, temp_db):
        """测试更新任务结果"""
        # 准备结果
        results = {
            1: {"result": "处理结果1", "summary": "摘要1"},
            2: {"result": "处理结果2", "summary": "摘要2"},
        }

        receipt = task_pool.update_task_results("batch-ok", results)
        assert receipt.committed_ids == (1, 2)

        # 验证数据库
        conn = sqlite3.connect(str(temp_db))
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM tasks WHERE id IN (1, 2)")
        rows = cursor.fetchall()
        conn.close()

        for row in rows:
            if row["id"] == 1:
                assert row["output_result"] == "处理结果1"
                assert row["output_summary"] == "摘要1"
            elif row["id"] == 2:
                assert row["output_result"] == "处理结果2"
                assert row["output_summary"] == "摘要2"

    def test_update_task_results_preflight_rejects_entire_atomic_batch(
        self,
        task_pool,
        temp_db,
    ):
        """不可写记录在事务启动前拒绝，其他记录不得写入。"""
        results = {
            1: {"result": "成功", "summary": "OK"},
            2: {"_error": "API Error", "result": "失败"},  # 有错误标记
        }

        receipt = task_pool.update_task_results("batch-preflight", results)

        assert [item.disposition for item in receipt.items] == [
            CommitDisposition.NOT_ATTEMPTED,
            CommitDisposition.REJECTED,
        ]
        connection = sqlite3.connect(str(temp_db))
        row = connection.execute(
            "SELECT output_result, output_summary FROM tasks WHERE id = 1"
        ).fetchone()
        connection.close()
        assert row == (None, None)

    def test_update_task_results_rolls_back_entire_batch(self, task_pool, temp_db):
        receipt = task_pool.update_task_results(
            "batch-rollback",
            {
                1: {"result": "must rollback", "summary": "rollback"},
                999: {"result": "missing", "summary": "missing"},
            },
        )

        assert [item.disposition for item in receipt.items] == [
            CommitDisposition.NOT_ATTEMPTED,
            CommitDisposition.REJECTED,
        ]
        assert receipt.items[1].code == "record_not_found"

        conn = sqlite3.connect(str(temp_db))
        row = conn.execute(
            "SELECT output_result, output_summary FROM tasks WHERE id = 1"
        ).fetchone()
        conn.close()
        assert row == (None, None)

    def test_same_value_update_is_committed(self, task_pool, temp_db):
        first = task_pool.update_task_results(
            "batch-first",
            {1: {"result": "same", "summary": "same-summary"}},
        )
        second = task_pool.update_task_results(
            "batch-same",
            {1: {"result": "same", "summary": "same-summary"}},
        )

        assert first.committed_ids == (1,)
        assert second.committed_ids == (1,)
        connection = sqlite3.connect(str(temp_db))
        row = connection.execute(
            "SELECT output_result, output_summary FROM tasks WHERE id = 1"
        ).fetchone()
        connection.close()
        assert row == ("same", "same-summary")

    def test_reconciliation_reads_all_expected_fields(self, task_pool):
        task_pool.update_task_results(
            "batch-write",
            {1: {"result": "done", "summary": "summary"}},
        )

        receipt = task_pool.reconcile_task_results(
            "batch-readback",
            {
                1: {"result": "done", "summary": "summary"},
                2: {"result": "different", "summary": "expected"},
                999: {"result": "missing"},
            },
        )

        assert [item.disposition for item in receipt.items] == [
            CommitDisposition.COMMITTED,
            CommitDisposition.REJECTED,
            CommitDisposition.REJECTED,
        ]
        assert receipt.items[1].code == "readback_mismatch"
        assert receipt.items[2].code == "record_not_found"

    def test_reconciliation_respects_column_affinity_and_exact_text(self, tmp_path):
        path = tmp_path / "affinity.db"
        connection = sqlite3.connect(path)
        connection.executescript(
            """
            CREATE TABLE tasks (
                id INTEGER PRIMARY KEY, input TEXT, label TEXT COLLATE NOCASE,
                score INTEGER, estimate REAL, raw BLOB
            );
            INSERT INTO tasks (id, input) VALUES (1, 'a'), (2, 'b'), (3, 'c');
            """
        )
        connection.close()
        columns = {key: key for key in ("label", "score", "estimate", "raw")}
        pool = SQLiteTaskPool(path, "tasks", ["input"], columns)
        try:
            large = 2**53 + 1
            values = {
                1: {"label": 1.25, "score": "0042", "estimate": large, "raw": None},
                2: {"label": "ABC", "estimate": str(large), "raw": "42"},
                3: {"label": "0042", "score": large, "raw": float(large)},
            }
            assert pool.update_task_results("write", values).succeeded
            assert pool.reconcile_task_results("verify", values).succeeded
            for key, change in (
                (1, {"raw": ""}),
                (2, {"label": "abc"}),
                (2, {"raw": 42}),
                (3, {"label": 42}),
                (3, {"score": large - 1}),
                (3, {"raw": large}),
            ):
                changed = {key: {**values[key], **change}}
                receipt = pool.reconcile_task_results("changed", changed)
                assert receipt.items[0].code == "readback_mismatch"
        finally:
            pool.close()

    @pytest.mark.parametrize("unsupported", [[], {}, 2**80])
    def test_reconciliation_isolates_unbindable_output(self, task_pool, unsupported):
        receipt = task_pool.reconcile_task_results(
            "mixed", {1: {"result": unsupported}, 3: {"result": "已处理"}}
        )
        assert receipt.items[0].code == "readback_mismatch"
        assert receipt.committed_ids == (3,)

    def test_reload_task_data(self, task_pool):
        """测试重载任务数据"""
        data = task_pool.reload_task_data(1)

        assert data is not None
        assert data["input_text"] == "输入文本1"
        assert data["context"] == "上下文1"

    def test_reload_task_data_not_found(self, task_pool):
        """测试重载不存在的记录"""
        data = task_pool.reload_task_data(999)
        assert data is None

    def test_sample_unprocessed_rows(self, task_pool):
        """测试采样未处理行"""
        samples = task_pool.sample_unprocessed_rows(10)

        assert len(samples) == 2
        assert "input_text" in samples[0]

    def test_sample_processed_rows(self, task_pool):
        """测试采样已处理行"""
        samples = task_pool.sample_processed_rows(10)

        assert len(samples) == 1
        assert "output_result" in samples[0]

    def test_fetch_all_rows(self, task_pool):
        """测试获取所有行"""
        rows = task_pool.fetch_all_rows(["input_text"])

        assert len(rows) == 5  # 所有行

    def test_fetch_all_processed_rows(self, task_pool):
        """测试获取所有已处理行"""
        rows = task_pool.fetch_all_processed_rows(["output_result"])

        assert len(rows) == 1
        assert rows[0]["output_result"] == "已处理"


class TestSQLiteTaskPoolWithRequireAny:
    """测试 require_all_input_fields=False 的情况"""

    @pytest.fixture
    def temp_db(self, tmp_path):
        """创建临时数据库"""
        db_path = tmp_path / "test_any.db"
        conn = sqlite3.connect(str(db_path))
        cursor = conn.cursor()

        cursor.execute(
            """
            CREATE TABLE tasks (
                id INTEGER PRIMARY KEY,
                input_text TEXT,
                context TEXT,
                output_result TEXT
            )
        """
        )

        test_data = [
            (1, "有文本", "", None),  # 只有 input_text
            (2, "", "有上下文", None),  # 只有 context
            (3, "", "", None),  # 都为空
        ]
        cursor.executemany("INSERT INTO tasks VALUES (?, ?, ?, ?)", test_data)
        conn.commit()
        conn.close()

        yield db_path

        # 清理，避免 Windows 下文件锁导致 tmp_path 回收失败
        try:
            SQLiteConnectionManager.close_connection()
        finally:
            if db_path.exists():
                for _ in range(5):
                    try:
                        db_path.unlink()
                        break
                    except PermissionError:
                        SQLiteConnectionManager.close_connection()
                        time.sleep(0.1)

    def test_require_any_input_field(self, temp_db):
        """测试 require_all_input_fields=False"""
        pool = SQLiteTaskPool(
            db_path=temp_db,
            table_name="tasks",
            columns_to_extract=["input_text", "context"],
            columns_to_write={"result": "output_result"},
            require_all_input_fields=False,  # 任一非空即可
        )

        count = pool.get_total_task_count()
        assert count == 2  # id=1 和 id=2 (至少有一个输入列非空)

        pool.close()


@pytest.mark.asyncio
async def test_sqlite_keyset_scan_preserves_string_ids(tmp_path):
    db_path = tmp_path / "string_ids.db"
    connection = sqlite3.connect(str(db_path))
    connection.execute(
        "CREATE TABLE tasks (id TEXT PRIMARY KEY, input_text TEXT, output_result TEXT)"
    )
    connection.executemany(
        "INSERT INTO tasks VALUES (?, ?, ?)",
        [("a-1", "one", None), ("b-2", "two", None), ("c-3", "three", None)],
    )
    connection.commit()
    connection.close()

    pool = SQLiteTaskPool(
        db_path=db_path,
        table_name="tasks",
        columns_to_extract=["input_text"],
        columns_to_write={"result": "output_result"},
    )
    try:
        assert pool.get_id_boundaries() == ("a-1", "c-3")
        first = await pool.scan(None, 2)
        second = await pool.scan(first.next_cursor, 2)
        assert [record.record_id for record in first.records] == ["a-1", "b-2"]
        assert first.next_cursor == {"last_id": "b-2"}
        assert [record.record_id for record in second.records] == ["c-3"]
        assert second.next_cursor is None
    finally:
        pool.close()
