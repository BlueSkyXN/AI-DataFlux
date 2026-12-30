"""
SQLite 数据源任务池实现模块

本模块提供 SQLite 数据库的任务池实现，适用于本地开发测试和中小规模数据处理。
SQLite 是 Python 标准库自带的嵌入式数据库，无需额外安装依赖。

类清单:
    SQLiteConnectionManager:
        SQLite 连接管理器（线程级单例），每个线程独立的连接实例。
        类方法:
            - set_db_path(db_path) -> None
                设置全局数据库路径（首次使用前调用）
            - get_connection(db_path=None) -> sqlite3.Connection
                获取当前线程的连接（不存在则创建并配置 WAL 模式）
            - close_connection() -> None
                关闭当前线程的连接（含 WAL checkpoint）

    SQLiteTaskPool(BaseTaskPool):
        SQLite 数据源任务池，轻量级实现适合本地开发和中小规模数据。

        公开方法（BaseTaskPool 接口实现）:
            - __init__(db_path, table_name, columns_to_extract, columns_to_write,
                       require_all_input_fields)
                初始化：验证文件 → 校验标识符 → 验证表存在
            - get_total_task_count() -> int
                COUNT(*) 统计未处理任务数
            - get_processed_task_count() -> int
                COUNT(*) 统计已处理任务数
            - get_id_boundaries() -> tuple[int, int]
                查询 MIN(id)/MAX(id) 获取 ID 边界
            - initialize_shard(shard_id, min_id, max_id) -> int
                SELECT 指定 ID 范围的未处理记录到内存队列
            - get_task_batch(batch_size) -> list[tuple]
                从内存队列弹出一批任务
            - update_task_results(results) -> None
                显式事务（BEGIN/COMMIT/ROLLBACK）批量写回结果
            - reload_task_data(record_id) -> dict | None
                SELECT 重新加载指定记录的输入数据
            - close() -> None
                等待本任务数据库操作结束并关闭任务独占连接

        Token 估算方法:
            - sample_unprocessed_rows(sample_size) -> list[dict]
            - sample_processed_rows(sample_size) -> list[dict]
            - fetch_all_rows(columns) -> list[dict]
            - fetch_all_processed_rows(columns) -> list[dict]

        内部方法:
            - _validate_table() -> None
                查询 sqlite_master 验证目标表存在
            - _validate_identifier(identifier, field_name) -> str  [静态]
                校验 SQL 标识符安全性（仅字母/数字/下划线）
            - _validate_identifiers(identifiers, field_name) -> list[str]
                批量校验 SQL 标识符
            - _build_unprocessed_condition() -> str
                构建未处理任务的 WHERE 条件（方括号标识符）
            - _build_processed_condition() -> str
                构建已处理任务的 WHERE 条件

        关键属性:
            - db_path (Path): SQLite 数据库文件路径
            - table_name (str): 目标数据表名
            - select_columns (list[str]): 查询列（id + 输入列）
            - write_colnames (list[str]): 写入列名列表

    模块级常量:
        - IDENTIFIER_PATTERN (re.Pattern): SQL 标识符合法性正则

    模块依赖:
        - base.BaseTaskPool: 抽象基类
        - sqlite3: Python 标准库 SQLite 接口

核心特性:
    - 零配置: Python 标准库自带，即装即用
    - 任务级连接: 每个任务独占连接，通过锁串行化跨线程访问
    - WAL 模式: 提升并发读取性能
    - 轻量级: 单文件数据库，便于部署和备份
    - 事务支持: 手动事务管理，批量更新原子性

架构设计:
    ┌─────────────────────────────────────────────────────────┐
    │                    SQLiteTaskPool                        │
    │  ┌─────────────┐   ┌──────────────────────────────────┐ │
    │  │ 任务队列    │   │ SQLiteConnectionManager          │ │
    │  │ tasks[]     │   │ (线程级连接管理)                 │ │
    │  └─────────────┘   └──────────────────────────────────┘ │
    │         │                        │                       │
    │         ▼                        ▼                       │
    │  ┌─────────────┐   ┌──────────────────────────────────┐ │
    │  │ 分片状态    │   │ SQLite Database File             │ │
    │  │ shard_id    │   │ {db_path}                        │ │
    │  │ min_id      │   │ Table: {table_name}              │ │
    │  │ max_id      │   │ 必需列: id (主键)                │ │
    │  └─────────────┘   └──────────────────────────────────┘ │
    └─────────────────────────────────────────────────────────┘

SQLite 限制:
    - 单写多读: 同一时刻只能有一个写操作
    - 并发限制: 高并发写入性能较差
    - 文件锁定: 数据库文件会被锁定
    - 数据量限制: 建议 < 10万行（大数据用 PostgreSQL）

WAL 模式优化:
    - journal_mode=WAL: 写前日志，提升并发读
    - synchronous=NORMAL: 平衡性能与安全
    - cache_size=-64000: 64MB 缓存

使用示例:
    from src.data.sqlite import SQLiteTaskPool

    pool = SQLiteTaskPool(
        db_path="data/tasks.db",
        table_name="tasks",
        columns_to_extract=["title", "content"],
        columns_to_write={"result": "ai_result"},
    )

    # 初始化分片
    count = pool.initialize_shard(0, 1, 1000)

    # 获取任务批次
    batch = pool.get_task_batch(100)

    # 处理后更新结果
    results = {1: {"result": "分析结果"}}
    pool.update_task_results(results)

    # 关闭连接
    pool.close()

表结构要求:
    - 必须有 id 列作为主键（INTEGER PRIMARY KEY）
    - 输入列和输出列类型通常为 TEXT

适用场景:
    ✓ 本地开发和测试
    ✓ 小规模数据处理（< 10万行）
    ✓ 单用户应用
    ✓ 嵌入式场景
    ✗ 高并发写入
    ✗ 大规模数据
    ✗ 多用户并发

注意事项:
    1. 任务池的连接允许跨线程使用，但数据库操作必须持有任务级锁
    2. 独立使用 SQLiteConnectionManager 时仍使用线程本地缓存
    3. 事务需要手动 BEGIN/COMMIT/ROLLBACK
    4. 数据库文件需要写权限
"""

import asyncio
from contextlib import closing, suppress
from functools import wraps
import logging
import re
import sqlite3
import threading
from pathlib import Path
from typing import Any, Callable, Concatenate, ParamSpec, TypeVar

from .base import BaseTaskPool
from .contracts import (
    AdapterCapabilities,
    CommitDisposition,
    TaskBatch,
    TaskRecord,
    WritebackItem,
    WritebackReceipt,
)

IDENTIFIER_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class _RollbackError(sqlite3.OperationalError):
    """无法确认任务连接上的事务已回滚。"""


def _rollback_transaction(conn: sqlite3.Connection) -> None:
    try:
        with closing(conn.cursor()) as cursor:
            cursor.execute("ROLLBACK")
        if not conn.in_transaction:
            return
    except Exception as error:
        raise _RollbackError(str(error)) from error
    raise _RollbackError("SQLite 回滚后事务仍未结束")


def _has_real_affinity(declared_type: str) -> bool:
    # SQLite 按子串和优先级确定列类型，例如 FLOATING POINT 先匹配 INT。
    name = declared_type.upper()
    if any(part in name for part in ("INT", "CHAR", "CLOB", "TEXT", "BLOB")):
        return False
    return any(part in name for part in ("REAL", "FLOA", "DOUB"))


def _readback_checks(
    expected: dict[str, Any], real_columns: set[str]
) -> tuple[str, tuple[Any, ...]]:
    """由 SQLite 按目标列的类型转换规则逐项比较，返回查询表达式和绑定参数。"""
    checks = []
    for column, value in expected.items():
        if isinstance(value, (dict, list)) or (
            isinstance(value, int) and not -(2**63) <= value < 2**63
        ):
            # sqlite3 无法绑定这些 JSON 值。只检查行是否存在，保留原有不匹配回执。
            return "0", ()
        parameter = "?"
        if column.lower() in real_columns and (
            isinstance(value, int)
            or (
                isinstance(value, str)
                and re.fullmatch(r"\s*[+-]?[0-9]+\s*", value, re.ASCII)
            )
        ):
            # REAL 写入时会把大整数转为双精度，比较时却可能保留精确整数。
            # 仅对整数做转换，避免把普通文本强制转成 0。
            parameter = "CAST(? AS REAL)"
        # IS 支持 NULL，BINARY 保留大小写和尾空格。
        checks.append(f"[{column}] COLLATE BINARY IS {parameter}")
    return ", ".join(checks), tuple(expected.values())


class SQLiteConnectionManager:
    """
    SQLite 连接管理器（线程与规范化数据库路径双重隔离）

    SQLite 连接不能在线程间共享，因此每个线程需要独立的连接。
    使用 threading.local() 中的路径字典缓存连接，切换数据库不关闭其他库连接。

    WAL 模式:
        Write-Ahead Logging 模式允许并发读取，提升性能:
        - 读操作不阻塞写操作
        - 多个读操作可以并发执行
        - 写操作仍然是串行的

    Attributes:
        _thread_local: 线程本地存储，保存按路径区分的连接
        _db_path: 仅供直接调用管理器使用的默认路径；任务池不读写这个默认值
        _lock: 设置路径时的线程锁

    使用模式:
        # 设置全局数据库路径（可选）
        SQLiteConnectionManager.set_db_path("data/tasks.db")

        # 获取当前线程的连接
        conn = SQLiteConnectionManager.get_connection()

        # 关闭当前线程的连接
        SQLiteConnectionManager.close_connection()
    """

    _thread_local = threading.local()
    _db_path: str | None = None
    _lock = threading.Lock()

    @classmethod
    def set_db_path(cls, db_path: str) -> None:
        """
        设置数据库路径（全局配置）

        在首次使用前设置，后续所有线程共享此路径。

        Args:
            db_path: 数据库文件的路径
        """
        with cls._lock:
            cls._db_path = db_path

    @classmethod
    def get_connection(cls, db_path: str | None = None) -> sqlite3.Connection:
        """
        获取当前线程的数据库连接

        如果当前线程没有连接，会创建新连接并配置 WAL 模式。
        连接存储在 threading.local() 中，每个线程独立。

        Args:
            db_path: 数据库文件路径
                - 如果提供，使用此路径
                - 如果未提供，使用 set_db_path() 设置的路径

        Returns:
            sqlite3.Connection: 当前线程的数据库连接

        Raises:
            ValueError: 数据库路径未设置

        连接配置:
            - check_same_thread=False: 允许跨线程（需谨慎使用）
            - timeout=30.0: 锁等待超时 30 秒
            - isolation_level=None: 自动提交模式
            - row_factory=sqlite3.Row: 支持通过列名访问
        """
        # 确定使用的路径
        path_to_use = db_path or cls._db_path
        if not path_to_use:
            raise ValueError(
                "数据库路径未设置，请先调用 set_db_path() 或传入 db_path 参数"
            )

        path_to_use = str(Path(path_to_use).resolve())
        if not hasattr(cls._thread_local, "connections"):
            cls._thread_local.connections = {}
        connections = cls._thread_local.connections
        if path_to_use not in connections:
            logging.debug(f"为线程 {threading.current_thread().name} 创建 SQLite 连接")
            connections[path_to_use] = cls._open_connection(path_to_use)

        return connections[path_to_use]

    @staticmethod
    def _open_connection(path: str) -> sqlite3.Connection:
        """创建连接；调用方负责串行访问和释放，初始化失败不遗留句柄。"""
        conn = sqlite3.connect(
            path,
            check_same_thread=False,
            timeout=30.0,
            isolation_level=None,
        )
        try:
            conn.row_factory = sqlite3.Row  # 字典式访问
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA cache_size=-64000")  # 64MB 缓存
        except BaseException:
            conn.close()
            raise
        return conn

    @classmethod
    def close_connection(cls, db_path: str | None = None) -> None:
        """
        关闭当前线程的连接

        在线程结束前调用，释放数据库资源。
        关闭后可以重新获取连接（会创建新连接）。
        """
        connections = getattr(cls._thread_local, "connections", {})
        paths = (
            [str(Path(db_path).resolve())] if db_path is not None else list(connections)
        )
        for path in paths:
            connection = connections.pop(path, None)
            if connection is None:
                continue
            try:
                # WAL 模式下先做 checkpoint，减少 Windows 下文件锁残留概率
                try:
                    connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                except Exception:
                    pass
                connection.close()
                logging.debug(
                    f"线程 {threading.current_thread().name} 的 SQLite 连接已关闭"
                )
            except Exception as e:
                logging.warning(f"关闭 SQLite 连接时出错: {e}")


_P = ParamSpec("_P")
_T = TypeVar("_T")


def _sqlite_operation(
    method: Callable[Concatenate["SQLiteTaskPool", _P], _T],
) -> Callable[Concatenate["SQLiteTaskPool", _P], _T]:
    """数据库操作与关闭共用任务级锁，避免关闭仍在执行的查询或事务。"""

    @wraps(method)
    def execute(self: "SQLiteTaskPool", /, *args: _P.args, **kwargs: _P.kwargs) -> _T:
        with self._connection_lock:
            if self._closed:
                raise RuntimeError("SQLite task pool is closed")
            return method(self, *args, **kwargs)

    return execute


class SQLiteTaskPool(BaseTaskPool):
    """
    SQLite 数据源任务池

    从 SQLite 数据库表读取未处理的任务数据，AI 处理后将结果写回。
    轻量级实现，适合本地开发和中小规模数据处理。

    与 MySQL/PostgreSQL 版本的差异:
        1. 每个任务池独占连接，数据库操作与关闭串行执行
        2. 手动事务: 需要显式 BEGIN/COMMIT
        3. 标识符引用: 使用方括号 [column]
        4. 类型系统: 动态类型，无需严格匹配

    Attributes:
        db_path (Path): SQLite 数据库文件路径
        table_name (str): 目标数据表名
        select_columns (list[str]): 查询列（id + 输入列）
        write_colnames (list[str]): 写入列名列表

    SQL 安全:
        - 表名和列名使用方括号转义
        - 值使用参数化查询（? 占位符）
    """

    def __init__(
        self,
        db_path: str | Path,
        table_name: str,
        columns_to_extract: list[str],
        columns_to_write: dict[str, str],
        require_all_input_fields: bool = True,
    ):
        """
        初始化 SQLite 任务池

        创建流程:
            1. 验证数据库文件存在
            2. 初始化基类
            3. 配置查询和写入列
            4. 将实例路径规范化；所有操作显式使用该路径
            5. 验证目标表存在
            6. 初始化分片状态

        Args:
            db_path: SQLite 数据库文件路径
                - 必须是已存在的文件
                - 需要读写权限
            table_name: 目标数据表名
            columns_to_extract: 需要提取的输入列名列表
            columns_to_write: AI 输出字段映射 {别名: 实际列名}
            require_all_input_fields: 是否要求所有输入字段都非空

        Raises:
            FileNotFoundError: 数据库文件不存在
            ValueError: 目标表不存在
            sqlite3.Error: 数据库连接失败
        """
        super().__init__(columns_to_extract, columns_to_write, require_all_input_fields)
        self._connection_lock = threading.RLock()
        self._connection: sqlite3.Connection | None = None
        self._closed = False

        self.db_path = Path(db_path).resolve()
        if not self.db_path.exists():
            raise FileNotFoundError(f"SQLite 数据库文件不存在: {self.db_path}")

        self.table_name = self._validate_identifier(table_name, "table_name")
        self.columns_to_extract = self._validate_identifiers(
            self.columns_to_extract,
            "columns_to_extract",
        )
        self.write_aliases = list(self.columns_to_write.keys())
        self.write_colnames = self._validate_identifiers(
            list(self.columns_to_write.values()),
            "columns_to_write",
        )
        self.select_columns = list(set(["id"] + self.columns_to_extract))

        # 验证数据库和表
        try:
            self._validate_table()
        except BaseException:
            self.close()
            raise

        # 分片状态
        self.current_shard_id = -1
        self.current_min_id = 0
        self.current_max_id = 0

        logging.info(
            f"SQLiteTaskPool 初始化完成，数据库: {self.db_path}, 表: {self.table_name}"
        )

    def _get_connection(self) -> sqlite3.Connection:
        """在任务级锁内取得本实例的连接，不使用线程本地的公共缓存。"""
        if self._connection is None:
            self._connection = SQLiteConnectionManager._open_connection(
                str(self.db_path)
            )
        return self._connection

    def _data_connection(self) -> sqlite3.Connection:
        """新一轮业务读写前先退出上一批残留的事务，避免读取未提交的触发器修改。"""
        conn = self._get_connection()
        if conn.in_transaction:
            _rollback_transaction(conn)
        return conn

    @_sqlite_operation
    def _validate_table(self) -> None:
        """
        验证目标表是否存在

        查询 sqlite_master 系统表检查表是否存在。

        Raises:
            ValueError: 表不存在
        """
        conn = self._data_connection()
        cursor = conn.cursor()
        try:
            cursor.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name=?",
                (self.table_name,),
            )
            if cursor.fetchone() is None:
                raise ValueError(f"表 '{self.table_name}' 在数据库中不存在")
        finally:
            cursor.close()

    @staticmethod
    def _validate_identifier(identifier: str, field_name: str) -> str:
        """校验 SQL 标识符，仅允许字母/数字/下划线"""
        if not IDENTIFIER_PATTERN.fullmatch(identifier):
            raise ValueError(
                f"{field_name} 包含非法标识符: {identifier!r}，仅允许字母/数字/下划线，且不能以数字开头"
            )
        return identifier

    def _validate_identifiers(
        self, identifiers: list[str], field_name: str
    ) -> list[str]:
        """批量校验 SQL 标识符"""
        return [self._validate_identifier(col, field_name) for col in identifiers]

    # ==================== 核心接口实现 ====================

    @_sqlite_operation
    def get_total_task_count(self) -> int:
        """
        获取未处理任务总数

        Returns:
            int: 未处理任务数量；查询失败时抛出异常
        """
        conn = self._data_connection()
        cursor = conn.cursor()
        try:
            where_clause = self._build_unprocessed_condition()
            sql = f"SELECT COUNT(*) as count FROM [{self.table_name}] WHERE {where_clause}"

            cursor.execute(sql)
            result = cursor.fetchone()
            count = result["count"] if result else 0

            logging.info(f"SQLite 中未处理的任务总数: {count}")
            return count
        finally:
            cursor.close()

    @_sqlite_operation
    def get_processed_task_count(self) -> int:
        """
        获取已处理任务总数

        统计所有输出列都非空的记录数。

        Returns:
            int: 已处理任务数量；查询失败时抛出异常
        """
        conn = self._data_connection()
        cursor = conn.cursor()
        try:
            where_clause = self._build_processed_condition()
            sql = f"SELECT COUNT(*) as count FROM [{self.table_name}] WHERE {where_clause}"

            cursor.execute(sql)
            result = cursor.fetchone()
            count = result["count"] if result else 0

            logging.info(f"SQLite 中已处理的任务总数: {count}")
            return count
        finally:
            cursor.close()

    @_sqlite_operation
    def get_id_boundaries(self) -> tuple[Any, Any]:
        """
        获取表中 ID 的边界值

        Returns:
            tuple[int, int]: (最小ID, 最大ID)
            表为空或查询失败返回 (0, 0)
        """
        try:
            conn = self._data_connection()
            cursor = conn.cursor()

            sql = (
                f"SELECT MIN(id) as min_id, MAX(id) as max_id FROM [{self.table_name}]"
            )
            cursor.execute(sql)
            result = cursor.fetchone()
            cursor.close()

            if result and result["min_id"] is not None and result["max_id"] is not None:
                min_id = result["min_id"]
                max_id = result["max_id"]
                logging.info(f"SQLite ID 范围: {min_id} - {max_id}")
                return (min_id, max_id)
            else:
                logging.warning("无法获取 SQLite 表的 ID 范围，返回 (0, 0)")
                return (0, 0)

        except Exception as e:
            logging.error(f"获取 ID 边界时出错: {e}")
            return (0, 0)

    @_sqlite_operation
    def initialize_shard(self, shard_id: int, min_id: Any, max_id: Any) -> int:
        """
        初始化分片，从数据库加载指定 ID 范围的未处理任务

        Args:
            shard_id: 分片标识符（用于日志）
            min_id: ID 范围起始（包含）
            max_id: ID 范围结束（包含）

        Returns:
            int: 实际加载的任务数量
        """
        shard_tasks: list[tuple[Any, dict[str, Any]]] = []

        try:
            conn = self._data_connection()
            cursor = conn.cursor()

            # 构建查询
            columns_str = ", ".join(f"[{col}]" for col in self.select_columns)
            where_clause = self._build_unprocessed_condition()

            sql = f"""
                SELECT {columns_str}
                FROM [{self.table_name}]
                WHERE id BETWEEN ? AND ? AND {where_clause}
                ORDER BY id ASC
            """

            cursor.execute(sql, (min_id, max_id))
            rows = cursor.fetchall()
            cursor.close()

            for row in rows:
                record_id = row["id"]
                record_dict = {col: row[col] for col in self.columns_to_extract}
                shard_tasks.append((record_id, record_dict))

        except Exception as e:
            logging.error(
                f"加载分片 {shard_id} (ID: {min_id}-{max_id}) 失败: {e}",
                exc_info=True,
            )
            shard_tasks = []

        # 更新任务队列
        with self.lock:
            self.tasks = shard_tasks

        # 更新分片状态
        self.current_shard_id = shard_id
        self.current_min_id = min_id
        self.current_max_id = max_id

        loaded_count = len(shard_tasks)
        logging.info(
            f"分片 {shard_id} (ID: {min_id}-{max_id}) 加载完成，任务数: {loaded_count}"
        )
        return loaded_count

    def get_task_batch(self, batch_size: int) -> list[tuple[Any, dict[str, Any]]]:
        """
        从内存任务队列获取一批任务

        Args:
            batch_size: 请求的任务数量

        Returns:
            list[tuple[Any, dict[str, Any]]]: 任务列表
        """
        with self.lock:
            batch = self.tasks[:batch_size]
            self.tasks = self.tasks[batch_size:]
            return batch

    @property
    def capabilities(self) -> AdapterCapabilities:
        return AdapterCapabilities(
            atomic_batch=True,
            idempotent_write=True,
            resumable=True,
            full_scan=True,
        )

    async def scan(self, cursor: Any | None, limit: int) -> TaskBatch:
        """Read a stable SQLite keyset page with an opaque JSON cursor."""

        if limit <= 0:
            raise ValueError("limit must be greater than 0")
        if cursor is not None and (
            not isinstance(cursor, dict) or set(cursor) != {"last_id"}
        ):
            raise ValueError("invalid SQLite cursor")

        return await asyncio.to_thread(self._scan_page, cursor, limit)

    @_sqlite_operation
    def _scan_page(self, cursor: Any | None, limit: int) -> TaskBatch:
        connection = self._data_connection()
        db_cursor = connection.cursor()
        try:
            columns = ", ".join(f"[{col}]" for col in self.select_columns)
            where = self._build_unprocessed_condition()
            params: list[Any] = []
            keyset = ""
            if cursor is not None:
                keyset = "id > ? AND "
                params.append(cursor["last_id"])
            params.append(limit)
            db_cursor.execute(
                f"SELECT {columns} FROM [{self.table_name}] "
                f"WHERE {keyset}{where} ORDER BY id ASC LIMIT ?",
                tuple(params),
            )
            rows = db_cursor.fetchall()
        finally:
            db_cursor.close()
        records = tuple(
            TaskRecord(
                record_id=row["id"],
                data={col: row[col] for col in self.columns_to_extract},
            )
            for row in rows
        )
        next_cursor = (
            {"last_id": records[-1].record_id} if len(records) == limit else None
        )
        return TaskBatch(records=records, next_cursor=next_cursor)

    @_sqlite_operation
    def update_task_results(
        self,
        batch_id: str,
        results: dict[Any, dict[str, Any]],
    ) -> WritebackReceipt:
        """Write one atomic transaction and return only provable outcomes."""

        if not results:
            return WritebackReceipt.committed(batch_id, (), atomic=True)

        updates: dict[Any, dict[str, Any]] = {}
        invalid: dict[Any, WritebackItem] = {}
        for record_id, row_result in results.items():
            if "_error" in row_result:
                invalid[record_id] = WritebackItem(
                    record_id,
                    CommitDisposition.REJECTED,
                    "invalid_result",
                    "结果包含 _error",
                    False,
                )
                continue
            values = {
                col_name: row_result[alias]
                for alias, col_name in self.columns_to_write.items()
                if alias in row_result
            }
            if values:
                updates[record_id] = values
            else:
                invalid[record_id] = WritebackItem(
                    record_id,
                    CommitDisposition.REJECTED,
                    "no_writable_fields",
                    "结果不包含任何 columns_to_write alias",
                    False,
                )
        if invalid:
            return WritebackReceipt(
                batch_id=batch_id,
                submitted_ids=tuple(results),
                items=tuple(
                    invalid.get(record_id)
                    or WritebackItem(
                        record_id,
                        CommitDisposition.NOT_ATTEMPTED,
                        "batch_preflight_failed",
                        "同一原子批次包含不可写记录",
                        True,
                    )
                    for record_id in results
                ),
                atomic=True,
            )

        def rollback_failed(error: _RollbackError) -> WritebackReceipt:
            return WritebackReceipt.indeterminate(
                batch_id,
                results,
                code="rollback_failed",
                message=str(error),
                atomic=True,
            )

        try:
            conn = self._data_connection()
        except _RollbackError as error:
            return rollback_failed(error)
        cursor = conn.cursor()
        statement_failure: WritebackItem | None = None
        try:
            cursor.execute("BEGIN TRANSACTION")
            for record_id, values in updates.items():
                set_parts = [f"[{column}] = ?" for column in values]
                params = list(values.values())
                statement = (
                    f"UPDATE [{self.table_name}] SET {', '.join(set_parts)} "
                    "WHERE id = ?"
                )
                params.append(record_id)
                try:
                    cursor.execute(statement, tuple(params))
                except Exception as exc:
                    statement_failure = WritebackItem(
                        record_id,
                        CommitDisposition.REJECTED,
                        "statement_failed",
                        str(exc),
                        True,
                    )
                    break
                if cursor.rowcount != 1:
                    statement_failure = WritebackItem(
                        record_id,
                        CommitDisposition.REJECTED,
                        "record_not_found",
                        f"记录更新行数异常: {cursor.rowcount}",
                        False,
                    )
                    break

            if statement_failure is not None:
                try:
                    _rollback_transaction(conn)
                except _RollbackError as error:
                    return rollback_failed(error)
                return WritebackReceipt(
                    batch_id=batch_id,
                    submitted_ids=tuple(results),
                    items=tuple(
                        (
                            statement_failure
                            if record_id == statement_failure.record_id
                            else WritebackItem(
                                record_id,
                                CommitDisposition.NOT_ATTEMPTED,
                                "batch_rolled_back",
                                "原子事务因其他记录失败而回滚",
                                True,
                            )
                        )
                        for record_id in results
                    ),
                    atomic=True,
                )

            try:
                cursor.execute("COMMIT")
                if conn.in_transaction:
                    raise sqlite3.OperationalError("SQLite 提交后事务仍未结束")
            except Exception as commit_error:
                if conn.in_transaction:
                    # 即使回滚失败，提交结果也仍然未知，交给回执核对处理。
                    with suppress(_RollbackError):
                        _rollback_transaction(conn)
                return WritebackReceipt.indeterminate(
                    batch_id,
                    results,
                    code="commit_outcome_unknown",
                    message=str(commit_error),
                    atomic=True,
                )
        finally:
            cursor.close()

        return WritebackReceipt.committed(batch_id, results, atomic=True)

    @_sqlite_operation
    def reconcile_task_results(
        self,
        batch_id: str,
        results: dict[Any, dict[str, Any]],
    ) -> WritebackReceipt:
        """Read back every expected output field from the SQLite file."""

        if not results:
            return WritebackReceipt.committed(batch_id, (), atomic=True)
        # 核对当前批次不主动回滚，事务未结束时仍返回 INDETERMINATE。
        conn = self._get_connection()
        if conn.in_transaction:
            # 回滚失败后，原连接仍能读到未提交的更新，整批结果都无法据此确认。
            return WritebackReceipt.indeterminate(
                batch_id,
                results,
                code="reconciliation_failed",
                message="SQLite 事务尚未结束，无法确认写回结果",
                atomic=True,
            )
        cursor = conn.cursor()
        items: list[WritebackItem] = []
        try:
            real_columns = {
                column["name"].lower()
                for column in cursor.execute(f"PRAGMA table_info([{self.table_name}])")
                if _has_real_affinity(column["type"])
            }
            for record_id, row_result in results.items():
                expected = {
                    col_name: row_result[alias]
                    for alias, col_name in self.columns_to_write.items()
                    if alias in row_result
                }
                if not expected:
                    items.append(
                        WritebackItem(
                            record_id,
                            CommitDisposition.REJECTED,
                            "no_writable_fields",
                            "结果不包含任何 columns_to_write alias",
                            False,
                        )
                    )
                    continue
                checks, params = _readback_checks(expected, real_columns)
                cursor.execute(
                    f"SELECT {checks} FROM [{self.table_name}] WHERE id = ?",
                    (*params, record_id),
                )
                row = cursor.fetchone()
                if row is None:
                    items.append(
                        WritebackItem(
                            record_id,
                            CommitDisposition.REJECTED,
                            "record_not_found",
                            "记录不存在",
                            False,
                        )
                    )
                elif all(row):
                    items.append(WritebackItem(record_id, CommitDisposition.COMMITTED))
                else:
                    items.append(
                        WritebackItem(
                            record_id,
                            CommitDisposition.REJECTED,
                            "readback_mismatch",
                            "磁盘值与 PreparedResult 不一致",
                            True,
                        )
                    )
        except Exception as exc:
            return WritebackReceipt.indeterminate(
                batch_id,
                results,
                code="reconciliation_failed",
                message=str(exc),
                atomic=True,
            )
        finally:
            cursor.close()
        return WritebackReceipt(
            batch_id=batch_id,
            submitted_ids=tuple(results),
            items=tuple(items),
            atomic=True,
        )

    @_sqlite_operation
    def reload_task_data(self, record_id: Any) -> dict[str, Any] | None:
        """
        重新加载任务的原始输入数据

        Args:
            record_id: 记录的主键 ID

        Returns:
            dict[str, Any] | None: 输入数据字典，记录不存在返回 None
        """
        conn = self._data_connection()
        cursor = conn.cursor()
        try:
            cols_str = ", ".join(f"[{c}]" for c in self.columns_to_extract)
            sql = f"SELECT {cols_str} FROM [{self.table_name}] WHERE id = ?"

            cursor.execute(sql, (record_id,))
            row = cursor.fetchone()

            if row:
                return {col: row[col] for col in self.columns_to_extract}
            else:
                logging.warning(f"记录 {record_id} 在 SQLite 中未找到")
                return None

        except Exception as e:
            logging.error(f"重载记录 {record_id} 数据失败: {e}")
            raise
        finally:
            cursor.close()

    def close(self) -> None:
        """等待本任务的数据库操作结束后释放连接，不触及其他任务或线程缓存。"""
        with self._connection_lock:
            if self._closed:
                return
            self._closed = True
            if self._connection is not None:
                try:
                    self._connection.close()
                finally:
                    self._connection = None

    # ==================== 内部方法 ====================

    def _build_unprocessed_condition(self) -> str:
        """
        构建未处理任务的 WHERE 条件

        SQLite 使用方括号 [] 引用标识符（也支持双引号）。

        Returns:
            str: WHERE 条件字符串

        示例输出:
            "(([col1] IS NOT NULL AND [col1] <> '')) AND (([out1] IS NULL OR [out1] = ''))"
        """
        # 输入条件
        input_conditions = []
        for col in self.columns_to_extract:
            input_conditions.append(f"([{col}] IS NOT NULL AND [{col}] <> '')")

        if self.require_all_input_fields:
            input_clause = " AND ".join(input_conditions) if input_conditions else "1=1"
        else:
            input_clause = " OR ".join(input_conditions) if input_conditions else "1=1"

        # 输出条件（任一为空）
        output_conditions = []
        for col in self.write_colnames:
            output_conditions.append(f"([{col}] IS NULL OR [{col}] = '')")

        output_clause = " OR ".join(output_conditions) if output_conditions else "1=0"

        return f"({input_clause}) AND ({output_clause})"

    def _build_processed_condition(self) -> str:
        """
        构建已处理任务的 WHERE 条件

        已处理定义: 所有输出列都非空。

        Returns:
            str: WHERE 条件字符串
        """
        output_conditions = []
        for col in self.write_colnames:
            output_conditions.append(f"([{col}] IS NOT NULL AND [{col}] <> '')")

        output_clause = " AND ".join(output_conditions) if output_conditions else "1=1"
        return output_clause

    # ==================== Token 估算采样 ====================

    @_sqlite_operation
    def sample_unprocessed_rows(self, sample_size: int) -> list[dict[str, Any]]:
        """
        采样未处理的行 (用于输入 token 估算)

        Args:
            sample_size: 采样数量

        Returns:
            采样数据列表 [{column: value, ...}, ...]
        """
        try:
            conn = self._data_connection()
            cursor = conn.cursor()

            if not self.columns_to_extract:
                return []

            cols_str = ", ".join(f"[{c}]" for c in self.columns_to_extract)
            where_clause = self._build_unprocessed_condition()

            sql = f"""
                SELECT {cols_str}
                FROM [{self.table_name}]
                WHERE {where_clause}
                LIMIT ?
            """

            cursor.execute(sql, (sample_size,))
            rows = cursor.fetchall()
            cursor.close()

            samples = []
            for row in rows:
                record_dict = {col: row[col] for col in self.columns_to_extract}
                samples.append(record_dict)

            logging.info(f"采样 {len(samples)} 条未处理记录用于输入 token 估算")
            return samples

        except Exception as e:
            logging.error(f"采样未处理行失败: {e}")
            return []

    @_sqlite_operation
    def sample_processed_rows(self, sample_size: int) -> list[dict[str, Any]]:
        """
        采样已处理的行 (用于输出 token 估算)

        Args:
            sample_size: 采样数量

        Returns:
            采样数据列表 [{column: value, ...}, ...]，包含输出列
        """
        try:
            conn = self._data_connection()
            cursor = conn.cursor()

            if not self.write_colnames:
                return []

            cols_str = ", ".join(f"[{c}]" for c in self.write_colnames)
            where_clause = self._build_processed_condition()

            sql = f"""
                SELECT {cols_str}
                FROM [{self.table_name}]
                WHERE {where_clause}
                LIMIT ?
            """

            cursor.execute(sql, (sample_size,))
            rows = cursor.fetchall()
            cursor.close()

            samples = []
            for row in rows:
                record_dict = {col: row[col] for col in self.write_colnames}
                samples.append(record_dict)

            logging.info(f"采样 {len(samples)} 条已处理记录用于输出 token 估算")
            return samples

        except Exception as e:
            logging.error(f"采样已处理行失败: {e}")
            return []

    @_sqlite_operation
    def fetch_all_rows(self, columns: list[str]) -> list[dict[str, Any]]:
        """
        获取所有行 (忽略处理状态)

        Args:
            columns: 需要提取的列名列表

        Returns:
            所有行的数据列表 [{column: value, ...}, ...]
        """
        try:
            conn = self._data_connection()
            cursor = conn.cursor()

            if not columns:
                return []

            safe_columns = self._validate_identifiers(columns, "columns")
            cols_str = ", ".join(f"[{c}]" for c in safe_columns)
            sql = f"SELECT {cols_str} FROM [{self.table_name}]"

            logging.info("正在查询所有记录")
            cursor.execute(sql)
            rows = cursor.fetchall()
            cursor.close()

            results = []
            for row in rows:
                record_dict = {col: row[col] for col in safe_columns}
                results.append(record_dict)

            logging.info(f"已获取 {len(results)} 条记录 (忽略处理状态)")
            return results

        except Exception as e:
            logging.error(f"获取所有行失败: {e}")
            return []

    @_sqlite_operation
    def fetch_all_processed_rows(self, columns: list[str]) -> list[dict[str, Any]]:
        """
        获取所有已处理行 (仅输出已完成的记录)

        Args:
            columns: 需要提取的列名列表

        Returns:
            已处理行的数据列表 [{column: value, ...}, ...]
        """
        try:
            conn = self._data_connection()
            cursor = conn.cursor()

            if not columns:
                return []

            safe_columns = self._validate_identifiers(columns, "columns")
            cols_str = ", ".join(f"[{c}]" for c in safe_columns)
            where_clause = self._build_processed_condition()
            sql = f"SELECT {cols_str} FROM [{self.table_name}] WHERE {where_clause}"

            logging.info("正在查询已处理记录")
            cursor.execute(sql)
            rows = cursor.fetchall()
            cursor.close()

            results = []
            for row in rows:
                record_dict = {col: row[col] for col in safe_columns}
                results.append(record_dict)

            logging.info(f"已获取 {len(results)} 条已处理记录")
            return results

        except Exception as e:
            logging.error(f"获取已处理行失败: {e}")
            return []
