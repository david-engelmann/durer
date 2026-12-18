"""Multi-world SQL verification (PR-054): grade a query on many databases, not one.

A fixed seed database lets a wrong query pass by accident (a missing `WHERE` that happens to
filter nothing, `COUNT` where `SUM` agrees). Each extra world keeps the schema and refills
every table with rows drawn from the column's own values, near misses of them, and the
literals in the reference query, in the style of distilled test suites (Zhong et al., 2020).

A world is used only if the reference query gives one well-defined, informative answer on it:
the answer must not change when rows are stored in another order (that would punish correct
queries for ties), must not be vacuous, and must add information over the worlds before it.
"""

from __future__ import annotations

import hashlib
import random
import re
import sqlite3
from collections import Counter
from collections.abc import Callable
from functools import lru_cache
from itertools import islice, product
from typing import Any

Rows = list[tuple[Any, ...]]
_STRING_RE = re.compile(r"'((?:[^']|'')*)'")
_NUMBER_RE = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?![\w.])")
_ID_RE = re.compile(r"(?:^|_)id$", re.IGNORECASE)
_ATTEMPTS_PER_WORLD = 4
_MIN_ROWS, _MAX_ROWS = 4, 14
_MAX_COLUMN_CHOICES = 1000


def _quote(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _as_rows(answer: Any) -> Rows:
    return list(answer.elements()) if isinstance(answer, Counter) else answer


def _near_misses(values: list[Any], rng: random.Random) -> list[Any]:
    """Return values that sit next to `values`, to separate `>` from `>=` and similar."""
    out: list[Any] = []
    for v in values:
        if isinstance(v, bool) or v is None or isinstance(v, bytes):
            continue
        if isinstance(v, int):
            out += [v - 1, v + 1, v + rng.randint(2, 9)]
        elif isinstance(v, float):
            out += [v - 1.0, v + 1.0, round(v * rng.uniform(0.5, 1.5), 2)]
        elif isinstance(v, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", v):
            year, month = int(v[:4]), int(v[5:7])
            out += [f"{year - 1}{v[4:]}", f"{year + 1}{v[4:]}", f"{year}-{month % 12 + 1:02d}-15"]
        elif isinstance(v, str) and v:
            out.append(f"{v} {rng.choice('ABCDE')}")
    return out


def _column_pools(
    tables: dict[str, tuple[list[str], list[str], Rows]], reference_sql: str, rng: random.Random
) -> dict[tuple[str, str], list[Any]]:
    strings = [s.replace("''", "'") for s in _STRING_RE.findall(reference_sql)]
    numbers = [
        float(n) if "." in n else int(n)
        for n in _NUMBER_RE.findall(_STRING_RE.sub("''", reference_sql))
    ]
    pools: dict[tuple[str, str], list[Any]] = {}
    shared_ids: list[Any] = []
    for table, (columns, types, rows) in tables.items():
        for c, column in enumerate(columns):
            seen = list(dict.fromkeys(r[c] for r in rows if r[c] is not None))
            numeric = (
                all(isinstance(v, (int, float)) for v in seen)
                if seen
                else any(t in types[c].upper() for t in ("INT", "REAL", "NUM", "DEC", "FLO", "DOU"))
            )
            literals: list[Any] = list(numbers if numeric else strings)
            base = seen or literals or ([1, 2, 3] if numeric else ["alpha", "beta"])
            pool = base + _near_misses(base, rng) + literals + _near_misses(literals, rng)
            pools[(table, column)] = pool
            if _ID_RE.search(column):
                shared_ids += base
    # Ids draw from one pool, so joins between refilled tables still match rows.
    for key in pools:
        if _ID_RE.search(key[1]) and shared_ids:
            ids = list(dict.fromkeys(shared_ids))
            # One dangling id, so an inner join and a left join can differ.
            pools[key] = [*ids, *_near_misses(ids[-1:], rng)[1:2]]
    return pools


def _read_tables(conn: sqlite3.Connection) -> dict[str, tuple[list[str], list[str], Rows]]:
    names = [
        r[0]
        for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
        )
    ]
    out = {}
    for name in names:
        info = conn.execute(f"PRAGMA table_info({_quote(name)})").fetchall()
        rows = conn.execute(f"SELECT * FROM {_quote(name)}").fetchall()
        out[name] = ([c[1] for c in info], [str(c[2]) for c in info], rows)
    return out


def _fill(conn: sqlite3.Connection, filled: dict[str, Rows]) -> None:
    for table, rows in filled.items():
        conn.execute(f"DELETE FROM {_quote(table)}")
        if rows:
            marks = ", ".join("?" * len(rows[0]))
            # IGNORE keeps key and CHECK constraints true without re-implementing them.
            conn.executemany(f"INSERT OR IGNORE INTO {_quote(table)} VALUES ({marks})", rows)
    conn.commit()


def _draw_tables(
    tables: dict[str, tuple[list[str], list[str], Rows]],
    pools: dict[tuple[str, str], list[Any]],
    rng: random.Random,
) -> dict[str, Rows]:
    filled: dict[str, Rows] = {}
    for table, (columns, _types, rows) in tables.items():
        n = rng.randint(_MIN_ROWS, _MAX_ROWS)
        drawn: Rows = []
        for _ in range(n):
            # Start from a real row half of the time: keeps plausible value combinations.
            seed_row = rng.choice(rows) if rows and rng.random() < 0.5 else None
            drawn.append(
                tuple(
                    seed_row[c]
                    if seed_row is not None and rng.random() < 0.6
                    else rng.choice(pools[(table, column)])
                    for c, column in enumerate(columns)
                )
            )
        filled[table] = drawn
    return filled


class SQLWorlds:
    """Reference answers for one example on its original database and extra worlds."""

    def __init__(
        self,
        sql_context: str,
        reference_sql: str,
        *,
        k: int,
        run: Callable[[sqlite3.Connection, str], Rows | None],
        normalize: Callable[[Rows], Any],
        is_vacuous: Callable[[Rows], bool],
    ) -> None:
        self._run = run
        self._normalize = normalize
        self.connections: list[sqlite3.Connection] = []
        self.expected: list[Any] = []

        base = self._open(sql_context)
        rows = run(base, reference_sql)
        if rows is None:
            base.close()
            return
        self.connections.append(base)
        self.expected.append(normalize(rows))

        digest = hashlib.sha256(f"{sql_context}\0{reference_sql}".encode()).digest()
        rng = random.Random(int.from_bytes(digest[:8], "big"))
        source = self._open(sql_context)
        tables = _read_tables(source)
        source.close()
        pools = _column_pools(tables, reference_sql, rng)
        for _ in range(k * _ATTEMPTS_PER_WORLD):
            if len(self.connections) > k:
                break
            world = self._try_world(sql_context, reference_sql, tables, pools, rng, is_vacuous)
            if world is not None:
                self.connections.append(world[0])
                self.expected.append(world[1])

    @staticmethod
    def _open(sql_context: str) -> sqlite3.Connection:
        conn = sqlite3.connect(":memory:", check_same_thread=False)
        conn.executescript(sql_context)
        return conn

    def _try_world(
        self,
        sql_context: str,
        reference_sql: str,
        tables: dict[str, tuple[list[str], list[str], Rows]],
        pools: dict[tuple[str, str], list[Any]],
        rng: random.Random,
        is_vacuous: Callable[[Rows], bool],
    ) -> tuple[sqlite3.Connection, Any] | None:
        filled = _draw_tables(tables, pools, rng)
        conn = self._open(sql_context)
        mirror = self._open(sql_context)
        keep = False
        try:
            _fill(conn, filled)
            # Copy what was accepted, not what was drawn: IGNORE keeps the first duplicate.
            stored = {t: rows for t, (_, _, rows) in _read_tables(conn).items()}
            _fill(mirror, {t: rows[::-1] for t, rows in stored.items()})
            rows = self._run(conn, reference_sql)
            mirrored = self._run(mirror, reference_sql)
            if rows is None or mirrored is None or is_vacuous(rows):
                return None
            answer = self._normalize(rows)
            if answer != self._normalize(mirrored) or answer in self.expected:
                return None
            keep = True
            return conn, answer
        except sqlite3.Error:
            return None
        finally:
            mirror.close()
            if not keep:
                conn.close()

    def matches(self, sql: str, *, stop_at_first_miss: bool) -> int:
        """Return how many worlds `sql` answers like the reference, in world order."""
        hits = 0
        for conn, expected in zip(self.connections, self.expected, strict=True):
            rows = self._run(conn, sql)
            if rows is not None and self._normalize(rows) == expected:
                hits += 1
            elif stop_at_first_miss:
                break
        return hits

    def matches_besides_columns(self, sql: str) -> bool:
        """Return whether `sql` has the reference's rows once extra columns are dropped.

        Columns may also come in another order, but the same choice of columns has to work
        in every world. A missing column is still wrong.
        """
        choices: list[tuple[int, ...]] | None = None
        for conn, expected in zip(self.connections, self.expected, strict=True):
            rows = self._run(conn, sql)
            if rows is None or bool(rows) != bool(expected):
                return False
            if not rows:
                continue
            answer, given = _as_rows(expected), _as_rows(self._normalize(rows))
            if choices is None:
                wanted = [Counter(col) for col in zip(*answer, strict=True)]
                found = [Counter(col) for col in zip(*given, strict=True)]
                options = [[i for i, col in enumerate(found) if col == w] for w in wanted]
                picks = islice(product(*options), _MAX_COLUMN_CHOICES)
                choices = [pick for pick in picks if len(set(pick)) == len(pick)]
            choices = [
                pick
                for pick in choices
                if self._normalize([tuple(row[i] for i in pick) for row in given]) == expected
            ]
            if not choices:
                return False
        return choices is not None

    def __len__(self) -> int:
        return len(self.connections)

    def __del__(self) -> None:
        for conn in self.connections:
            conn.close()


def world_cache(
    run: Callable[[sqlite3.Connection, str], Rows | None],
    normalize_for: Callable[[str], Callable[[Rows], Any]],
    is_vacuous: Callable[[Rows], bool],
) -> Callable[[str, str, int], SQLWorlds]:
    """Return a cached `(sql_context, reference_sql, k) -> SQLWorlds` builder."""

    @lru_cache(maxsize=256)
    def build(sql_context: str, reference_sql: str, k: int) -> SQLWorlds:
        return SQLWorlds(
            sql_context,
            reference_sql,
            k=k,
            run=run,
            normalize=normalize_for(reference_sql),
            is_vacuous=is_vacuous,
        )

    return build
