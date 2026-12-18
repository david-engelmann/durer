"""Every question Durer asks Jev about SQL, in one place (PR-053, PR-055, PR-060).

Jev answers one judgment per question. Code combines them, and the executable grader always
has the last word. Run `scripts/jev/calibrate.py` again after changing any wording.
"""

from __future__ import annotations

from typing import Any


def _noul(instructions: str, yes: str, no: str) -> dict[str, Any]:
    return {"type": "noul", "instructions": instructions, "criteria": {"true": yes, "false": no}}


# No reference answer needed: usable on unlabeled traffic (PR-064) and generated pairs (PR-059).
BLIND_RUBRIC: dict[str, dict[str, Any]] = {
    "tables": _noul(
        "Does `query` read from the tables that hold the data `request` asks about?",
        "Every table that is needed is used",
        "A needed table is missing, or the data is read from the wrong table",
    ),
    "joins": _noul(
        "Are the tables in `query` combined correctly for `request`?",
        "The tables are joined on matching columns, or only one table is needed",
        "A join uses the wrong columns or the wrong join type, or a needed join is missing",
    ),
    "filters": _noul(
        "Does `query` apply every condition stated in `request`, and no others?",
        "Each condition in the request appears in the query with the right column and value",
        "A condition is missing, is added without being asked for, or uses the wrong value",
    ),
    "boundaries": _noul(
        "Do the comparisons in `query` include or exclude the boundary value as `request` says?",
        "'More than 5' is written as > 5 and 'at least 5' as >= 5, or there is no comparison",
        "'More than 5' is written as >= 5, or 'at least 5' as > 5",
    ),
    "aggregate": _noul(
        "Does `query` calculate the quantity `request` asks for?",
        "A total uses SUM, an average uses AVG, a highest value uses MAX, or none is needed",
        "The query calculates a different quantity, such as an average instead of a total",
    ),
    "grouping": _noul(
        "Does `query` give one result per group exactly when `request` asks for a breakdown?",
        "The grouping matches the breakdown in the request, or no breakdown is asked for",
        "The grouping is missing, unneeded, or uses the wrong column",
    ),
    "ordering": _noul(
        "Does `query` sort and limit its results the way `request` asks?",
        "The order and number of results match the request, or the request does not mention them",
        "The results are sorted the wrong way, or the wrong number of results is returned",
    ),
    "columns": _noul(
        "Does `query` return the information `request` asks to see?",
        "The returned columns contain what was asked for",
        "A requested column is missing or a different one is returned",
    ),
    "overall": _noul(
        "Does `query` correctly answer `request` using the tables in `database`?",
        "Running the query gives exactly the answer that was asked for",
        "Running the query gives a wrong, incomplete or different answer",
    ),
}

# Compared with the known answer: a dense training signal next to the executed result.
REFERENCE_RUBRIC: dict[str, dict[str, Any]] = {
    "ref_tables": _noul(
        "Does `query` use the same tables as `correct_query`?",
        "Both queries read the same tables",
        "One query reads a table that the other does not",
    ),
    "ref_joins": _noul(
        "Does `query` join its tables the same way as `correct_query`?",
        "The join types and join columns have the same effect, or neither query joins",
        "The join type or the join columns differ",
    ),
    "ref_filters": _noul(
        "Does `query` keep the same rows as `correct_query`?",
        "The filter conditions have the same effect, even if they are written differently",
        "A condition is missing, added, or has a different column, value or comparison",
    ),
    "ref_aggregate": _noul(
        "Does `query` calculate the same quantity as `correct_query`?",
        "Both apply the same calculation to the same column, or neither calculates anything",
        "The calculation or the column it is applied to differs",
    ),
    "ref_grouping": _noul(
        "Does `query` group its results the same way as `correct_query`?",
        "Both group by the same columns, or neither groups",
        "The grouping differs",
    ),
    "ref_ordering": _noul(
        "Does `query` sort and limit its results the same way as `correct_query`?",
        "The sort direction, sort column and limit match, or neither query has them",
        "The sort direction, sort column or limit differs",
    ),
    "ref_overall": _noul(
        "Do `query` and `correct_query` always return the same result?",
        "The two queries mean the same thing, even if they are written differently",
        "The two queries can return different results",
    ),
}

FAILURE_KINDS: dict[str, str] = {
    "missing_filter": "A filter condition of the correct query is left out",
    "wrong_filter_logic": "The conditions are combined with OR instead of AND, or the reverse",
    "wrong_filter_value": "A filter compares with the wrong column or the wrong value",
    "wrong_boundary": "A comparison includes a boundary value it should exclude, or the reverse",
    "wrong_aggregate": "The wrong calculation is used, such as AVG instead of SUM",
    "missing_distinct": "Duplicates are counted because DISTINCT is left out",
    "wrong_join": "The tables are joined with the wrong join type or on the wrong columns",
    "wrong_table": "The data is read from the wrong table",
    "wrong_order_or_limit": "The results are sorted in the wrong direction or cut off wrongly",
    "wrong_columns": "The query returns different columns from the correct query",
    "wrong_grouping": "The results are grouped by the wrong column, or grouping is missing",
}


def failure_question() -> dict[str, Any]:
    """Which mistake explains a failed rollout, so the curriculum can target it (PR-055)."""
    return {
        "type": "choice",
        "instructions": "Which mistake makes `query` differ from `correct_query`?",
        "criteria": FAILURE_KINDS,
    }


def rubric_state(example: dict[str, Any], query: str, *, reference: bool) -> dict[str, Any]:
    """State for one query: what a person would need to judge it, and nothing else."""
    state = {
        "request": str(example["question"]).rsplit("Request: ", 1)[-1],
        "database": str(example["sql_context"]),
        "query": query,
    }
    if reference:
        state["correct_query"] = str(example["reference_sql"])
    return state
