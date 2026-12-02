"""差旅域复合行程确定性规划流水线（PLAN_EXECUTE 步骤生成）。"""

from __future__ import annotations

from datetime import timedelta
from typing import Any

from app.core.memory.trip_draft import TripDraft
from app.core.tools.coercion import parse_cn_date
from app.core.tools.spec import ToolContext

MCP_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "plan_intercity_transport",
        "query_train_tickets",
        "plan_driving_route",
        "search_local_hotels",
        "query_weather_forecast",
        "query_lunar_almanac",
        "query_flights",
    }
)


def build_realtime_steps(draft: TripDraft) -> list[tuple[str, dict[str, Any]]]:
    """行程要素齐全时追加 MCP 实时查询步骤。"""
    origin = draft.value("origin_city")
    destination = draft.value("destination_city")
    depart_date = draft.value("depart_date")
    if not (origin and destination and depart_date):
        return []
    steps: list[tuple[str, dict[str, Any]]] = [
        (
            "plan_intercity_transport",
            {
                "origin": origin,
                "destination": destination,
                "date": depart_date,
                "include_flight": True,
            },
        )
    ]
    if draft.value("hotel_needed"):
        steps.append(("search_local_hotels", {"city": destination}))
    steps.append(("query_weather_forecast", {"city": destination, "start_date": depart_date}))
    steps.append(("query_lunar_almanac", {"date": depart_date}))
    return steps


def build_plan_steps(ctx: ToolContext) -> list[tuple[str, dict[str, Any]]]:
    """构建差旅 PLAN_EXECUTE 顺序执行流水线。"""
    draft = ctx.draft
    steps: list[tuple[str, dict[str, Any]]] = [
        ("get_travel_policy", {"city": draft.value("destination_city")})
    ]
    if (
        draft.value("origin_city")
        and draft.value("destination_city")
        and draft.value("depart_date")
    ):
        flight_args: dict[str, Any] = {
            "origin_city": draft.value("origin_city"),
            "destination_city": draft.value("destination_city"),
            "depart_date": draft.value("depart_date"),
        }
        if draft.value("return_date"):
            flight_args["return_date"] = draft.value("return_date")
        if draft.value("cabin_class"):
            flight_args["cabin_class"] = draft.value("cabin_class")
        steps.append(("search_flights", flight_args))
    if draft.value("hotel_needed"):
        check_in = draft.value("depart_date")
        check_out = draft.value("return_date")
        if not check_out and check_in:
            depart = parse_cn_date(check_in, field="depart_date")
            check_out = (depart + timedelta(days=1)).isoformat() if depart else check_in
        steps.append(
            (
                "search_hotels",
                {
                    "city": draft.value("destination_city"),
                    "check_in": check_in,
                    "check_out": check_out,
                    "star": draft.value("hotel_star"),
                },
            )
        )
    steps.append(("check_travel_compliance", {}))
    steps.append(("plan_trip", {}))
    if ctx.mcp is not None:
        steps.extend(build_realtime_steps(draft))
    return steps
