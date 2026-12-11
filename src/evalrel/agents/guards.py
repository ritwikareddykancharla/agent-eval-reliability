"""Policy rules checked in code before a write tool runs.

Each check reads the conversation so far (as tau2 messages) and the live domain database
read-only, and returns None if the call may proceed or a sentence naming the violated rule.
The checks cover rules the tau2 tools do not enforce themselves (the airline policy says so
explicitly: "The API does not check these for the agent") plus the conversational rules that
can be decided mechanically: authentication, ownership and explicit confirmation.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from datetime import datetime, timedelta
from typing import Any

AFFIRM = re.compile(
    r"\b(yes|yeah|yep|yup|confirm(ed)?|proceed|go ahead|sure|correct|please do|do it|ok(ay)?|absolutely"
    r"|that'?s right)\b",
    re.IGNORECASE,
)

RETAIL_WRITES = frozenset(
    {
        "cancel_pending_order",
        "modify_pending_order_address",
        "modify_pending_order_items",
        "modify_pending_order_payment",
        "modify_user_address",
        "exchange_delivered_order_items",
        "return_delivered_order_items",
    }
)
AIRLINE_WRITES = frozenset(
    {
        "book_reservation",
        "cancel_reservation",
        "update_reservation_flights",
        "update_reservation_baggages",
        "update_reservation_passengers",
        "send_certificate",
    }
)
AIRLINE_NOW = datetime(2024, 5, 15, 15, 0, 0)
FREE_BAGS = {
    "regular": {"basic_economy": 0, "economy": 1, "business": 2},
    "silver": {"basic_economy": 1, "economy": 2, "business": 3},
    "gold": {"basic_economy": 2, "economy": 3, "business": 4},
}
COVERED_REASON = re.compile(
    r"\b(health|sick|ill|illness|medical|hospital|surgery|injur\w*|doctor|weather|storm|hurricane|snow|flood)\b",
    re.IGNORECASE,
)
COMPENSATION_ASK = re.compile(r"compensat|certificate|voucher|make up for|reimburs|gesture", re.IGNORECASE)


def _role(m: Any) -> str:
    r = getattr(m, "role", "")
    return str(getattr(r, "value", r))


def _user_texts(history: list[Any]) -> list[str]:
    return [m.content for m in history if _role(m) == "user" and getattr(m, "content", None)]


def _tool_results(history: list[Any]) -> list[tuple[str, dict[str, Any], str]]:
    """(tool name, arguments, output) for every executed assistant tool call in the history."""
    calls: dict[str, tuple[str, dict[str, Any]]] = {}
    out = []
    for m in history:
        if _role(m) == "assistant" and getattr(m, "tool_calls", None):
            for tc in m.tool_calls:
                calls[tc.id] = (tc.name, tc.arguments)
        elif _role(m) == "tool" and m.id in calls and not getattr(m, "error", False):
            name, args = calls[m.id]
            out.append((name, args, m.content or ""))
    return out


def confirmed(history: list[Any]) -> bool:
    texts = _user_texts(history)
    return bool(texts) and bool(AFFIRM.search(texts[-1]))


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


# --------------------------------------------------------------------------- retail
def retail_authenticated_user(history: list[Any]) -> str | None:
    uid = None
    for name, _args, out in _tool_results(history):
        if name in ("find_user_id_by_email", "find_user_id_by_name_zip"):
            uid = out.strip().strip('"')
    return uid


def check_retail(db: Any, name: str, args: dict[str, Any], history: list[Any]) -> str | None:
    if name not in RETAIL_WRITES:
        return None
    uid = retail_authenticated_user(history)
    if uid is None:
        return (
            "The user is not authenticated. Find the user id with find_user_id_by_email or "
            "find_user_id_by_name_zip before any write action."
        )
    if not confirmed(history):
        return (
            "The user has not explicitly confirmed this action. List the action details and ask the "
            "user to confirm with 'yes' before calling the tool."
        )
    if name == "modify_user_address":
        if args.get("user_id") != uid:
            return f"The address can only be changed for the authenticated user ({uid})."
        return None
    order = db.orders.get(args.get("order_id")) if hasattr(db, "orders") else None
    if order is None:
        return f"Order {args.get('order_id')} does not exist. Look up the user's orders first."
    if order.user_id != uid:
        return "This order belongs to a different user. You can only act on the authenticated user's orders."
    status = order.status
    if name.startswith("cancel") or name.startswith("modify_pending"):
        if status != "pending":
            return f"Order status is '{status}'; only 'pending' orders can be cancelled or modified."
    if name in ("exchange_delivered_order_items", "return_delivered_order_items") and status != "delivered":
        return f"Order status is '{status}'; only 'delivered' orders can be returned or exchanged."
    if name == "cancel_pending_order" and args.get("reason") not in ("no longer needed", "ordered by mistake"):
        return "The cancellation reason must be 'no longer needed' or 'ordered by mistake'."
    pm = args.get("payment_method_id")
    if pm is not None:
        user = db.users.get(uid)
        if user is None or pm not in user.payment_methods:
            return f"Payment method {pm} is not in the authenticated user's profile."
        if name == "return_delivered_order_items":
            original = {p.payment_method_id for p in order.payment_history if p.transaction_type == "payment"}
            if pm not in original and not pm.startswith("gift_card"):
                return "A refund must go to the original payment method or to an existing gift card."
    if name in ("exchange_delivered_order_items", "modify_pending_order_items"):
        items = {i.item_id: i for i in order.items}
        for old, new in zip(args.get("item_ids", []), args.get("new_item_ids", []), strict=False):
            if old not in items:
                return f"Item {old} is not in order {order.order_id}."
            product = db.products.get(items[old].product_id)
            if product is None or new not in product.variants:
                return (
                    f"Item {new} is not a variant of the same product as {old}. Items can only change "
                    "to another option of the same product."
                )
            if not product.variants[new].available:
                return f"Item {new} is not available."
    return None


# --------------------------------------------------------------------------- airline
def _flight_time(db: Any, flight_number: str, date: str) -> datetime | None:
    flight = db.flights.get(flight_number)
    if flight is None:
        return None
    try:
        hhmm = flight.scheduled_departure_time_est
        return datetime.fromisoformat(f"{date}T{hhmm}")
    except (AttributeError, ValueError):
        return datetime.fromisoformat(f"{date}T00:00:00")


def _flight_status(db: Any, flight_number: str, date: str) -> str | None:
    flight = db.flights.get(flight_number)
    if flight is None:
        return None
    d = flight.dates.get(date)
    return None if d is None else _get(d, "status")


def _any_flown(db: Any, res: Any) -> bool:
    for f in res.flights:
        st = _flight_status(db, f.flight_number, f.date)
        if st in ("flying", "landed"):
            return True
        t = _flight_time(db, f.flight_number, f.date)
        if t is not None and t < AIRLINE_NOW:
            return True
    return False


def _user_ids_mentioned(history: list[Any]) -> str:
    return "\n".join(_user_texts(history))


def check_airline(db: Any, name: str, args: dict[str, Any], history: list[Any]) -> str | None:
    if name not in AIRLINE_WRITES:
        return None
    said = _user_ids_mentioned(history)
    if name != "send_certificate" and not confirmed(history):
        return (
            "The user has not explicitly confirmed this action. List the action details and ask the "
            "user to confirm with 'yes' before calling the tool."
        )
    if name == "book_reservation":
        uid = args.get("user_id")
        if uid not in said:
            return "The user id must come from the user. Ask the user for their user id."
        user = db.users.get(uid)
        if user is None:
            return f"User {uid} does not exist."
        pax = args.get("passengers") or []
        if len(pax) > 5:
            return "A reservation can have at most five passengers."
        pms = [p.get("payment_id") if isinstance(p, dict) else p.payment_id for p in args.get("payment_methods") or []]
        kinds = [user.payment_methods[p].source if p in user.payment_methods else None for p in pms]
        if None in kinds:
            return "Every payment method must already be in the user's profile."
        if kinds.count("certificate") > 1 or kinds.count("credit_card") > 1 or kinds.count("gift_card") > 3:
            return "At most one travel certificate, one credit card and three gift cards per reservation."
        cabin = args.get("cabin")
        free = FREE_BAGS.get(user.membership, {}).get(cabin, 0) * len(pax)
        total = int(args.get("total_baggages") or 0)
        nonfree = int(args.get("nonfree_baggages") or 0)
        if nonfree != max(0, total - free):
            return (
                f"Non-free bags must be {max(0, total - free)}: a {user.membership} member gets {free} free "
                f"bags for {len(pax)} {cabin} passenger(s) and {total} bags were requested."
            )
        return None
    if name == "send_certificate":
        uid = args.get("user_id")
        user = db.users.get(uid)
        if user is None:
            return f"User {uid} does not exist."
        if not any(COMPENSATION_ASK.search(t) for t in _user_texts(history)):
            return "Do not offer compensation unless the user explicitly asks for it."
        reservations = [db.reservations[r] for r in user.reservations if r in db.reservations]
        eligible = user.membership in ("silver", "gold") or any(
            r.insurance == "yes" or r.cabin == "business" for r in reservations
        )
        if not eligible:
            return (
                "Compensation is only for silver or gold members, or reservations with travel insurance or "
                "business cabin."
            )
        allowed = {50 * len(r.passengers) for r in reservations} | {100 * len(r.passengers) for r in reservations}
        if int(args.get("amount") or 0) not in allowed:
            return (
                f"Certificate amount must be $100 x passengers (cancelled flight) or $50 x passengers (delayed "
                f"flight, after the change or cancellation); allowed values here are {sorted(allowed)}."
            )
        return None
    res = db.reservations.get(args.get("reservation_id"))
    if res is None:
        return f"Reservation {args.get('reservation_id')} does not exist."
    if res.user_id not in said:
        return "The user must provide the user id that owns this reservation before it can be changed."
    if name == "cancel_reservation":
        if _any_flown(db, res):
            return "Part of this trip has already been flown; it cannot be cancelled. Transfer to a human agent."
        created = datetime.fromisoformat(res.created_at)
        within_24h = AIRLINE_NOW - created <= timedelta(hours=24)
        airline_cancelled = any(_flight_status(db, f.flight_number, f.date) == "cancelled" for f in res.flights)
        business = res.cabin == "business"
        insured = res.insurance == "yes" and any(COVERED_REASON.search(t) for t in _user_texts(history))
        if not (within_24h or airline_cancelled or business or insured):
            return (
                "Cancellation not allowed: the booking is older than 24 hours, no flight was cancelled by the "
                "airline, the cabin is not business, and there is no travel insurance with a health or weather "
                "reason."
            )
        return None
    if name == "update_reservation_flights":
        new_flights = args.get("flights") or []
        new_keys = [(_get(f, "flight_number"), _get(f, "date")) for f in new_flights]
        old_keys = [(f.flight_number, f.date) for f in res.flights]
        cabin = args.get("cabin")
        if res.cabin == "basic_economy" and new_keys != old_keys:
            return "Basic economy flights cannot be modified (only the cabin can be changed)."
        if cabin != res.cabin and _any_flown(db, res):
            return "Cabin cannot be changed after any flight in the reservation has been flown."
        if new_keys != old_keys:
            o = db.flights.get(new_keys[0][0]) if new_keys else None
            if o is None or o.origin != res.origin:
                return "The origin cannot change when flights are modified."
            if res.flight_type == "one_way":
                d = db.flights.get(new_keys[-1][0])
                if d is None or d.destination != res.destination:
                    return "The destination cannot change when flights are modified."
            elif not any(
                (fl := db.flights.get(k[0])) is not None and fl.destination == res.destination for k in new_keys
            ):
                return "The destination cannot change when flights are modified."
        pid = args.get("payment_id")
        user = db.users.get(res.user_id)
        if user is None or pid not in user.payment_methods:
            return "The payment method must already be in the user's profile."
        if new_keys != old_keys and user.payment_methods[pid].source not in ("credit_card", "gift_card"):
            return "When flights change, payment or refund must use a single credit card or gift card."
        return None
    if name == "update_reservation_baggages":
        if int(args.get("total_baggages") or 0) < res.total_baggages:
            return f"Checked bags can be added but not removed (currently {res.total_baggages})."
        user = db.users.get(res.user_id)
        if user is None or args.get("payment_id") not in user.payment_methods:
            return "The payment method must already be in the user's profile."
        return None
    if name == "update_reservation_passengers":
        if len(args.get("passengers") or []) != len(res.passengers):
            return "The number of passengers cannot change."
        return None
    return None


CHECKS: dict[str, Callable[[Any, str, dict[str, Any], list[Any]], str | None]] = {
    "retail": check_retail,
    "airline": check_airline,
}


def describe(name: str, args: dict[str, Any]) -> str:
    return f"{name}({json.dumps(args, default=str)[:300]})"
