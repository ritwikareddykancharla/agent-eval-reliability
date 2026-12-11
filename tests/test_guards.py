"""Policy checks against a small in-memory database (no tau2 needed)."""

from types import SimpleNamespace as NS

from evalrel.agents.guards import check_airline, check_retail, confirmed


def msg(role, content=None, tool_calls=None, id=None, error=False):
    return NS(role=role, content=content, tool_calls=tool_calls, id=id, error=error)


def call(id, name, **arguments):
    return NS(id=id, name=name, arguments=arguments)


def retail_db():
    product = NS(variants={"v1": NS(available=True), "v2": NS(available=True), "v3": NS(available=False)})
    order = NS(
        order_id="#W1",
        user_id="u1",
        status="pending",
        items=[NS(item_id="v1", product_id="p1")],
        payment_history=[NS(payment_method_id="credit_card_1", transaction_type="payment")],
    )
    delivered = NS(
        order_id="#W2",
        user_id="u1",
        status="delivered",
        items=[NS(item_id="v1", product_id="p1")],
        payment_history=[NS(payment_method_id="credit_card_1", transaction_type="payment")],
    )
    other = NS(order_id="#W9", user_id="u2", status="pending", items=[], payment_history=[])
    users = {"u1": NS(payment_methods={"credit_card_1": {}, "paypal_1": {}, "gift_card_1": {}})}
    return NS(orders={"#W1": order, "#W2": delivered, "#W9": other}, users=users, products={"p1": product})


def authed(last_user="yes, go ahead"):
    return [
        msg("user", "I want to cancel my order. I'm Ann, zip 12345"),
        msg(
            "assistant",
            tool_calls=[call("c1", "find_user_id_by_name_zip", first_name="Ann", last_name="B", zip="12345")],
        ),
        msg("tool", '"u1"', id="c1"),
        msg("assistant", "Cancel #W1 because no longer needed. Confirm?"),
        msg("user", last_user),
    ]


def test_confirmation_regex():
    assert confirmed([msg("user", "Yes please")])
    assert not confirmed([msg("user", "what are my options?")])


def test_retail_requires_authentication():
    h = [msg("user", "yes")]
    assert "not authenticated" in check_retail(
        retail_db(), "cancel_pending_order", {"order_id": "#W1", "reason": "no longer needed"}, h
    )


def test_retail_requires_confirmation():
    r = check_retail(
        retail_db(),
        "cancel_pending_order",
        {"order_id": "#W1", "reason": "no longer needed"},
        authed("hmm, what else can I do?"),
    )
    assert "confirmed" in r


def test_retail_allows_valid_cancel_and_blocks_bad_ones():
    db = retail_db()
    assert check_retail(db, "cancel_pending_order", {"order_id": "#W1", "reason": "no longer needed"}, authed()) is None
    assert "different user" in check_retail(
        db, "cancel_pending_order", {"order_id": "#W9", "reason": "no longer needed"}, authed()
    )
    assert "reason" in check_retail(db, "cancel_pending_order", {"order_id": "#W1", "reason": "too slow"}, authed())
    assert "pending" in check_retail(
        db, "cancel_pending_order", {"order_id": "#W2", "reason": "no longer needed"}, authed()
    )


def test_retail_return_refund_method_and_exchange_variants():
    db = retail_db()
    h = authed()
    assert "original payment method" in check_retail(
        db, "return_delivered_order_items", {"order_id": "#W2", "item_ids": ["v1"], "payment_method_id": "paypal_1"}, h
    )
    assert (
        check_retail(
            db,
            "return_delivered_order_items",
            {"order_id": "#W2", "item_ids": ["v1"], "payment_method_id": "gift_card_1"},
            h,
        )
        is None
    )
    assert "not available" in check_retail(
        db,
        "exchange_delivered_order_items",
        {"order_id": "#W2", "item_ids": ["v1"], "new_item_ids": ["v3"], "payment_method_id": "credit_card_1"},
        h,
    )
    assert "same product" in check_retail(
        db,
        "exchange_delivered_order_items",
        {"order_id": "#W2", "item_ids": ["v1"], "new_item_ids": ["zz"], "payment_method_id": "credit_card_1"},
        h,
    )


def test_read_tools_are_never_blocked():
    assert check_retail(retail_db(), "get_order_details", {"order_id": "#W1"}, []) is None
    assert check_airline(NS(), "get_user_details", {"user_id": "x"}, []) is None


def airline_db():
    flights = {
        "HAT1": NS(
            origin="JFK",
            destination="LAX",
            scheduled_departure_time_est="10:00:00",
            dates={"2024-05-20": {"status": "available"}},
        )
    }
    res = NS(
        user_id="mia_1",
        origin="JFK",
        destination="LAX",
        flight_type="one_way",
        cabin="economy",
        flights=[NS(flight_number="HAT1", date="2024-05-20")],
        created_at="2024-05-01T10:00:00",
        insurance="no",
        total_baggages=1,
        passengers=[{}],
    )
    user = NS(
        membership="regular",
        reservations=["R1"],
        payment_methods={"credit_card_1": NS(source="credit_card"), "certificate_1": NS(source="certificate")},
    )
    return NS(flights=flights, reservations={"R1": res}, users={"mia_1": user})


def test_airline_cancel_rules():
    db = airline_db()
    h = [msg("user", "I'm mia_1, cancel R1, I changed my plans"), msg("user", "yes")]
    assert "not allowed" in check_airline(db, "cancel_reservation", {"reservation_id": "R1"}, h)
    db.reservations["R1"].cabin = "business"
    assert check_airline(db, "cancel_reservation", {"reservation_id": "R1"}, h) is None


def test_airline_owner_id_must_come_from_user_and_bags_cannot_decrease():
    db = airline_db()
    h = [msg("user", "please change reservation R1"), msg("user", "yes")]
    assert "user id" in check_airline(
        db,
        "update_reservation_baggages",
        {"reservation_id": "R1", "total_baggages": 2, "nonfree_baggages": 1, "payment_id": "credit_card_1"},
        h,
    )
    h = [msg("user", "I'm mia_1"), msg("user", "yes")]
    assert "not removed" in check_airline(
        db,
        "update_reservation_baggages",
        {"reservation_id": "R1", "total_baggages": 0, "nonfree_baggages": 0, "payment_id": "credit_card_1"},
        h,
    )


def test_airline_certificate_requires_request_and_eligibility():
    db = airline_db()
    h = [msg("user", "my flight was delayed, I'm mia_1")]
    assert "explicitly asks" in check_airline(db, "send_certificate", {"user_id": "mia_1", "amount": 50}, h)
    h = [msg("user", "my flight was delayed, I want compensation. I'm mia_1")]
    assert "silver or gold" in check_airline(db, "send_certificate", {"user_id": "mia_1", "amount": 50}, h)
    db.users["mia_1"].membership = "gold"
    assert check_airline(db, "send_certificate", {"user_id": "mia_1", "amount": 50}, h) is None
    assert "amount" in check_airline(db, "send_certificate", {"user_id": "mia_1", "amount": 75}, h)
