import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import date

from aegisrag.knowledge import AccessScope, KnowledgeCatalog
from aegisrag.service_orders import Order, OrderStore
from aegisrag.service_tickets import TicketLedger


def test_ticket_revalidates_scoped_state_and_serializes_confirmation(tmp_path):
    catalog = KnowledgeCatalog(tmp_path / "catalog.sqlite")
    workspace = catalog.create_workspace("alder")
    scope = AccessScope("alder", workspace, catalog.create_knowledge_base("alder", workspace, "Guide"))
    version = catalog.publish(scope, {"guide.txt": "Neutral parcel rules."}).version
    store = OrderStore(tmp_path / "orders.sqlite")
    order = Order("PAR-84", "pending", date(2026, 4, 1))
    store.seed(scope, [order])
    store.save_selection(scope, "one", version.id, 0, (order.order_id,), "label-copy")
    ledger = TicketLedger(store, catalog)
    offer = ledger.offer(scope, "one", version.id, 1, order, "label-copy")
    assert offer and ledger.confirm(scope, "two", offer) is None
    assert ledger.confirm(AccessScope("other", workspace, scope.kb_id), "one", offer) is None
    store.reset_selection(scope, "one")
    assert ledger.confirm(scope, "one", offer) is None
    store.save_selection(scope, "one", version.id, 2, (order.order_id,), "label-copy")
    valid = ledger.offer(scope, "one", version.id, 3, order, "label-copy")
    assert valid and valid != offer
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: ledger.confirm(scope, "one", valid), range(4)))
    assert results[0] and len(set(results)) == 1
    assert TicketLedger(OrderStore(store.path), catalog).confirm(scope, "one", valid) == results[0]
    with closing(sqlite3.connect(store.path)) as db:
        assert db.execute("SELECT order_id,operation FROM tickets").fetchall() == [("PAR-84", "label-copy")]
    store.save_selection(scope, "one", version.id, 3, (order.order_id,), "label-copy")
    stale = ledger.offer(scope, "one", version.id, 4, order, "label-copy")
    with closing(sqlite3.connect(store.path)) as db, db:
        db.execute("UPDATE orders SET status='delivered'")
    assert ledger.confirm(scope, "one", stale) is None
    with closing(sqlite3.connect(store.path)) as db, db:
        db.execute("UPDATE orders SET status='pending'")
    catalog.publish(scope, {"guide.txt": "A replacement."})
    assert ledger.confirm(scope, "one", stale) is None
    assert ledger.offer(scope, "one", version.id, 4, order, "label-copy") is None
