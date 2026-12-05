from datetime import date

import pytest

from aegisrag.knowledge import AccessScope, KnowledgeCatalog, KnowledgeUnavailable
from aegisrag.service_orders import Order
from aegisrag.service_policy import OrderPolicy


def test_policy_is_scoped_versioned_and_keeps_source_offsets_for_each_order(tmp_path):
    catalog = KnowledgeCatalog(tmp_path / "catalog.sqlite")
    workspace = catalog.create_workspace("neutral")
    kb = catalog.create_knowledge_base("neutral", workspace, "Guide")
    scope = AccessScope("neutral", workspace, kb)
    text = ("label-copy\tpending\tallowed\t🌿 Pending parcels can receive another label.\n"
            "label-copy\tin_transit\treview\tA dispatched parcel requires staff review.")
    first = catalog.publish(scope, {"rules.txt": text}).version
    policy = OrderPolicy.load(catalog, scope, "rules.txt", first.snapshot)
    orders = [Order("AB-12", "pending", date(2026, 3, 17)), Order("AB-13", "in_transit", date(2026, 3, 17))]
    results = [policy.evaluate("label-copy", order) for order in orders]
    assert [r.outcome for r in results] == ["allowed", "review"]
    for r in results:
        assert r.version_id == first.id and len(r.sources) == 1
        s = r.sources[0]
        assert text[s.start:s.end] == s.claim and s.document == "rules.txt"
    assert policy.evaluate("unknown", orders[0]).outcome == "missing"
    second = catalog.publish(scope, {"rules.txt": text + "\nlabel-copy\tpending\tdenied\tDuplicate labels prohibited."}).version
    with pytest.raises(KnowledgeUnavailable):
        OrderPolicy.load(catalog, scope, "rules.txt", first.snapshot)
    conflict = OrderPolicy.load(catalog, scope, "rules.txt", second.snapshot).evaluate("label-copy", orders[0])
    assert conflict.outcome == "conflicting" and len(conflict.sources) == 2
    with pytest.raises(KnowledgeUnavailable):
        OrderPolicy.load(catalog, AccessScope("other", workspace, kb), "rules.txt", second.snapshot)
