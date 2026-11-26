"""Regression tests for pre-inspection receipts issued before intake.

Core rule: an early receipt must only be *recorded* at its issue minute; it
must not train the adaptive model before the batch arrives.  At the intake
minute the batch is graded first with start-of-minute centroids, and then
trained exactly once on the latest receipt available so far.
"""

import copy
import json

from recycling_backtest.csvio import build_dataset
from recycling_backtest.engine import ReplayEngine


def _engine(inbound: str, lab: str) -> ReplayEngine:
    return ReplayEngine(build_dataset(inbound, lab))


LEAK_INBOUND = (
    "批号,入厂分钟,含水率,白度\n"
    "A01,4,14.2,74.6\nA02,4,15.0,73.2\nA03,4,15.6,72.4\n"
    "A04,4,21.8,60.2\nA05,4,22.6,59.0\n"
    "B01,3,16.3,70.6\n"
)
LEAK_LAB = (
    "批号,出单分钟,合格与否\n"
    "A01,2,合格\nA02,2,合格\nA03,2,合格\n"
    "A04,2,不合格\nA05,2,不合格\n"
    "B01,9,合格\n"
)


def test_early_receipt_is_recorded_but_not_trained():
    eng = _engine(
        "批号,入厂分钟,含水率,白度\nE,5,12,80\n",
        "批号,出单分钟,合格与否\nE,1,合格\n",
    )
    block = eng.step()  # minute 1
    rcpt = block["receipts"][0]
    assert rcpt["early"] is True
    assert rcpt["applied"] is False
    assert rcpt["trained_minute"] is None
    # recorded into history ...
    assert "E" in eng.history
    # ... but the adaptive model is untouched
    assert eng.adaptive.receipts_applied == 0
    assert eng.adaptive.contributions == {}
    state = eng.state_dict()
    row = [b for b in state["batches"] if b["batch"] == "E"][0]
    assert row["pending_inbound"] is True
    assert row["inbound_status_cn"] == "待入厂"


def test_early_training_does_not_leak_into_critical_grade():
    """The exact reported bug: early A receipts used to flip B01 to qualified,
    removing it from the adaptive wrong-reject (漏收) list."""
    eng = _engine(LEAK_INBOUND, LEAK_LAB)
    eng.run_all()
    state = eng.state_dict()
    assert "B01" in state["lists"]["adaptive"]["wrong_reject"]
    assert "B01" in state["lists"]["fixed"]["wrong_reject"]
    b01 = next(b for b in state["batches"] if b["batch"] == "B01")
    assert b01["pred_adaptive"]["label_cn"] == "不合格"
    # B01 was graded at minute 3 on seed centroids only: equal to fixed grade
    assert b01["pred_adaptive"]["label"] == b01["pred_fixed"]["label"]


def test_early_receipts_train_latest_only_once_at_intake():
    eng = _engine(
        "批号,入厂分钟,含水率,白度\nD,5,12.0,80.0\n",
        "批号,出单分钟,合格与否\nD,1,合格\nD,3,不合格\n",
    )
    eng.step()  # m1 park first receipt
    eng.step()  # m3 park second receipt
    assert eng.adaptive.receipts_applied == 0
    block = eng.step()  # m5 intake + catch-up
    assert [c["batch"] for c in block["catchups"]] == ["D"]
    cu = block["catchups"][0]
    assert cu["original_minute"] == 3
    assert cu["trained_minute"] == 5
    assert cu["qualified"] == 0  # latest receipt wins
    assert eng.adaptive.receipts_applied == 1
    assert eng.adaptive.contributions["D"][0] == 0
    # the older receipt is never applied
    old_entry = eng._entry_by_key[("D", 1)]
    assert old_entry["applied"] is False
    assert old_entry["status"] == "superseded"
    # applied count exposed at top level and via model snapshot
    state = eng.state_dict()
    assert state["applied_receipt_count"] == 1
    assert state["models"]["adaptive"]["receipts_applied"] == 1
    assert state["recorded_receipt_count"] == 2


def test_pending_early_receipt_checks_only_batches_arriving_that_minute():
    """At minute 3 E01 arrives while D has a new early receipt for a later
    intake: only E01 may be catch-up trained."""
    eng = _engine(
        "批号,入厂分钟,含水率,白度\nE01,3,14,75\nD,5,12,80\n",
        "批号,出单分钟,合格与否\nE01,2,合格\nD,3,不合格\n",
    )
    eng.step()  # m2: E01 early
    block = eng.step()  # m3: E01 arrives, D receipt arrives early
    assert [c["batch"] for c in block["classifications"]] == ["E01"]
    assert [c["batch"] for c in block["catchups"]] == ["E01"]
    assert set(eng.adaptive.contributions) == {"E01"}
    d_entry = [r for r in block["receipts"] if r["batch"] == "D"][0]
    assert d_entry["early"] is True and d_entry["applied"] is False


def test_same_minute_receipt_still_classifies_before_training():
    eng = _engine(
        "批号,入厂分钟,含水率,白度\nA,1,15.0,73.0\n",
        "批号,出单分钟,合格与否\nA,1,合格\n",
    )
    pre = eng.adaptive.predict((15.0, 73.0))["label"]
    block = eng.step()
    assert block["classifications"][0]["adaptive"]["label"] == pre
    # exactly one training application for the same-minute receipt
    assert eng.adaptive.receipts_applied == 1
    assert len(eng.adaptive.contributions) == 1
    entry = block["receipts"][0]
    assert entry["applied"] is True
    assert entry["trained_minute"] == 1
    assert block["catchups"] == []  # not an *early* catch-up


def test_later_correction_replaces_contribution_after_catchup():
    eng = _engine(
        "批号,入厂分钟,含水率,白度\nA,4,15.6,72.4\n",
        "批号,出单分钟,合格与否\nA,2,合格\nA,6,不合格\n",
    )
    while eng.next_minute != 4:
        eng.step()
    eng.step()  # intake catch-up applies early 合格 once
    q_after = eng.adaptive.counts[1]
    while eng.next_minute != 6:
        eng.step()
    block = eng.step()  # correction
    r = block["receipts"][0]
    assert r["correction"] is True
    assert r["previous_label_cn"] == "合格"
    assert eng.adaptive.counts[1] == q_after - 1
    assert eng.adaptive.contributions["A"][0] == 0
    # early catch-up + correction = 2 applications total
    assert eng.adaptive.receipts_applied == 2


def test_step_all_and_run_all_states_identical_after_reset():
    inbound = (
        "批号,入厂分钟,含水率,白度\n"
        "D01,5,12.0,80.0\nE01,3,14.0,75.0\nP01,4,16.3,70.6\n"
        "A01,6,14.2,74.6\nA02,6,15.0,73.2\nA03,6,15.6,72.4\n"
        "A04,6,21.8,60.2\nA05,6,22.6,59.0\nS01,5,11.0,81.0\n"
    )
    lab = (
        "批号,出单分钟,合格与否\n"
        "D01,1,合格\n"
        "A01,2,合格\nA02,2,合格\nA03,2,合格\nA04,2,不合格\nA05,2,不合格\n"
        "E01,2,合格\nD01,3,不合格\nS01,5,合格\nP01,9,合格\nA03,8,不合格\n"
    )

    stepped = _engine(inbound, lab)
    while not stepped.done:
        stepped.step()
    s1 = stepped.state_dict()

    ran = _engine(inbound, lab)
    ran.run_all()
    s2 = ran.state_dict()
    assert json.dumps(s1, sort_keys=True, ensure_ascii=False) == json.dumps(
        s2, sort_keys=True, ensure_ascii=False
    )

    # reset + single stepping on the same engine must reproduce it exactly
    stepped.reset()
    while not stepped.done:
        stepped.step()
    assert json.dumps(stepped.state_dict(), sort_keys=True, ensure_ascii=False) == json.dumps(
        s2, sort_keys=True, ensure_ascii=False
    )


def test_final_centroids_match_from_scratch_latest_labels():
    eng = _engine(LEAK_INBOUND, LEAK_LAB)
    eng.run_all()
    fresh = _engine(LEAK_INBOUND, LEAK_LAB)
    latest = {}
    for r in eng.dataset.lab:
        latest[r.batch] = r.qualified
    for batch, label in latest.items():
        fresh.adaptive.apply_receipt(batch, eng._inbound_index[batch].x, label)
    snap = eng.state_dict()["models"]["adaptive"]["centroids"]
    ref = fresh.adaptive.centroids()
    for kind in ("qualified", "unqualified"):
        assert snap[kind][0] == ref[kind][0]
        assert snap[kind][1] == ref[kind][1]
