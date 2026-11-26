"""Minute-stepped replay engine for the two classifier comparison.

Temporal causality rules (important)
------------------------------------
A lab receipt (化验回单) may be *issued before the batch arrives*
(预检回单早于批次到厂).  Such an early receipt must **not** train the adaptive
model at its issue minute, because that would leak future information (the
batch's feature vector is only known at intake) and could move the centroids
used to grade other critical batches.

Every replayed minute follows this exact order:

1. Grade **all** batches arriving at this minute with the centroids as they
   stand at the *start* of the minute.
2. Record this minute's receipts into each batch's receipt history.  Receipts
   whose batch has not arrived yet are parked as "early / pending intake" and
   do not touch the model.
3. Catch-up training for early receipts: inspect **only** batches arriving at
   this minute.  For each such batch that already has receipts, train **once**
   on only its latest receipt as of this minute.
4. Finally process this minute's genuinely new receipts for batches that had
   already arrived; a changed verdict (改判) replaces the old contribution.

Because every application path is deterministic and a reset rebuilds all
mutable state, stepping one minute at a time and running straight through
produce byte-identical states.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from .centroids import (
    LABEL_CN,
    LABEL_NAME,  # re-exported for backwards compatibility
    QUALIFIED,
    SEED_SAMPLES,
    CentroidModel,
)
from .csvio import Dataset, InboundRow, LabRow

WRONG_ACCEPT = "wrong_accept"   # 错收: predicted qualified, lab says unqualified
WRONG_REJECT = "wrong_reject"   # 漏收: predicted unqualified, lab says qualified

# Receipt lifecycle status codes.
STATUS_EARLY_PENDING = "early_pending"    # issued before intake, parked
STATUS_TRAINED = "trained"                # actually used to train the model
STATUS_SUPERSEDED = "superseded"          # an older early receipt replaced before use

STATUS_CN = {
    STATUS_EARLY_PENDING: "早到待入厂",
    STATUS_TRAINED: "已训练",
    STATUS_SUPERSEDED: "已被新回单覆盖",
}


@dataclass
class BatchView:
    inbound: InboundRow
    pred_fixed: Optional[dict] = None
    pred_adaptive: Optional[dict] = None

    @property
    def batch(self) -> str:
        return self.inbound.batch

    @property
    def arrived(self) -> bool:
        """True once the intake minute has been replayed (grade recorded)."""
        return self.pred_fixed is not None


class ReplayEngine:
    """Holds all replay state for one loaded dataset."""

    def __init__(self, dataset: Dataset):
        self.dataset = dataset
        self.minutes: List[int] = sorted(
            {r.minute for r in dataset.inbound} | {r.minute for r in dataset.lab}
        )
        self.reset()

    # ------------------------------------------------------------------
    def reset(self) -> None:
        self.fixed = CentroidModel(name="fixed")
        self.adaptive = CentroidModel(name="adaptive")

        self.views: Dict[str, BatchView] = {
            r.batch: BatchView(inbound=r) for r in self.dataset.inbound
        }
        # inbound rows grouped by minute, file order preserved
        self._in_by_minute: Dict[int, List[InboundRow]] = {}
        for r in self.dataset.inbound:
            self._in_by_minute.setdefault(r.minute, []).append(r)

        self._lab_by_minute: Dict[int, List[LabRow]] = {}
        for r in self.dataset.lab:
            self._lab_by_minute.setdefault(r.minute, []).append(r)

        self._inbound_index = self.dataset.inbound_by_batch

        self.cursor = 0                 # number of minutes already played
        self.current_minute: Optional[int] = None
        self.latest: Dict[str, LabRow] = {}
        self.history: Dict[str, List[LabRow]] = {}
        self.minute_log: List[dict] = []

        # (batch, issue_minute) -> application metadata.  Receipt identity is
        # (batch, minute), guaranteed unique by CSV validation.
        self.receipt_state: Dict[Tuple[str, int], dict] = {}
        # (batch, issue_minute) -> the mutable timeline entry describing it,
        # so a later catch-up can annotate the original issue-minute entry
        # with the actual training minute.
        self._entry_by_key: Dict[Tuple[str, int], dict] = {}

    # ------------------------------------------------------------------
    @property
    def done(self) -> bool:
        return self.cursor >= len(self.minutes)

    @property
    def next_minute(self) -> Optional[int]:
        return None if self.done else self.minutes[self.cursor]

    def inbound_minute(self, batch: str) -> int:
        return self._inbound_index[batch].minute

    # ------------------------------------------------------------------
    def step(self) -> Optional[dict]:
        """Advance one recorded minute (see module docstring for order)."""
        if self.done:
            return None
        minute = self.minutes[self.cursor]
        self.cursor += 1
        self.current_minute = minute

        block: dict = {
            "minute": minute,
            "classifications": [],
            "receipts": [],      # one entry per receipt *issued* this minute
            "early_receipts": [],  # subset issued before their batch arrives
            "catchups": [],      # early receipts actually trained this minute
            "trainings": [],     # every model application happening this minute
        }

        # 1) intake grading first, with start-of-minute centroids ------------
        for row in self._in_by_minute.get(minute, []):
            view = self.views[row.batch]
            view.pred_fixed = self.fixed.predict(row.x)
            view.pred_adaptive = self.adaptive.predict(row.x)
            block["classifications"].append(
                {
                    "batch": row.batch,
                    "minute": minute,
                    "inbound_minute": minute,
                    "fixed": _pred_brief(view.pred_fixed),
                    "adaptive": _pred_brief(view.pred_adaptive),
                }
            )

        # 2) record this minute's receipts into history (no training yet) -----
        minute_rcpts = self._lab_by_minute.get(minute, [])
        for rcpt in minute_rcpts:
            batch = rcpt.batch
            ib_minute = self.inbound_minute(batch)
            previous = self.latest.get(batch)
            self.history.setdefault(batch, []).append(rcpt)
            self.latest[batch] = rcpt

            early = minute < ib_minute
            entry = {
                "batch": batch,
                # "minute" keeps its historical meaning: original issue minute
                "minute": minute,
                "issue_minute": minute,
                "original_minute": minute,
                "inbound_minute": ib_minute,
                "qualified": rcpt.qualified,
                "label_cn": LABEL_CN[rcpt.qualified],
                "line_no": rcpt.line_no,
                "early": early,
                "pending_inbound": early,
                # application metadata, filled in if/when actually trained
                "applied": False,
                "trained": False,
                "trained_minute": None,
                "training_minute": None,
                "actual_training_minute": None,
                "applied_minute": None,
                "status": STATUS_EARLY_PENDING if early else STATUS_TRAINED,
                "status_cn": STATUS_CN[STATUS_EARLY_PENDING] if early else "",
                "had_previous": previous is not None,
                "previous_minute": None if previous is None else previous.minute,
                "previous_label_cn": (
                    None if previous is None else LABEL_CN[previous.qualified]
                ),
                "correction": False,
                "model_update": None,
            }
            key = (batch, rcpt.minute)
            self.receipt_state[key] = {
                "applied": False,
                "trained_minute": None,
            }
            self._entry_by_key[key] = entry
            block["receipts"].append(entry)
            if early:
                block["early_receipts"].append(entry)

        # 3) catch-up: only batches arriving *this* minute are inspected -------
        for row in self._in_by_minute.get(minute, []):
            batch = row.batch
            rcpt = self.latest.get(batch)  # latest among issue minutes <= now
            if rcpt is None:
                continue
            key = (batch, rcpt.minute)
            state = self.receipt_state[key]
            if state["applied"]:
                # Defensive: an arriving batch is trained at most once here.
                continue

            update = self.adaptive.apply_receipt(batch, row.x, rcpt.qualified)
            self._mark_applied(key, minute, update)

            entry = self._entry_by_key[key]
            original_minute = rcpt.minute
            catchup = {
                "batch": batch,
                "minute": minute,              # actual training / replay minute
                "training_minute": minute,
                "trained_minute": minute,
                "applied_minute": minute,
                "issue_minute": original_minute,
                "receipt_minute": original_minute,
                "original_minute": original_minute,
                "inbound_minute": minute,
                "qualified": rcpt.qualified,
                "label_cn": LABEL_CN[rcpt.qualified],
                "line_no": rcpt.line_no,
                "early": original_minute < minute,
                "catchup": True,
                "correction": bool(update["correction"]),
                "model_update": update,
            }
            block["trainings"].append(catchup)
            # "catchups" are only *late* trainings of receipts issued in an
            # earlier minute; same-minute receipts show up as normal receipts.
            if original_minute < minute:
                block["catchups"].append(catchup)

            # Mark any older, now-superseded early receipts of this batch so
            # the UI can explain why they were never trained.
            hist = self.history.get(batch, [])
            for old in hist[:-1] if hist[-1] is rcpt else hist:
                old_key = (batch, old.minute)
                old_state = self.receipt_state.get(old_key)
                if old_state is not None and not old_state["applied"]:
                    old_entry = self._entry_by_key.get(old_key)
                    if old_entry is not None and old_entry["status"] == STATUS_EARLY_PENDING:
                        old_entry["status"] = STATUS_SUPERSEDED
                        old_entry["status_cn"] = STATUS_CN[STATUS_SUPERSEDED]

        # 4) this minute's new receipts for already-arrived batches -----------
        for rcpt in minute_rcpts:
            batch = rcpt.batch
            ib_minute = self.inbound_minute(batch)
            if ib_minute >= minute:
                # ib == minute: handled once in phase 3 (latest <= minute).
                # ib  > minute: early receipt, stays parked until intake.
                continue

            key = (batch, rcpt.minute)
            x = self._inbound_index[batch].x
            update = self.adaptive.apply_receipt(batch, x, rcpt.qualified)
            self._mark_applied(key, minute, update)

            entry = self._entry_by_key[key]
            entry["correction"] = bool(update["correction"])
            entry["model_update"] = update
            entry["status"] = STATUS_TRAINED
            entry["status_cn"] = STATUS_CN[STATUS_TRAINED]
            training = dict(entry)
            training["catchup"] = False
            block["trainings"].append(training)

        self.minute_log.append(block)
        # Convenient aliases for consumers/tests naming applied events.
        block["applied_receipts"] = block["trainings"]
        block["trained_receipts"] = block["trainings"]
        block["pending_receipts"] = block["early_receipts"]
        return block

    # ------------------------------------------------------------------
    def _mark_applied(self, key: Tuple[str, int], minute: int, update: dict) -> None:
        state = self.receipt_state[key]
        state["applied"] = True
        state["trained_minute"] = minute
        entry = self._entry_by_key.get(key)
        if entry is not None:
            entry["applied"] = True
            entry["trained"] = True
            entry["trained_minute"] = minute
            entry["training_minute"] = minute
            entry["actual_training_minute"] = minute
            entry["applied_minute"] = minute
            entry["status"] = STATUS_TRAINED
            entry["status_cn"] = STATUS_CN[STATUS_TRAINED]
            # phase-3 same-minute receipts already carry their own update;
            # phase-2 catch-up needs it back-filled onto the issue entry.
            if entry.get("model_update") is None:
                entry["model_update"] = update
                entry["correction"] = bool(update["correction"])

    def run_all(self) -> int:
        n = 0
        while not self.done:
            self.step()
            n += 1
        return n

    # ------------------------------------------------------------------
    def evaluation(self) -> dict:
        """Build per-batch rows and the four error lists.

        Truth is the *latest receipt recorded so far* for each batch.
        Predictions are the ones recorded at each batch's intake minute and
        are never retroactively re-graded.  Batches that have not arrived yet
        are reported as ``pending_inbound`` and never enter error lists.
        """
        rows: List[dict] = []
        lists = {
            "fixed": {WRONG_ACCEPT: [], WRONG_REJECT: []},
            "adaptive": {WRONG_ACCEPT: [], WRONG_REJECT: []},
        }
        counts = {
            "fixed": {
                WRONG_ACCEPT: 0, WRONG_REJECT: 0, "correct": 0, "pending": 0,
            },
            "adaptive": {
                WRONG_ACCEPT: 0, WRONG_REJECT: 0, "correct": 0, "pending": 0,
            },
        }

        for in_row in self.dataset.inbound:
            view = self.views[in_row.batch]
            arrived = view.arrived
            rcpt = self.latest.get(in_row.batch)
            item = {
                "batch": in_row.batch,
                "minute": in_row.minute,
                "inbound_minute": in_row.minute,
                "moisture": in_row.moisture,
                "whiteness": in_row.whiteness,
                "arrived": arrived,
                "pending_inbound": not arrived,
                "inbound_status": "arrived" if arrived else "pending_inbound",
                "inbound_status_cn": "已到厂" if arrived else "待入厂",
                "pred_fixed": None if view.pred_fixed is None else _pred_brief(view.pred_fixed),
                "pred_adaptive": None
                if view.pred_adaptive is None
                else _pred_brief(view.pred_adaptive),
                "receipt": None,
                "receipt_history": [
                    self._history_brief(r)
                    for r in self.history.get(in_row.batch, [])
                ],
                "error_fixed": None,
                "error_adaptive": None,
            }
            if rcpt is not None:
                hist = self.history.get(in_row.batch, [])
                label_changed = len(hist) > 1 and hist[0].qualified != hist[-1].qualified
                rcpt_state = self.receipt_state.get((in_row.batch, rcpt.minute), {})
                rcpt_applied = bool(rcpt_state.get("applied"))
                rcpt_trained_minute = rcpt_state.get("trained_minute")
                item["receipt"] = {
                    "minute": rcpt.minute,
                    "issue_minute": rcpt.minute,
                    "original_minute": rcpt.minute,
                    "trained_minute": rcpt_trained_minute,
                    "training_minute": rcpt_trained_minute,
                    "actual_training_minute": rcpt_trained_minute,
                    "applied_minute": rcpt_trained_minute if rcpt_applied else None,
                    "early": rcpt.minute < in_row.minute,
                    "applied": rcpt_applied,
                    "qualified": rcpt.qualified,
                    "label_cn": LABEL_CN[rcpt.qualified],
                    "revised": label_changed,
                    "repeat_count": len(hist),
                }

            if not arrived:
                rows.append(item)
                continue

            if rcpt is not None:
                for key, pred in (
                    ("fixed", view.pred_fixed),
                    ("adaptive", view.pred_adaptive),
                ):
                    if pred is None:
                        continue
                    err = _classify_error(pred["label"], rcpt.qualified)
                    item[f"error_{key}"] = err
                    if err is None:
                        counts[key]["correct"] += 1
                    else:
                        counts[key][err] += 1
                        lists[key][err].append(in_row.batch)
            else:
                # arrived and graded, but no receipt recorded yet
                for key in ("fixed", "adaptive"):
                    counts[key]["pending"] += 1

            rows.append(item)

        return {"rows": rows, "lists": lists, "counts": counts}

    def _history_brief(self, r: LabRow) -> dict:
        state = self.receipt_state.get((r.batch, r.minute), {})
        ib_minute = self.inbound_minute(r.batch)
        early = r.minute < ib_minute
        applied = bool(state.get("applied"))
        if applied:
            status = STATUS_TRAINED
        else:
            # Distinguish "still waiting for intake" from "superseded before
            # it was ever used".
            latest = self.latest.get(r.batch)
            if early and latest is not None and latest is not r:
                status = STATUS_SUPERSEDED
            else:
                # Parked receipt waiting for its batch's intake minute.
                status = STATUS_EARLY_PENDING
        return {
            "minute": r.minute,
            "issue_minute": r.minute,
            "original_minute": r.minute,
            "trained_minute": state.get("trained_minute"),
            "training_minute": state.get("trained_minute"),
            "applied_minute": state.get("trained_minute") if applied else None,
            "early": early,
            "applied": applied,
            "qualified": r.qualified,
            "label_cn": LABEL_CN[r.qualified],
            "status": status,
            "status_cn": STATUS_CN.get(status, ""),
        }

    # ------------------------------------------------------------------
    def state_dict(self) -> dict:
        ev = self.evaluation()
        recorded_receipts = sum(len(b["receipts"]) for b in self.minute_log)
        early_issued = sum(len(b.get("early_receipts", [])) for b in self.minute_log)
        catchup_count = sum(len(b.get("catchups", [])) for b in self.minute_log)
        pending_inbound_batches = sum(
            1 for v in self.views.values() if not v.arrived
        )
        # Receipts currently parked because their batch has not arrived.
        pending_early_receipts: List[dict] = []
        for batch, hist in self.history.items():
            ib_minute = self.inbound_minute(batch)
            if self.views[batch].arrived:
                continue
            for r in hist:
                rst = self.receipt_state.get((batch, r.minute), {})
                if not rst.get("applied"):
                    pending_early_receipts.append(
                        {
                            "batch": batch,
                            "minute": r.minute,
                            "issue_minute": r.minute,
                            "original_minute": r.minute,
                            "inbound_minute": ib_minute,
                            "qualified": r.qualified,
                            "label_cn": LABEL_CN[r.qualified],
                        }
                    )
        applied_receipts = self.adaptive.receipts_applied
        return {
            "loaded": True,
            "seed_samples": [
                {"moisture": s[0], "whiteness": s[1], "qualified": s[2]}
                for s in SEED_SAMPLES
            ],
            "dataset": {
                "inbound_name": self.dataset.inbound_name,
                "lab_name": self.dataset.lab_name,
                "inbound_count": len(self.dataset.inbound),
                "lab_count": len(self.dataset.lab),
            },
            "minutes": self.minutes,
            "played_minute_count": self.cursor,
            "total_minute_count": len(self.minutes),
            "current_minute": self.current_minute,
            "next_minute": self.next_minute,
            "done": self.done,
            # "processed" stays as the historical alias for recorded/issued
            # receipts visible in the log; "applied" counts only receipts that
            # actually trained the adaptive model.
            "processed_receipt_count": recorded_receipts,
            "recorded_receipt_count": recorded_receipts,
            "seen_receipt_count": recorded_receipts,
            "applied_receipt_count": applied_receipts,
            "trained_receipt_count": applied_receipts,
            "actually_trained_receipt_count": applied_receipts,
            "early_receipt_count": early_issued,
            "early_issued_count": early_issued,
            "catchup_count": catchup_count,
            "pending_inbound_batch_count": pending_inbound_batches,
            "pending_early_receipts": pending_early_receipts,
            "models": {
                "fixed": self.fixed.snapshot(),
                "adaptive": self.adaptive.snapshot(),
            },
            "lists": ev["lists"],
            "counts": ev["counts"],
            "batches": ev["rows"],
            "minute_log": self.minute_log,
        }


def _pred_brief(pred: dict) -> dict:
    return {
        "label": pred["label"],
        "label_name": pred["label_name"],
        "label_cn": pred["label_cn"],
        "tie": pred["tie"],
        "distance_qualified": pred["distance_qualified"],
        "distance_unqualified": pred["distance_unqualified"],
    }


def _classify_error(pred_label: int, truth: int) -> Optional[str]:
    if pred_label == QUALIFIED and truth != QUALIFIED:
        return WRONG_ACCEPT
    if pred_label != QUALIFIED and truth == QUALIFIED:
        return WRONG_REJECT
    return None
