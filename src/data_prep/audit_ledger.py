"""
Record of which test-split labels curators have audited, kept in audit_ledger.csv (checked into git, since unlike
everything under data/ it can't be regenerated).

Each row is a (case_id, doc_id) whose label of a given `kind` a curator checked, e.g. kind `negative` for a doc the
negatives audit (audit_negatives.py) showed because a model scored it above most of the case's test positives. The
ledger records coverage only: curators fix labels in Phoenix, so a doc fixed during an audit shows up as a positive in
the next DB dump, and the ledger never needs to be reconciled with the labels.

Each row also holds a hash of the doc's wording (text_hash) as of the DB dump it was audited on. An audit only counts
while the doc's text still matches it: a re-crawl that changes the wording can add or remove the case's evidence, so
the doc goes back to unaudited ('stale') until it's audited again, which appends a row with the new hash.

Consumers:
- audit_negatives.py hides docs audited on their current text, so auditing a new model's flagged docs only covers new
  ones, and shows stale ones again
- make_classification_datasets.load_docs adds an `audited` column (the row's label was checked on its current text)
- sent_spans.thresholds reports, per operating point, the share of test negatives above the threshold that are audited
- make_classification_datasets.run checks every ledger doc is still in the test split
"""

import hashlib
import html
import logging
import re
from collections.abc import Iterable
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from src import utils

logger = logging.getLogger(__name__)

LEDGER_PATH = Path(__file__).parent / "audit_ledger.csv"
COLUMNS = ["case_id", "doc_id", "kind", "text_hash", "model_version", "db_dump", "marked_on"]
# The doc label that was audited, matching the doc datasets' `label` values
KINDS = {"negative"}
TAG_RE = re.compile(r"<[^>]+>")
NON_WORD_RE = re.compile(r"[\W_]+")


def text_hash(text: str) -> str:
    """
    Fingerprint of a doc's wording: its letters and digits, lowercased, once tags and entities are stripped. Markup,
    whitespace and punctuation changes between crawls leave it unchanged. Running utils.preprocess_doc_text first
    (a no-op on already-preprocessed text) makes it the same for a dump's raw doc text and the doc datasets' text.
    """
    words = NON_WORD_RE.sub("", html.unescape(TAG_RE.sub(" ", utils.preprocess_doc_text(text))).lower())
    return hashlib.sha256(words.encode()).hexdigest()[:16]


def load() -> pd.DataFrame:
    if not LEDGER_PATH.exists():
        return pd.DataFrame({col: pd.Series(dtype="int64" if col.endswith("_id") else "object") for col in COLUMNS})
    return pd.read_csv(
        LEDGER_PATH, dtype={"case_id": "int64", "doc_id": "int64", "text_hash": str, "model_version": str}
    )


def audit_status(kind: str, case_ids: Iterable[int], doc_ids: Iterable[int], texts: Iterable[str]) -> np.ndarray:
    """
    :param texts: each doc's current text (a dump's raw text or the doc datasets' text; see text_hash)
    :return: per (case_id, doc_id), "audited" if its `kind` label was audited on its current text, "stale" if only on
        earlier text, otherwise ""
    """
    ledger = load()
    ledger = ledger[ledger.kind == kind]
    hashes = ledger.groupby([ledger.case_id.astype(int), ledger.doc_id.astype(int)]).text_hash.agg(set).to_dict()
    status = []
    for case_id, doc_id, text in zip(case_ids, doc_ids, texts):
        audited_hashes = hashes.get((int(case_id), int(doc_id)))
        # Only hash the few docs in the ledger
        if audited_hashes is None:
            status.append("")
        else:
            status.append("audited" if isinstance(text, str) and text_hash(text) in audited_hashes else "stale")
    return np.array(status, dtype=object)


def add(
    case_ids: Iterable[int], doc_ids: Iterable[int], texts: Iterable[str], kind: str, model_version: str, db_dump: str
) -> int:
    """
    Appends audited (case_id, doc_id) pairs, with a hash of the text they were audited on. Pairs already audited on
    the same text are skipped, keeping their first audit's provenance, so marking a case twice is a no-op.
    :param texts: each doc's text in `db_dump`
    :param model_version: the model whose audit page showed the docs
    :param db_dump: the DB dump that page was built from
    :return: the number of rows added
    """
    if kind not in KINDS:
        raise ValueError(f"Unknown audit kind {kind!r}, expected one of {sorted(KINDS)}")
    ledger = load()
    existing = set(zip(ledger.case_id.astype(int), ledger.doc_id.astype(int), ledger.kind, ledger.text_hash))
    new_keys = sorted({(int(c), int(d), kind, text_hash(t)) for c, d, t in zip(case_ids, doc_ids, texts)} - existing)
    if not new_keys:
        return 0
    rows = pd.DataFrame(new_keys, columns=["case_id", "doc_id", "kind", "text_hash"]).assign(
        model_version=model_version, db_dump=db_dump, marked_on=date.today().isoformat()
    )
    pd.concat([ledger, rows], ignore_index=True)[COLUMNS].to_csv(LEDGER_PATH, index=False)
    logger.info(f"Added {len(new_keys)} {kind} audits to {LEDGER_PATH}")
    return len(new_keys)
