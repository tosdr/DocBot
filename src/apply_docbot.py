import json
import logging
import os
import pickle
import re
import sqlite3
import tempfile
import time
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path

import boto3
import pandas as pd
import spacy
import torch
from botocore.client import Config as BotoConfig
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src import apply_local, aws_auth, inference, phoenix, utils
from src.data_prep import make_classification_datasets
from src.inference import MODEL_VERSION
from src.quote_locator import QuoteLocator
from src.sent_spans import AVOID_CASE_IDS

"""
Script run weekly within ToS;DR to apply our case models to any recently crawled privacy/terms documents.
Uses Phoenix API enpoints (phoenix.py) to retrieve docs and points, and to POST new points.
"""

here = Path(__file__).parent
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
# logging.getLogger('src').setLevel(logging.DEBUG)

MODEL_S3_BUCKET = "tosdr-training"
AWS_REGION = "us-east-1"
BOTO_CONFIG = BotoConfig(
    connect_timeout=30,  # seconds for the initial connection
    read_timeout=180,  # seconds for reading data from an established connection
    retries={"mode": "standard", "max_attempts": 12},  # 'standard' mode offers exponential backoff
    region_name=AWS_REGION,
)

DOCBOT_USER_ID = 21032

# Current peft writes adapter weights as safetensors; models trained with older peft versions (v3) have a .bin
ADAPTER_WEIGHTS_FILENAMES = ["adapter_model.safetensors", "adapter_model.bin"]

# Batch size for flushing docbot records to API
DOCBOT_RECORD_BATCH_SIZE = 50

# Point statuses that don't stand for their case on their doc. Every other status (approved, pending,
# changes-requested, approved-not-found, pending-not-found, ...) does: the point is live. pyapi already leaves out
# deleted points; local DB dumps don't
NON_CLAIMING_STATUSES = {"declined", "draft", "deleted"}
# A live docbot point with one of these statuses hasn't been acted on by a curator (a curator's edit makes them its
# author), so it's revisable: whichever model version runs keeps, replaces or retracts it. Every other live point is
# anchored, and docbot leaves it alone
REVISABLE_STATUSES = {"pending", "pending-not-found"}
# The point fields run_case uses. Also gives the points DataFrame its columns for a case without points
POINT_COLUMNS = ["id", "document_id", "service_id", "user_id", "docbot_version", "status", "quote_text", "quote_start"]
# Why docbot retracted a point, kept on it as its point_change
RETRACT_REASONS = {
    "redundant": "the document has another point for this case",
    "sibling": "another of the service's documents has a point for this case",
    "unusable": "the document's text is empty or not in English",
    "notfound": "no quote in the document's current text scored above the threshold",
    "duplicate": "another Docbot point on the document has the same quote",
}

LOG_DIR = here / "../logs"
DOC_CACHE_LOC = here / "../data/docbot_doc_cache.sqlite"


def get_results_dir(timestamp):
    return here / f"../data/results/{timestamp}"


class DocStore:
    """
    Docs with precomputed language, HTML-free content and sentence boundaries, keyed by (doc ID, text version).

    Look docs up by the text version the doc list gives. A fetched doc is stored under its own text_version, which is
    newer than the one asked for if the doc was recrawled since the doc list was taken; callers should record
    doc["text_version"], the text actually analyzed.
    """

    def __init__(self, local_data: bool, phoenix_client):
        logger.info("Loading spacy model")
        # Minimal pipeline for sentence splitting
        self.spacy_model = spacy.load("en_core_web_md", disable=["attribute_ruler", "lemmatizer", "ner"])

        self.local_data = local_data
        self.phoenix_client = phoenix_client
        if self.local_data:
            # Non-clean version to match the DB. Only loaded in local mode -- the pkl isn't baked into Docker images.
            self.local_docs = pd.read_pickle(here / f"../data/db_dumps/{apply_local.LOCAL_DUMP_VERSION}/documents.pkl")

        # Since we plan to use one machine we can just keep docs in memory here. If we scale up to a big cluster we can
        # have them share a cache.
        # Update: since fetching/prepping docs is the slowest step, and we're seeing intermittent crashes from API DNS
        # failures, docs are also cached on disk so they're preserved across restarts (non-local only). sqlite writes
        # each doc once, in a transaction, so a crash mid-write can't corrupt the cache.
        self.docs: dict[tuple[int, str | None], dict | None] = dict()
        self.cache_db = None
        if not self.local_data:
            self.cache_db = sqlite3.connect(DOC_CACHE_LOC)
            # The key is the JSON of [doc ID, text version], since text_version can be null
            self.cache_db.execute("CREATE TABLE IF NOT EXISTS docs (key TEXT PRIMARY KEY, doc BLOB)")
            for key, doc in self.cache_db.execute("SELECT key, doc FROM docs"):
                self.docs[tuple(json.loads(key))] = pickle.loads(doc)
            logger.info(f"Loaded {len(self.docs)} cached docs from {DOC_CACHE_LOC}")

    def get(self, doc_id: int, text_version: str | None) -> dict | None:
        """The doc, or None if it no longer exists. Fetched unless it's cached at `text_version`"""
        key = (doc_id, text_version)
        if key in self.docs:
            return self.docs[key]
        return self._fetch([key])[0]

    def fetch_batch(self, keys: list[tuple[int, str | None]], batch_size: int = 5, desc: str | None = None):
        """
        Fetch the docs not cached at the given text versions, in parallel with small batch size to avoid API overload.
        :param keys: (doc ID, text version) tuples
        :param desc: shows a progress bar with this description
        """
        to_fetch = [key for key in keys if key not in self.docs]
        for i in tqdm(range(0, len(to_fetch), batch_size), desc=desc, disable=desc is None or not to_fetch):
            self._fetch(to_fetch[i : i + batch_size])

    def _fetch(self, keys: list[tuple[int, str | None]]) -> list[dict | None]:
        with ThreadPoolExecutor(max_workers=len(keys)) as executor:
            docs = list(executor.map(lambda key: self.fetch_doc(key[0]), keys))

        rows = []
        for (doc_id, text_version), doc in zip(keys, docs):
            # Store under the version actually fetched. A doc that no longer exists has none, so it goes under the
            # requested one
            key = (doc_id, text_version if doc is None else doc["text_version"])
            self.docs[key] = doc
            rows.append((json.dumps(key), pickle.dumps(doc)))
        if self.cache_db is not None:
            with self.cache_db:  # Commits
                self.cache_db.executemany("INSERT OR REPLACE INTO docs VALUES (?, ?)", rows)
        return docs

    def fetch_doc(self, doc_id):
        if self.local_data:
            doc = self.local_docs.loc[doc_id].to_dict()
        else:
            doc = self.phoenix_client.get_doc(int(doc_id))

        # Precompute language, HTML-free content, and sentence boundaries
        if doc is not None and doc["text"] is not None:
            content = utils.preprocess_doc_text(doc["text"])
            doc["content"] = content
            doc["lang"] = inference.detect_lang(content)

            if doc["lang"] == "en":
                # Spacy has a default limit of 1mil characters. This can be increased, but probably safest to have a ceiling
                spacy_doc = self.spacy_model(content[:1000000])
                sents = list(filter(lambda sent: sent.text != "" and not sent.text.isspace(), spacy_doc.sents))
                sent_boundaries = list(sorted(map(lambda s: s.start_char, sents)))
                doc["sent_boundaries"] = sent_boundaries

        return doc


@contextmanager
def s3_fileobj(bucket, key, s3_client):
    obj = s3_client.get_object(Bucket=bucket, Key=key)
    yield BytesIO(obj["Body"].read())


def load_peft_model(case_id, base_model, local_models):
    if local_models:
        peft_model_loc = apply_local.peft_path(case_id)
        logger.info(f"Initializing PEFT adapter from {peft_model_loc}")
    else:
        # Credentials come from the process-wide assumed-role session (auto-refreshing), so a fresh client here
        # is always valid no matter how long earlier cases took
        s3_client = boto3.client("s3", config=BOTO_CONFIG)

        tmpdir = tempfile.TemporaryDirectory()
        logger.info(f"Pulling PEFT adapter from: s3://{MODEL_S3_BUCKET}/{MODEL_VERSION}/{case_id}/")

        def download(filename):
            with s3_fileobj(MODEL_S3_BUCKET, f"{MODEL_VERSION}/{case_id}/{filename}", s3_client) as f:
                with open(f"{tmpdir.name}/{filename}", "wb") as to_file:
                    to_file.write(f.read())

        download("adapter_config.json")
        for weights_filename in ADAPTER_WEIGHTS_FILENAMES:
            try:
                download(weights_filename)
                break
            except s3_client.exceptions.NoSuchKey:
                continue
        else:
            raise FileNotFoundError(f"No adapter weights for case {case_id} (tried {ADAPTER_WEIGHTS_FILENAMES})")
        peft_model_loc = tmpdir.name

        # The thresholds menu ships alongside the adapters; cache it where inference.get_threshold() looks.
        # Model versions predating thresholds.json (inference.LEGACY_THRESHOLD_VERSIONS) fall back to the legacy
        # inference.THRESHOLDS dict; for any other version, get_threshold() refuses a case without one.
        try:
            with s3_fileobj(MODEL_S3_BUCKET, f"{MODEL_VERSION}/{case_id}/thresholds.json", s3_client) as f:
                local_dir = inference.model_dir(case_id)
                local_dir.mkdir(parents=True, exist_ok=True)
                with open(local_dir / "thresholds.json", "wb") as to_file:
                    to_file.write(f.read())
        except s3_client.exceptions.NoSuchKey:
            logger.info(f"No thresholds.json in S3 for case {case_id}")

    model = PeftModel.from_pretrained(base_model, peft_model_loc)
    # https://github.com/huggingface/peft/issues/217#issuecomment-1506224612
    # pyrefly: ignore[not-callable]  # merge_and_unload is delegated via PeftModel.__getattr__
    return model.merge_and_unload()


def run_case(
    case_id: int,
    local_models: bool,
    local_data: bool,
    dont_post: bool,
    doc_list: list[tuple[int, str]],
    doc_store,
    phoenix_client,
    batch_size: int,
    device: str,
    skip_point_check: bool = False,
    tokenizer=None,
):
    """
    Applies the case's model to each doc not yet visited at its current text version, and revises docbot's pending
    points for the case (REVISABLE_STATUSES) as it goes:
    - A doc with an anchored point for the case is skipped, and docbot's points on it retracted as redundant.
    - A doc whose service has a settled claim on the case on another doc (an anchored point, or a revisable point this
      model version stands behind) is skipped, and docbot's points on it retracted.
    - If no quote scores above the threshold, or the text is empty or not English, docbot's points are retracted.
    - If one does and a pending docbot point has the same quote (ignoring HTML, whitespace and case), it's kept, else a
      new point replaces docbot's points on the doc. Either way the service's claim is settled.
    Writes are guarded server-side: one that conflicts with changes since the doc and points were read (a recrawl, a
    curator's review) writes nothing, and the doc isn't marked visited, so the next run looks again.

    :param local_models: If True loads PEFT adapters from `data/models/`, else pulls from S3
    :param local_data: If True gets docs and points via local DB dumps, otherwise hits the phoenix API
    :param dont_post: Don't POST results (new points, retractions and docbot records) to phoenix, just run locally.
        Results are counted as if they had been
    :param doc_list: (Doc ID, text version) tuples, listed recently: a doc is fetched unless it's cached at that version
    :param skip_point_check: Ignore existing points (used for local inference)
    :return: result counts (per doc: skip_*, ran_found, ran_notfound, conflict; per point: points_kept,
        points_created, points_replaced, points_retracted_*), scores by doc ID, mean prefilter rate

    The score threshold deciding whether a new pending point is created comes from inference.get_threshold(),
    resolved after model artifacts are pulled (thresholds.json is fetched alongside the adapters).
    """
    points = pd.DataFrame(columns=POINT_COLUMNS)
    if not skip_point_check:
        if local_data:
            local_points = pd.read_pickle(here / f"../data/db_dumps/{apply_local.LOCAL_DUMP_VERSION}/points.pkl")
            points = local_points[local_points.case_id == case_id].copy()
        else:
            points_list = phoenix_client.get_points_for_case(case_id)
            # Turn list of dicts into a dataframe, to match the access pattern when local_data is True
            points = pd.DataFrame(points_list, columns=POINT_COLUMNS)
        logger.info(f"Found {len(points)} points")
        # Points document_id is a float, we'll want to turn it into a int for comparison (ideally this should be done upstream)
        points["document_id"] = points.document_id.apply(lambda doc_id: None if pd.isna(doc_id) else int(doc_id))
    else:
        assert dont_post, "Are you sure existing points should be ignored?"

    live = points[~points.status.isin(NON_CLAIMING_STATUSES)]
    is_revisable = (live.user_id == DOCBOT_USER_ID) & live.status.isin(REVISABLE_STATUSES) & live.document_id.notna()
    revisable_by_doc = {int(doc_id): doc_points for doc_id, doc_points in live[is_revisable].groupby("document_id")}
    anchored = live[~is_revisable]
    anchored_doc_ids = {int(doc_id) for doc_id in anchored.document_id.dropna()}
    declined = points[points.status == "declined"]
    declined_by_doc = {int(doc_id): doc_points for doc_id, doc_points in declined.groupby("document_id")}
    # An empty DataFrame with the same columns as points.
    no_points = points.iloc[:0]

    if local_data:
        visited_docs = set()
    else:
        # pyapi returns each doc's latest record, so a doc is visited only if that one has the doc's current text
        # version: a doc whose text reverted to an earlier version is looked at again
        visited_docs = phoenix_client.get_docbot_records(case_id, MODEL_VERSION)
        logger.info(f"{len(visited_docs)} records found for case {case_id} version {MODEL_VERSION}")

    # Services with a settled claim on the case. Their other docs are skipped, and docbot's points on those retracted:
    # curators have mostly kept one point per case per service and decline valid points on a service's other docs, so
    # suggesting them wastes curation effort. Settled are services with an anchored point for the case, and those with a
    # revisable point on a doc this model version has visited at its current text version: that visit kept the point or
    # created it, and retracted any others on the doc. Points this run keeps or creates are added as it goes, so a
    # service ends up with at most one.
    # Docbot's other points don't settle a claim yet: a doc earlier in the order could retract them.
    # TODO: if we decide a case's evidence should be annotated on every doc of a service it applies to, delete
    #  `settled_services` and its uses below. Skipped docs aren't marked visited, so the next run scores them. Also undo
    #  the matching dataset exclusions (make_classification_datasets.case_service_doc_ids), which treat these docs as
    #  unlabeled for the case, then rebuild the datasets, retrain and recompute thresholds.
    listed_versions = dict(doc_list)
    settled_services = {int(service_id) for service_id in anchored.service_id.dropna()}
    for doc_id, doc_points in revisable_by_doc.items():
        if doc_id in listed_versions and (doc_id, listed_versions[doc_id]) in visited_docs:
            settled_services |= {int(service_id) for service_id in doc_points.service_id.dropna()}
    logger.info(
        f"{len(settled_services)} services have a settled claim on the case, {len(revisable_by_doc)} docs have Docbot "
        f"points to revise"
    )
    # Docs with points to revise go first, so their points are kept or replaced before a sibling doc can claim the
    # service (which would retract them)
    doc_list = sorted(doc_list, key=lambda key: key[0] not in revisable_by_doc)

    # Model loading
    prefilter_kwargs = inference.load_prefilter_kwargs(case_id)
    # Base model must be loaded fresh each case because merge_and_unload() permanently modifies weights
    base_model = AutoModelForSequenceClassification.from_pretrained(inference.BASE_MODEL_NAME)
    model = load_peft_model(case_id, base_model, local_models)
    model = model.to(device)
    threshold = inference.get_threshold(case_id)
    logger.info(f"Using threshold {threshold:.4f} (operating point {inference.DEFAULT_OPERATING_POINT})")
    # Tokenizer can be reused across cases (passed from run_all_cases)
    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(inference.BASE_MODEL_NAME)

    # In theory this should let us test how big we can make our batches, though I've noticed it can still run OOM
    inference.test_gpu_memory(batch_size, model, device, tokenizer.model_max_length)

    # Maps from string status (found, not found, skipped, etc.) to a count for how many docs had that status, and from
    # what happened to points (kept, created, ...) to how many
    result_counts = defaultdict(int)
    # Maps from a doc ID to a dict with score, best_start_char, best_end_char, filter_rate
    result_scores = dict()
    prefilter_rates = []

    # Batch docbot records to reduce API calls
    docbot_records_pending: list[dict] = []

    def _flush_docbot_records():
        """Flush pending docbot records to API."""
        if docbot_records_pending and not dont_post:
            phoenix_client.add_docbot_records(docbot_records_pending)
            docbot_records_pending.clear()

    def _visited_record(doc_id: int, doc: dict, **scores) -> dict:
        """A docbot record marking the doc visited at the text version that was analyzed, which is newer than the doc
        list's if the doc was recrawled since it was listed"""
        return {
            "case_id": case_id,
            "document_id": doc_id,
            "text_version": doc["text_version"],
            "docbot_version": MODEL_VERSION,
            **scores,
        }

    def _retract(doc_id: int, doc_points: pd.DataFrame, reason: str, expected_text_version: str | None) -> bool:
        """
        Retracts docbot's points on the doc
        :param expected_text_version: the doc's text version as docbot knows it
        :return: False if it conflicted with a change since they were read (and nothing was retracted)
        """
        if doc_points.empty:
            return True
        point_change = f"Retracted by Docbot {MODEL_VERSION}: {RETRACT_REASONS[reason]}"
        point_ids = [int(point_id) for point_id in doc_points.id]
        if not dont_post and not phoenix_client.retract_docbot(
            DOCBOT_USER_ID, doc_id, point_ids, point_change, expected_text_version
        ):
            result_counts["conflict"] += 1
            return False
        logger.info(f"\n🗑️ Doc {doc_id}: retracted Docbot point(s) {point_ids}, {RETRACT_REASONS[reason]}")
        result_counts[f"points_retracted_{reason}"] += len(point_ids)
        return True

    def _create_point(
        doc_id: int, doc: dict, best_start: int, best_end: int, score: float, supersedes: pd.DataFrame
    ) -> bool:
        """
        Creates a pending point for the span, replacing docbot's points `supersedes` on the doc
        :return: False if it conflicted with a change since the doc and its points were read (and nothing was written)
        """
        supersedes_ids = [int(point_id) for point_id in supersedes.id]
        if not dont_post:
            point_id = phoenix_client.add_point(
                case_id,
                DOCBOT_USER_ID,
                doc_id,
                doc["service_id"],
                doc["url"],
                f"Created by Docbot version {MODEL_VERSION}",
                # Quote using the original text (with HTML) as opposed to doc['content'], which has the same offsets
                doc["text"][best_start:best_end],
                best_start,
                best_end,
                MODEL_VERSION,
                score,
                expected_text_version=doc["text_version"],
                supersedes=supersedes_ids,
            )
            if point_id is None:
                result_counts["conflict"] += 1
                return False
        if supersedes_ids:
            logger.info(f"\n🔁 Doc {doc_id}: replaced Docbot point(s) {supersedes_ids}, a different quote was found")
        result_counts["points_created"] += 1
        result_counts["points_replaced"] += len(supersedes_ids)
        return True

    def _needs_doc(key: tuple[int, str | None]) -> bool:
        """Whether the loop below fetches the doc"""
        return key not in visited_docs and key[0] not in anchored_doc_ids

    # Fetch docs in batches as we process (go easy on server, fail fast)
    doc_fetch_batch_size = 5
    with tqdm(total=len(doc_list)) as pbar:
        for i, (doc_id, text_version) in enumerate(doc_list):
            if i != 0:
                pbar.update(1)
                pbar.set_description(str(dict(result_counts)))
            try:
                # Prefetch next batch of docs at the start of each batch, leaving out the ones that won't be fetched
                if i % doc_fetch_batch_size == 0:
                    batch = [key for key in doc_list[i : i + doc_fetch_batch_size] if _needs_doc(key)]
                    doc_store.fetch_batch(batch, batch_size=doc_fetch_batch_size)

                if (doc_id, text_version) in visited_docs:
                    logger.debug(f"Skipping {doc_id, text_version}")
                    result_counts["skip_visited"] += 1
                    continue

                doc_revisable = revisable_by_doc.get(doc_id, no_points)
                if doc_id in anchored_doc_ids:
                    # Another point stands for the case on this doc, so there's no need to apply the model, and
                    # docbot's points here are redundant. Don't mark visited because point statuses can change.
                    # We could probably mark visited if there are approved points, but it's not a big deal to keep
                    # re-checking
                    logger.debug(f"Skipping doc {doc_id}, it has an anchored point for the case")
                    # The doc isn't fetched, so this is the listed text version
                    _retract(doc_id, doc_revisable, "redundant", text_version)
                    result_counts["skip_points"] += 1
                    continue

                doc = doc_store.get(doc_id, text_version)
                if doc is None:
                    # Edge case that should only come up when the original GET all doc IDs call returns some ID that can no
                    # longer be retrieved from phoenix. Don't mark it as visited.
                    result_counts["skip_notfound"] += 1
                    continue

                empty = "text" not in doc or doc["text"] is None or doc["content"].strip() == ""
                if empty or doc["lang"] != "en":
                    result_counts["skip_empty" if empty else "skip_non_en"] += 1
                    # Docbot can't stand behind its points on this text. If it changes, the next run looks again.
                    # Otherwise mark visited, so we don't re-consider it next time
                    if _retract(doc_id, doc_revisable, "unusable", doc["text_version"]):
                        docbot_records_pending.append(_visited_record(doc_id, doc))
                    continue

                if not skip_point_check:
                    if int(doc["service_id"]) in settled_services:
                        # Not marked visited, for the same reason as above (and see the TODO on settled_services)
                        _retract(doc_id, doc_revisable, "sibling", doc["text_version"])
                        result_counts["skip_sibling"] += 1
                        continue

                    # Mark declined points as offlimits, so those character spans don't get suggested again. Phoenix
                    # doesn't re-anchor declined points when a doc's text changes, so their stored offsets can be
                    # stale: find each quote in the current text the way phoenix finds other points' quotes. A
                    # declined point without quote_text can't be checked against the text, so it isn't trusted.
                    # TODO if a declined point was ever "quote not found", technically we shouldn't mark it offlimit here
                    # This might only be possible to know using the `versions` table
                    locator = QuoteLocator(doc["text"])
                    off_limits = []
                    for point in declined_by_doc.get(doc_id, no_points).itertuples():
                        stored_start = None if pd.isna(point.quote_start) else int(point.quote_start)
                        location = locator.locate(point.quote_text, stored_start=stored_start)
                        if location is not None:
                            off_limits.append(location)
                else:
                    off_limits = []

                ret = inference.apply_sent_span_model(
                    doc["content"],
                    doc["sent_boundaries"],
                    prefilter_kwargs,
                    tokenizer,
                    model,
                    batch_size,
                    device,
                    off_limits,
                )
                scores = dict()
                success = False
                if ret is not None:
                    score, best_start, best_end, _, filter_rate = ret
                    prefilter_rates.append(filter_rate)
                    result_scores[doc_id] = {
                        "score": score,
                        "best_start": best_start,
                        "best_end": best_end,
                        "filter_rate": filter_rate,
                    }
                    scores = dict(char_start=best_start, char_end=best_end, ml_score=score)
                    # TODO we shouldn't suggest case 216 if it conflicts with case 220; maybe other high-level rules
                    # or should we handle this downstream, either in curator guide (/suggestion in UI) or in grading?
                    # If we want to handle it here, things might get tricky since we're decoupling reaching this point
                    # vs POSTing results (we could always resolve these overlaps later before posting)
                    success = score >= threshold
                # ret is None in the edge case that the entire document is off limits, so there's nothing to return
                result_counts["ran_found" if success else "ran_notfound"] += 1

                if not success:
                    if _retract(doc_id, doc_revisable, "notfound", doc["text_version"]):
                        docbot_records_pending.append(_visited_record(doc_id, doc, **scores))
                else:
                    logger.info(
                        f"\n✅ Doc {doc_id} scored {score:.3f} with span:\n{doc['content'][best_start:best_end]}"
                    )
                    same_quote = find_same_quote(doc_revisable, doc["text"][best_start:best_end])
                    if same_quote is not None:
                        # Leave it be, retracting any other docbot points on the doc
                        others = doc_revisable[doc_revisable.id != same_quote]
                        succeeded = _retract(doc_id, others, "duplicate", doc["text_version"])
                        result_counts["points_kept"] += succeeded
                    else:
                        succeeded = _create_point(doc_id, doc, best_start, best_end, score, doc_revisable)
                    if succeeded:
                        # The point covers the service's other docs too. Also without posting, so dry runs match
                        # production
                        settled_services.add(int(doc["service_id"]))
                        docbot_records_pending.append(_visited_record(doc_id, doc, **scores))
                        # Save the record now instead of risking it with the rest of the batch
                        _flush_docbot_records()

                # Periodic flush to ensure progress is saved
                if len(docbot_records_pending) >= DOCBOT_RECORD_BATCH_SIZE:
                    _flush_docbot_records()
            except Exception as e:
                # Flush pending records before re-raising to preserve progress
                _flush_docbot_records()
                raise RuntimeError(f"Issue processing doc {doc_id} text_version {text_version} case {case_id}") from e

    # Final flush after loop completes
    _flush_docbot_records()

    return (
        result_counts,
        result_scores,
        sum(prefilter_rates) / len(prefilter_rates) if len(prefilter_rates) > 0 else 0.0,
    )


def find_same_quote(doc_points: pd.DataFrame, quote: str) -> int | None:
    """
    The ID of a pending point among `doc_points` whose quote matches `quote` ignoring HTML tags, whitespace and case,
    as phoenix matches a point's quote to a doc's new text. Not-found points are left out: their offsets are stale
    """
    normalized = QuoteLocator.normalize(quote)[0]
    for point in doc_points[doc_points.status == "pending"].itertuples():
        if isinstance(point.quote_text, str) and QuoteLocator.normalize(point.quote_text)[0] == normalized:
            return int(point.id)
    return None


def get_all_docs(local_data, phoenix_client, doc_store: DocStore) -> list[tuple[int, str | None]]:
    """(Doc ID, text version) tuples, sorted by doc ID"""
    if local_data:
        # Non-clean version to match the DB
        # ids = pd.read_pickle(here / f'../data/db_dumps/{apply_local.LOCAL_DUMP_VERSION}/documents.pkl').id.values

        # Temporary override: instead of the full docs table from the DB dump, I'd like to use this script to find true
        # negatives from the doc dataset.
        doc_datasets: dict[int, pd.DataFrame] = make_classification_datasets.load_docs()
        ids = set()
        for case_id in doc_datasets:
            negatives = doc_datasets[case_id][doc_datasets[case_id].label == "negative"]
            ids |= set(negatives.id_doc)

        # The dump's own text versions, so DocStore finds its docs cached under the versions listed here
        dump_versions = doc_store.local_docs.text_version
        return [(int(i), dump_versions.get(i)) for i in sorted(ids)]
    else:
        return sorted(phoenix_client.get_docs())


def list_case_models_s3(s3_client) -> list[int]:
    """
    Cases with a model under MODEL_VERSION in S3. Past the legacy versions, a case also needs its thresholds.json:
    train.py uploads adapters before thresholds.py has picked their thresholds, and those cases mustn't be served yet.
    """
    filenames_by_case = defaultdict(set)
    paginator = s3_client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=MODEL_S3_BUCKET, Prefix=f"{MODEL_VERSION}/"):
        for obj in page.get("Contents", []):
            match = re.match(rf"^{MODEL_VERSION}/(\d+)/([^/]+)$", obj["Key"])
            if match is not None:
                filenames_by_case[int(match.group(1))].add(match.group(2))

    needs_thresholds = MODEL_VERSION not in inference.LEGACY_THRESHOLD_VERSIONS
    case_ids = []
    for case_id, filenames in sorted(filenames_by_case.items()):
        if not filenames & set(ADAPTER_WEIGHTS_FILENAMES):
            continue
        if needs_thresholds and "thresholds.json" not in filenames:
            logger.warning(f"Skipping case {case_id}: its model has no thresholds.json in S3 yet")
            continue
        if case_id in AVOID_CASE_IDS:
            continue
        case_ids.append(case_id)
    return case_ids


def save_results(case_result_scores, case_result_counts, results_dir, s3_client, timestamp):
    for obj, name in [(case_result_scores, "result_scores"), (case_result_counts, "result_counts")]:
        # Save locally
        pickle.dump(obj, open(results_dir / f"{name}.pkl", "wb"))

        # Save to s3, optionally
        if s3_client is not None:
            buffer = BytesIO()
            pickle.dump(obj, buffer)
            buffer.seek(0)
            s3_key = f"infer/{timestamp}/{name}.pkl"
            logger.info(f"Uploading to s3://{MODEL_S3_BUCKET}/{s3_key}")
            s3_client.upload_fileobj(buffer, MODEL_S3_BUCKET, s3_key, ExtraArgs={"ContentType": "application/x-binary"})


def run_all_cases(
    limit: int,
    local_models: bool,
    local_data: bool,
    dont_post: bool,
    batch_size: int,
    device: str,
    skip_point_check: bool = False,
):
    start_s = time.time()
    LOG_DIR.mkdir(exist_ok=True)
    logger.addHandler(logging.FileHandler(LOG_DIR / f"{int(start_s)}.log"))
    logger.info(f"Starting at {int(start_s)}")

    phoenix_client = None if (local_data and dont_post) else phoenix.Client()

    s3_client = None
    if not dont_post or not local_models:
        s3_client = boto3.client("s3", config=BOTO_CONFIG)

    # Load a list of case IDs
    if local_models:
        case_id_strs = filter(lambda f: f.isdigit(), os.listdir(apply_local.LOCAL_PEFT_PATH))
        case_ids = list(sorted(list(map(int, case_id_strs))))
    else:
        case_ids = list_case_models_s3(s3_client)

    logger.info(f"Found {len(case_ids)} case IDs: {case_ids}")

    doc_store = DocStore(local_data, phoenix_client)

    doc_list = get_all_docs(local_data, phoenix_client, doc_store)
    logger.info(f"Found {len(doc_list)} docs")
    if limit:
        case_ids = [134]
        # case_ids = case_ids[:25]
        doc_list = doc_list[:limit]
        logger.info(f"Limiting to {len(doc_list)} docs, cases {case_ids}")

    # Load tokenizer once and reuse across all cases (same for all BERT-based models)
    logger.info("Loading tokenizer")
    tokenizer = AutoTokenizer.from_pretrained(inference.BASE_MODEL_NAME)

    total_result_counts = defaultdict(int)
    # Maps from case ID to status to count
    case_result_counts: dict[int, dict[str, int]] = dict()
    # Maps from case ID to doc ID to a score dict (score, best_start, best_end, filter_rate)
    case_result_scores: dict[int, dict[int, dict]] = dict()
    timestamp_key = int(start_s)
    results_dir = get_results_dir(timestamp_key)
    results_dir.mkdir(exist_ok=True, parents=True)

    for case_idx, case_id in enumerate(case_ids):
        logger.info(f"====================== Case {case_id} ({case_idx}/{len(case_ids)}) ========================")
        case_start_s = time.time()

        if case_idx > 0 and not local_data:
            # Inference can run for days, so re-list docs for each case: a doc recrawled since the last listing has a
            # new text version, which DocStore fetches instead of serving its cached text
            doc_list = get_all_docs(local_data, phoenix_client, doc_store)
            doc_list = doc_list[:limit] if limit else doc_list

        result_counts, result_scores, mean_prefilter_rate = run_case(
            case_id,
            local_models,
            local_data,
            dont_post,
            doc_list,
            doc_store,
            phoenix_client,
            batch_size,
            device,
            tokenizer=tokenizer,
            skip_point_check=skip_point_check,
        )
        for result, count in result_counts.items():
            total_result_counts[result] += count
        case_result_counts[case_id] = result_counts
        case_result_scores[case_id] = result_scores

        logger.info(f"Case {case_id} took {time.time() - case_start_s:.2f} seconds to process")
        logger.info(f"Mean filter rate for TF-IDF prefilter: {100 * mean_prefilter_rate:.2f}%")
        logger.info(f"Results:\n\t{dict(result_counts)}")
        if len(result_scores) > 0:
            pred_scores = [d["score"] for d in result_scores.values()]
            logger.info(f"Prediction scores:\n{pd.Series(pred_scores).describe()}")

        # Serialize latest results in case of crash. The assumed-role session auto-refreshes, so the s3_client
        # created at startup stays valid past the old 12-hour credential limit.
        save_results(
            case_result_scores, case_result_counts, results_dir, None if dont_post else s3_client, timestamp_key
        )

    end_s = time.time()
    logger.info(f"Ending at {int(end_s)} for a duration of {end_s - start_s:.3f} seconds")
    logger.info(f"Results:\n\t{dict(total_result_counts)}")
    save_results(case_result_scores, case_result_counts, results_dir, None if dont_post else s3_client, timestamp_key)


def resolve_device(args):
    if torch.cuda.is_available():
        device = "cuda"
    elif args.cuda_only:
        raise RuntimeError("Cuda not available")
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    logger.info(f"Using device {device}")
    return device


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--limit", type=int, required=False, help="Run one case model on some docs, for testing")
    parser.add_argument("--local_models", action="store_true", help="Load HF models from disk instead of S3")
    parser.add_argument(
        "--local_data",
        action="store_true",
        help="Load docs, points, and docbot history from disk instead of calling Phoenix APIs",
    )
    parser.add_argument(
        "--dont_post",
        action="store_true",
        help="Instead of POSTing new docbot history and new points to Phoenix, just print",
    )
    parser.add_argument(
        "--skip_point_check",
        action="store_true",
        help="Dont avoid running case/doc pairs that already have existing points (used for local inference)",
    )
    parser.add_argument(
        "--cuda_only",
        action="store_true",
        help="Only run if cuda hardware is available. Will still run on CUDA if not set, this just enforces it.",
    )
    parser.add_argument("--batch_size", type=int, default=16)
    parser.set_defaults(local_models=False, local_data=False, dont_post=False, cuda_only=False, skip_point_check=False)
    args = parser.parse_args()

    # Inference hosts authenticate as the bootstrap IAM user (env-var keys) and assume tosdr-infer for the S3 work.
    # Only needed when models come from S3. Set AWS_SKIP_ASSUME_ROLE=1 to use ambient creds instead (e.g. running
    # locally from a root profile that already has access).
    if not args.local_models and not os.environ.get("AWS_SKIP_ASSUME_ROLE"):
        # Role ARN comes from AWS_ACCOUNT (or a full AWS_INFER_ROLE_ARN override); the host itself only needs the
        # tosdr-infer-bootstrap user's keys in the environment.
        infer_role_arn = aws_auth.role_arn("tosdr-infer", "AWS_INFER_ROLE_ARN")
        aws_auth.install_assumed_role_session(infer_role_arn, AWS_REGION, session_prefix="docbot-infer")

    device = resolve_device(args)
    run_all_cases(
        args.limit, args.local_models, args.local_data, args.dont_post, args.batch_size, device, args.skip_point_check
    )
