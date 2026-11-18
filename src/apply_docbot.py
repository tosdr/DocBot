import logging
import os
import pickle
import re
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
# DocStore.service_ids() saves the doc cache to disk after every this many fetched docs
DOC_CACHE_SAVE_EVERY = 50

LOG_DIR = here / "../logs"


def get_results_dir(timestamp):
    return here / f"../data/results/{timestamp}"


class DocStore:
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
        # failures, I'm adding a cache on disk so this is preserved across restarts (non-local only)
        self.docs = dict()
        if not self.local_data:
            self.cache_loc = here / "../data/docbot_doc_cache.pkl"
            try:
                self.docs = pickle.load(open(self.cache_loc, "rb"))
            except FileNotFoundError:
                pass

    def __getitem__(self, doc_id):
        if doc_id not in self.docs:
            self.docs[doc_id] = self.fetch_doc(doc_id)
            if not self.local_data:
                pickle.dump(self.docs, open(self.cache_loc, "wb"))
        return self.docs[doc_id]

    def fetch_batch(self, doc_ids: list[int], batch_size: int = 5):
        """Fetch multiple docs in parallel with small batch size to avoid API overload."""
        to_fetch = [d for d in doc_ids if d not in self.docs]
        if not to_fetch:
            return

        logger.debug(f"Prefetching {len(to_fetch)} docs in batches of {batch_size}")
        for i in range(0, len(to_fetch), batch_size):
            batch = to_fetch[i : i + batch_size]
            with ThreadPoolExecutor(max_workers=batch_size) as executor:
                results = list(executor.map(self.fetch_doc, batch))
            for doc_id, doc in zip(batch, results):
                self.docs[doc_id] = doc

        # Persist cache once after all fetches, not per doc
        if not self.local_data:
            pickle.dump(self.docs, open(self.cache_loc, "wb"))
        logger.debug(f"Prefetched and cached {len(to_fetch)} docs")

    def service_ids(self, doc_ids) -> dict[int, int]:
        """Service id by doc id, leaving out docs that no longer exist"""
        if self.local_data:
            # Cheaper than fetch_doc, which also splits sentences
            local_service = self.local_docs.service_id
            return {doc_id: int(local_service[doc_id]) for doc_id in doc_ids if doc_id in local_service.index}
        # pyapi's point schema has no service_id, so fetch the docs. They're in the doc list, which run_case fetches
        # anyway: pyapi lists every non-deleted doc, and get_doc returns None for deleted ones. Save the cache as it
        # fills, like run_case's small batches do: on a cold cache (e.g. a new container) the first case fetches over
        # a thousand docs here, which a crash (e.g. an API DNS failure) would otherwise lose
        to_fetch = [doc_id for doc_id in doc_ids if doc_id not in self.docs]
        for i in tqdm(
            range(0, len(to_fetch), DOC_CACHE_SAVE_EVERY), desc="Fetching docs with points", disable=not to_fetch
        ):
            self.fetch_batch(to_fetch[i : i + DOC_CACHE_SAVE_EVERY])
        return {doc_id: int(self.docs[doc_id]["service_id"]) for doc_id in doc_ids if self.docs[doc_id] is not None}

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
    :param local_models: If True loads PEFT adapters from `data/models/`, else pulls from S3
    :param local_data: If True gets docs and points via local DB dumps, otherwise hits the phoenix API
    :param dont_post: Don't POST results (new points and docbot records) to phoenix, just run locally
    :param doc_list: (Doc ID, text version) tuples
    :param skip_point_check: Don't skip a case/doc pair if there is an existing point (used for local inference)
    :return:

    The score threshold deciding whether a new pending point is created comes from inference.get_threshold(),
    resolved after model artifacts are pulled (thresholds.json is fetched alongside the adapters).
    """
    points = pd.DataFrame()
    if not skip_point_check:
        if local_data:
            local_points = pd.read_pickle(here / f"../data/db_dumps/{apply_local.LOCAL_DUMP_VERSION}/points.pkl")
            points = local_points[local_points.case_id == case_id].copy()
        else:
            points_list = phoenix_client.get_points_for_case(case_id)
            # Turn list of dicts into a dataframe, to match the access pattern when local_data is True
            points = pd.DataFrame(points_list)
        logger.info(f"Found {len(points)} points")
        # Points document_id is a float, we'll want to turn it into a int for comparison (ideally this should be done upstream)
        points["document_id"] = points.document_id.apply(lambda doc_id: None if pd.isna(doc_id) else int(doc_id))
    else:
        assert dont_post, "Are you sure existing points should be ignored?"

    # Services with an approved or pending point for the case on some doc. Their other docs are skipped below: curators
    # have mostly kept one point per case per service and decline valid points on a service's other docs, so suggesting
    # them wastes curation effort. Points this run submits are added as it goes, so a service gets at most one.
    # TODO: if we decide a case's evidence should be annotated on every doc of a service it applies to, delete
    #  `case_services` and its uses below. Skipped docs aren't marked visited, so the next run scores them. Also undo
    #  the matching dataset exclusions (make_classification_datasets.case_service_doc_ids), which treat these docs as
    #  unlabeled for the case, then rebuild the datasets, retrain and recompute thresholds.
    case_services: set[int] = set()
    if not skip_point_check:
        claimed = points[points.status.isin(["approved", "pending"]) & points.document_id.notna()]
        case_services = set(doc_store.service_ids(set(claimed.document_id)).values())
        logger.info(f"{len(case_services)} services already have the case approved or pending")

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

    if local_data:
        visited_docs = set()
    else:
        visited_docs = phoenix_client.get_docbot_records(case_id, MODEL_VERSION)
        logger.info(f"{len(visited_docs)} records found for case {case_id} version {MODEL_VERSION}")

    # Maps from string status (found, not found, skipped, etc.) to a count for how many docs had that status
    result_counts = defaultdict(int)
    # Maps from a doc ID to a dict with score, best_start_char, best_end_char, filter_rate
    result_scores = dict()
    prefilter_rates = []

    # Batch docbot records to reduce API calls
    docbot_records_pending: list[dict] = []

    def flush_docbot_records():
        """Flush pending docbot records to API."""
        if docbot_records_pending and not dont_post:
            phoenix_client.add_docbot_records(docbot_records_pending)
            docbot_records_pending.clear()

    # Fetch docs in batches as we process (go easy on server, fail fast)
    doc_fetch_batch_size = 5
    with tqdm(total=len(doc_list)) as pbar:
        for i, (doc_id, text_version) in enumerate(doc_list):
            if i != 0:
                pbar.update(1)
                pbar.set_description(str(dict(result_counts)))
            try:
                # Prefetch next batch of docs at the start of each batch
                if i % doc_fetch_batch_size == 0:
                    batch_end = min(i + doc_fetch_batch_size, len(doc_list))
                    batch_doc_ids = [doc_list[j][0] for j in range(i, batch_end)]
                    doc_store.fetch_batch(batch_doc_ids, batch_size=doc_fetch_batch_size)

                if (doc_id, text_version) in visited_docs:
                    logger.debug(f"Skipping {doc_id, text_version}")
                    result_counts["skip_visited"] += 1
                    continue

                doc = doc_store[doc_id]
                if doc is None:
                    # Edge case that should only come up when the original GET all doc IDs call returns some ID that can no
                    # longer be retrieved from phoenix. Don't mark it as visited.
                    result_counts["skip_notfound"] += 1
                    continue

                if "text" not in doc or doc["text"] is None or doc["content"].strip() == "":
                    result_counts["skip_empty"] += 1
                    # Mark as visited
                    docbot_records_pending.append(
                        {
                            "case_id": case_id,
                            "document_id": doc_id,
                            "text_version": text_version,
                            "docbot_version": MODEL_VERSION,
                        }
                    )
                    continue

                if doc["lang"] != "en":
                    result_counts["skip_non_en"] += 1
                    # If the doc is not english, mark visited so we don't re-consider it next time
                    docbot_records_pending.append(
                        {
                            "case_id": case_id,
                            "document_id": doc_id,
                            "text_version": text_version,
                            "docbot_version": MODEL_VERSION,
                        }
                    )
                    continue

                # If doc has points of any status except for declined or draft (approved, pending, disputed, changes-requested)
                # we don't need to apply the model
                if not skip_point_check:
                    doc_points = points[points.document_id == doc_id]
                    skipable_statuses = set(doc_points.status.values) - {"declined", "draft"}
                    if len(skipable_statuses) > 0:
                        logger.debug(f"Skipping due to existing {skipable_statuses} points")
                        # Don't mark visited because point statuses can change.
                        # We could probably mark visited if there are approved points, but it's not a big deal to keep re-checking
                        result_counts["skip_points"] += 1
                        continue

                    # This doc has no approved or pending point of its own, so another of its service's docs has one.
                    # Don't mark visited, for the same reason as above (and see the TODO on case_services)
                    if int(doc["service_id"]) in case_services:
                        result_counts["skip_sibling"] += 1
                        continue

                    # Mark declined points as offlimits, so those character spans don't get suggested again
                    # TODO if the document changes, the declined point spans will be incorrect. Really, we should add
                    # text_version to the Point schema and only invalidate if they are current.
                    # TODO if a declined point was ever "quote not found", technically we shouldn't mark it offlimit here
                    # This might only be possible to know using the `versions` table
                    declined_points = doc_points[doc_points.status == "declined"]
                    off_limits = [
                        (point.quote_start, point.quote_end)
                        for i, point in declined_points.iterrows()
                        if not pd.isna(point.quote_start) and not pd.isna(point.quote_end)
                    ]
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
                if ret is None:
                    # Edge case: if the entire document is off limits, there's nothing to return
                    result_counts["ran_notfound"] += 1
                    docbot_records_pending.append(
                        {
                            "case_id": case_id,
                            "document_id": doc_id,
                            "text_version": text_version,
                            "docbot_version": MODEL_VERSION,
                        }
                    )
                else:
                    score, best_start, best_end, _, filter_rate = ret
                    prefilter_rates.append(filter_rate)

                    # TODO we shouldn't suggest case 216 if it conflicts with case 220; maybe other high-level rules
                    # or should we handle this downstream, either in curator guide (/suggestion in UI) or in grading?
                    # If we want to handle it here, things might get tricky since we're decoupling reaching this point
                    # vs POSTing results (we could always resolve these overlaps later before posting)

                    success = score >= threshold
                    if success:
                        logger.info(
                            f"\n✅ Doc {doc_id} scored {score:.3f} with span:\n{doc['content'][best_start:best_end]}"
                        )
                        # The new pending point covers the service's other docs too. Also without posting, so dry runs
                        # match production
                        case_services.add(int(doc["service_id"]))
                    result_counts["ran_found" if success else "ran_notfound"] += 1
                    result_scores[doc_id] = {
                        "score": score,
                        "best_start": best_start,
                        "best_end": best_end,
                        "filter_rate": filter_rate,
                    }

                    if not dont_post:
                        # Submit a quote using the original text (with HTML) as opposed to doc['content']
                        if success:
                            analysis = f"Created by Docbot version {MODEL_VERSION}"
                            phoenix_client.add_point(
                                case_id,
                                DOCBOT_USER_ID,
                                doc_id,
                                doc["service_id"],
                                doc["url"],
                                analysis,
                                doc["text"][best_start:best_end],
                                best_start,
                                best_end,
                                MODEL_VERSION,
                                score,
                            )
                    docbot_records_pending.append(
                        {
                            "case_id": case_id,
                            "document_id": doc_id,
                            "text_version": text_version,
                            "docbot_version": MODEL_VERSION,
                            "char_start": best_start,
                            "char_end": best_end,
                            "ml_score": score,
                        }
                    )

                # Periodic flush to ensure progress is saved
                if len(docbot_records_pending) >= DOCBOT_RECORD_BATCH_SIZE:
                    flush_docbot_records()
            except Exception as e:
                # Flush pending records before re-raising to preserve progress
                flush_docbot_records()
                raise RuntimeError(f"Issue processing doc {doc_id} text_version {text_version} case {case_id}") from e

    # Final flush after loop completes
    flush_docbot_records()

    return (
        result_counts,
        result_scores,
        sum(prefilter_rates) / len(prefilter_rates) if len(prefilter_rates) > 0 else 0.0,
    )


def get_all_docs(local_data, phoenix_client) -> list[tuple[int, str]]:
    if local_data:
        # Non-clean version to match the DB
        # ids = pd.read_pickle(here / f'../data/db_dumps/{apply_local.LOCAL_DUMP_VERSION}/documents.pkl').id.values
        # Instead of the full docs table from the DB dump, I'd like to use this script to find true negatives from the
        # doc dataset.
        doc_datasets: dict[int, pd.DataFrame] = make_classification_datasets.load_docs()
        ids = set()
        for case_id in doc_datasets:
            negatives = doc_datasets[case_id][doc_datasets[case_id].label == "negative"]
            ids |= set(negatives.id_doc)

        # There was no text_version in the older documents schema, so just pretend they're all '0'
        return [(i, "0") for i in ids]
    else:
        return phoenix_client.get_docs()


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

    doc_list = get_all_docs(local_data, phoenix_client)
    logger.info(f"Found {len(doc_list)} docs")
    if limit:
        case_ids = [134]
        # case_ids = case_ids[:25]
        doc_list = doc_list[:limit]
        logger.info(f"Limiting to {len(doc_list)} docs, cases {case_ids}")

    doc_store = DocStore(local_data, phoenix_client)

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
