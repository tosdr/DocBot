"""
Tests for src/apply_docbot.py: run_case() with models, the DocStore and the Phoenix client stubbed out, and DocStore's
cache.

run_case() fixed parameters:
- local_models=True: Load models from disk, not S3 (stubbed)
- local_data=False: Use Phoenix client (stubbed) for docs/points
"""

from types import SimpleNamespace
from unittest.mock import ANY, Mock, patch

import pytest

from src import apply_docbot

# Test case ID used across tests
TEST_CASE_ID = 134
THRESHOLD = 0.5
DOCBOT = apply_docbot.DOCBOT_USER_ID
HUMAN = 7
TEXT = "Intro sentence. We <b>sell</b> your data. Outro."
# The span the stubbed model picks, and a docbot point's quote that matches it
SPAN_START, SPAN_END = TEXT.index("We"), TEXT.index(". Outro")
QUOTE = "We sell your data"
# apply_sent_span_model returns (score, best_start, best_end, num_sents, filter_rate)
FOUND = (0.95, SPAN_START, SPAN_END, 2, 0.5)
NOT_FOUND = (0.3, SPAN_START, SPAN_END, 2, 0.5)


def make_doc(doc_id, lang="en", text=TEXT, service_id=1, text_version="1"):
    """Helper to create a document dict as DocStore serves it"""
    return {
        "id": doc_id,
        "text": text,
        "content": text,  # In real code this is preprocessed, but for tests we use same text
        "lang": lang,
        "sent_boundaries": [0],
        "service_id": service_id,
        "url": "http://example.com",
        "text_version": text_version,
    }


def run_case(doc_list, docs, points=(), inference=FOUND, dont_post=True, visited=(), conflicting=None):
    """
    Runs apply_docbot.run_case with models stubbed out.
    :param docs: doc by doc ID, which the stubbed DocStore serves for any text version
    :param inference: apply_sent_span_model's return value, or a list of them for successive calls
    :param visited: (doc ID, text version) tuples docbot records already cover
    :param conflicting: "add_point" or "retract_docbot", to make the first such write conflict
    """
    doc_store = Mock()
    doc_store.get = Mock(side_effect=lambda doc_id, text_version: docs.get(doc_id))

    client = Mock()
    client.get_points_for_case.return_value = list(points)
    client.get_docbot_records.return_value = set(visited)
    client.add_point.side_effect = [None if conflicting == "add_point" else 1000] + [1000] * 100
    client.retract_docbot.side_effect = [conflicting != "retract_docbot"] + [True] * 100
    # run_case clears its pending list after posting it, so copy each batch
    posted_records = []
    client.add_docbot_records = Mock(side_effect=lambda records: posted_records.append(list(records)))

    inference_mock = {"side_effect": inference} if isinstance(inference, list) else {"return_value": inference}
    with (
        patch("src.apply_docbot.inference.apply_sent_span_model", **inference_mock) as mock_inference,
        patch("src.apply_docbot.inference.get_threshold", return_value=THRESHOLD),
        patch("src.apply_docbot.inference.load_prefilter_kwargs", return_value={}),
        patch("src.apply_docbot.inference.test_gpu_memory"),
        patch("src.apply_docbot.load_peft_model"),
        patch("src.apply_docbot.AutoModelForSequenceClassification.from_pretrained"),
        patch("src.apply_docbot.AutoTokenizer.from_pretrained"),
    ):
        result_counts, result_scores, _ = apply_docbot.run_case(
            case_id=TEST_CASE_ID,
            local_models=True,
            local_data=False,
            dont_post=dont_post,
            doc_list=doc_list,
            doc_store=doc_store,
            phoenix_client=client,
            batch_size=1,
            device="cpu",
        )
    return SimpleNamespace(
        counts=result_counts,
        scores=result_scores,
        client=client,
        posted_records=posted_records,
        records=[record for batch in posted_records for record in batch],
        inference=mock_inference,
        doc_store=doc_store,
    )


_point_ids = iter(range(1, 1_000_000))


def point(doc_id, status, quote_text=None, quote_start=None, user_id=HUMAN, service_id=1, point_id=None):
    """A point as pyapi serves it. By a human unless user_id says otherwise"""
    return {
        "id": next(_point_ids) if point_id is None else point_id,
        "document_id": doc_id,
        "service_id": service_id,
        "user_id": user_id,
        "docbot_version": "v3" if user_id == DOCBOT else None,
        "status": status,
        "quote_text": quote_text,
        "quote_start": quote_start,
    }


def docbot_point(doc_id, quote_text=QUOTE, status="pending", **kwargs):
    return point(doc_id, status, quote_text, user_id=DOCBOT, **kwargs)


def retraction(ret, call_idx=0):
    """(doc ID, point IDs, point_change, expected text version) of a retract_docbot call"""
    user_id, doc_id, point_ids, point_change, expected_text_version = ret.client.retract_docbot.call_args_list[
        call_idx
    ].args
    assert user_id == DOCBOT
    return doc_id, point_ids, point_change, expected_text_version


class TestRunCase:
    def test_ran_found_creates_result(self):
        """A doc scoring above threshold is found, and its score recorded"""
        ret = run_case([(123, "1")], {123: make_doc(123)}, inference=FOUND)

        assert ret.counts["ran_found"] == 1
        assert ret.counts.get("ran_notfound", 0) == 0
        assert ret.counts["points_created"] == 1
        assert ret.scores[123]["score"] == 0.95

    def test_ran_notfound_below_threshold(self):
        """A doc scoring below threshold is not found, but its score is still recorded"""
        ret = run_case([(456, "1")], {456: make_doc(456)}, inference=NOT_FOUND)

        assert ret.counts.get("ran_found", 0) == 0
        assert ret.counts["ran_notfound"] == 1
        assert ret.scores[456]["score"] == 0.3

    def test_skip_non_english_doc(self):
        ret = run_case([(789, "1")], {789: make_doc(789, lang="fr")})

        assert ret.counts["skip_non_en"] == 1
        assert ret.counts.get("ran_found", 0) == 0
        assert ret.counts.get("ran_notfound", 0) == 0
        ret.inference.assert_not_called()

    @pytest.mark.parametrize(
        "status", ["approved", "pending", "changes-requested", "approved-not-found", "pending-not-found"]
    )
    def test_skip_doc_with_existing_points(self, status):
        """A doc with an anchored point for the case is skipped without fetching it or running the model"""
        ret = run_case([(321, "1")], {321: make_doc(321)}, points=[point(321, status)])

        assert ret.counts["skip_points"] == 1
        ret.inference.assert_not_called()
        ret.doc_store.get.assert_not_called()

    def test_multiple_docs_mixed_outcomes(self):
        docs = {100: make_doc(100), 200: make_doc(200, service_id=2), 300: make_doc(300, lang="fr", service_id=3)}
        ret = run_case([(100, "1"), (200, "1"), (300, "1")], docs, inference=[FOUND, NOT_FOUND])

        assert ret.counts["ran_found"] == 1
        assert ret.counts["ran_notfound"] == 1
        assert ret.counts["skip_non_en"] == 1
        assert ret.scores[100]["score"] == 0.95
        assert ret.scores[200]["score"] == 0.3
        assert 300 not in ret.scores
        assert ret.inference.call_count == 2

    def test_case_without_points(self):
        """A case with no points at all still runs (the points DataFrame has its columns)"""
        ret = run_case([(1, "1")], {1: make_doc(1)}, points=[])
        assert ret.counts["ran_found"] == 1

    @pytest.mark.parametrize("status", ["approved", "pending", "approved-not-found", "changes-requested"])
    def test_skip_sibling_of_live_point(self, status):
        """A live point on one of a service's docs keeps docbot off the service's other docs"""
        # Doc 1 has the point; it isn't in the doc list (e.g. deleted since), and only the point says its service
        ret = run_case([(2, "1")], {2: make_doc(2, service_id=7)}, points=[point(1, status, service_id=7)])

        assert ret.counts["skip_sibling"] == 1
        ret.inference.assert_not_called()

    def test_point_without_doc_claims_service(self):
        ret = run_case([(2, "1")], {2: make_doc(2, service_id=7)}, points=[point(None, "approved", service_id=7)])
        assert ret.counts["skip_sibling"] == 1

    def test_declined_sibling_doesnt_claim_service(self):
        ret = run_case([(2, "1")], {2: make_doc(2)}, points=[point(1, "declined", "Some quote", 0)])
        assert ret.counts["ran_found"] == 1

    def test_declined_quotes_located_in_current_text(self):
        """Off-limits spans come from finding declined quotes in the current text, not from stored offsets"""
        text = "A new first sentence. We sell your data. Last one."
        declined = "We sell your data."
        points = [
            # Stored offsets from before the doc changed
            point(1, "declined", declined, quote_start=0),
            # No quote_text, so it can't be checked against the text
            point(1, "declined", None, quote_start=22),
            # Quote gone from the text
            point(1, "declined", "We never sell your data.", quote_start=22),
        ]
        ret = run_case([(1, "1")], {1: make_doc(1, text=text)}, points=points)

        off_limits = ret.inference.call_args.args[7]
        start = text.index(declined)
        assert off_limits == [(start, start + len(declined))]

    def test_records_name_analyzed_text_version(self):
        """A doc recrawled since the doc list was taken is recorded at the version actually analyzed"""
        doc = make_doc(1, text_version="new")
        ret = run_case([(1, "old")], {1: doc}, inference=NOT_FOUND, dont_post=False)

        assert [record["text_version"] for record in ret.records] == ["new"]

    def test_record_flushed_once_point_posted(self):
        docs = {1: make_doc(1), 2: make_doc(2, service_id=2)}
        ret = run_case([(1, "1"), (2, "1")], docs, inference=[FOUND, NOT_FOUND], dont_post=False)

        ret.client.add_point.assert_called_once()
        # Doc 1's record goes out right after its point, doc 2's with the final flush
        assert [[record["document_id"] for record in batch] for batch in ret.posted_records] == [[1], [2]]

    def test_prefetch_leaves_out_docs_it_wont_fetch(self):
        docs = {1: make_doc(1), 2: make_doc(2), 3: make_doc(3)}
        ret = run_case([(1, "1"), (2, "1"), (3, "1")], docs, points=[point(3, "approved")], visited={(1, "1")})

        ret.doc_store.fetch_batch.assert_called_once_with([(2, "1")], batch_size=5)
        assert ret.counts["skip_visited"] == 1


class TestRevisePoints:
    """Docbot's pending points: kept, replaced or retracted"""

    def test_same_quote_kept(self):
        """A pending docbot point whose quote matches, ignoring HTML, whitespace and case, is left alone"""
        old = docbot_point(1, quote_text=" we SELL\nyour data ")
        ret = run_case([(1, "1")], {1: make_doc(1, text=TEXT)}, points=[old], dont_post=False)

        assert ret.counts["points_kept"] == 1
        ret.client.add_point.assert_not_called()
        ret.client.retract_docbot.assert_not_called()
        assert [record["document_id"] for record in ret.records] == [1]

    def test_other_quote_replaced(self):
        old = docbot_point(1, quote_text="Intro sentence.")
        ret = run_case([(1, "1")], {1: make_doc(1, text=TEXT, text_version="h1")}, points=[old], dont_post=False)

        kwargs = ret.client.add_point.call_args.kwargs
        assert ret.client.add_point.call_args.args[6] == "We <b>sell</b> your data"
        assert kwargs == {"expected_text_version": "h1", "supersedes": [old["id"]]}
        assert (ret.counts["points_created"], ret.counts["points_replaced"]) == (1, 1)
        ret.client.retract_docbot.assert_not_called()

    def test_same_quote_but_not_found_replaced(self):
        """A pending-not-found point's offsets are stale, so it's replaced even if its quote matches"""
        old = docbot_point(1, quote_text="We sell your data", status="pending-not-found")
        ret = run_case([(1, "1")], {1: make_doc(1, text=TEXT)}, points=[old], dont_post=False)

        assert ret.client.add_point.call_args.kwargs["supersedes"] == [old["id"]]

    def test_duplicate_retracted_when_one_kept(self):
        kept, other = docbot_point(1), docbot_point(1, quote_text="Intro sentence.")
        ret = run_case(
            [(1, "1")], {1: make_doc(1, text=TEXT, text_version="h1")}, points=[other, kept], dont_post=False
        )

        assert retraction(ret)[:2] == (1, [other["id"]])
        assert "same quote" in retraction(ret)[2]
        assert ret.counts["points_kept"] == 1
        ret.client.add_point.assert_not_called()

    def test_below_threshold_retracted(self):
        old = docbot_point(1)
        ret = run_case(
            [(1, "1")],
            {1: make_doc(1, text=TEXT, text_version="h1")},
            points=[old],
            inference=NOT_FOUND,
            dont_post=False,
        )

        doc_id, point_ids, point_change, expected_text_version = retraction(ret)
        assert (doc_id, point_ids, expected_text_version) == (1, [old["id"]], "h1")
        assert (
            point_change == "Retracted by Docbot v3: no quote in the document's current text scored above the threshold"
        )
        assert ret.counts["points_retracted_notfound"] == 1
        assert [record["document_id"] for record in ret.records] == [1]

    @pytest.mark.parametrize(
        "doc", [make_doc(1, lang="fr", text_version="h1"), make_doc(1, text=" ", text_version="h1")]
    )
    def test_unusable_text_retracted(self, doc):
        ret = run_case([(1, "1")], {1: doc}, points=[docbot_point(1)], dont_post=False)

        assert retraction(ret)[3] == "h1"
        assert ret.counts["points_retracted_unusable"] == 1
        assert [record["document_id"] for record in ret.records] == [1]
        ret.inference.assert_not_called()

    @pytest.mark.parametrize("status", ["approved", "pending", "changes-requested"])
    def test_redundant_retracted(self, status):
        """Another point on the doc, including a docbot point a curator has acted on, makes docbot's redundant"""
        anchored = point(1, status) if status == "pending" else docbot_point(1, status=status)
        old = docbot_point(1)
        ret = run_case([(1, "listed")], {1: make_doc(1)}, points=[anchored, old], dont_post=False)

        # The doc isn't fetched, so the retraction expects the listed text version
        assert retraction(ret) == (1, [old["id"]], ANY, "listed")
        ret.doc_store.get.assert_not_called()
        assert ret.counts["points_retracted_redundant"] == 1
        assert ret.counts["skip_points"] == 1
        assert ret.records == []

    def test_sibling_retracted(self):
        old = docbot_point(2, service_id=7)
        ret = run_case(
            [(2, "listed")],
            {2: make_doc(2, service_id=7, text_version="fetched")},
            points=[point(1, "approved", service_id=7), old],
            dont_post=False,
        )

        assert retraction(ret) == (2, [old["id"]], ANY, "fetched")
        assert ret.counts["skip_sibling"] == 1
        assert ret.records == []

    def test_docs_with_points_to_revise_go_first(self):
        """The doc with docbot's point keeps it, rather than a sibling earlier in the doc list taking the service"""
        docs = {1: make_doc(1, text=TEXT), 2: make_doc(2, text=TEXT)}
        ret = run_case([(1, "1"), (2, "1")], docs, points=[docbot_point(2)], dont_post=False)

        assert ret.counts["points_kept"] == 1
        assert ret.counts["skip_sibling"] == 1
        ret.client.add_point.assert_not_called()

    def test_new_point_settles_service(self):
        """A docbot point created this run settles the service, so its other docs and their points are skipped"""
        docs = {1: make_doc(1, text=TEXT), 2: make_doc(2, text=TEXT)}
        old = docbot_point(2, quote_text="Intro sentence.")
        ret = run_case([(1, "1"), (2, "1")], docs, points=[old], inference=FOUND, dont_post=False)

        # Doc 2 goes first, its point is replaced, then doc 1 is a sibling
        assert ret.client.add_point.call_args.args[2] == 2
        assert ret.counts["skip_sibling"] == 1

    @pytest.mark.parametrize("listed_version,settled", [("1", True), ("2", False)])
    def test_point_on_visited_doc_settles_service(self, listed_version, settled):
        """
        Docbot's point on a doc this model version has visited at its current text version stands, so the service's
        other docs are skipped. If the doc has a new text version, the point is revised first
        """
        docs = {1: make_doc(1, text=TEXT), 2: make_doc(2, text=TEXT)}
        ret = run_case(
            [(1, listed_version), (2, "1")], docs, points=[docbot_point(1)], visited={(1, "1")}, inference=NOT_FOUND
        )

        if settled:
            assert ret.counts["skip_visited"] == 1
            assert ret.counts["skip_sibling"] == 1
            ret.inference.assert_not_called()
        else:
            # Doc 1 retracts its point, which leaves doc 2 to run
            assert ret.counts["points_retracted_notfound"] == 1
            assert ret.inference.call_count == 2

    def test_human_and_declined_points_left_alone(self):
        points = [point(1, "pending"), docbot_point(2, status="declined"), docbot_point(3, status="approved")]
        docs = {i: make_doc(i, service_id=i) for i in (1, 2, 3)}
        ret = run_case([(1, "1"), (2, "1"), (3, "1")], docs, points=points, inference=NOT_FOUND, dont_post=False)

        ret.client.retract_docbot.assert_not_called()

    @pytest.mark.parametrize("write", ["add_point", "retract_docbot"])
    def test_conflicts(self, write):
        """A write that conflicts with changes since the doc and points were read leaves the doc unvisited, and its
        service unsettled"""
        docs = {1: make_doc(1, text=TEXT), 2: make_doc(2, text=TEXT)}
        old = docbot_point(1, quote_text="Intro sentence.")
        first = FOUND if write == "add_point" else NOT_FOUND
        ret = run_case(
            [(1, "1"), (2, "1")], docs, points=[old], inference=[first, NOT_FOUND], dont_post=False, conflicting=write
        )

        assert ret.counts["conflict"] == 1
        assert [record["document_id"] for record in ret.records] == [2]
        assert ret.inference.call_count == 2

    def test_dry_run_counts_without_writing(self):
        docs = {1: make_doc(1, text=TEXT), 2: make_doc(2, text=TEXT, service_id=2)}
        points = [docbot_point(1, quote_text="Intro sentence.", service_id=1), docbot_point(2, service_id=2)]
        ret = run_case([(1, "1"), (2, "1")], docs, points=points, inference=[FOUND, NOT_FOUND], dont_post=True)

        assert (ret.counts["points_created"], ret.counts["points_replaced"]) == (1, 1)
        assert ret.counts["points_retracted_notfound"] == 1
        ret.client.add_point.assert_not_called()
        ret.client.retract_docbot.assert_not_called()
        ret.client.add_docbot_records.assert_not_called()


class TestDocStore:
    @pytest.fixture
    def cache_loc(self, tmp_path):
        with patch.object(apply_docbot, "DOC_CACHE_LOC", tmp_path / "doc_cache.sqlite"):
            yield

    def test_cached_under_fetched_text_version(self, cache_loc):
        client = Mock()
        client.get_doc.return_value = {
            "id": 1,
            "text": "We sell your data. We keep it forever.",
            "text_version": "new",
            "service_id": 5,
            "url": "http://example.com",
        }
        store = apply_docbot.DocStore(local_data=False, phoenix_client=client)

        # The doc list said "old", but the doc was recrawled since
        doc = store.get(1, "old")
        assert doc["text_version"] == "new"
        assert store.get(1, "new") is doc
        assert client.get_doc.call_count == 1

        # A new listing that says "old" again (the text reverted) mustn't be served the "new" text
        store.get(1, "old")
        assert client.get_doc.call_count == 2

        # The cache survives a restart
        restarted = apply_docbot.DocStore(local_data=False, phoenix_client=client)
        assert restarted.get(1, "new")["sent_boundaries"] == doc["sent_boundaries"]
        assert client.get_doc.call_count == 2

    def test_deleted_doc_cached_under_requested_version(self, cache_loc):
        client = Mock()
        client.get_doc.return_value = None
        store = apply_docbot.DocStore(local_data=False, phoenix_client=client)

        assert store.get(1, "1") is None
        store.fetch_batch([(1, "1")])
        assert client.get_doc.call_count == 1
