from src import phoenix

DOC_ID = 1378
SERVICE_ID = 502
CASE_ID = 235
DOCBOT_USER_ID = 21032


def test_get_docs():
    client = phoenix.Client()
    docs = client.get_docs()
    assert len(docs) > 0


def test_get_doc():
    client = phoenix.Client()
    doc = client.get_doc(DOC_ID)
    assert doc is not None
    assert doc["id"] == DOC_ID
    assert len(doc["text"]) > 200


def test_get_points_for_case():
    client = phoenix.Client()
    points = client.get_points_for_case(CASE_ID)
    assert len(points) > 100
    print(points[100])


def test_add_point():
    client = phoenix.Client()
    client.add_point(
        CASE_ID,
        DOCBOT_USER_ID,
        DOC_ID,
        SERVICE_ID,
        "test_source",
        "Docbot test",
        "This policy applies",
        4,
        23,
        "1",
        0.1,
        expected_text_version=client.get_doc(DOC_ID)["text_version"],
    )


def test_get_records():
    client = phoenix.Client()
    client.get_docbot_records(CASE_ID, "1")


def test_add_record():
    client = phoenix.Client()
    client.add_docbot_records(
        [
            dict(
                case_id=CASE_ID,
                document_id=DOC_ID,
                text_version="1",
                docbot_version="1",
                char_start=4,
                char_end=23,
                ml_score=1.0,
            )
        ]
    )


# The tests above call a real Phoenix API. The ones below stub out HTTP.


def stub_client(monkeypatch, responses):
    """A Client whose requests get `responses` in order, as (status code, body) tuples"""
    from unittest.mock import Mock

    monkeypatch.setenv("PHOENIX_API_URL", "http://phoenix.test")
    monkeypatch.setenv("PHOENIX_API_KEY", "key")
    client = phoenix.Client()
    client._request = Mock(side_effect=[Mock(status_code=status, text=body) for status, body in responses])
    return client


def test_get_points_for_case_without_points(monkeypatch):
    client = stub_client(monkeypatch, [(404, '{"detail": "No Points found for case 235"}')])
    assert client.get_points_for_case(CASE_ID) == []


def test_get_points_for_case_unexpected_404(monkeypatch):
    import pytest

    client = stub_client(monkeypatch, [(404, "<html>Not Found</html>")])
    with pytest.raises(RuntimeError, match="Unexpected 404"):
        client.get_points_for_case(CASE_ID)


def test_get_docs_returns_tuples(monkeypatch):
    client = stub_client(monkeypatch, [(200, '{"documents": [[1, "abc"], [2, null]]}')])
    assert client.get_docs() == [(1, "abc"), (2, None)]


def add_point(client, **kwargs):
    return client.add_point(
        CASE_ID, DOCBOT_USER_ID, DOC_ID, SERVICE_ID, "source", "analysis", "quote", 4, 9, "v5", 0.9, **kwargs
    )


def test_add_point_guarded(monkeypatch):
    client = stub_client(monkeypatch, [(201, '{"id": 77}')])
    assert add_point(client, expected_text_version=None, supersedes=[5, 6]) == 77

    payload = client._request.call_args.args[0]["json"]
    assert payload["expected_text_version"] is None
    assert payload["supersedes"] == [5, 6]


def test_add_point_conflict(monkeypatch):
    """A 409 isn't retried: the DB won't change its mind"""
    client = stub_client(monkeypatch, [(409, '{"detail": "Document 1378 has text version b, not a"}')])
    assert add_point(client, expected_text_version="a") is None
    assert client._request.call_count == 1


def test_retract_docbot(monkeypatch):
    client = stub_client(monkeypatch, [(200, "{}"), (409, '{"detail": "Point 5 (approved) ..."}')])

    # A null text version is still checked
    assert client.retract_docbot(DOCBOT_USER_ID, DOC_ID, [5], "why", None)
    request = client._request.call_args.args[0]
    assert request["url"] == "http://phoenix.test/point/retract_docbot/v1"
    assert request["json"] == {
        "user_id": DOCBOT_USER_ID,
        "document_id": DOC_ID,
        "point_ids": [5],
        "point_change": "why",
        "expected_text_version": None,
    }

    assert not client.retract_docbot(DOCBOT_USER_ID, DOC_ID, [5], "why", "abc")
