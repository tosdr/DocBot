"""
Builds a static HTML page for auditing likely mislabeled negatives: comprehensively reviewed (and declined) docs that
the case models score above most positives. A handful of these per case caps recall at high precision targets, and many
turn out to be missed points, so they're the ones to curate first.

Only the test split (make_classification_datasets.service_split) is shown by default. Its labels decide the thresholds
that ship with the models (sent_spans/thresholds.py), and its docs were scored by a model that never trained on them,
so a mislabeled negative hasn't been fit away. Negatives are ranked by the share of the case's test positives they
outscore. --include_training_data adds train-split negatives, whose scores are in-sample: positives would be inflated
(hence ranking against test positives only), and declined docs are under-flagged since their declined passages were
training examples. Reviewed docs are only lightly affected, as training sees a couple of random passages from each.

Docs of a service with the case approved on another of its docs are left out: whether such a doc should get its own
point is unsettled, and the datasets no longer treat them as negatives (make_classification_datasets.case_service_doc_ids).
Neutral cases are left out unless --include_neutral is given.

Docs already in the audit ledger (audit_ledger.py) are hidden, so a later model's page only shows the docs it newly
flags, and cases with nothing left to check are struck through. Docs whose text changed since their audit are shown
again, with a note. When curators finish cases, --mark_finished re-flags
those cases' docs and adds them to the ledger before rebuilding the page. Re-flagging gives the docs curators saw only
for the same model, DB dump and options, so all of those go in the page name, and marking refuses to run unless that
page already exists. In particular, mark cases before bumping DB_DUMP_VERSION: a newer dump flags docs the curators
never saw.

Each row links to where it can be fixed on edit.tosdr.org: the doc's pending or declined points for the case when it
has any (e.g. Docbot v3 suggestions awaiting curation), otherwise the service's annotate view. Point statuses are as of
the DB dump the datasets were built from (make_classification_datasets.DB_DUMP_VERSION). Pages are written to
data/audits/negatives_{model_version}_{db_dump}_beats{min_beats_pos as a percentage}.html, with suffixes for other
non-default options (page_path).

    uv run python -m src.data_prep.audit_negatives --model_version v4.5
    uv run python -m src.data_prep.audit_negatives --model_version v4.5 --mark_finished 127,128
"""

import html
import logging
import pickle
import re
from argparse import ArgumentParser
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_prep import audit_ledger, make_classification_datasets
from src.sent_spans import AVOID_CASE_IDS

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
here = Path(__file__).parent

AUDITS_DIR = here / "../../data/audits"
EDIT_URL = "https://edit.tosdr.org"
# Keep negatives that outscore at least this share of the case's test positives (see flag_negatives)
MIN_BEATS_POS = 0.75
NEGATIVE_SOURCES = ["reviewed", "declined"]
MAX_PASSAGE_CHARS = 500
MAX_NOTE_CHARS = 120
TAG_RE = re.compile(r"<[^>]+>")
# Point analysis boilerplate that only repeats the origin label
DOCBOT_NOTE_RE = re.compile(r"^\s*Created by Docbot version \S+\s*$")


def _plain(text: str, max_chars: int) -> str:
    """Doc text (which carries HTML fragments and entities) as whitespace-collapsed plain text, truncated"""
    text = " ".join(html.unescape(TAG_RE.sub(" ", text)).split())
    return text if len(text) <= max_chars else text[:max_chars].rstrip() + "…"


def page_path(
    model_version: str, min_beats_pos: float, sources: list[str], include_training_data: bool, include_neutral: bool
) -> Path:
    """Names the page after every input that changes which docs it flags, so --mark_finished can check that the page
    it re-flags was built"""
    name = f"negatives_{model_version}_{make_classification_datasets.DB_DUMP_VERSION}_beats{min_beats_pos * 100:g}"
    if set(sources) != set(NEGATIVE_SOURCES):
        name += "_sources-" + "-".join(sorted(sources))
    name += ("_with_train" if include_training_data else "") + ("_with_neutral" if include_neutral else "")
    return (AUDITS_DIR / f"{name}.html").resolve()


def flag_negatives(
    doc_results: dict[int, pd.DataFrame], min_beats_pos: float, sources: list[str], include_training_data: bool
) -> pd.DataFrame:
    """
    :param doc_results: doc predictions by case (train.py output), each with a `split` column
    :return: one row per negative doc outscoring at least `min_beats_pos` of the case's test positives (the only ones
        the model never trained on), with that share (`beats_pos`) and the passage the model scored highest
    """
    frames = []
    for case_id, df in doc_results.items():
        df = df[df.pred_score.notna()]
        pos = np.sort(df[(df.split == "test") & (df.label == "positive")].pred_score.values)
        neg = df[(df.label == "negative") & df.source.isin(sources)]
        if not include_training_data:
            neg = neg[neg.split == "test"]
        if len(pos) == 0 or len(neg) == 0:
            continue
        beats_pos = np.searchsorted(pos, neg.pred_score.values, side="left") / len(pos)
        keep = beats_pos >= min_beats_pos
        flagged = neg[keep].copy()
        flagged["case_id"] = int(case_id)
        flagged["beats_pos"] = beats_pos[keep]
        flagged["passage"] = [
            _plain(text[int(start) : int(end)], MAX_PASSAGE_CHARS) if pd.notna(start) and pd.notna(end) else ""
            for text, start, end in zip(flagged.text, flagged.pred_char_start, flagged.pred_char_end)
        ]
        frames.append(
            flagged[["case_id", "id_doc", "id_service", "source", "split", "pred_score", "beats_pos", "passage"]]
        )
    return pd.concat(frames, ignore_index=True)


def drop_neutral_cases(flagged: pd.DataFrame, cases: pd.DataFrame) -> pd.DataFrame:
    neutral = flagged.case_id.isin(cases.index[cases.classification == "neutral"])
    logger.info(f"Leaving out {neutral.sum()} docs over {flagged.case_id[neutral].nunique()} neutral cases")
    return flagged[~neutral]


def drop_case_service_docs(flagged: pd.DataFrame, documents: pd.DataFrame, points: pd.DataFrame) -> pd.DataFrame:
    """Leaves out docs of a service with the case approved on another of its docs (see module docstring)
    :param points: all points, unfiltered, so an approved point on any doc counts
    """
    service_docs = make_classification_datasets.case_service_doc_ids(points, documents.service_id)
    on_case_service = np.array([doc in service_docs[case] for case, doc in zip(flagged.case_id, flagged.id_doc)])
    logger.info(f"Leaving out {on_case_service.sum()} docs whose service has the case approved on another doc")
    return flagged[~on_case_service]


def mark_finished(flagged: pd.DataFrame, documents: pd.DataFrame, case_ids: list[int], model_version: str):
    """Adds the flagged test docs of `case_ids` to the audit ledger, with their text in the current DB dump"""
    not_on_page = sorted(set(case_ids) - set(flagged.case_id))
    if not_on_page:
        raise ValueError(f"Cases {not_on_page} have no flagged docs on the page, so there's nothing to mark")
    finished = flagged[flagged.case_id.isin(case_ids) & (flagged.split == "test")]
    texts = documents.text.reindex(finished.id_doc)
    n_added = audit_ledger.add(
        finished.case_id,
        finished.id_doc,
        texts,
        "negative",
        model_version,
        make_classification_datasets.DB_DUMP_VERSION,
    )
    logger.info(
        f"Marked {len(case_ids)} cases finished: {n_added} of their {len(finished)} docs were new to the ledger"
    )


def attach_points(flagged: pd.DataFrame, documents: pd.DataFrame, points: pd.DataFrame) -> pd.DataFrame:
    """
    Adds doc/service names and each doc's points for the case (none are approved, since these are negatives)
    """
    flagged = flagged.copy()
    names = documents.reindex(flagged.id_doc)
    flagged["name_doc"] = names.name_doc.values
    flagged["name_service"] = names.name_service.values

    keys = set(zip(flagged.case_id, flagged.id_doc))
    doc_points: dict[tuple[int, int], list[dict]] = {}
    for point in points.itertuples():
        key = (int(point.case_id), int(point.document_id))
        if key in keys and point.status != "approved":
            doc_points.setdefault(key, []).append(
                {
                    "id": int(point.id),
                    "status": point.status,
                    "origin": f"docbot {point.docbot_version}" if pd.notna(point.ml_score) else "human",
                    "note": point.analysis
                    if isinstance(point.analysis, str) and not DOCBOT_NOTE_RE.match(point.analysis)
                    else "",
                }
            )
    flagged["points"] = [
        sorted(doc_points.get(key, []), key=lambda p: p["id"]) for key in zip(flagged.case_id, flagged.id_doc)
    ]

    # make_doc_datasets only lets pending Docbot points onto reviewed negatives, and declined negatives have a declined
    # point by definition
    flagged["action"] = [
        "pending" if any(p["status"] == "pending" for p in pts) else "declined" if pts else "annotate"
        for pts in flagged.points
    ]
    return flagged


CSS = """
:root {
  --bg: #ffffff; --surface: #f6f7f9; --text: #1f2328; --muted: #656d76; --border: #d8dee4; --link: #0b62c4;
  --pending-bg: #fff4d6; --pending-fg: #7a4d00; --declined-bg: #fde7e9; --declined-fg: #8e1d2c;
  --annotate-bg: #e7f0fd; --annotate-fg: #0b4a8f;
}
@media (prefers-color-scheme: dark) {
  :root {
    --bg: #0f1216; --surface: #171b21; --text: #e6e9ee; --muted: #9aa4b0; --border: #2c333c; --link: #6fb3ff;
    --pending-bg: #3d2f0a; --pending-fg: #f5cf6b; --declined-bg: #3f1a20; --declined-fg: #f4a3ae;
    --annotate-bg: #132b48; --annotate-fg: #9cc7fb;
  }
}
* { box-sizing: border-box; }
body {
  margin: 0 auto; max-width: 1400px; padding: 24px 16px 64px; background: var(--bg); color: var(--text);
  font: 14px/1.45 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
}
a { color: var(--link); }
h1 { font-size: 22px; margin: 0 0 4px; }
.meta, .muted { color: var(--muted); }
.intro { max-width: 900px; }
table { border-collapse: collapse; width: 100%; margin: 8px 0 16px; }
th, td { border-bottom: 1px solid var(--border); padding: 6px 8px; text-align: left; vertical-align: top; }
th { background: var(--surface); font-weight: 600; white-space: nowrap; }
td.num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
td.passage { min-width: 320px; max-width: 560px; }
.scroll { overflow-x: auto; }
details { border: 1px solid var(--border); border-radius: 6px; margin: 12px 0; padding: 0 12px; }
summary { cursor: pointer; padding: 10px 0; font-weight: 600; }
summary .muted { font-weight: 400; }
.badge { display: inline-block; border-radius: 4px; padding: 0 6px; font-size: 12px; white-space: nowrap; }
.pending, .stale { background: var(--pending-bg); color: var(--pending-fg); }
.declined, .other { background: var(--declined-bg); color: var(--declined-fg); }
.annotate { background: var(--annotate-bg); color: var(--annotate-fg); }
.point { margin-bottom: 4px; }
.note { font-size: 12px; }
.finished { text-decoration: line-through; color: var(--muted); }
"""


def _point_html(point: dict) -> str:
    status_class = point["status"] if point["status"] in ("pending", "declined") else "other"
    note = (
        f'<div class="note muted">{html.escape(_plain(point["note"], MAX_NOTE_CHARS))}</div>' if point["note"] else ""
    )
    url = f"{EDIT_URL}/points/{point['id']}"
    return (
        f'<div class="point"><a href="{url}">{url}</a> <span class="badge {status_class}">{html.escape(point["status"])}'
        f'</span> <span class="muted">{html.escape(point["origin"])}</span>{note}</div>'
    )


def _row_html(rank: int, row, show_split: bool) -> str:
    if row.points:
        fix = "".join(_point_html(p) for p in row.points)
    else:
        fix = f'<a href="{EDIT_URL}/services/{row.id_service}/annotate">Annotate service</a>'
    doc_name = html.escape(str(row.name_doc)) if pd.notna(row.name_doc) else "document"
    return (
        "<tr>"
        f'<td class="num">{rank}</td>'
        f'<td class="num">{row.beats_pos:.0%}</td>'
        f'<td class="num">{row.pred_score:.4f}</td>'
        f"<td>{html.escape(row.source)}</td>"
        + (f"<td>{html.escape(row.split)}</td>" if show_split else "")
        + f"<td>{html.escape(str(row.name_service))}</td>"
        f'<td><a href="{EDIT_URL}/documents/{row.id_doc}">{doc_name}</a> <span class="muted">#{row.id_doc}</span>'
        + ('<div><span class="badge stale">text changed since audit</span></div>' if row.stale else "")
        + "</td>"
        f'<td class="passage">{html.escape(row.passage)}</td>'
        f"<td>{fix}</td>"
        "</tr>"
    )


def _counts(case_df: pd.DataFrame) -> dict[str, int]:
    return {action: int((case_df.action == action).sum()) for action in ["pending", "declined", "annotate"]}


def render_html(
    flagged: pd.DataFrame, cases: pd.DataFrame, model_version: str, include_training_data: bool, include_neutral: bool
) -> str:
    """
    :param flagged: flagged docs with `audited` and `stale` columns; audited ones only count toward the summary table
    """
    split_header = "<th>Split</th>" if include_training_data else ""
    index_rows, sections = [], []
    for case_id, case_df in flagged.groupby("case_id", sort=True):
        n_audited = int(case_df.audited.sum())
        case_df = case_df[~case_df.audited].sort_values(["beats_pos", "pred_score"], ascending=False)
        title = html.escape(str(cases.loc[case_id, "title"])) if case_id in cases.index else ""
        counts = _counts(case_df)
        if len(case_df) == 0:
            title = f'<span class="finished">{title}</span>'
            case_link = str(case_id)
        else:
            case_link = f'<a href="#case-{case_id}">{case_id}</a>'
        index_rows.append(
            f'<tr><td class="num">{case_link}</td><td>{title}</td>'
            f'<td class="num">{len(case_df)}</td><td class="num">{n_audited}</td>'
            + "".join(f'<td class="num">{n}</td>' for n in counts.values())
            + "</tr>"
        )
        if len(case_df) == 0:
            continue
        summary_counts = ", ".join(f"{n} {action}" for action, n in counts.items() if n)
        n_stale = int(case_df.stale.sum())
        audited_note = (f" · {n_audited} already audited" if n_audited else "") + (
            f" · {n_stale} to re-check (text changed)" if n_stale else ""
        )
        rows = "".join(_row_html(rank, row, include_training_data) for rank, row in enumerate(case_df.itertuples(), 1))
        sections.append(
            f'<details id="case-{case_id}" open><summary>Case {case_id}: {title} '
            f'<span class="muted">· {len(case_df)} docs ({summary_counts}){audited_note} · '
            f'<a href="{EDIT_URL}/cases/{case_id}">case page</a> · <a href="#top">top</a></span></summary>'
            '<div class="scroll"><table><thead><tr><th>#</th><th>Outscores</th><th>Score</th><th>Source</th>'
            f"{split_header}<th>Service</th><th>Document</th><th>Passage</th><th>Fix here</th></tr></thead>"
            f"<tbody>{rows}</tbody></table></div></details>"
        )

    to_check = flagged[~flagged.audited]
    total_counts = ", ".join(f"{n} {action}" for action, n in _counts(to_check).items() if n)
    scope = "test and train splits" if include_training_data else "test split"
    neutral_note = "" if include_neutral else " · neutral cases left out"
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Negatives audit {model_version}, {scope}</title>
<style>{CSS}</style>
</head>
<body id="top">
<h1>Likely mislabeled negatives ({model_version} case models, {scope})</h1>
<p class="meta">Generated {date.today().isoformat()} · DB dump {make_classification_datasets.DB_DUMP_VERSION}
  (point statuses as of then) · {len(to_check)} docs to check over {to_check.case_id.nunique()} cases
  ({total_counts}) · {int(flagged.audited.sum())} already audited{neutral_note}</p>
<div class="intro">
<p>We need a cleaner dataset to measure the precision of docbot. We are using a set of ~500 comprehensively reviewed services to assume that if a case was *not* found
by the annotator, it must not be present in the ToS. However, our latest model ({model_version}) is finding many legitimate points that just weren't annotated.</p><p>
Please use this file to go through and fix missing points, if Docbot's finding was indeed legitimate. For some of these, an older model (v3) has already found
 the same quote and submitted it to Phoenix, so you can simply approve. For others, you will need to click to the annotation page and highlight the quote yourself.</p>
 <p> Other things to keep in mind:
 <ul>
 <li>Docbot makes mistakes, so please check carefully</li>
 <li>Let us know which Case IDs you are going through, so we don't duplicate efforts</li>
 <li>Points are left out if the service already has an existing approved/pending point on a different doc.</li>
 <li>Docs that have already been audited are hidden, and cases with a <span class="finished">struck-through</span> title
 have nothing left to check. Docs whose text changed since their audit are shown again, marked
 <span class="badge stale">text changed since audit</span></li>
</ul>
</p>
</div>
<h2>Summary table of Cases</h2>
<div class="scroll"><table>
<thead><tr><th>Case</th><th>Title</th><th>To check</th><th>Already audited</th><th>Pending point</th>
<th>Declined point</th><th>No point (annotate)</th></tr></thead>
<tbody>{"".join(index_rows)}</tbody>
</table></div>
{"".join(sections)}
</body>
</html>
"""


def run(
    model_version: str,
    min_beats_pos: float,
    sources: list[str],
    include_training_data: bool = False,
    include_neutral: bool = False,
    finished_case_ids: list[int] | None = None,
) -> Path:
    """
    :param finished_case_ids: cases curators have finished auditing on this page, to add to the audit ledger
    """
    out_path = page_path(model_version, min_beats_pos, sources, include_training_data, include_neutral)
    if finished_case_ids:
        # Checked before the slow part: the ledger only covers the test split, and only docs curators actually saw
        if include_training_data:
            raise ValueError("Cases can only be marked finished on a test-split page (without --include_training_data)")
        if not out_path.exists():
            raise FileNotFoundError(
                f"{out_path} doesn't exist, so curators can't have audited it. Mark cases with the options of the page "
                "they were audited on. Cases audited on a page from an older DB dump need re-checking on this dump's page"
            )

    training_dir = here / f"../../data/training/{model_version}"
    doc_pred_path = training_dir / "doc_pred.pkl"
    logger.info(f"Loading doc predictions from {doc_pred_path}")
    with open(doc_pred_path, "rb") as f:
        doc_results: dict[int, pd.DataFrame] = pickle.load(f)
    for case_id in AVOID_CASE_IDS:
        if case_id in doc_results:
            del doc_results[case_id]

    for df in doc_results.values():
        # Train-split docs held out for early stopping were scored honestly, unlike the rest of the train split
        df.loc[df.stopping_slice, "split"] = "stop"

    flagged = flag_negatives(doc_results, min_beats_pos, sources, include_training_data)
    del doc_results  # the doc text makes this several GB
    logger.info(f"{len(flagged)} negatives outscore >= {min_beats_pos:.0%} of their case's test positives")
    logger.info(f"By split: {flagged.split.value_counts().to_dict()}")

    cases, documents, points = make_classification_datasets.load_clean_dumps()
    if not include_neutral:
        flagged = drop_neutral_cases(flagged, cases)
    flagged = drop_case_service_docs(flagged, documents, points)
    if finished_case_ids:
        mark_finished(flagged, documents, finished_case_ids, model_version)
    status = audit_ledger.audit_status(
        "negative", flagged.case_id, flagged.id_doc, documents.text.reindex(flagged.id_doc)
    )
    flagged["audited"] = status == "audited"
    flagged["stale"] = status == "stale"
    logger.info(
        f"Hiding {flagged.audited.sum()} docs already in the audit ledger, and showing {flagged.stale.sum()} whose text "
        "changed since their audit"
    )

    cases = cases.drop(list(AVOID_CASE_IDS))
    points = points[~points.case_id.isin(AVOID_CASE_IDS)]
    flagged = attach_points(flagged, documents, points)
    logger.info(f"Fix-here actions: {_counts(flagged[~flagged.audited])}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(render_html(flagged, cases, model_version, include_training_data, include_neutral))
    logger.info(f"Wrote {out_path}")
    return out_path


if __name__ == "__main__":
    parser = ArgumentParser(description="Build a static HTML page of high-scoring negatives to audit for missed points")
    parser.add_argument(
        "--model_version",
        type=str,
        required=True,
        help="Reads data/training/{model_version}/doc_pred.pkl and writes "
        "data/audits/negatives_{model_version}_{db_dump}_beats{min_beats_pos}[...].html",
    )
    parser.add_argument(
        "--include_training_data",
        action="store_true",
        help="Also flag train-split negatives (written with a _with_train suffix). By default only the test split, "
        "whose labels decide the shipped thresholds, is audited",
    )
    parser.add_argument(
        "--include_neutral",
        action="store_true",
        help="Also audit cases classified as neutral (written with a _with_neutral suffix). By default they're left out",
    )
    parser.add_argument(
        "--min_beats_pos",
        type=float,
        default=MIN_BEATS_POS,
        help="Keep negatives scoring above at least this share of the case's test positives",
    )
    parser.add_argument(
        "--sources", type=str, default=",".join(NEGATIVE_SOURCES), help="Comma-separated negative sources to include"
    )
    parser.add_argument(
        "--mark_finished",
        type=str,
        default="",
        help="Comma-separated case ids that curators have finished auditing on this model's page for the current DB "
        "dump. Their flagged docs are added to the audit ledger (audit_ledger.csv) before the page is rebuilt",
    )
    args = parser.parse_args()
    run(
        args.model_version,
        args.min_beats_pos,
        args.sources.split(","),
        include_training_data=args.include_training_data,
        include_neutral=args.include_neutral,
        finished_case_ids=[int(c) for c in args.mark_finished.split(",") if c.strip()],
    )
