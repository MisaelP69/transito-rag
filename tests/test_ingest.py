import re

import pytest

from evals.common import load_questions
from transito.ingest import DATA, build_chunks
from transito.retrieval import normalise


@pytest.fixture(scope="module")
def chunks():
    return build_chunks((DATA / "ley_769_2002.txt").read_text(encoding="utf-8"))


def by_id(chunks, chunk_id):
    return next(c for c in chunks if c.id == chunk_id)


def test_every_article_is_present_except_the_skipped_one(chunks):
    numbers = {c.article for c in chunks}
    assert {str(n) for n in range(1, 171)} - numbers == {"128"}


def test_ids_are_unique(chunks):
    assert len({c.id for c in chunks}) == len(chunks)


def test_superseded_wording_is_removed(chunks):
    text = "\n".join(c.text for c in chunks)
    assert "Texto anterior" not in text
    assert "a partir de los modelos 1998" not in text  # old version of article 37


@pytest.mark.parametrize("code,fine", [("A.1", "cuatro (4)"), ("B.1", "ocho (8)"), ("C.38", "quince (15)"),
                                       ("D.4", "treinta (30)")])
def test_each_infraction_carries_its_fine(chunks, code, fine):
    assert f"Multa: {fine} salarios" in by_id(chunks, f"art-131-{code}").text


def test_missing_group_e_header_is_disclosed(chunks):
    assert "no indica el valor" in by_id(chunks, "art-131-E.1").text


def test_outdated_alcohol_article_has_a_warning(chunks):
    assert any("1696" in w for w in by_id(chunks, "art-152").warnings)


def test_struck_down_passages_are_flagged(chunks):
    assert by_id(chunks, "art-133").warnings


def test_gold_facts_exist_in_the_accepted_evidence(chunks):
    """Guards the evaluation itself: a wrong label would make every score meaningless."""
    for q in load_questions():
        if q.evidence:
            evidence = [normalise(c.text) for c in chunks if q.supported_by(c)]
            assert any(re.search(q.fact, t) for t in evidence), q.id


def test_infractions_say_who_they_apply_to(chunks):
    assert "no automotor" in by_id(chunks, "art-131-A.4").text
    assert "vehículo automotor" in by_id(chunks, "art-131-C.2").text
