from entsearch.eval.dataset import EvalQuestion, EvalSetConfig, dev_quotas, split_questions


def test_quotas_are_proportional_with_a_floor():
    quotas = dev_quotas({"big": 175, "mid": 125, "tiny": 10}, dev_size=62, min_per_type=4)
    assert quotas == {"big": 35, "mid": 25, "tiny": 4}


def test_quota_never_exceeds_available_questions():
    assert dev_quotas({"a": 100, "b": 2}, dev_size=10, min_per_type=4)["b"] == 2


def make_q(i: int, qtype: str) -> EvalQuestion:
    return EvalQuestion(
        question_id=f"q{i:03d}",
        question="?",
        question_type=qtype,
        source_types=[],
        gold_doc_ids=[],
        gold_answer="",
        answer_facts=[],
    )


def test_split_is_disjoint_complete_and_seeded(tmp_path):
    qs = [make_q(i, "a" if i < 80 else "b") for i in range(100)]
    cfg = EvalSetConfig(
        name="t", question_file=tmp_path / "x", dev_size=20, min_dev_per_type=4, seed=1
    )
    first, second = split_questions(qs, cfg), split_questions(qs, cfg)
    assert [q.split for q in first] == [q.split for q in second]
    assert len(first) == 100 and sum(q.split == "dev" for q in first) == 20
