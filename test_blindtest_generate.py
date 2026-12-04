import random

from blindtest_generate import category_plan, check_item, normalize, page_order

PAGE = "FR-12: The system shall respond within\n2 seconds for 95% of requests. FR-13: Backups shall run nightly at 02:00."
CORPUS = normalize(PAGE + " Some other page about logging.")


def test_category_plan_and_page_order_are_seeded_and_split_60_25_15():
    plan = category_plan(30, random.Random(7))
    assert plan == category_plan(30, random.Random(7))
    assert {c: plan.count(c) for c in set(plan)} == {"answerable": 18, "unanswerable_near": 8, "multi_requirement": 4}
    pages = ["x" * 400, "short", "y" * 400]
    assert sorted(page_order(pages, random.Random(1))) == [0, 2]


def test_answerable_quote_must_be_verbatim_but_tolerates_pdf_line_breaks():
    item = {"question": "How fast must the system respond?", "reference_answer": "Within 2 seconds.",
            "supporting_quote": "The system shall respond within 2 seconds for 95% of requests"}
    accepted, reason = check_item("answerable", item, 5, PAGE, CORPUS, set())
    assert reason is None and accepted["sources"] == [{"page": 5, "supporting_quote": item["supporting_quote"]}]
    paraphrased = {**item, "supporting_quote": "The system must answer in 2 seconds for most requests"}
    assert check_item("answerable", paraphrased, 5, PAGE, CORPUS, set()) == (None, "quote_not_verbatim")
    assert check_item("answerable", item, 5, PAGE, CORPUS, {normalize(item["question"])}) == (None, "duplicate_question")


def test_unanswerable_missing_term_must_be_absent_from_whole_pdf():
    absent = {"question": "Which Kubernetes version is required?", "missing_term": "Kubernetes"}
    accepted, reason = check_item("unanswerable_near", absent, 5, PAGE, CORPUS, set())
    assert reason is None and accepted["answerable"] is False and accepted["sources"] == []
    present = {"question": "How is logging configured?", "missing_term": "logging"}
    assert check_item("unanswerable_near", present, 5, PAGE, CORPUS, set()) == (None, "missing_term_in_pdf")
    generic = {"question": "What is the exact number of days allowed?", "missing_term": "exact number of days"}
    assert check_item("unanswerable_near", generic, 5, PAGE, CORPUS, set()) == (None, "missing_term_too_generic")


def test_multi_requirement_needs_two_distinct_verbatim_quotes_and_no_layout_reference():
    item = {"question": "What are the response time and backup requirements?", "reference_answer": "2 s; nightly.",
            "supporting_quotes": ["respond within 2 seconds for 95% of requests", "Backups shall run nightly at 02:00"]}
    accepted, reason = check_item("multi_requirement", item, 5, PAGE, CORPUS, set())
    assert reason is None and len(accepted["sources"]) == 2
    overlapping = {**item, "supporting_quotes": ["respond within 2 seconds", "respond within 2 seconds for 95%"]}
    assert check_item("multi_requirement", overlapping, 5, PAGE, CORPUS, set()) == (None, "overlapping_quotes")
    layout = {**item, "question": "What does this page say about backups?"}
    assert check_item("multi_requirement", layout, 5, PAGE, CORPUS, set()) == (None, "mentions_layout")
