import json
import re
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from agent.agent import run_agent


TEST_QUERIES_PATH = PROJECT_ROOT / "evaluation" / "test_queries.json"
REPORT_JSON_PATH = PROJECT_ROOT / "evaluation" / "evaluation_report.json"
REPORT_MD_PATH = PROJECT_ROOT / "evaluation" / "evaluation_report.md"


def load_test_queries():
    with open(TEST_QUERIES_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


def normalize_text(text):
    return text.lower().strip()


def answer_mentions_keyword(answer, keyword):
    if not keyword:
        return True

    answer = normalize_text(answer)
    keyword = normalize_text(keyword)

    return keyword in answer


def extract_prices(answer):
    patterns = [
        r"rs\.?\s*(\d+(?:\.\d+)?)",
        r"inr\s*(\d+(?:\.\d+)?)",
        r"price:\s*(\d+(?:\.\d+)?)",
        r"\$\s*(\d+(?:\.\d+)?)",
    ]

    prices = []

    for pattern in patterns:
        matches = re.findall(pattern, answer.lower())
        prices.extend(float(match) for match in matches)

    return prices


def answer_respects_budget(answer, max_price):
    if max_price is None:
        return True

    prices = extract_prices(answer)

    if not prices:
        return False

    return any(price <= float(max_price) for price in prices)


def answer_uses_reviews(answer):
    review_words = [
        "review",
        "reviews",
        "customer",
        "customers",
        "feedback",
        "rating",
        "rated",
        "liked",
        "purchased",
        "verified",
        "drawback",
        "quality",
        "comfort",
        "complaint",
    ]

    answer = normalize_text(answer)

    return any(word in answer for word in review_words)


def answer_handles_no_result(answer):
    no_result_phrases = [
        "could not find",
        "no matching",
        "not available",
        "don't know",
        "do not know",
        "unable to",
        "try changing",
        "does not contain",
    ]

    answer = normalize_text(answer)

    return any(phrase in answer for phrase in no_result_phrases)


def answer_has_reasoning(answer):
    reasoning_words = [
        "because",
        "reason",
        "recommend",
        "matches",
        "fits",
        "based on",
        "suitable",
        "best",
    ]

    answer = normalize_text(answer)

    return any(word in answer for word in reasoning_words)


def answer_has_enough_detail(answer):
    word_count = len(answer.split())
    return word_count >= 50


def calculate_case_score(results):
    checks = [
        results["keyword_ok"],
        results["budget_ok"],
        results["review_ok"],
        results["no_result_ok"],
        results["reasoning_ok"],
        results["detail_ok"],
    ]

    return round(sum(int(check) for check in checks) / len(checks), 2)


def write_markdown_report(report):
    lines = [
        "# Evaluation Report",
        "",
        f"Total queries: {report['total_queries']}",
        "",
        "## Metrics",
        "",
        f"- Keyword match accuracy: {report['keyword_match_accuracy']}",
        f"- Budget match accuracy: {report['budget_match_accuracy']}",
        f"- Review usage rate: {report['review_usage_rate']}",
        f"- No-result handling accuracy: {report['no_result_handling_accuracy']}",
        f"- Reasoning presence rate: {report['reasoning_presence_rate']}",
        f"- Answer detail rate: {report['answer_detail_rate']}",
        f"- Overall average score: {report['overall_average_score']}",
        "",
        "## Query-Level Results",
        "",
    ]

    for item in report["details"]:
        lines.extend(
            [
                f"### {item['query']}",
                "",
                f"- Keyword OK: {item['keyword_ok']}",
                f"- Budget OK: {item['budget_ok']}",
                f"- Review OK: {item['review_ok']}",
                f"- No-result OK: {item['no_result_ok']}",
                f"- Reasoning OK: {item['reasoning_ok']}",
                f"- Detail OK: {item['detail_ok']}",
                f"- Case score: {item['case_score']}",
                "",
                "Answer preview:",
                "",
                item["answer_preview"],
                "",
            ]
        )

    with open(REPORT_MD_PATH, "w", encoding="utf-8") as file:
        file.write("\n".join(lines))


def evaluate():
    test_cases = load_test_queries()

    total = len(test_cases)

    keyword_matches = 0
    budget_matches = 0
    review_usage_matches = 0
    no_result_matches = 0
    reasoning_matches = 0
    detail_matches = 0

    case_scores = []
    detailed_results = []

    for index, case in enumerate(test_cases, start=1):
        query = case["query"]

        print(f"\n[{index}/{total}] Running: {query}")

        answer = run_agent(query)

        keyword_ok = answer_mentions_keyword(answer, case.get("expected_keyword"))
        budget_ok = answer_respects_budget(answer, case.get("max_price"))

        if case.get("should_use_reviews"):
            review_ok = answer_uses_reviews(answer)
        else:
            review_ok = True

        if case.get("expected_no_result"):
            no_result_ok = answer_handles_no_result(answer)
        else:
            no_result_ok = True

        reasoning_ok = answer_has_reasoning(answer)
        detail_ok = answer_has_enough_detail(answer)

        case_result = {
            "query": query,
            "keyword_ok": keyword_ok,
            "budget_ok": budget_ok,
            "review_ok": review_ok,
            "no_result_ok": no_result_ok,
            "reasoning_ok": reasoning_ok,
            "detail_ok": detail_ok,
            "answer_preview": answer[:500],
        }

        case_score = calculate_case_score(case_result)
        case_result["case_score"] = case_score

        keyword_matches += int(keyword_ok)
        budget_matches += int(budget_ok)
        review_usage_matches += int(review_ok)
        no_result_matches += int(no_result_ok)
        reasoning_matches += int(reasoning_ok)
        detail_matches += int(detail_ok)

        case_scores.append(case_score)
        detailed_results.append(case_result)

    report = {
        "total_queries": total,
        "keyword_match_accuracy": round(keyword_matches / total, 2),
        "budget_match_accuracy": round(budget_matches / total, 2),
        "review_usage_rate": round(review_usage_matches / total, 2),
        "no_result_handling_accuracy": round(no_result_matches / total, 2),
        "reasoning_presence_rate": round(reasoning_matches / total, 2),
        "answer_detail_rate": round(detail_matches / total, 2),
        "overall_average_score": round(sum(case_scores) / total, 2),
        "details": detailed_results,
    }

    print("\nEvaluation Report")
    print(json.dumps(report, indent=2))

    with open(REPORT_JSON_PATH, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)

    write_markdown_report(report)

    print(f"\nSaved JSON report to: {REPORT_JSON_PATH}")
    print(f"Saved Markdown report to: {REPORT_MD_PATH}")


if __name__ == "__main__":
    evaluate()