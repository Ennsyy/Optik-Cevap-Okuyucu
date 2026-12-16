from typing import Any


def grade_answers(
    results: dict[int, dict[str, Any]],
    answer_key: dict[int, str],
    points_per_question: float = 10.0,
    wrong_penalty: float = 0.0,
) -> dict[str, Any]:
    """Okunan cevapları cevap anahtarıyla karşılaştırır ve puan/net özeti üretir."""
    if not answer_key:
        raise ValueError("Cevap anahtari bos olamaz.")

    details: list[dict[str, Any]] = []
    correct_count = 0
    wrong_count = 0
    blank_count = 0

    for q_num in sorted(answer_key.keys()):
        expected = str(answer_key[q_num]).strip().upper()
        q_result = results.get(q_num, {})
        given = str(q_result.get("secilen", "BOS")).strip().upper()
        fill_ratio = q_result.get("doluluk", 0.0)

        if given == "BOS" or given == "":
            status = "BOS"
            blank_count += 1
        elif given == expected:
            status = "DOGRU"
            correct_count += 1
        else:
            status = "YANLIS"
            wrong_count += 1

        details.append(
            {
                "soru": q_num,
                "verilen": given,
                "dogru_cevap": expected,
                "durum": status,
                "doluluk": fill_ratio,
            }
        )

    raw_score = (correct_count * points_per_question) - (wrong_count * wrong_penalty)
    max_score = len(answer_key) * points_per_question
    final_score = max(0.0, round(raw_score, 2))
    net = round(correct_count - (wrong_count * (wrong_penalty / points_per_question)) if points_per_question > 0 else float(correct_count), 2)

    return {
        "dogru": correct_count,
        "yanlis": wrong_count,
        "bos": blank_count,
        "net": net,
        "puan": final_score,
        "maks_puan": round(max_score, 2),
        "detaylar": details,
    }