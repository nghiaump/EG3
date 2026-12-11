"""Aspect schema: 24 fine aspects in six illness-script blocks, plus one coarse management aspect.

Each entry is (key, block, Vietnamese definition). The Vietnamese definition is the exact text shown to the
aspect labeler (see ``prompts/aspect_labeling.txt``); the labeler answers with the 1-based index of one entry,
or 0 for "none of the above". Out-of-range answers are dropped and counted, never clamped.
"""
from __future__ import annotations

#: (key, block, definition shown to the labeler)
ASPECTS: list[tuple[str, str, str]] = [
    ("definition", "disease", "định nghĩa, khái niệm, tổng quan về bệnh / triệu chứng / khái niệm (\"X là gì\")"),
    ("epidemiology", "disease", "dịch tễ: tần suất, tỷ lệ mắc, tuổi / giới / vùng hay gặp"),
    ("etiology", "disease", "nguyên nhân, căn nguyên, tác nhân gây bệnh"),
    ("risk_factor", "disease", "yếu tố nguy cơ, yếu tố thuận lợi, đối tượng dễ mắc"),
    ("classification", "disease", "phân loại, thể bệnh, thể lâm sàng, phân nhóm"),
    ("pathophysiology", "mechanism", "cơ chế bệnh sinh, sinh lý bệnh: vì sao / bằng cách nào gây ra bệnh hay triệu chứng"),
    ("pathology", "mechanism", "giải phẫu bệnh, tổn thương mô học / đại thể"),
    ("normal_physiology_anatomy", "mechanism", "giải phẫu, sinh lý, mô học, phôi thai BÌNH THƯỜNG; trị số bình thường"),
    ("symptom", "symptoms", "triệu chứng cơ năng (người bệnh kể), bệnh sử, lý do vào viện"),
    ("sign", "symptoms", "triệu chứng thực thể, dấu hiệu khi khám, nghiệm pháp khám"),
    ("symptom_character", "symptoms", "ĐẶC ĐIỂM của một triệu chứng: khởi phát, vị trí, tính chất, hướng lan, mức độ, thời gian / cơn, yếu tố tăng / giảm"),
    ("associated", "symptoms", "triệu chứng đi kèm, hội chứng / nhóm triệu chứng thường gặp cùng nhau"),
    ("course", "course", "diễn tiến tự nhiên, giai đoạn bệnh, tiến triển theo thời gian"),
    ("complication", "course", "biến chứng"),
    ("prognosis", "course", "tiên lượng, yếu tố tiên lượng, theo dõi / tái khám"),
    ("diagnostic_criteria", "diagnosis", "tiêu chuẩn chẩn đoán, chẩn đoán xác định, chẩn đoán dựa vào"),
    ("differential", "diagnosis", "chẩn đoán phân biệt, so sánh hai hay nhiều bệnh, điểm khác nhau, biện luận loại trừ"),
    ("approach_from_findings", "diagnosis", "tiếp cận từ triệu chứng / dữ kiện đến chẩn đoán, lưu đồ, đặt vấn đề, hướng chẩn đoán"),
    ("severity_staging", "diagnosis", "phân độ, mức độ nặng, giai đoạn, thang điểm"),
    ("lab", "tests", "xét nghiệm máu / sinh hoá / huyết học / nước tiểu / khí máu và ý nghĩa kết quả"),
    ("microbiology", "tests", "vi sinh, cấy, huyết thanh học, kháng nguyên / kháng thể, PCR"),
    ("imaging", "tests", "chẩn đoán hình ảnh: X-quang, siêu âm, CT, MRI và hình ảnh điển hình"),
    ("functional_endoscopy", "tests", "thăm dò chức năng, điện tâm đồ, nội soi, đo chức năng hô hấp"),
    ("biopsy_cytology", "tests", "sinh thiết, tế bào học, chọc hút, xét nghiệm dịch (dịch não tuỷ, dịch màng phổi …)"),
    ("management", "management", "MỌI nội dung điều trị: thuốc, liều, phác đồ, thủ thuật, phẫu thuật, chăm sóc, dự phòng"),
]

KEYS: list[str] = [k for k, _, _ in ASPECTS]
BLOCK: dict[str, str] = {k: b for k, b, _ in ASPECTS}
#: the six illness-script blocks, in schema order; ``management`` is a separate coarse aspect
BLOCKS: tuple[str, ...] = ("disease", "mechanism", "symptoms", "course", "diagnosis", "tests")
FINE: list[str] = [k for k in KEYS if k != "management"]

assert len(FINE) == 24 and {BLOCK[k] for k in FINE} == set(BLOCKS)


def definitions() -> str:
    """Numbered list inserted into the labeling prompt (1-based; 0 is appended by the prompt)."""
    return "\n".join(f"{i}. {d}" for i, (_, _, d) in enumerate(ASPECTS, 1))


def parse_label(answer: object) -> str | None | bool:
    """Map the labeler's integer answer to an aspect key.

    Returns the key, ``None`` for 0 ("none of the above"), or ``False`` for an invalid or out-of-range answer,
    which the caller must drop and count.
    """
    if not isinstance(answer, int) or isinstance(answer, bool) or not 0 <= answer <= len(ASPECTS):
        return False
    return KEYS[answer - 1] if answer else None
