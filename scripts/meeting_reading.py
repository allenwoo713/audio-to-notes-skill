"""Render the reviewed dialogue and keep exact replay intervals available."""

from meeting import timestamp


def gap_ranges(source):
    """Return long portions of the processed source not sent to ASR."""
    if "source_range" not in source or "recognition_windows" not in source:
        return None  # Old work directories did not record recognition coverage.
    cursor, end = source["source_range"]
    gaps = []
    for a, b in source["recognition_windows"]:
        if a - cursor >= 30:
            gaps.append([cursor, a])
        cursor = max(cursor, b)
    if end - cursor >= 30:
        gaps.append([cursor, end])
    return gaps


def quality(groups, gaps):
    voiced = [g for g in groups if g["text"].strip()]
    empty = len(groups) - len(voiced)
    pending = sum(g["needs_review"] for g in groups)
    last = max((g["end"] for g in voiced), default=None)
    reasons = []
    if not voiced:
        reasons.append("没有可辨认的发言")
    if len(groups) >= 5 and (empty * 4 >= len(groups) or pending * 2 >= len(groups)):
        reasons.append("大量轮次缺字或仍待回听")
    if any(not g["text"].strip() and g["end"] - g["start"] >= 15 for g in groups):
        reasons.append("存在连续至少 15 秒的未辨清区间")
    if gaps:
        reasons.append("有连续至少 30 秒的区间未送入听写")
    return dict(
        status="待复核" if reasons else "上下文校订",
        reasons=reasons,
        groups=len(groups),
        empty_groups=empty,
        pending_groups=pending,
        last_text_end=last,
        unexamined_gaps=gaps,
    )


def reading(groups, report, conflict_line):
    lines = [f"# 会议逐字稿（{report['status']}）", ""]
    if report["reasons"]:
        lines += ["；".join(report["reasons"]) + "。", ""]
    paragraphs, empty_ranges = [], []
    last_empty = False
    for group in groups:
        start, end, speaker = group["start"], group["end"], group["speaker"]
        text = group["text"].strip()
        if not text:
            if last_empty and start - empty_ranges[-1][1] <= 1.2:
                empty_ranges[-1][1] = max(empty_ranges[-1][1], end)
            else:
                empty_ranges.append([start, end])
            last_empty = True
            continue
        marker = (
            f"〔待回听 {timestamp(start)}〕"
            if group["needs_review"] and "待回听" not in text
            else ""
        )
        prev = paragraphs[-1] if paragraphs else None
        if (
            prev
            and not last_empty
            and prev["speaker"] == speaker
            and speaker not in {"待确认", "重叠", "其他声音"}
            and start - prev["end"] <= 1.2
            and end - prev["start"] <= 40
        ):
            separator = (
                " " if prev["text"][-1:].isascii() and text[:1].isascii() else ""
            )
            prev["text"] += separator + text + marker
            prev["end"] = max(prev["end"], end)
        else:
            paragraphs.append(
                dict(start=start, end=end, speaker=speaker, text=text + marker)
            )
        last_empty = False
    for p in paragraphs:
        lines += [
            f"**{p['speaker']}** `{timestamp(p['start'])}–{timestamp(p['end'])}`",
            p["text"],
            "",
        ]
    if empty_ranges:
        lines += ["## 未辨清的区间", ""]
        examples = empty_ranges
        if len(empty_ranges) > 8:
            examples = sorted(
                sorted(empty_ranges, key=lambda x: x[1] - x[0], reverse=True)[:8]
            )
            lines.append(
                f"共有 {len(empty_ranges)} 处，以下按时间列出最长的 8 处。详见同目录 replay.md。"
            )
        lines += [f"- {timestamp(a)}–{timestamp(b)}" for a, b in examples]
        lines.append("")
    if report["unexamined_gaps"]:
        lines += ["## 尚未核实有无对话的长间隔", ""]
        lines += [
            f"- {timestamp(a)}–{timestamp(b)}" for a, b in report["unexamined_gaps"]
        ]
        lines.append("")
    conflicts = [c for g in groups for c in g.get("source_conflicts", [])]
    if conflicts:
        lines += ["## 关键措辞分歧", ""]
        if len(conflicts) > 8:
            lines.append(
                f"按时间列出前 8 项。全部 {len(conflicts)} 项详见同目录 replay.md。"
            )
        lines += [conflict_line(c) for c in conflicts[:8]]
    return "\n".join(lines) + "\n"


def replay(groups, conflict_line):
    lines = ["# 回听清单", ""]
    for g in groups:
        if not g["needs_review"]:
            continue
        lines.append(
            f"- {timestamp(g['start'])}–{timestamp(g['end'])}　{g['speaker']}　"
            + (g["text"].strip() or "未辨清")
            + "　"
            + g["reason"]
        )
        lines.extend(conflict_line(c) for c in g.get("source_conflicts", []))
    if len(lines) == 2:
        lines.append("没有待回听的轮次。")
    return "\n".join(lines) + "\n"
