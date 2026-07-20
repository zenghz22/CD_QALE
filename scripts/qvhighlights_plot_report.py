#!/usr/bin/env python3
"""Create compact SVG and text reports for a QVHighlights CD-QALE run.

The script intentionally uses only the Python standard library so it works on
servers without matplotlib. It reads training histories plus Step6 evaluation
JSON and writes:
  1) a single SVG figure containing loss curves and routing metrics;
  2) a concise Markdown-style text report for quick copy/paste feedback.
"""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

Color = str
Point = Tuple[float, float]


def read_json(path: Path, default: Any) -> Any:
    if path is None or not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def values(records: List[Dict[str, Any]], key: str) -> List[float]:
    return [float(r[key]) for r in records if key in r and r[key] is not None]


def epochs(records: List[Dict[str, Any]], key: str) -> List[int]:
    return [int(r.get("epoch", i + 1)) for i, r in enumerate(records) if key in r and r[key] is not None]


def esc(text: Any) -> str:
    return html.escape(str(text), quote=True)


def fmt(value: float | int | None, digits: int = 4) -> str:
    if value is None:
        return "N/A"
    return f"{float(value):.{digits}f}"


def polyline(points: Sequence[Point], color: Color, width: float = 2.2) -> str:
    if not points:
        return ""
    pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
    return f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="{width}" />'


def circles(points: Sequence[Point], color: Color) -> str:
    return "".join(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.5" fill="{color}" />' for x, y in points)


def scale_points(xs: Sequence[float], ys: Sequence[float], x: float, y: float, w: float, h: float,
                 y_min: float | None = None, y_max: float | None = None) -> List[Point]:
    if not xs or not ys:
        return []
    x_min, x_max = min(xs), max(xs)
    if x_min == x_max:
        x_min -= 0.5
        x_max += 0.5
    if y_min is None:
        y_min = min(ys)
    if y_max is None:
        y_max = max(ys)
    if y_min == y_max:
        y_min -= 0.5
        y_max += 0.5
    out = []
    for xv, yv in zip(xs, ys):
        px = x + (xv - x_min) / (x_max - x_min) * w
        py = y + h - (yv - y_min) / (y_max - y_min) * h
        out.append((px, py))
    return out


def panel(x: float, y: float, w: float, h: float, title: str) -> List[str]:
    return [
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="14" fill="#ffffff" stroke="#1f2937" stroke-width="1.5" />',
        f'<text x="{x + 18}" y="{y + 30}" font-size="19" font-weight="700" fill="#111827">{esc(title)}</text>',
        f'<line x1="{x + 55}" y1="{y + h - 42}" x2="{x + w - 30}" y2="{y + h - 42}" stroke="#d1d5db" />',
        f'<line x1="{x + 55}" y1="{y + 52}" x2="{x + 55}" y2="{y + h - 42}" stroke="#d1d5db" />',
    ]


def y_domain(records: List[Dict[str, Any]], keys: Sequence[Tuple[str, str, Color]],
             y_fixed: Tuple[float, float] | None) -> Tuple[float, float] | None:
    if y_fixed:
        return y_fixed
    all_values: List[float] = []
    for key, _label, _color in keys:
        all_values.extend(values(records, key))
    if not all_values:
        return None
    y_min, y_max = min(all_values), max(all_values)
    if y_min == y_max:
        pad = max(abs(y_min) * 0.1, 0.1)
    else:
        pad = (y_max - y_min) * 0.08
    return y_min - pad, y_max + pad


def add_y_ticks(parts: List[str], x: float, y: float, h: float, y_min: float, y_max: float,
                ticks: int = 5) -> None:
    for i in range(ticks):
        frac = i / max(ticks - 1, 1)
        value = y_min + (y_max - y_min) * frac
        py = y + h - frac * h
        parts.append(f'<line x1="{x - 4}" y1="{py:.1f}" x2="{x}" y2="{py:.1f}" stroke="#9ca3af" />')
        parts.append(f'<line x1="{x}" y1="{py:.1f}" x2="{x + 5}" y2="{py:.1f}" stroke="#e5e7eb" />')
        parts.append(f'<text x="{x - 8}" y="{py + 4:.1f}" text-anchor="end" font-size="11" fill="#6b7280">{fmt(value, 2)}</text>')


def add_line_chart(parts: List[str], records: List[Dict[str, Any]], keys: Sequence[Tuple[str, str, Color]],
                   x: float, y: float, w: float, h: float, title: str, y_fixed: Tuple[float, float] | None = None) -> None:
    parts.extend(panel(x, y, w, h, title))
    plot_x, plot_y, plot_w, plot_h = x + 55, y + 52, w - 85, h - 94
    legend_x = x + 55
    domain = y_domain(records, keys, y_fixed)
    has_data = domain is not None
    if domain is not None:
        y_min, y_max = domain
        add_y_ticks(parts, plot_x, plot_y, plot_h, y_min, y_max)
    for idx, (key, label, color) in enumerate(keys):
        xs = epochs(records, key)
        ys = values(records, key)
        if not xs or not ys or domain is None:
            continue
        y_min, y_max = domain
        pts = scale_points(xs, ys, plot_x, plot_y, plot_w, plot_h, y_min, y_max)
        parts.append(polyline(pts, color))
        parts.append(circles(pts, color))
        # Mark the final value directly on the curve for easier reading.
        if pts:
            lx, ly = pts[-1]
            parts.append(f'<text x="{lx + 6:.1f}" y="{ly - 6:.1f}" font-size="11" fill="{color}">{esc(label)}={fmt(ys[-1], 3)}</text>')
        ly = y + h - 17 + idx * 16
        parts.append(f'<circle cx="{legend_x}" cy="{ly}" r="4" fill="{color}" />')
        parts.append(f'<text x="{legend_x + 10}" y="{ly + 5}" font-size="13" fill="#374151">{esc(label)}</text>')
    if not has_data:
        parts.append(f'<text x="{x + w / 2}" y="{y + h / 2}" text-anchor="middle" font-size="16" fill="#6b7280">无可用数据</text>')


def add_bar_chart(parts: List[str], metrics: Dict[str, Dict[str, float]], pos_text: str,
                  x: float, y: float, w: float, h: float, title: str) -> None:
    parts.extend(panel(x, y, w, h, title))
    if not metrics:
        parts.append(f'<text x="{x + w / 2}" y="{y + h / 2}" text-anchor="middle" font-size="16" fill="#6b7280">无 Step6 metrics</text>')
        return
    names = list(metrics.keys())
    plot_x, plot_y, plot_w, plot_h = x + 55, y + 58, w - 95, h - 120
    add_y_ticks(parts, plot_x, plot_y, plot_h, 0.0, 1.0, ticks=6)
    series = [
        ("avg_oracle_recall", "Recall", "#2563eb"),
        ("hit_any_rate", "Hit-any", "#059669"),
        ("avg_decode_ratio", "Decode", "#ea580c"),
    ]
    group_w = plot_w / max(len(names), 1)
    bar_w = min(24, group_w / 4)
    for i, name in enumerate(names):
        cx = plot_x + i * group_w + group_w / 2
        for j, (key, _label, color) in enumerate(series):
            val = float(metrics[name].get(key, 0.0))
            clipped = max(0.0, min(1.0, val))
            bh = clipped * plot_h
            bx = cx + (j - 1) * (bar_w + 3) - bar_w / 2
            by = plot_y + plot_h - bh
            parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" fill="{color}" />')
            parts.append(f'<text x="{bx + bar_w / 2:.1f}" y="{by - 4:.1f}" text-anchor="middle" font-size="10" fill="{color}">{fmt(val, 2)}</text>')
        parts.append(f'<text x="{cx:.1f}" y="{plot_y + plot_h + 18:.1f}" text-anchor="middle" font-size="12" fill="#374151">{esc(name)}</text>')
    for j, (_key, label, color) in enumerate(series):
        lx = x + 55 + j * 95
        ly = y + h - 20
        parts.append(f'<rect x="{lx}" y="{ly - 10}" width="12" height="12" fill="{color}" />')
        parts.append(f'<text x="{lx + 18}" y="{ly}" font-size="13" fill="#374151">{esc(label)}</text>')
    parts.append(f'<text x="{x + w - 18}" y="{y + h - 20}" text-anchor="end" font-size="12" fill="#6b7280">{esc(pos_text)}</text>')


def add_recall_histogram_chart(parts: List[str], metrics: Dict[str, Dict[str, Any]],
                               x: float, y: float, w: float, h: float, title: str) -> None:
    """Plot per-query oracle recall histograms for each top-k setting."""
    parts.extend(panel(x, y, w, h, title))
    if not metrics:
        parts.append(f'<text x="{x + w / 2}" y="{y + h / 2}" text-anchor="middle" font-size="16" fill="#6b7280">无 recall distribution</text>')
        return

    names = list(metrics.keys())
    first_dist = metrics[names[0]].get("recall_distribution", {}) if names else {}
    bins = first_dist.get("histogram_bins", ["0", "(0,0.2]", "(0.2,0.4]", "(0.4,0.6]", "(0.6,0.8]", "(0.8,1.0]"])
    distributions = [metrics[name].get("recall_distribution", {}) for name in names]
    counts_by_name = [dist.get("histogram_counts", [0] * len(bins)) for dist in distributions]
    max_count = max([max(counts) if counts else 0 for counts in counts_by_name] + [1])

    plot_x, plot_y, plot_w, plot_h = x + 65, y + 58, w - 105, h - 115
    add_y_ticks(parts, plot_x, plot_y, plot_h, 0.0, float(max_count), ticks=5)
    group_w = plot_w / max(len(bins), 1)
    bar_w = min(22, group_w / max(len(names) + 1, 2))
    colors = ["#2563eb", "#059669", "#ea580c", "#7c3aed", "#0891b2"]

    for i, bin_label in enumerate(bins):
        group_center = plot_x + i * group_w + group_w / 2
        for j, (name, counts) in enumerate(zip(names, counts_by_name)):
            count = int(counts[i]) if i < len(counts) else 0
            bh = count / max_count * plot_h
            bx = group_center + (j - (len(names) - 1) / 2) * (bar_w + 3) - bar_w / 2
            by = plot_y + plot_h - bh
            color = colors[j % len(colors)]
            parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" fill="{color}" />')
            if count > 0:
                parts.append(f'<text x="{bx + bar_w / 2:.1f}" y="{by - 4:.1f}" text-anchor="middle" font-size="10" fill="{color}">{count}</text>')
        parts.append(f'<text x="{group_center:.1f}" y="{plot_y + plot_h + 18:.1f}" text-anchor="middle" font-size="11" fill="#374151">{esc(bin_label)}</text>')

    for j, name in enumerate(names):
        lx = x + 65 + j * 95
        ly = y + h - 20
        color = colors[j % len(colors)]
        dist = metrics[name].get("recall_distribution", {})
        zr = float(dist.get("zero_recall_rate", 0.0))
        parts.append(f'<rect x="{lx}" y="{ly - 10}" width="12" height="12" fill="{color}" />')
        parts.append(f'<text x="{lx + 18}" y="{ly}" font-size="13" fill="#374151">{esc(name)} zero={fmt(zr, 2)}</text>')


def best_record(records: List[Dict[str, Any]], key: str, higher_is_better: bool = True) -> Dict[str, Any] | None:
    valid = [r for r in records if key in r and r[key] is not None]
    if not valid:
        return None
    return max(valid, key=lambda r: float(r[key])) if higher_is_better else min(valid, key=lambda r: float(r[key]))


def latest(records: List[Dict[str, Any]]) -> Dict[str, Any] | None:
    return records[-1] if records else None


def build_text_report(phase1: List[Dict[str, Any]], router: List[Dict[str, Any]], eval_summary: Dict[str, Any],
                      checkpoint_dir: Path, eval_json: Path, svg_output: Path) -> str:
    lines = [
        "# CD-QALE QVHighlights 训练与验证简报",
        "",
        f"- checkpoint_dir: `{checkpoint_dir}`",
        f"- eval_json: `{eval_json}`",
        f"- svg_report: `{svg_output}`",
        "",
    ]

    if phase1:
        first = phase1[0]
        last = latest(phase1) or {}
        best_r1 = best_record(phase1, "recall@1", higher_is_better=True)
        lines.extend([
            "## 网络A：视觉-CLIP 对齐",
            f"- epochs: {len(phase1)}",
            f"- loss: {fmt(first.get('loss'))} → {fmt(last.get('loss'))}",
            f"- recall@1: {fmt(first.get('recall@1'))} → {fmt(last.get('recall@1'))}",
        ])
        if best_r1:
            lines.append(f"- best recall@1: {fmt(best_r1.get('recall@1'))} @ epoch {best_r1.get('epoch')}")
        lines.append("")
    else:
        lines.extend(["## 网络A：视觉-CLIP 对齐", "- 未找到 phase1_history.json", ""])

    if router:
        first = router[0]
        last = latest(router) or {}
        best_r20 = best_record(router, "recall@20%", higher_is_better=True)
        best_r10 = best_record(router, "recall@10%", higher_is_better=True)
        best_r30 = best_record(router, "recall@30%", higher_is_better=True)
        lines.extend([
            "## 网络B：路由训练",
            f"- epochs: {len(router)}",
            f"- loss_total: {fmt(first.get('loss_total'))} → {fmt(last.get('loss_total'))}",
            f"- loss_bpr: {fmt(first.get('loss_bpr'))} → {fmt(last.get('loss_bpr'))}",
            f"- latest recall@10/20/30%: {fmt(last.get('recall@10%'))} / {fmt(last.get('recall@20%'))} / {fmt(last.get('recall@30%'))}",
        ])
        if best_r10:
            lines.append(f"- best recall@10%: {fmt(best_r10.get('recall@10%'))} @ epoch {best_r10.get('epoch')}")
        if best_r20:
            lines.append(f"- best recall@20%: {fmt(best_r20.get('recall@20%'))} @ epoch {best_r20.get('epoch')}")
        if best_r30:
            lines.append(f"- best recall@30%: {fmt(best_r30.get('recall@30%'))} @ epoch {best_r30.get('epoch')}")
        lines.append("")
    else:
        lines.extend(["## 网络B：路由训练", "- 未找到 router_history.json", ""])

    metrics = eval_summary.get("metrics", {}) if isinstance(eval_summary, dict) else {}
    pos = eval_summary.get("pos_gops", {}) if isinstance(eval_summary, dict) else {}
    lines.extend([
        "## Step6 推理验证",
        f"- split: {eval_summary.get('split', 'unknown') if isinstance(eval_summary, dict) else 'unknown'}",
        f"- samples: {eval_summary.get('count', 0) if isinstance(eval_summary, dict) else 0}",
        f"- unique_videos: {eval_summary.get('unique_videos', 0) if isinstance(eval_summary, dict) else 0}",
        f"- avg_pos_gops: {fmt(pos.get('avg_pos_gops'))}",
        f"- avg_pos_ratio: {fmt(pos.get('avg_pos_ratio'))}",
        "",
    ])
    if metrics:
        lines.append("| topk | oracle_recall | hit_any | decode_ratio |")
        lines.append("|---|---:|---:|---:|")
        for name, metric in metrics.items():
            lines.append(
                f"| {name} | {fmt(metric.get('avg_oracle_recall'))} | "
                f"{fmt(metric.get('hit_any_rate'))} | {fmt(metric.get('avg_decode_ratio'))} |"
            )
        lines.append("")
        lines.append("### Per-query recall 分布")
        lines.append("| topk | median | p25 | p75 | zero_recall_rate | full_recall_rate | histogram_counts |")
        lines.append("|---|---:|---:|---:|---:|---:|---|")
        for name, metric in metrics.items():
            dist = metric.get("recall_distribution", {})
            lines.append(
                f"| {name} | {fmt(dist.get('median'))} | {fmt(dist.get('p25'))} | "
                f"{fmt(dist.get('p75'))} | {fmt(dist.get('zero_recall_rate'))} | "
                f"{fmt(dist.get('full_recall_rate'))} | {dist.get('histogram_counts', [])} |"
            )
    else:
        lines.append("- 未找到 Step6 metrics")
    lines.append("")

    # Very small heuristic to make follow-up discussion easier.
    if router and metrics:
        last = latest(router) or {}
        lines.append("## 快速解读")
        if len(router) >= 2 and last.get("loss_total") is not None and router[0].get("loss_total") is not None:
            if float(last["loss_total"]) < float(router[0]["loss_total"]):
                lines.append("- 训练 loss 有下降，说明路由器在当前监督上学到了信号。")
            else:
                lines.append("- 训练 loss 未明显下降，建议检查学习率、负样本和 oracle 稀疏度。")
        best_metric_name, best_metric = max(
            metrics.items(), key=lambda kv: float(kv[1].get("hit_any_rate", 0.0))
        )
        lines.append(
            f"- 当前 hit-any 最好的设置是 {best_metric_name}，"
            f"hit_any={fmt(best_metric.get('hit_any_rate'))}，"
            f"decode_ratio={fmt(best_metric.get('avg_decode_ratio'))}。"
        )
        lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Create SVG and text reports from CD-QALE QVHighlights run artifacts")
    p.add_argument("--checkpoint-dir", type=Path, required=True, help="Directory containing phase1_history.json and router_history.json")
    p.add_argument("--eval-json", type=Path, required=True, help="Step6 evaluation JSON from qvhighlights_eval_val_step6.py")
    p.add_argument("--output", type=Path, required=True, help="Output SVG path")
    p.add_argument("--text-output", type=Path, default=None, help="Output text/Markdown report path. Defaults to OUTPUT with .txt suffix")
    p.add_argument("--title", default="CD-QALE QVHighlights 训练与验证报告")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    checkpoint_dir = args.checkpoint_dir.expanduser().resolve()
    phase1 = read_json(checkpoint_dir / "phase1_history.json", [])
    router = read_json(checkpoint_dir / "router_history.json", [])
    eval_json = args.eval_json.expanduser().resolve()
    eval_summary = read_json(eval_json, {})
    metrics = eval_summary.get("metrics", {}) if isinstance(eval_summary, dict) else {}
    pos = eval_summary.get("pos_gops", {}) if isinstance(eval_summary, dict) else {}
    pos_text = f"samples={eval_summary.get('count', 0)} videos={eval_summary.get('unique_videos', 0)} avg_pos={float(pos.get('avg_pos_gops', 0.0)):.2f}"

    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1400" height="1600" viewBox="0 0 1400 1600">',
        '<rect width="1400" height="1600" fill="#f7fafc" />',
        f'<text x="50" y="52" font-size="30" font-weight="700" fill="#111827">{esc(args.title)}</text>',
        f'<text x="50" y="82" font-size="15" fill="#6b7280">checkpoint={esc(checkpoint_dir)} | eval={esc(eval_json)}</text>',
    ]
    # Keep metrics with different units/scales in separate panels. In particular,
    # phase1 loss and recall@1 should not share a single y-axis.
    add_line_chart(parts, phase1, [("loss", "Phase1 Loss", "#dc2626")],
                   50, 115, 620, 300, "网络A：阶段1 Loss", None)
    add_line_chart(parts, phase1, [("recall@1", "Recall@1", "#059669")],
                   730, 115, 620, 300, "网络A：阶段1 Recall@1", (0.0, 1.0))
    add_line_chart(parts, router, [("loss_total", "Total", "#dc2626"), ("loss_bpr", "BPR", "#ea580c")],
                   50, 475, 620, 300, "网络B：主训练损失", None)
    add_line_chart(parts, router, [("loss_listnet", "ListNet", "#7c3aed"), ("loss_align", "Align", "#0891b2")],
                   730, 475, 620, 300, "网络B：辅助损失", None)
    add_line_chart(parts, router, [("recall@10%", "R@10%", "#2563eb"), ("recall@20%", "R@20%", "#059669"), ("recall@30%", "R@30%", "#ea580c")],
                   50, 835, 620, 300, "训练内部验证 Recall", (0.0, 1.0))
    add_bar_chart(parts, metrics, pos_text, 730, 835, 620, 300, f"Step6 官方验证路由指标（split={eval_summary.get('split', 'unknown')}）")
    add_recall_histogram_chart(parts, metrics, 50, 1195, 1300, 300, "Step6 每条样本 Oracle Recall 分布直方图")
    parts.append('</svg>')

    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(parts), encoding="utf-8")
    print(f"Saved report SVG to: {output}")

    text_output = args.text_output.expanduser().resolve() if args.text_output else output.with_suffix(".txt")
    text_output.parent.mkdir(parents=True, exist_ok=True)
    text = build_text_report(phase1, router, eval_summary, checkpoint_dir, eval_json, output)
    text_output.write_text(text, encoding="utf-8")
    print(f"Saved text report to: {text_output}")


if __name__ == "__main__":
    main()
