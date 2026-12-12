#!/usr/bin/env python3
"""事后探索性分析，未预登记 -- markdown tables for docs/MOTION_V2_POSTHOC_20261208_ZH.md, read straight from the
packaged JSON so that no number in the report is typed by hand.

  python report_tables.py --package results/motion_v2/posthoc_20261208 [--online-summary online/batch1_summary ...]

Prints markdown to stdout: 4.1 gate and reproduction checks, offline deletion metrics per label x snapshot step,
the online tables written by summarize_online.py (copied verbatim), and the A100 accounting.
"""
import argparse
import json
import sys
from pathlib import Path

NOTE = "事后探索性分析，未预登记"
LABELS = ("local_position", "use_time_position", "local_feature", "use_time_feature", "shuffle_local_position",
          "future_attention")


def load(path):
    return json.loads(Path(path).read_text()) if Path(path).is_file() else None


def f(value, digits=3):
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "是" if value else "否"
    if isinstance(value, float):
        return f"{value:.{digits}f}" if abs(value) >= 10 ** -digits or value == 0 else f"{value:.2e}"
    return str(value)


def gate_section(gate, check):
    lines = ["## 4.1 复现检查与闸门（gate.json / check_reproduction.json）", ""]
    if gate is None:
        return lines + ["gate.json 缺失【待确认】", ""]
    lines += [f"闸门总判定 passed = {f(gate['passed'])}（判据在看到结果前固定，见 gate_experiment1.py）", "",
              "| 判据 | 通过 | 数值 |", "|---|---|---|"]
    g1 = gate["G1_hard_checks"]
    lines.append(f"| G1 硬检查全部通过 | {f(g1['passed'])} | "
                 + "; ".join(f"{k}={f(v)}" for k, v in g1["hard_checks"].items()) + " |")
    g2 = gate["G2_ce_vs_17925"]
    lines.append(f"| G2 验证 CE 与 17925 最大绝对差 ≤ {g2['tolerance']} | {f(g2['passed'])} | "
                 f"max abs diff = {f(g2['max_abs_diff_all_arms_all_steps'], 6)}；step0 逐位相等的臂 = "
                 f"{g2['step0_bitwise_equal_arms']} |")
    g3 = gate["G3_local_position_keep_correct"]
    for step, row in g3["steps"].items():
        lines.append(f"| G3 local_position keep-correct @ {step}: {row['target']}±{g3['tolerance']} | "
                     f"{f(row['passed'])} | 种子均值 {f(row['mean_of_seeds'])}（"
                     + "/".join(f(v) for v in row["per_seed"]) + "） |")
    g4 = gate["G4_shuffle_not_above_chance"]
    worst = max(g4["steps"].items(), key=lambda item: item[1]["mean_of_seeds"])
    lines.append(f"| G4 shuffle_local_position 每个 step≥50 不高于 {f(g4['limit'])} | {f(g4['passed'])} | "
                 f"最高的种子均值 {f(worst[1]['mean_of_seeds'])} @ step {worst[0]}（{len(g4['steps'])} 个 step） |")
    lines.append("")
    if check is not None:
        s = check["summary"]
        i, ii, iii, iv = (s.get("i_vs_17925_validation_ce", {}), s.get("ii_step0_weights_vs_17925_exported_pt", {}),
                          s.get("iii_self_consistency", {}), s.get("iv_reference_fit", {}))
        lines += ["| check_reproduction 项 | 数值 |", "|---|---|",
                  f"| i 验证 CE（本次 − 17925，step 0,100,…,1000）| 全部 max abs = "
                  f"{f(i.get('max_abs_diff_all_arms_all_steps'), 6)}；step0 max abs = "
                  f"{f(i.get('max_abs_diff_step0'), 9)}；原规则选点翻转 = "
                  f"{json.dumps(i.get('selection_flips_under_original_rule'), ensure_ascii=False)} |",
                  f"| ii step0 权重 vs 17925 导出 pt | 逐位相等 {ii.get('bitwise_equal_arms')}/"
                  f"{ii.get('arms_with_17925_selected_step0')} 臂；max abs param diff = "
                  f"{f(ii.get('max_abs_param_diff'), 6)} |",
                  f"| iii 快照自洽 | CE 逐位相等 {iii.get('ce_bitwise_equal')}/{iii.get('snapshots_revalidated')} |",
                  f"| iv 参考重拟合 | 通过 {iv.get('arms_passed')}/{iv.get('arms')} 臂 |",
                  f"| hard_checks_passed | {f(check.get('hard_checks_passed'))} |", ""]
    return lines


def offline_section(offline):
    lines = ["## 4.1 离线删除指标（offline_metrics.json；种子 17/29/43 平均）", ""]
    if offline is None:
        return lines + ["offline_metrics.json 缺失【待确认】", ""]
    means = offline["students_mean_over_seeds"]["set"]
    labels = [label for label in LABELS if label in means]
    steps = sorted({int(step) for label in labels for step in means[label]})
    for key, title in (("a", "a = 两新帧段 keep-correct 率（随机 1/3）"),
                       ("b_protection", "b = 信息帧保护率（随机 "
                        + f(offline['random_reference']['b_protection_rate']) + "）")):
        lines += [f"### {title}", "", "| step | " + " | ".join(labels) + " |", "|---" * (len(labels) + 1) + "|"]
        for step in steps:
            lines.append(f"| {step} | " + " | ".join(f(means[label].get(str(step), {}).get(key)) for label in labels)
                         + " |")
        lines.append("")
    refs = offline["references"]
    lines += ["| 参考 | a | b |", "|---|---|---|",
              f"| 随机删除 | {f(offline['random_reference']['a_keep_correct_pair_rate'])} | "
              f"{f(offline['random_reference']['b_protection_rate'])} |",
              f"| 删最旧（FIFO） | {f(refs['delete_oldest']['a_two_new_segment']['keep_correct_pair_rate'])} | "
              f"{f(refs['delete_oldest']['b_informative']['protection_rate'])} |"]
    for label in labels:
        teacher = refs["teacher_argmin"].get(label)
        if teacher:
            lines.append(f"| teacher argmin（{label}） | {f(teacher['a_two_new_segment']['keep_correct_pair_rate'])} | "
                         f"{f(teacher['b_informative']['protection_rate'])} |")
    counts = offline.get("parent_counts", {})
    lines += ["", f"验证父节点 {counts.get('validation_parents')}，两新帧段父节点 {counts.get('two_new_segment_parents')}。",
              ""]
    return lines


def accounting_section(accounting):
    lines = ["## A100 使用（accounting.json）", ""]
    if accounting is None:
        return lines + ["accounting.json 缺失【待确认】", ""]
    lines += [f"规则：{accounting['rule']}", "", "| 作业 | 尝试次数 | 状态 | A100 秒 |", "|---|---|---|---|"]
    for job, entry in sorted(accounting["per_job"].items()):
        lines.append(f"| {job} | {entry['attempts']} | {', '.join(entry['states'])} | {entry['a100_seconds']} |")
    lines += ["", f"本任务作业合计 {accounting['a100_seconds_listed_jobs']} A100 秒；2026-12-08 以来全部 GPU 行合计 "
                  f"{accounting['a100_seconds_all_gpu_rows_since_start']}；预算 "
                  f"{accounting['budget_a100_seconds_experiments_1_and_2']}，剩余 "
                  f"{accounting['remaining_against_budget_all_gpu_rows']}；仍在运行或排队："
                  f"{accounting['still_running_or_pending'] or '无'}。", ""]
    if accounting.get("gpu_rows_not_in_job_list"):
        lines += [f"名单外 GPU 行 {len(accounting['gpu_rows_not_in_job_list'])} 条（已计入上面的全部合计）。", ""]
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--online-summary", action="append", default=None,
                        help="summary folders inside the package (default: every online/*_summary)")
    args = parser.parse_args()
    root = args.package
    checks = root / "snapshots" / "checks"
    lines = [f"<!-- {NOTE}; generated by report_tables.py from {root.as_posix()} -->", ""]
    lines += gate_section(load(checks / "gate.json"), load(checks / "check_reproduction.json"))
    lines += offline_section(load(checks / "offline_metrics.json"))
    summaries = args.online_summary or sorted(p.relative_to(root).as_posix()
                                              for p in (root / "online").glob("*summary") if p.is_dir())
    for name in summaries:
        tables = root / name / "online_tables.md"
        lines += [f"## 4.2/4.3 在线评估（{name}/online_tables.md，原样）", ""]
        lines += tables.read_text().splitlines() if tables.is_file() else ["online_tables.md 缺失【待确认】"]
        lines.append("")
    lines += accounting_section(load(root / "accounting.json"))
    sys.stdout.write("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
