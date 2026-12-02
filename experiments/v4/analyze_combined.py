"""Independently audit and combine frozen v3 and quartic fallback results."""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments" / "v1"))
from audit_pilot import check_success  # noqa: E402

DATA = ROOT / "data" / "v1"
V3 = ROOT / "results" / "v3_joint_full360" / "cases"
V4 = ROOT / "results" / "v4_greedy_quartic" / "cases"
V1_PILOT = ROOT / "results" / "pilot9_results" / "results" / "v1_pilot9" / "cases"
OUTPUT = ROOT / "results" / "combined_v3_v4"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    manifest = read_json(DATA / "manifest.json")
    ids = manifest["case_ids"]
    if len(ids) != 360:
        raise RuntimeError("Expected 360 frozen cases")
    rows = []
    for case_id in ids:
        case = read_json(DATA / "inputs" / f"{case_id}.json")
        seed = read_json(V3 / f"{case_id}.json")
        if seed["success"]:
            result = seed
            branch = seed["selected_branch"]
        else:
            if case["degree"] != 4 or case["planted_terms"] != 4:
                raise RuntimeError(f"Unexpected seed failure: {case_id}")
            result = read_json(V4 / f"{case_id}.json")
            branch = "greedy_fallback"
        if (not result["success"] or result["case_id"] != case_id or
                result["degree"] != case["degree"] or
                result["grid_m"] != case["degree"] + 1 or
                result["grid_n"] != case["degree"] + 1):
            raise RuntimeError(f"Missing or invalid full-grid result: {case_id}")
        independent = check_success(case, result)
        if result["independent_audit"]["terms"] != independent["terms"]:
            raise RuntimeError(f"Saved audit differs: {case_id}")
        rows.append({
            "case_id": case_id, "degree": case["degree"],
            "group": case["group"], "planted_terms": case["planted_terms"],
            "numerical_rank_lower_bound": case["numerical_rank_lower_bound"],
            "terms": result["terms"],
            "gap_to_planted": result["terms"] - case["planted_terms"],
            "at_numerical_lower_bound": result["terms"] == case["numerical_rank_lower_bound"],
            "branch": branch, "runtime_seconds": result["runtime_seconds"],
            "moment_residual": independent["moment_residual"],
            "ordinary_relative_residual": independent["ordinary_relative_residual"],
        })
    by_degree = defaultdict(list)
    by_group = defaultdict(list)
    for row in rows:
        by_degree[row["degree"]].append(row)
        by_group[row["group"]].append(row)
    summary = {
        "planned": len(ids), "checked": len(rows),
        "verified_reconstructions": len(rows),
        "at_numerical_lower_bound": sum(row["at_numerical_lower_bound"] for row in rows),
        "branches": dict(sorted(Counter(row["branch"] for row in rows).items())),
        "by_degree": {str(k): {"checked": len(v),
                               "at_numerical_lower_bound": sum(x["at_numerical_lower_bound"] for x in v)}
                      for k, v in sorted(by_degree.items())},
        "by_group": {k: {"checked": len(v),
                         "at_numerical_lower_bound": sum(x["at_numerical_lower_bound"] for x in v)}
                     for k, v in sorted(by_group.items())},
        "not_at_lower_bound": [row for row in rows if not row["at_numerical_lower_bound"]],
        "max_moment_residual": max(row["moment_residual"] for row in rows),
        "max_ordinary_relative_residual": max(row["ordinary_relative_residual"] for row in rows),
        "audit_passed": True,
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "audit.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True,
                   allow_nan=False) + "\n", encoding="utf-8")
    (OUTPUT / "cases.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2, sort_keys=True,
                   allow_nan=False) + "\n", encoding="utf-8")

    lines = [
        "# 冻结360例：联合矩候选 + 低次数贪心回退",
        "",
        "所有360例均重新读取冻结输入、独立重建矩和普通多项式系数；误差阈值均为1e-8。",
        f"有效重构：{summary['verified_reconstructions']}/360；达到数值秩下界："
        f"{summary['at_numerical_lower_bound']}/360。",
        "",
        "| 次数 | 样本数 | 达数值下界 |",
        "| ---: | ---: | ---: |",
    ]
    lines.extend(f"| {degree} | {item['checked']} | {item['at_numerical_lower_bound']} |"
                 for degree, item in sorted(summary["by_degree"].items(),
                                            key=lambda pair: int(pair[0])))
    lines += ["", "| 样本组 | 样本数 | 达数值下界 |",
              "| --- | ---: | ---: |"]
    lines.extend(f"| {group} | {item['checked']} | {item['at_numerical_lower_bound']} |"
                 for group, item in summary["by_group"].items())
    lines += ["", "| 求解分支 | 例数 |", "| --- | ---: |"]
    lines.extend(f"| {branch} | {count} |"
                 for branch, count in summary["branches"].items())
    lines += ["", "未达到数值下界的例子："]
    for row in summary["not_at_lower_bound"]:
        lines.append(f"- `{row['case_id']}`：构造{row['planted_terms']}项，"
                     f"求得{row['terms']}项，分支 `{row['branch']}`。")
    lines += [
        "", "这批样本均由少数实数 x-chart 仿射幂构造，且生成规则使多数例子满足矩提取的可辨识条件。",
        "矩提取分支在满网格中只激活少数节点；它不是原满支撑逐项删项算法的速度优化，",
        "也不证明对任意三元形式都能稳定达到最少项。低次数回退复用了原逐项删项算法。",
    ]
    if V1_PILOT.exists():
        lines += ["", "## 同9例的项数对照", "",
                  "下表比较相同冻结输入的项数；v1 在 AutoDL，组合方法在本地运行，不比较绝对耗时。",
                  "", "| 次数 | 构造项数 | v1逐项删项 | 组合方法 |",
                  "| ---: | ---: | ---: | ---: |"]
        for case_id in manifest["pilot_ids"]:
            if "_generic_" not in case_id:
                continue
            baseline = read_json(V1_PILOT / f"{case_id}.json")
            row = next(row for row in rows if row["case_id"] == case_id)
            lines.append(f"| {row['degree']} | {row['planted_terms']} | "
                         f"{baseline['terms']} | {row['terms']} |")
    (OUTPUT / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
