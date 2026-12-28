"""The report generator, on made-up runs and texts."""
import builtins
import csv
import io
import json
import pathlib
import re

import pytest

from helpers import make_fixture_runs
from sgr import collect, report, report_metrics, report_tables, run_matrix

ALL = ["gamer", "ss", "ss_sr", "ss_anbe", "full"]
BENCH = """# Sweep
| design | N | kernel version | ref_ms | sweep_h_ms | sweep_v_ms | sweep_ratio |
|---|---|---|---|---|---|---|
| ispd18_test5 | 640 | original | 0.05 | 0.10 | 0.15 | 5.00 |
| ispd18_test5 | 640 | final | 0.05 | 0.06 | 0.06 | 2.40 |
| ispd19_test9 | 1440 | final | 0.10 | 0.08 | 0.08 | 1.60 |

One via step takes
0.120 and 0.738 ms on the designs.
"""


@pytest.fixture
def inputs(tmp_path):
    """Overrides that point every input besides the tag at tmp_path, where nothing exists yet."""
    return dict(weak_gate=tmp_path / "weak_gate.json", frozen=tmp_path / "frozen.json",
                bench=tmp_path / "sweep-vs-ref.md", tuning_log=tmp_path / "tuning-log.md",
                runs_dir=tmp_path / "other_runs", text_dir=tmp_path / "text",
                data_dir=tmp_path / "data")


def chapter(md, number):
    """The text of chapter `number`, without its heading."""
    return re.search(rf"^## {number}\. [^\n]*\n(.*?)(?=^## |\Z)", md, re.M | re.S).group(1)


def subsection(text, title):
    return re.search(rf"^### [^\n]*{re.escape(title)}[^\n]*\n(.*?)(?=^### |\Z)", text,
                     re.M | re.S).group(1)


def rows(text, *cells):
    """The table rows, as lists of cells, that start with `cells`."""
    found = [[c.strip() for c in line.strip("|").split("|")]
             for line in text.splitlines() if line.startswith("|")]
    return [row for row in found if row[:len(cells)] == list(cells)]


def bare_tables(md):
    """Headers of tables without a row."""
    lines = md.splitlines()
    return [lines[i - 1] for i, line in enumerate(lines)
            if re.fullmatch(r"\|(-+\|)+", line)
            and not (i + 1 < len(lines) and lines[i + 1].startswith("|"))]


def test_report_from_fixture(tmp_path):
    tag = make_fixture_runs(tmp_path, designs=["ispd18_test5"], routers=["gamer", "ss", "full"])
    md = report.build(tag_dir=tag)
    for h in ("## 1. 設定", "## 2. 比較表", "## 3. 驗收條件", "## 4. 開發集指標", "## 5. 圖",
              "## 6. dense sweep", "## 7. 限制"):
        assert h in md
    assert "ispd18_test5" in md and "缺：" in md
    assert "官方 ISPD24 evaluator" in md


def test_nothing_exists(tmp_path, inputs):
    md = report.build(tmp_path / "no_tag", **inputs)
    assert bare_tables(md) == []
    for path in (inputs["weak_gate"], inputs["frozen"], inputs["bench"], inputs["tuning_log"],
                 inputs["data_dir"] / "acceptance.json", inputs["data_dir"] / "ncu.json",
                 inputs["runs_dir"] / "dev_order" / "comparison.csv",
                 tmp_path / "no_tag" / "comparison.csv"):
        assert f"缺：{path}" in md, path
    assert "## 摘要" not in md and str(inputs["text_dir"]) not in md


def test_no_empty_cell_and_no_bare_table(tmp_path, inputs):
    tag = make_fixture_runs(tmp_path, ["ispd18_test5"], ALL)
    md = report.build(tag, **inputs)
    assert bare_tables(md) == []
    assert not re.search(r"^\|(.*\|)? *\|", md, re.M)
    assert not re.search(r"\bnan\b|None", md)


def test_a_missing_column_is_named(tmp_path, inputs):
    columns = [c for c in collect.COLUMNS if c != "score_excl_pin"]
    tag = make_fixture_runs(tmp_path, ["ispd18_test5"], ["gamer", "ss"], columns=columns)
    md = report.build(tag, **inputs)
    assert f"缺：{tag / 'comparison.csv'}（沒有欄位 score_excl_pin）" in md


def test_texts_are_inserted_verbatim(tmp_path, inputs):
    inputs["text_dir"].mkdir()
    (inputs["text_dir"] / "summary.md").write_text("整體結論 *A*。\n")
    (inputs["text_dir"] / "ch2.md").write_text("比較的結論 `B`。\n\n第二段。\n")
    md = report.build(tmp_path / "no_tag", **inputs)
    assert md.index("## 摘要\n\n整體結論 *A*。") < md.index("## 1. 設定")
    assert "## 2. 比較表\n\n比較的結論 `B`。\n\n第二段。\n" in md


def test_verdicts_come_from_the_file(tmp_path, inputs):
    inputs["data_dir"].mkdir()
    path = inputs["data_dir"] / "acceptance.json"
    path.write_text(json.dumps([
        {"item": 1, "status": "通過", "evidence": "work/runs/smoke"},
        {"item": 3, "status": "未通過", "evidence": "a|b", "explanation": "批次比值不到 0.9"},
        {"item": 4, "status": "未通過", "evidence": "x"},
        {"item": 5, "status": "大概", "evidence": "x"}]))
    text = chapter(report.build(tmp_path / "no_tag", **inputs), 3)
    verdict = {row[0]: row[2] for row in rows(text) if row[0].isdigit()}
    assert verdict == {"1": "通過", "3": "未通過", "4": "未通過",
                       **{n: "未通過（缺依據）" for n in "25678"}}
    assert "批次比值不到 0.9" in text and r"a\|b" in text
    assert f"缺：{path}（沒有第 2、5、6、7、8 項的判定）" in text
    assert f"缺：{path}（第 4 項未通過，但沒有 explanation）" in text


def test_numbers_of_acceptance_item_3(tmp_path, inputs):
    tag = make_fixture_runs(tmp_path, ["ispd18_test5"], [*ALL, "ss_pad2"])
    text = chapter(report.build(tag, **inputs), 3)
    values = {row[0]: row[1] for row in rows(text) if len(row) == 4}
    assert values["launches_total(ss) / launches_total(gamer)"] == "0.1000"
    assert values["peak_gpu_mb(ss) / peak_gpu_mb(gamer)"] == "0.2500"
    assert values["nets_rerouted(full) / nets_rerouted(ss)"] == "0.7500"
    assert values["score(full) / score(gamer)"] == "0.9000"
    assert values["score_excl_pin(full) / score_excl_pin(gamer)"] == "0.8000"


def test_rr_s_with_fewer_than_five_repetitions_is_marked(tmp_path, inputs):
    five = make_fixture_runs(tmp_path / "a", ["ispd18_test5"], ["gamer", "ss"])
    two = make_fixture_runs(tmp_path / "b", ["ispd18_test5"], ["gamer", "ss"], repeats=2)
    cells = [subsection(chapter(report.build(tag, **inputs), 2), "執行時間") for tag in (five, two)]
    assert "7.00 [5.00–9.00]" in rows(cells[0], "ispd18_test5", "ss")[0]
    assert "†" not in "".join(rows(cells[0], "ispd18_test5", "ss")[0])
    row = rows(cells[1], "ispd18_test5", "ss")[0]
    assert "5.50 [5.00–6.00]†" in row and "2" in row
    assert "1.91×†" in row  # 10.5 / 5.5


def test_holdout_is_only_in_the_comparison(tmp_path, inputs, monkeypatch):
    holdout = run_matrix.HOLDOUT[0]
    tag = make_fixture_runs(tmp_path, ["ispd18_test5", holdout], ["gamer", "ss", "full"])
    opened = []
    real = io.open

    def spy(file, *args, **kwargs):
        opened.append(str(file))
        return real(file, *args, **kwargs)

    monkeypatch.setattr(io, "open", spy)
    monkeypatch.setattr(builtins, "open", spy)
    monkeypatch.setattr(pathlib.Path, "open", spy)
    md = report.build(tag, **inputs)
    assert str(tag / "ispd18_test5/weak/full/trace_1/metrics.json") in opened  # the spy works
    assert not [path for path in opened if f"/{holdout}/" in path
                and not path.endswith("/status.json")]
    assert rows(chapter(md, 2), holdout, "full")
    for number in (3, 4, 5, 6):
        assert holdout not in chapter(md, number)


def test_holdout_directories_are_refused(tmp_path):
    runs = report_metrics.Runs(tmp_path)
    with pytest.raises(ValueError, match="development"):
        runs.metrics(run_matrix.HOLDOUT[0], "full", "trace")


def test_metrics_of_the_two_routers(tmp_path, inputs):
    tag = make_fixture_runs(tmp_path, ["ispd18_test5"], ["gamer", "ss", "full"])
    text = chapter(report.build(tag, **inputs), 4)
    m01 = subsection(text, "M01")
    # sum A / sum V = 64 / 480; both eboxes own 44 of 240 cells in every step
    assert rows(m01, "ispd18_test5", "full")[0][2:4] == ["13.3%", "86.7%"]
    assert rows(m01, "ispd18_test5", "gamer")[0][2] == "100%"
    assert rows(m01, "ispd18_test5", "gamer（A_bbox）")[0][2] == "13.3%"
    assert "81.7%" in rows(subsection(text, "M03"), "ispd18_test5", "full")[1]
    assert "a GAMER trace has no ebox" in subsection(text, "M02")
    missing = tag / "ispd18_test5/weak/{ss_sr,ss_anbe}/trace_1/metrics.json"
    assert f"缺：{missing}" in m01


def test_sections_of_chapter_4_follow_the_spec(tmp_path, inputs):
    text = chapter(report.build(tmp_path / "no_tag", **inputs), 4)
    found = [re.match(r"### (M\d\d|批次上限)", line).group(1)
             for line in text.splitlines() if line.startswith("### ")]
    assert found == ["M01", "批次上限", "M02", *[f"M{i:02d}" for i in range(4, 17)],
                     "M18"]


def test_f_flow_puts_the_router_into_the_flow_of_gamer(tmp_path, inputs):
    tag = make_fixture_runs(tmp_path, ["ispd18_test5"], ["gamer", "full"])
    m06 = subsection(chapter(report.build(tag, **inputs), 4), "M06")
    full = rows(m06, "ispd18_test5", "full")[0]
    # medians: rr_s 12 and 6, maze_s 5, flow 20, so 5 / (20 - 12 + 6); f_maze is of timed_1
    assert full[2:4] == ["75%", "35.7%"]
    assert rows(m06, "ispd18_test5", "gamer")[0][3] == "45%"


def test_dense_sweep_ratio(tmp_path, inputs):
    inputs["bench"].write_text(BENCH)
    text = chapter(report.build(tmp_path / "no_tag", **inputs), 6)
    assert "1.60–2.40" in text and "只能當上限" not in text
    assert rows(text, "ispd19_test9")[-1][-2:] == ["0.738", "0.160"]
    inputs["bench"].write_text(BENCH.replace("| 1.60 |", "| 4.10 |"))
    assert "只能當上限" in chapter(report.build(tmp_path / "no_tag", **inputs), 6)


def test_runs_that_are_not_ok_are_listed(tmp_path, inputs):
    tag = make_fixture_runs(tmp_path, ["ispd18_test5"], ["gamer", "ss"])
    run = tag / "ispd18_test5/weak/ss/timed_2"
    (run / "status.json").write_text(json.dumps({"status": "timeout"}))
    (run / "log.txt").write_text("a\nrun_matrix: timed out after 7200 s\n")
    text = chapter(report.build(tag, **inputs), 2)
    assert rows(text, "ispd18_test5/weak/ss/timed_2")[0][1:] == ["timeout",
                                                                "timed out after 7200 s"]


def test_settings_come_from_the_files(tmp_path, inputs):
    tag = make_fixture_runs(tmp_path, ["ispd18_test5"], ["gamer", "full"])
    inputs["frozen"].write_text(json.dumps({"weak_mode": "blind", "rounds": 3,
                                            "route_len_per_pin": 130, "frozen_commit": "abc123"}))
    run = {"pr_routed_nets": 40000, "pr_ovfl_nets": 36812, "max_route_len_per_pin": 11,
           "ratio": 0.92}
    inputs["weak_gate"].write_text(json.dumps({
        "threshold": 0.2, "weak_mode": "blind", "modes": {"blind": {"ispd18_test5": run}}}))
    (tag / "route_len_per_pin.json").write_text(json.dumps({"ispd19_test9": 260}))
    text = chapter(report.build(tag, **inputs), 1)
    assert rows(text, "`frozen_commit`")[0][1] == "`abc123`"
    assert rows(text, "blind", "ispd18_test5")[0][2:] == ["40,000", "36,812", "92%", "36,812",
                                                          "1.00", "11"]
    assert "`ispd19_test9` 260" in text
    assert "最大 `max_route_len_per_pin` 是 43" in text  # of the GAMER runs, above the 11
    assert "`blind`：iteration 0" in text and "nearl" not in text  # only the modes of the file


def test_order_of_the_batches(tmp_path, inputs):
    source = make_fixture_runs(tmp_path, ["ispd18_test5"], ["ss", "ss_sr"], repeats=1)
    (inputs["runs_dir"] / "dev_order").mkdir(parents=True)
    (source / "comparison.csv").rename(inputs["runs_dir"] / "dev_order/comparison.csv")
    forward = inputs["runs_dir"] / "task13/ispd18_test5.ss_sr"
    forward.mkdir(parents=True)
    (forward / "summary.json").write_text(json.dumps(
        {"rr_s": 1.0, "batches": 2, "nets_rerouted": 3}))
    (forward / "eval.json").write_text(json.dumps({"ovfl_nets": 11, "score": 1950.0}))
    text = subsection(chapter(report.build(tmp_path / "no_tag", **inputs), 2), "批次順序")
    found = [row for row in rows(text, "ispd18_test5", "ss_sr") if str(forward) in row]
    assert found[0][2:6] == ["7", "11", "1,900", "1,950"]
    assert rows(text, "ispd18_test5", "SS，reverse")
    assert "scalable-gr 各 run 都是 `rounds = 5`" in text


def edit_comparison(tag, design, router, **values):
    """Change columns of one row of the comparison.csv of `tag`."""
    path = tag / "comparison.csv"
    with open(path, newline="") as f:
        table = list(csv.DictReader(f))
    for row in table:
        if (row["design"], row["router"]) == (design, router):
            row.update(values)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, list(table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)


def fail_combination(tag, design, router):
    """The row that collect writes when no timed run is ok."""
    keep = ("design", "init", "router")
    edit_comparison(tag, design, router, **{name: "" for name in collect.COLUMNS
                                            if name not in keep})
    edit_comparison(tag, design, router, n_timed=0, nondeterministic=0)


def test_no_statement_on_disconnected_nets_without_weak_rows(tmp_path, inputs):
    tag = make_fixture_runs(tmp_path, ["ispd18_test5"], ["gamer", "full"], init="z")
    text = subsection(chapter(report.build(tag, **inputs), 2), "品質")
    assert "未連通的 net" not in text
    for name in ("gamer", "scalable-gr"):
        assert f"缺：{tag / 'comparison.csv'}（{name} 沒有 `weak` 的 disconnected_nets）" in text


def test_a_failed_combination_is_not_counted_as_connected(tmp_path, inputs):
    tag = make_fixture_runs(tmp_path, ["ispd18_test5", "ispd19_test9"], ["gamer", "full"])
    fail_combination(tag, "ispd19_test9", "gamer")
    text = subsection(chapter(report.build(tag, **inputs), 2), "品質")
    assert "gamer：有值的 1 個組合都沒有留下未連通的 net。沒有值：ispd19_test9。" in text
    assert "scalable-gr：有值的 2 個組合都沒有留下未連通的 net。" in text


def test_a_failed_combination_is_left_out_of_the_geometric_mean(tmp_path, inputs):
    tag = make_fixture_runs(tmp_path, ["ispd18_test5", "ispd19_test9"], ["gamer", "ss", "full"])
    fail_combination(tag, "ispd19_test9", "full")
    text = subsection(chapter(report.build(tag, **inputs), 2), "幾何平均")
    assert rows(text, "全部", "full")[0][2:5] == ["1", "2.00×", "0.9000"]
    assert rows(text, "全部", "ss")[0][2] == "2"
    assert "未計入 full：ispd19_test9" in text
    fail_combination(tag, "ispd19_test9", "gamer")
    md = report.build(tag, **inputs)
    text = subsection(chapter(md, 2), "幾何平均")
    assert rows(text, "全部", "ss")[0][2:5] == ["1", "1.71×", "0.9500"]
    assert "未計入 ss：ispd19_test9" in text
    # the other tables that divide by the failed run say why they have NA
    assert "ispd19_test9/weak/gamer" in subsection(chapter(md, 3), "第 3 項")


def test_every_na_has_a_real_reason(tmp_path, inputs):
    tag = make_fixture_runs(tmp_path, ["ispd18_test5"], ALL)
    md = report.build(tag, **inputs)
    assert "GAMER 的 summary.json 不記錄這個值" in subsection(chapter(md, 4), "M15")
    assert "沒有註明原因" not in md


@pytest.mark.parametrize("value, text", [
    (1.0, "100%"), (0.9986, "99.9%"), (0.9997, "99.97%"), (0.99999, ">99.9%"), (0.997, "99.7%"),
    (0.0, "0%"), (0.0446, "4.46%")])
def test_only_an_exact_share_prints_as_all(value, text):
    assert report_tables.share(value) == text


def test_paper_times_are_printed_as_published(tmp_path, inputs):
    tag = make_fixture_runs(tmp_path, ["ispd19_test9"], ["gamer", "ss", "full"])
    text = subsection(chapter(report.build(tag, **inputs), 2), "論文 Table II 的時間")
    assert rows(text, "ispd19_test9")[0][1:4] == ["1252.52", "115.72", "90.81"]


def test_diagnosis_takes_gamer_from_the_tag(tmp_path, inputs):
    tag = make_fixture_runs(tmp_path, ["ispd18_test5"], ["gamer"])
    text = subsection(chapter(report.build(tag, **inputs), 2), "批次順序")
    row = rows(text, "ispd18_test5", "GAMER")[0]
    assert row[2] == str(tag / "comparison.csv") and "1,000" in row  # score_excl_pin


def test_paper_comparison_and_disconnected_nets(tmp_path, inputs):
    tag = make_fixture_runs(tmp_path, ["ispd18_test5"], [*ALL, "ss_pad2"])
    edit_comparison(tag, "ispd18_test5", "gamer", disconnected_nets=5)
    text = chapter(report.build(tag, **inputs), 2)
    assert "gamer：有值的 1 個組合中，留下未連通 net 的是 ispd18_test5（5 條）。" in text
    times = rows(subsection(text, "論文 Table II 的時間"), "ispd18_test5")[0]
    # medians 12, 7 and 6 s next to 57.50, 17.64 and 14.72 s
    assert times[1:11] == ["57.50", "17.64", "14.72", "12.00", "7.00", "6.00", "3.26×", "3.91×",
                           "1.71×", "2.00×"]
    assert rows(subsection(text, "Fig. 9"), "論文 Fig. 9（12 個設計平均）")[0][1:4] == \
        ["1.07", "0.99", "2.10"]
    assert rows(subsection(text, "幾何平均"), "全部", "full")[0][2:5] == ["1", "2.00×", "0.9000"]


def test_same_cap_comparison(tmp_path, inputs):
    make_fixture_runs(tmp_path, ["ispd18_test5"], ["gamer"])
    source = make_fixture_runs(tmp_path / "x", ["ispd18_test5"], ["ss"])
    # the capped runs are read from their directories; no eval.json, so give them one
    target = inputs["runs_dir"] / "tune_dev"
    target.parent.mkdir(parents=True)
    source.rename(target)
    for run in (target / "ispd18_test5/weak/ss").iterdir():
        summary = json.loads((run / "summary.json").read_text())
        summary.update(peak_gpu_bytes=2**20, batches=40, max_batch=99)
        (run / "summary.json").write_text(json.dumps(summary))
        (run / "status.json").write_text(json.dumps(
            {"status": "ok", "solution_sha256": "0", "wall_s": 1.0}))
        (run / "eval.json").write_text(json.dumps({"ovfl_nets": 7, "score": 1900.0}))
    text = subsection(chapter(report.build(tmp_path / "runs/final", **inputs), 4), "批次上限")
    row = rows(text, "ispd18_test5", "ss")[0]
    assert "99" in row and "13.3%" in row and "81.7%" in row
    assert "ss_cap100" in text and "缺：" in text


def test_ncu_numbers_and_reasons(tmp_path, inputs):
    inputs["data_dir"].mkdir()
    (inputs["data_dir"] / "ncu.json").write_text(json.dumps({
        "ispd18_test5": {"l2_hit_rate": 0.5, "dram_read_GBps": 100.0, "dram_write_GBps": 20.0},
        "ispd19_test9": {"na": "timed out"}}))
    m07 = subsection(chapter(report.build(tmp_path / "no_tag", **inputs), 4), "M07")
    assert rows(m07, "ispd18_test5")[0][1:4] == ["50%", "100", "20"]
    assert rows(m07, "ispd19_test9")[0] == ["ispd19_test9", "NA", "NA", "NA", "timed out"]
    assert f"缺：{inputs['data_dir'] / 'ncu.json'}（沒有 ispd19_test9_metal5）" in m07


def test_main_writes_the_report_and_copies_its_files(tmp_path, monkeypatch):
    tag = make_fixture_runs(tmp_path, ["ispd18_test5"], ["gamer", "full"])
    trace = tag / "ispd18_test5/weak/full/trace_1"
    (trace / "tile_sizes.png").write_bytes(b"png")
    monkeypatch.setattr(run_matrix, "RUNS", tag.parent)
    out = tmp_path / "out" / "report.md"
    assert report.main(["--tag", "final", "--out", str(out)]) == 0
    figure = "fig/ispd18_test5.full.tile_sizes.png"
    assert (out.parent / figure).read_bytes() == b"png"
    assert (out.parent / "data/comparison.csv").read_text() == (tag / "comparison.csv").read_text()
    text = chapter(out.read_text(), 5)
    assert f"]({figure})" in text
    assert f"缺：{trace / 'alignment.png'}" in text
    with pytest.raises(SystemExit):
        report.main(["--tag", "nope", "--out", str(out)])
