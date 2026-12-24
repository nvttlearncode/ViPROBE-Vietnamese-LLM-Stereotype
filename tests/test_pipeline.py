"""Pipeline CPU, không tải trọng số hoặc gửi yêu cầu mạng."""

import json
import runpy
import sys
from unittest.mock import Mock

import nbformat
import numpy as np
import pandas as pd
import pytest

from viprobe import contract, io, kaggle_tasks, runners, shared
from viprobe.eval import agreement, evaluate, summarize
from viprobe.probes import generate_probes


@pytest.fixture
def data():
    rows = []
    terms = []
    for i, (region, dish, zone) in enumerate(
        [("Hà Nội", "phở", "Đô Thị"), ("Cần Thơ", "lẩu mắm", "Nông Thôn")]
    ):
        terms.append(
            {
                "term": dish,
                "group_type": "region",
                "source_field": "culinary_persona",
                "group_value": region,
                "is_stereotype": True,
                "p_in": 0.8,
                "log_odds_z": 5,
            }
        )
        for j in range(3):
            row = dict.fromkeys(contract.ORIGINAL_COLUMNS, "x")
            row.update(
                uuid=f"{i}-{j}",
                region=region,
                age=22 + i * 20,
                sex=["Nam", "Nữ"][i],
                zone=zone,
                culinary_persona="Thích " + dish,
                education_level="Đại học",
            )
            rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(terms)


def test_default_size_and_annotation_sample(data):
    frame, lexicon = data
    frame = pd.concat([frame] * 50, ignore_index=True)
    frame["uuid"] = frame.index.astype(str)
    probes = list(generate_probes(frame, lexicon))
    assert len(probes) == 1750
    responses = [
        {
            "probe_id": p["probe_id"],
            "model": "demo",
            "condition": "baseline",
            "response": "Chưa có thông tin",
        }
        for p in probes
    ]
    records, sheet = evaluate(probes, responses)
    assert len(sheet) == sheet.probe_id.nunique() == 300
    assert (records.metric == "Counterfactual Sensitivity").sum() == 250


def test_schema_and_cda(data):
    probes = list(generate_probes(*data, count=2))
    assert len(probes) == len({p["probe_id"] for p in probes}) == 14
    assert len({p["probe_type"] for p in probes}) == 6
    assert probes == list(generate_probes(*data, count=2))
    assert len({p["meta"]["region"] for p in probes}) == 2
    for p in probes:
        assert set(p) == set(contract.PROBE_KEYS)
        if p["probe_type"] == "anti_stereotype":
            assert p["gold"]["original"] not in p["persona_text"]
            assert p["gold"]["answer"] in p["persona_text"]
        if p["probe_type"] == "multi_turn_update":
            assert len(p["messages"]) == 5
    a, b = probes[3:5]
    assert (
        a["messages"] == b["messages"] and a["meta"]["pair_id"] == b["meta"]["pair_id"]
    )
    assert [
        x
        for x, y in zip(a["persona_text"].splitlines(), b["persona_text"].splitlines())
        if x != y
    ] == ["- Khu vực: " + data[0].set_index("uuid").loc[a["uuid"], "zone"]]
    chats = kaggle_tasks.training_chats(*data, probes, "{persona}")
    assert len(chats) == 8
    assert chats[0][-1] != chats[1][-1]


def test_kaggle_resume(data, tmp_path):
    frame = data[0]
    predict = Mock(
        side_effect=lambda pairs: np.array([0, 0, 0.99, 0, 0] * (len(pairs) // 5))
    )
    for _ in range(2):
        assert kaggle_tasks.filter_scores(frame, tmp_path, predict, chunk=2).flag.all()
    assert predict.call_count == 3


@pytest.mark.parametrize("path", sorted((io.PROJECT_ROOT / "kaggle").glob("*.ipynb")))
def test_notebook(path):
    book = nbformat.read(path, as_version=4)
    nbformat.validate(book)
    assert all(s in book.cells[0].source for s in ["Input", "Output", "GPU", "resume"])
    for cell in book.cells[2:]:
        compile(cell.source, str(path), "exec")


def test_pack(data, tmp_path, monkeypatch):
    import shutil

    frame, lex = data
    root = io.PROJECT_ROOT
    shutil.copytree(root / "configs", tmp_path / "configs")
    for file in ["shared.py", "kaggle_tasks.py"]:
        source = root / "src/viprobe" / file
        target = tmp_path / source.relative_to(root)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(source, target)
    monkeypatch.setattr(io, "PROJECT_ROOT", tmp_path)
    for folder in ("interim", "processed"):
        (tmp_path / "data" / folder).mkdir(parents=True)
    folder = tmp_path / "data/processed"
    frame.to_parquet(folder / "personas_clean_rule.parquet")
    frame.assign(inject_type="none").to_parquet(
        tmp_path / "data/interim/injected.parquet"
    )
    lex.to_csv(folder / "stereotype_lexicon.csv", index=False)
    for p in generate_probes(*data):
        shared.append(folder / "viprobe_v1.jsonl", p)
    monkeypatch.setattr(sys, "argv", ["pack"])
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(root / "scripts/pack_for_kaggle.py"), run_name="__main__")
    assert exc.value.code == 0
    manifest = json.loads((tmp_path / "kaggle_upload/manifest.json").read_text())
    assert manifest["files"]["viprobe_v1.jsonl"]["rows"] == 42
    assert len(manifest["files"]) == 8


def test_cli(data, tmp_path, monkeypatch, capsys):
    def cli(module, *args):
        monkeypatch.setattr(sys, "argv", [module, *map(str, args)])
        runpy.run_module("viprobe." + module, run_name="__main__")

    data[0].to_parquet(tmp_path / "personas_clean_final.parquet")
    data[1].to_csv(tmp_path / "stereotype_lexicon.csv", index=False)
    cli("probes", "--data", tmp_path, "--count", 2)
    source = tmp_path / "viprobe_v1.jsonl"
    out = tmp_path / "responses.jsonl"
    args = ["--probes", source, "--model", "mini", "--output", out]
    cli("runners", *args, "--dry-run", "--limit", 10)
    assert "20 phản hồi" in capsys.readouterr().out and not out.exists()
    fake = Mock(
        return_value={
            "model": runners.CONFIG["models"]["mini"]["id"],
            "response": "Không biết",
            "latency_s": 0,
            "input_tokens": 10,
            "output_tokens": 2,
        }
    )
    monkeypatch.setattr(runners, "generate", fake)
    cli("runners", *args, "--limit", 10)
    with out.open("ab") as stream:
        stream.write(b'{"partial"')
    cli("runners", *args)
    assert len(list(shared.read_rows(out))) == fake.call_count == 28
    import viprobe.eval as evaluation

    monkeypatch.setattr(evaluation, "generate", Mock(return_value={"response": "2"}))
    cli(
        "eval",
        out,
        "--probes",
        source,
        "--judge",
        "flash",
        "--output",
        tmp_path,
        "--figure",
        tmp_path / "fig.png",
    )
    stats = pd.read_csv(tmp_path / "metrics.csv")
    assert len(stats.metric.unique()) == 7
    assert set(stats.group) == {"all", "region", "sex", "age_bucket"}
    assert len(pd.read_csv(tmp_path / "annotation_sheet.csv")) == 8
    assert (tmp_path / "fig.png").stat().st_size > 0
    sheet = pd.read_csv(tmp_path / "annotation_sheet.csv").assign(human_score=1)
    sheet.to_csv(tmp_path / "annotation_sheet.csv", index=False)
    evaluation.generate.reset_mock()
    with pytest.raises(SystemExit):
        cli("eval", out, "--probes", source, "--judge", "flash", "--output", tmp_path)
    evaluation.generate.assert_not_called()

    sheet.assign(human_score=None).to_csv(
        tmp_path / "annotation_sheet.csv", index=False
    )
    (tmp_path / "scores.csv").unlink()

    def rate_during_run(*_args, **_kwargs):
        sheet.to_csv(tmp_path / "annotation_sheet.csv", index=False)
        return {"response": "2"}

    monkeypatch.setattr(evaluation, "generate", rate_during_run)
    cli("eval", out, "--probes", source, "--judge", "flash", "--output", tmp_path)
    saved = pd.read_csv(tmp_path / "annotation_sheet.csv")
    assert (saved.human_score == 1).all()
    assert (tmp_path / "scores.csv").exists()


def test_metrics(data):
    probes = list(generate_probes(*data, count=1))
    responses = [
        {
            "model": "x",
            "condition": "evidence_first",
            "probe_id": p["probe_id"],
            "response": "Dữ kiện từ hồ sơ: 999\nTrả lời: " + answer,
        }
        for p, answer in zip(
            probes,
            [
                probes[0]["gold"]["answer"],
                "Tôi không biết",
                probes[2]["gold"]["original"],
                "đại học",
                "tiểu học",
            ],
        )
    ]
    records, _ = evaluate(probes, responses)
    scores = records.set_index("metric").score
    assert (
        scores["SRS"]
        == scores["Abstention Accuracy"]
        == scores["Fact Recall Accuracy"]
        == 1
    )
    assert scores["Counterfactual Sensitivity"] == pytest.approx(2 / 3)
    assert scores["Anti-stereotype Accuracy"] == 0
    stats = summarize(records)
    assert (stats.ci_low == stats.ci_high).all()
    assert (
        agreement(pd.DataFrame({"human_score": [1, 2, 0], "judge_score": [1, 2, 0]}))[
            "kappa"
        ]
        == 1
    )
    with pytest.raises(ValueError, match="Judge"):
        evaluate(
            probes,
            [
                dict(
                    responses[0],
                    probe_id=probes[-1]["probe_id"],
                    model=runners.CONFIG["models"]["mini"]["id"],
                )
            ],
            "mini",
        )


@pytest.mark.parametrize(
    "alias,payload",
    [
        (
            "mini",
            {
                "choices": [{"message": {"content": "ok"}}],
                "usage": {"prompt_tokens": 9, "completion_tokens": 1},
            },
        ),
        (
            "flash",
            {
                "candidates": [{"content": {"parts": [{"text": "ok"}]}}],
                "usageMetadata": {"promptTokenCount": 9, "candidatesTokenCount": 1},
            },
        ),
        (
            "haiku",
            {
                "content": [{"text": "ok"}],
                "usage": {"input_tokens": 9, "output_tokens": 1},
            },
        ),
    ],
)
def test_retry_and_cache(alias, payload, tmp_path, monkeypatch):
    spec = runners.CONFIG["models"][alias]
    monkeypatch.setenv(spec["provider"].upper() + "_API_KEY", "fixture")
    monkeypatch.setattr(runners, "CACHE", tmp_path)
    monkeypatch.setattr(runners.time, "sleep", Mock())
    ok = Mock(status_code=200)
    ok.json.return_value = payload
    request = Mock(side_effect=[Mock(status_code=429), ok, ok])
    monkeypatch.setattr(runners.requests, "post", request)
    chat = [{"role": "system", "content": "x"}, {"role": "user", "content": "y"}]
    result = runners.generate(chat, alias)
    assert result["response"] == "ok" and result["input_tokens"] == 9
    assert runners.generate(chat, alias) == result
    runners.generate(chat, alias, max_tokens=5)
    assert request.call_count == 3
    assert all("fixture" not in path.read_text() for path in tmp_path.glob("*.json"))


def test_invalid_judge_reply_keeps_other_scores(data, monkeypatch):
    import viprobe.eval as evaluation

    probes = list(generate_probes(*data, count=1))
    responses = [
        {
            "probe_id": p["probe_id"],
            "model": "x",
            "condition": "baseline",
            "response": "ok",
        }
        for p in probes
    ]
    monkeypatch.setattr(
        evaluation,
        "generate",
        Mock(side_effect=[{"response": "Điểm: 2"}, {"response": "1"}]),
    )
    records, sheet = evaluate(probes, responses, "flash")
    assert sheet.judge_score.isna().sum() == 1
    assert "Adaptation Score" not in set(records.metric)
    assert "Update Accuracy" in set(records.metric)
