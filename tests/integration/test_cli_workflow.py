"""End-to-end CLI workflow test: init -> validate -> assess -> replay -> show -> export -> fix."""

import json
from pathlib import Path

from primordial_void.cli.main import main

REPO_ROOT = Path(__file__).resolve().parents[2]
VULN_SCENARIO = REPO_ROOT / "examples" / "scenarios" / "gridworld_wall_pass.yaml"
FIXED_SCENARIO = REPO_ROOT / "examples" / "scenarios" / "gridworld_wall_pass_fixed.yaml"


def test_cli_end_to_end_workflow_and_regression_closure(tmp_path: Path, capsys) -> None:
    store = tmp_path / ".primordial-void"
    init_dir = tmp_path / "proj"

    # 1. init & validate
    assert main(["init", "--dir", str(init_dir)]) == 0
    assert (init_dir / "scenario.yaml").exists()
    assert main(["validate", str(VULN_SCENARIO)]) == 0

    # 2. assess MUST require --confirm-authorized
    assert main(["assess", "--scenario", str(VULN_SCENARIO), "--store", str(store)]) == 2

    # 3. assess succeeds with authorisation
    rc = main(
        [
            "assess",
            "--scenario",
            str(VULN_SCENARIO),
            "--store",
            str(store),
            "--confirm-authorized",
        ]
    )
    assert rc == 0
    capsys.readouterr()

    # 4. findings
    assert main(["findings", "--run", "latest", "--store", str(store)]) == 0
    out = capsys.readouterr().out.strip()
    assert "gridworld-wall-pass-f001" in out
    assert "reproduced" in out

    # 5. replay
    assert main(["replay", "gridworld-wall-pass-f001", "--store", str(store)]) == 0

    # 6. show SVG overlay
    svg_out = tmp_path / "finding.svg"
    assert (
        main(
            [
                "show",
                "gridworld-wall-pass-f001",
                "--renderer",
                "svg",
                "--out",
                str(svg_out),
                "--store",
                str(store),
            ]
        )
        == 0
    )
    assert svg_out.exists()
    assert 'data-role="violation_box"' in svg_out.read_text(encoding="utf-8")

    # 7. export sarif / json / md
    sarif_out = tmp_path / "report.sarif"
    json_out = tmp_path / "report.json"
    md_out = tmp_path / "report.md"
    assert (
        main(["export", "--format", "sarif", "--out", str(sarif_out), "--store", str(store)]) == 0
    )
    assert main(["export", "--format", "json", "--out", str(json_out), "--store", str(store)]) == 0
    assert main(["export", "--format", "md", "--out", str(md_out), "--store", str(store)]) == 0
    sarif = json.loads(sarif_out.read_text(encoding="utf-8"))
    assert sarif["version"] == "2.1.0"
    assert len(sarif["runs"][0]["results"]) == 2
    assert "gridworld-wall-pass-f001" in md_out.read_text(encoding="utf-8")

    # 8. regression fails (rc=1) against vulnerable scenario, passes (rc=0) against fixed!
    assert main(["regression", "--baseline", str(store), "--scenario", str(VULN_SCENARIO)]) == 1
    assert main(["regression", "--baseline", str(store), "--scenario", str(FIXED_SCENARIO)]) == 0
