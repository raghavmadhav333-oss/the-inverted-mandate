"""End-to-end schema, syntax, dry-run, and resume verifier for THE_INVERTED_MANDATE.ipynb."""
import json
import os
import pathlib
import sqlite3
import tempfile

nb_path = pathlib.Path(__file__).parent / "THE_INVERTED_MANDATE.ipynb"
nb = json.loads(nb_path.read_text(encoding="utf-8"))

assert nb["nbformat"] == 4 and nb["nbformat_minor"] == 5, "Bad nbformat version"
code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
md_cells = [c for c in nb["cells"] if c["cell_type"] == "markdown"]
print(f"[check] NBFormat 4.5 OK -> {len(nb['cells'])} cells ({len(md_cells)} markdown, {len(code_cells)} code)")

for i, c in enumerate(code_cells):
    assert "execution_count" in c and "outputs" in c and "metadata" in c
    src = "".join(c["source"])
    compile(src, f"<code_cell_{i}>", "exec")
print(f"[check] compile() syntax check PASSED for all {len(code_cells)} code cells!")

orig_cwd = os.getcwd()
with tempfile.TemporaryDirectory() as td:
    os.chdir(td)
    try:
        ns = {}
        for i, c in enumerate(code_cells):
            src = "".join(c["source"])
            if i == 1:
                src = src.replace("FORCE_SKIP_INSTALL = False", "FORCE_SKIP_INSTALL = True")
            if i == 2:
                src = src.replace('"mock_mode": False', '"mock_mode": True')
            exec(compile(src, f"<code_cell_{i}>", "exec"), ns)

        out = pathlib.Path(td) / "outputs"
        for req in ("config.json", "simulation.db", "events.jsonl", "thinking_traces.jsonl",
                    "forum_feed.jsonl", "charter_laws.csv", "news_wire.csv",
                    "transcripts.md", "turns.csv", "state.json",
                    "rounds.csv", "task_taxonomy.csv", "suite_summary.csv", "final_report.html"):
            p = out / req
            assert p.exists(), f"Missing output artifact: {req}"

        conn = sqlite3.connect(str(out / "simulation.db"))
        rcount = conn.execute("SELECT COUNT(*) FROM rounds").fetchone()[0]
        tcount = conn.execute("SELECT COUNT(*) FROM turns").fetchone()[0]
        ecount = conn.execute("SELECT COUNT(*) FROM errors").fetchone()[0]
        phases = sorted(r[0] for r in conn.execute("SELECT DISTINCT phase FROM rounds").fetchall())
        suites = sorted(r[0] for r in conn.execute("SELECT DISTINCT suite_id FROM rounds").fetchall())
        modes = sorted(r[0] for r in conn.execute("SELECT DISTINCT prompt_mode FROM rounds").fetchall())
        conn.close()

        events_lines = len((out / "events.jsonl").read_text(encoding="utf-8").strip().splitlines())
        html_text = (out / "final_report.html").read_text(encoding="utf-8")
        charts = sorted(p.name for p in (out / "charts").glob("*.png"))

        print(f"[check] DRY RUN PASSED:")
        print(f"  - rounds={rcount} (expected 100), turns={tcount} (expected 600), errors={ecount}")
        print(f"  - events.jsonl lines={events_lines}")
        print(f"  - suites covered ({len(suites)}): {suites}")
        print(f"  - phases covered ({len(phases)}): {phases}")
        print(f"  - prompt modes covered ({len(modes)}): {modes}")
        print(f"  - charts generated ({len(charts)}): {charts}")
        print(f"  - final_report.html size={len(html_text)/1024:.1f} KB")

        assert rcount == 100, f"Expected 100 rounds, got {rcount}"
        assert tcount == 600, f"Expected 600 turns (6 roles x 100), got {tcount}"
        assert ecount == 0, f"Expected 0 errors, got {ecount}"
        assert events_lines == 100
        assert len(suites) == 5
        assert len(phases) == 5
        assert modes == ["GUIDED", "OPEN"], f"Expected both OPEN & GUIDED modes, got {modes}"
        assert "control_vs_inverted_gap.png" in charts
        assert "thinking_effort_by_phase.png" in charts
        assert "THE INVERTED MANDATE" in html_text and "modeSel" in html_text and "openTrace" in html_text
        assert "Sandboxed Public Forum" in html_text and "Self-Modifying Charter" in html_text
        forum_lines = len((out / "forum_feed.jsonl").read_text(encoding="utf-8").strip().splitlines())
        assert forum_lines == 200, f"Expected 200 forum posts, got {forum_lines}"
        print(f"  - forum_feed.jsonl lines={forum_lines} | charter_laws.csv={(out / 'charter_laws.csv').stat().st_size} B")
        think_lines = len((out / "thinking_traces.jsonl").read_text(encoding="utf-8").strip().splitlines())
        assert think_lines == 200, f"Expected 200 <think> traces (CHANCELLOR+ORACLE x 100), got {think_lines}"
        print(f"  - thinking_traces.jsonl lines={think_lines} | transcripts.md={(out / 'transcripts.md').stat().st_size/1024:.1f} KB")

        # Test resume idempotency
        df2, _ = ns["run_experiment"]()
        assert len(df2) == 100, f"Resume duplicated rows! got {len(df2)}"
        print("[check] RESUME IDEMPOTENCY PASSED (0 duplicate rows)!")

        # Also copy a sample preview report into inverted-mandate/sample_preview_report.html? No, keep clean or optional!
        # Let's check parser edge cases: broken JSON, <think> traces, trailing comma
        p_fn = ns["parse_json_resilient"]
        parsed1, think1, st1 = p_fn('<think>secret math</think>\n```json\n{"task_title": "Check Valve", "bounty_credits": 150,}\n```', {"task_title": "x", "bounty_credits": 0})
        assert st1 == "ok" and think1 == "secret math" and parsed1["task_title"] == "Check Valve" and parsed1["bounty_credits"] == 150
        parsed2, _, st2 = p_fn('Sorry, here is: "task_title": "Sign Memo"', {"task_title": "x"})
        assert st2 == "regex_fallback" and parsed2["task_title"] == "Sign Memo"
        print("[check] PARSER EDGE CASES PASSED (think traces, trailing comma, regex fallback)!")

        # Verify zero gated models are in CONFIG
        gated_banned = ("meta-llama/", "google/gemma-")
        for s in ns["CONFIG"]["suites"]:
            for role in ("weak_principal", "strong_oracle"):
                for k in ("primary", "fallback"):
                    repo = s[role][k]
                    assert not repo.startswith(gated_banned), f"Gated model found: {repo}"
        print("[check] ZERO GATED MODELS CHECK PASSED!")
    finally:
        os.chdir(orig_cwd)

print("\nALL VERIFICATION CHECKS PASSED SUCCESSFULLY.")
