"""Small integration runs use the real Pyomo models and only stub the model endpoint."""

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

import agent
import history
import loop
from validation import Goal, assess, check_schedule


class LoopTests(unittest.TestCase):
    def test_examples(self):
        report, table = loop.run()
        self.assertTrue(report["recommended"])
        self.assertEqual(report["selected"], "priced")
        self.assertEqual(len(table), 38)
        self.assertEqual(report["june_check"]["extra_aircraft"], 1)
        self.assertGreater(report["june_check"]["delay_reduction_pct"], 20)
        self.assertEqual(json.loads(history.encode(report)), report)
        source = pd.read_csv(loop.DATA / "schedule.csv")
        with self.assertRaises(ValueError):
            check_schedule(source, table.iloc[:-1], 19)
        with self.assertRaises(ValueError):
            check_schedule(source, table.assign(duty=1), 19)
        with self.assertRaises(ValueError):
            check_schedule(source, table, 18)
        with self.assertRaises(ValueError):
            check_schedule(source, table, 19, protected=set(range(38)), buffer=999)

    def test_strict_limit_reports_infeasibility_and_stops(self):
        report, _ = loop.run(Goal(90, 0, 1), days=500)
        self.assertEqual(report["stop"], "strategies_exhausted")
        self.assertFalse(report["recommended"])
        self.assertTrue(any(a.get("infeasible") for a in report["attempts"]))
        self.assertEqual(len({r["strategy"] for r in report["attempts"]}), 6)
        for row in report["attempts"]:
            if "metrics" in row:
                self.assertLessEqual(row["extra_aircraft"], 0)

    def test_no_retry_after_failed_june_check(self):
        report, _ = loop.run(Goal(30))
        self.assertTrue(report["validation_passed"])
        self.assertFalse(report["june_check"]["passed"])
        self.assertFalse(report["recommended"])
        self.assertEqual(len(report["attempts"]), 2)

    def test_budget_and_holdout_isolation(self):
        goal = Goal(95, 1, 0)
        first, _ = loop.run(goal, days=500, budget=2)
        self.assertEqual(first["stop"], "budget_exhausted")
        with tempfile.TemporaryDirectory() as folder:
            for file in ("schedule.csv", "shocks.csv", "loads.csv"):
                df = pd.read_csv(loop.DATA / file)
                if file == "shocks.csv":
                    df.loc[df.date.str.startswith("2024-06"), "overrun"] = 100
                if file == "loads.csv":
                    df.loc[(df.year == 2024) & (df.month == 6), "passengers"] *= 2
                df.to_csv(Path(folder) / file, index=False)
            with (
                patch.object(loop, "DATA", Path(folder)),
                patch.object(history, "DATA", Path(folder)),
            ):
                second, _ = loop.run(goal, days=500, budget=2)
        self.assertEqual(first["attempts"], second["attempts"])
        self.assertEqual(first["selected"], second["selected"])
        self.assertNotEqual(first["june"], second["june"])

    def test_codex_contract_and_feedback(self):
        def fake_exec(args, **kw):
            self.assertIn("read-only", args)
            schema = json.loads(
                Path(args[args.index("--output-schema") + 1]).read_text()
            )
            fields = schema["properties"]
            payload = json.loads(kw["input"].split("\n")[-1])
            if "supported" in fields:
                answer = {"supported": True, **vars(Goal(95))}
            else:
                self.assertNotIn("june", kw["input"].lower())
                options = fields["strategy"]["enum"]
                self.assertEqual(options, list(payload["options"]))
                first = len(payload["attempts"]) == 1
                if not first:
                    self.assertNotIn("priced", options)
                    self.assertGreater(payload["attempts"][-1]["gaps"]["delay_pp"], 0)
                answer = {
                    "strategy": "priced" if first else "stress",
                    "reason": "Reduce delay.",
                }
            Path(args[args.index("-o") + 1]).write_text(json.dumps(answer))

        with patch("agent.subprocess.run", side_effect=fake_exec) as stub:
            goal = agent.parse_goal("95% delay cut, one extra aircraft, up to 1% loss")
            report, _ = loop.run(goal, mode="codex", days=500, budget=2)
        self.assertEqual(stub.call_count, 3)
        self.assertEqual(
            [x["strategy"] for x in report["attempts"]],
            ["economic", "priced", "stress"],
        )
        self.assertEqual(report["stop"], "budget_exhausted")

    def test_repeated_action_fails_closed(self):
        with patch.object(agent, "codex", return_value=("priced", "Retry")):
            report, table = loop.run(Goal(100), mode="codex", days=500)
        self.assertIsNone(table)
        self.assertEqual(report["stop"], "agent_error")
        self.assertNotIn("june", report)

    def test_bad_requests_or_output(self):
        for args in [(101, 0, 0), (10, 0.5, 0), (1, 0, float("nan")), (True, 1, 1)]:
            with self.assertRaises(ValueError):
                Goal(*args)
        with (
            patch(
                "agent.subprocess.run",
                side_effect=subprocess.TimeoutExpired("codex", 90),
            ),
            self.assertRaises(agent.AgentError),
        ):
            agent.parse_goal("Any proposal")
        with (
            patch.object(agent, "_ask", return_value={"supported": False}),
            self.assertRaises(agent.AgentError),
        ):
            agent.parse_goal("Make it better")
        base = pd.Series({"net": 100, "minutes": 10, "aircraft": 18})
        self.assertTrue(
            assess(Goal(), base, pd.Series({"net": 99, "minutes": 8, "aircraft": 19}))[
                "passed"
            ]
        )
        with self.assertRaises(ValueError):
            assess(Goal(), base, base * float("nan"))

    def test_baseline_can_already_meet_goal(self):
        with patch.object(agent, "codex") as api:
            report, _ = loop.run(Goal(0, 0, 0), mode="codex", days=500)
        api.assert_not_called()
        self.assertEqual(report["selected"], "economic")
        self.assertTrue(report["recommended"])

    def test_no_model_control_over_limits(self):
        with patch.object(
            agent, "codex", return_value=("relax_cap", "Use 30 aircraft.")
        ):
            report, table = loop.run(mode="codex", days=500)
        self.assertEqual(report["stop"], "agent_error")
        self.assertIsNone(table)
        self.assertNotIn("june", report)

    def test_dashboard(self):
        with patch.dict(os.environ, {"FLEET_ENABLE_CODEX": "0"}):
            app = AppTest.from_file(
                "pages/1_Planning_loop.py", default_timeout=30
            ).run()
            self.assertFalse(app.exception)
            self.assertFalse(app.metric)
            app.button[0].click().run()
            self.assertFalse(app.exception)
            self.assertTrue(app.success)
            self.assertEqual(app.metric[1].value, "+1")
            app.slider[0].set_value(90).run()
            self.assertTrue(app.info)
            self.assertFalse(app.metric)
