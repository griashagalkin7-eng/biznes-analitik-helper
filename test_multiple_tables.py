import io
import json
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd
from openpyxl import Workbook
from streamlit.testing.v1 import AppTest

from app import make_analysis_context, profile_data


class Uploaded:
    def __init__(self, name, raw):
        self.name = name
        self.raw = raw
        self.size = len(raw)

    def getvalue(self):
        return self.raw


APP_PATH = str(Path(__file__).with_name("app.py"))


class MultipleTablesTests(unittest.TestCase):
    def test_profiles_keep_sources_and_do_not_merge_same_named_columns(self):
        tables = []
        for name, ids in [("orders.csv", [1, 2]), ("clients.csv", [9])]:
            df = pd.DataFrame({"id": ids})
            tables.append({"table_id": name, "source_file": name, "sheet": None,
                           "row_meaning": "Не указано", "profile": profile_data(df, ["id"], False)})
        result = make_analysis_context("task", "branch", tables, True)
        self.assertEqual([t["profile"]["rows"] for t in result["tables"]], [2, 1])
        self.assertEqual([t["source_file"] for t in result["tables"]], ["orders.csv", "clients.csv"])
        self.assertIn("25%", tables[0]["profile"]["profiled_columns"][0]["statistics"])
        self.assertNotIn("25%", result["tables"][0]["profile"]["profiled_columns"][0]["statistics"])

    def test_two_csv_files_reach_model_as_separate_tables(self):
        uploads = [Uploaded("orders.csv", b"id,amount\n1,10\n2,20\n"),
                   Uploaded("clients.csv", b"id,name\n9,Alice\n")]
        response = Mock()
        response.json.return_value = {"choices": [{"text": "Готовый совместный отчёт", "finish_reason": "stop"}]}
        with patch("streamlit.file_uploader", return_value=uploads), patch("requests.post", return_value=response) as post:
            a = AppTest.from_file(APP_PATH).run(timeout=20)
            self.assertFalse(a.exception)
            next(x for x in a.text_input if x.label == "ID модели из LM Studio").set_value("qwen3.5-9b-mlx")
            next(x for x in a.text_area if x.label == "Бизнес-задача").set_value("Предложи метрики продаж и клиентов")
            a.run(timeout=20)
            next(x for x in a.button if x.label == "Выполнить первичный анализ").click().run(timeout=20)
            self.assertFalse(a.exception)
            self.assertFalse(a.error)
            payload = post.call_args.kwargs["json"]
            self.assertIn("orders.csv", payload["prompt"])
            self.assertIn("clients.csv", payload["prompt"])
            self.assertEqual(a.session_state["report_source"], "orders.csv; clients.csv")
            self.assertIn("Готовый совместный отчёт", a.session_state["report"])

    def test_two_excel_sheets_keep_their_own_row_counts(self):
        book = Workbook()
        book.active.title = "Sales"
        book.active.append(["id", "amount"])
        book.active.append([1, 100])
        clients = book.create_sheet("Clients")
        clients.append(["id", "name"])
        clients.append([1, "A"])
        clients.append([2, "B"])
        buffer = io.BytesIO()
        book.save(buffer)
        with patch("streamlit.file_uploader", return_value=[Uploaded("data.xlsx", buffer.getvalue())]):
            a = AppTest.from_file(APP_PATH).run(timeout=20)
            next(x for x in a.multiselect if x.label == "Листы Excel для анализа").set_value(["Sales", "Clients"]).run(timeout=20)
            self.assertFalse(a.exception)
            self.assertFalse(a.error)
            context = json.loads(a.json[0].value)
            self.assertEqual([t["sheet"] for t in context["tables"]], ["Sales", "Clients"])
            self.assertEqual([t["profile"]["rows"] for t in context["tables"]], [1, 2])


if __name__ == "__main__":
    unittest.main()
