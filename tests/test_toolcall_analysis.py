import unittest

import pandas as pd

import toolcall_analysis as ta


def frame(rows):
    return pd.DataFrame(rows, columns=["Tested Language", "Expected Tool Call",
                                       "Tool Call Matched", "Timed Out", "Timestamp"])


class BoolTest(unittest.TestCase):
    def test_many_spellings(self):
        s = pd.Series(["TRUE", "true", " Yes", "1", True, 1, "FALSE", "no", "", None, 0])
        self.assertEqual(ta.to_bool(s).tolist(),
                         [True, True, True, True, True, True, False, False, False, False, False])


class PreprocessTest(unittest.TestCase):
    def setUp(self):
        self.df = ta.preprocess(frame([
            ["English", "dev_tool_page_get_weather", "TRUE", "No", "2025-08-19 09:00"],
            ["English", "dev_tool_page_set_alarm", "true", "No", "2025-08-19 10:00"],
            ["Arabic", "dev_tool_page_get_weather", "FALSE", "No", "2025-08-19 10:30"],
            ["Arabic", "dev_tool_page_set_alarm", "TRUE", "Yes", "not a date"],
        ]))

    def test_outcomes_are_exclusive(self):
        self.assertEqual(self.df["Outcome"].tolist(), ["Successful", "Successful", "Failed", "Timed Out"])

    def test_rates_add_to_100(self):
        s = ta.summary(self.df)
        self.assertAlmostEqual(s["successful_rate"] + s["timed_out_rate"] + s["failed_rate"], 100.0)
        self.assertEqual(s["successful_calls"], 2)

    def test_bad_timestamp_row_is_kept(self):
        # The old version silently dropped rows whose timestamp didn't parse.
        self.assertEqual(len(self.df), 4)

    def test_prefix_is_detected(self):
        self.assertEqual(sorted(self.df["Tool Name"].unique()), ["Get Weather", "Set Alarm"])

    def test_breakdown(self):
        table = ta.breakdown(self.df, "Tested Language")
        self.assertEqual(list(table.index), ["English", "Arabic"])
        self.assertEqual(table.loc["Arabic", "Timed Out"], 1)
        self.assertEqual(table.loc["English", "Success Rate (%)"], 100.0)

    def test_missing_timed_out_column(self):
        df = ta.preprocess(pd.DataFrame({"Tested Language": ["X"], "Tool Call Matched": ["TRUE"]}))
        self.assertEqual(ta.summary(df)["successful_calls"], 1)
        self.assertIsNotNone(ta.breakdown(df, "Tested Language"))

    def test_pivot(self):
        rate, count = ta.success_pivot(self.df)
        self.assertEqual(rate.loc["Get Weather", "English"], 100.0)
        self.assertEqual(count.loc["Get Weather", "Arabic"], 1)


class HelpersTest(unittest.TestCase):
    def test_common_prefix_needs_underscore(self):
        self.assertEqual(ta.common_prefix(["abc_x", "abc_y"]), "abc_")
        self.assertEqual(ta.common_prefix(["apple", "apricot"]), "")

    def test_sample_data_shape(self):
        df = ta.preprocess(ta.sample_data(50))
        self.assertEqual(len(df), 50)
        self.assertTrue(set(df["Outcome"]) <= set(ta.OUTCOMES))


if __name__ == "__main__":
    unittest.main()
