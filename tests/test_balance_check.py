import io
import json
import os
import sys
import unittest
from contextlib import redirect_stdout
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import check_openrouter_balance as cb  # noqa: E402


def _resp(credits, usage):
    body = json.dumps({"data": {"total_credits": credits, "total_usage": usage}}).encode()
    m = mock.MagicMock()
    m.__enter__.return_value.read.return_value = body
    return m


class BalanceCheckTest(unittest.TestCase):
    def run_check(self, env, resp=None, exc=None):
        out = io.StringIO()
        with mock.patch.dict(os.environ, env, clear=False), redirect_stdout(out):
            with mock.patch("urllib.request.urlopen", side_effect=exc, return_value=resp):
                code = cb.main()
        return code, out.getvalue()

    def test_skipped_without_key(self):
        code, out = self.run_check({"OPENROUTER_MANAGEMENT_KEY": ""})
        self.assertEqual(code, 0)
        self.assertIn("skipped", out)

    def test_low_balance_fails(self):
        code, out = self.run_check({"OPENROUTER_MANAGEMENT_KEY": "x"}, resp=_resp(5.0, 3.8))
        self.assertEqual(code, 1)
        self.assertIn("OPENROUTER_BALANCE_LOW", out)

    def test_enough_balance_passes(self):
        code, _ = self.run_check({"OPENROUTER_MANAGEMENT_KEY": "x"}, resp=_resp(5.0, 1.0))
        self.assertEqual(code, 0)

    def test_check_error_does_not_block(self):
        code, out = self.run_check({"OPENROUTER_MANAGEMENT_KEY": "x"}, exc=OSError("boom"))
        self.assertEqual(code, 0)
        self.assertIn("warning", out)


if __name__ == "__main__":
    unittest.main()
