import unittest
from unittest.mock import patch

from agent.runner import _base_url_problem


class AgentRunnerConnectionTests(unittest.TestCase):
    def test_base_url_problem_rejects_missing_hostname(self):
        problem = _base_url_problem("https:///v1")
        self.assertIn("no hostname", problem)

    def test_base_url_problem_rejects_non_http_scheme(self):
        problem = _base_url_problem("ftp://example.com/v1")
        self.assertIn("http:// or https://", problem)

    def test_base_url_problem_reports_dns_failure(self):
        with patch("agent.runner.socket.getaddrinfo", side_effect=OSError("no dns")):
            problem = _base_url_problem("https://missing.example/v1")
        self.assertIn("Cannot resolve host", problem)

    def test_base_url_problem_accepts_resolvable_url(self):
        with patch("agent.runner.socket.getaddrinfo", return_value=[object()]):
            problem = _base_url_problem("http://localhost:11434/v1")
        self.assertIsNone(problem)


if __name__ == "__main__":
    unittest.main()
