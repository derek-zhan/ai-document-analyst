import unittest

import httpx

from health_client import check_health


class HealthClientTests(unittest.IsolatedAsyncioTestCase):
    def mock_client(self, outcomes):
        self.calls = 0
        results = iter(outcomes)

        def respond(request):
            self.calls += 1
            self.assertEqual(request.method, "GET")
            self.assertEqual(request.url.path, "/health")
            outcome = next(results)
            if outcome == "timeout":
                raise httpx.ReadTimeout("Simulated timeout", request=request)
            return httpx.Response(outcome, json={"status": "ok"})

        return httpx.AsyncClient(
            base_url="https://example.test",
            transport=httpx.MockTransport(respond),
        )

    async def test_success(self):
        for outcomes in ([200], ["timeout", 200]):
            with self.subTest(outcomes=outcomes):
                async with self.mock_client(outcomes) as client:
                    response = await check_health(client)
                self.assertEqual(response.status_code, 200)
                self.assertEqual(self.calls, len(outcomes))

    async def test_two_timeouts_raise(self):
        async with self.mock_client(["timeout", "timeout"]) as client:
            with self.assertRaises(httpx.ReadTimeout):
                await check_health(client)
        self.assertEqual(self.calls, 2)

    async def test_404_raises_after_one_call(self):
        async with self.mock_client([404]) as client:
            with self.assertRaises(httpx.HTTPStatusError) as error:
                await check_health(client)
        self.assertEqual(error.exception.response.status_code, 404)
        self.assertEqual(self.calls, 1)