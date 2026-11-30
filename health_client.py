import asyncio
import os

import httpx


async def check_health(client: httpx.AsyncClient) -> httpx.Response:
    try:
        response = await client.get("/health")
    except (httpx.ConnectTimeout, httpx.ReadTimeout):
        response = await client.get("/health")

    response.raise_for_status()
    return response


async def main() -> None:
    base_url = os.environ["DOCUMENT_API_BASE_URL"]
    async with httpx.AsyncClient(base_url=base_url, timeout=2.0) as client:
        response = await check_health(client)
        print(response.json())


if __name__ == "__main__":
    asyncio.run(main())