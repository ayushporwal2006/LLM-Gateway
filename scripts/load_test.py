import argparse
import asyncio
import math
import time
from uuid import uuid4

import httpx


def _positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed


async def run_load_test(
    url: str, request_count: int, concurrency: int, team_id: str
) -> None:
    semaphore = asyncio.Semaphore(concurrency)
    latencies: list[float] = []
    ok_count = 0
    rate_limited_count = 0
    error_count = 0
    run_id = uuid4().hex[:8]

    async with httpx.AsyncClient(timeout=60.0) as client:

        async def send_request(index: int) -> None:
            nonlocal ok_count, rate_limited_count, error_count
            payload = {
                "team_id": team_id,
                "conversation_id": f"load-{run_id}-{index}",
                "task_type": "summarize",
                "provider_override": "ollama",
                "messages": [
                    {
                        "role": "user",
                        "content": "Summarize this short local load-test message.",
                    }
                ],
            }
            async with semaphore:
                started_at = time.perf_counter()
                try:
                    response = await client.post(url, json=payload)
                except httpx.HTTPError:
                    error_count += 1
                else:
                    if response.status_code == 200:
                        ok_count += 1
                    elif response.status_code == 429:
                        rate_limited_count += 1
                    else:
                        error_count += 1
                finally:
                    latencies.append((time.perf_counter() - started_at) * 1000)

        await asyncio.gather(
            *(send_request(index) for index in range(request_count))
        )

    sorted_latencies = sorted(latencies)
    average_latency = sum(sorted_latencies) / len(sorted_latencies)
    p95_index = max(0, math.ceil(0.95 * len(sorted_latencies)) - 1)
    p95_latency = sorted_latencies[p95_index]

    print(f"{'Metric':<25} | Value")
    print("-" * 40)
    print(f"{'Total requests':<25} | {request_count}")
    print(f"{'200 OK':<25} | {ok_count}")
    print(f"{'429 Rate Limited':<25} | {rate_limited_count}")
    print(f"{'Errors':<25} | {error_count}")
    print(f"{'Average latency (ms)':<25} | {average_latency:.2f}")
    print(f"{'P95 latency (ms)':<25} | {p95_latency:.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Async LLM Gateway load test")
    parser.add_argument("--url", default="http://localhost:8000/v1/chat")
    parser.add_argument("--requests", type=_positive_int, default=20)
    parser.add_argument("--concurrency", type=_positive_int, default=10)
    parser.add_argument("--team-id", default="load-test-team")
    args = parser.parse_args()
    asyncio.run(
        run_load_test(args.url, args.requests, args.concurrency, args.team_id)
    )


if __name__ == "__main__":
    main()
