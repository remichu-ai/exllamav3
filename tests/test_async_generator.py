import asyncio
import unittest
from unittest.mock import patch

import exllamav3.generator.async_generator as async_generator_module
from exllamav3.generator.async_generator import AsyncGenerator, AsyncJob


class FakeGenerator:
    def __init__(self, results=None, error=None):
        self.results = results or []
        self.error = error
        self.enqueued = []
        self.cancelled = []

    def enqueue(self, job):
        self.enqueued.append(job)

    def cancel(self, job):
        self.cancelled.append(job)

    def iterate(self):
        if self.error is not None:
            error = self.error
            self.error = None
            raise error
        if self.results:
            return self.results.pop(0)
        return []


def make_async_generator(fake):
    with patch.object(async_generator_module, "Generator", return_value=fake):
        return AsyncGenerator()


def make_async_job(generator, job):
    async_job = object.__new__(AsyncJob)
    async_job.generator = generator
    async_job.job = job
    async_job.queue = asyncio.Queue()
    async_job.cancelled = False
    return async_job


async def collect(async_job):
    return [result async for result in async_job]


class AsyncGeneratorCancellationTests(unittest.IsolatedAsyncioTestCase):
    async def test_cancel_wakes_consumer_blocked_in_queue_get(self):
        fake = FakeGenerator()
        generator = make_async_generator(fake)
        job = make_async_job(generator, object())
        generator.enqueue(job)

        consumer = asyncio.create_task(collect(job))
        await asyncio.sleep(0)
        self.assertFalse(consumer.done())

        await generator.cancel(job)
        results = await asyncio.wait_for(consumer, timeout=1)

        self.assertEqual(results, [])
        self.assertEqual(fake.cancelled, [job.job])
        await generator.close()

    async def test_stalled_consumer_does_not_block_another_job(self):
        stalled_key = object()
        active_key = object()
        stalled_events = [
            {"job": stalled_key, "eos": False, "serial": serial}
            for serial in range(17)
        ]
        active_event = {"job": active_key, "eos": True, "serial": 0}
        fake = FakeGenerator(results=[stalled_events + [active_event]])
        generator = make_async_generator(fake)
        stalled = make_async_job(generator, stalled_key)
        active = make_async_job(generator, active_key)
        generator.enqueue(stalled)
        generator.enqueue(active)

        results = await asyncio.wait_for(collect(active), timeout=1)

        self.assertEqual(results, [active_event])
        self.assertEqual(stalled.queue.qsize(), 17)
        await generator.close()

    async def test_generator_error_reaches_current_and_later_jobs(self):
        error = RuntimeError("shared iteration failed")
        fake = FakeGenerator(error=error)
        generator = make_async_generator(fake)
        current = make_async_job(generator, object())
        generator.enqueue(current)

        with self.assertRaisesRegex(RuntimeError, "shared iteration failed"):
            await asyncio.wait_for(collect(current), timeout=1)

        later = make_async_job(generator, object())
        generator.enqueue(later)
        with self.assertRaisesRegex(RuntimeError, "shared iteration failed"):
            await asyncio.wait_for(collect(later), timeout=1)

        self.assertIs(generator.error, error)
        self.assertNotIn(later.job, fake.enqueued)
        await generator.close()


if __name__ == "__main__":
    unittest.main()
