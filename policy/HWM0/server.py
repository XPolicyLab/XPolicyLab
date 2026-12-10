"""One HWM0 GPU shared by isolated XPolicyLab WebSocket evaluations."""
import asyncio
from collections import OrderedDict, deque
from copy import copy
import logging
import time

import numpy as np
import torch

from client_server.ws.model_server import PolicyServer, PolicyServerConfig
from client_server.ws.protocol.codec import decode_envelope
from client_server.ws.protocol.exceptions import WsError
from client_server.ws.protocol.messages import MessageType
from websockets.exceptions import ConnectionClosed

logger = logging.getLogger(__name__)


class ContextBatcher:
    def __init__(self, model, *, wait_ms=10, capacity=160):
        self.model = model
        self.limit = model.inference_batch_size
        self.capacity = max(self.limit, capacity)
        self.wait = wait_ms / 1000
        self.lock = asyncio.Lock()  # Legacy tool calls and context calls share the same GPU.
        self.queue = deque()
        self.pending = 0
        self.worker = None
        self.arrived = asyncio.Event()
        self.mixed_batches = 0

    async def submit(self, observations):
        if not isinstance(observations, list) or not observations:
            raise ValueError("infer_context requires a nonempty observation list")
        if self.pending + len(observations) > self.capacity:
            raise RuntimeError("HWM0 inference queue is full")
        loop = asyncio.get_running_loop()
        ticket = object()
        results = [loop.create_future() for _ in observations]
        now = loop.time()
        self.queue.extend((now, ticket, obs, future) for obs, future in zip(observations, results))
        self.pending += len(results)
        self.arrived.set()
        if self.worker is None or self.worker.done():
            self.worker = asyncio.create_task(self.drain())
        return await asyncio.gather(*results)

    async def drain(self):
        while self.queue:
            deadline = self.queue[0][0] + self.wait
            while len(self.queue) < self.limit:
                left = deadline - asyncio.get_running_loop().time()
                if left <= 0:
                    break
                self.arrived.clear()
                try:
                    await asyncio.wait_for(self.arrived.wait(), left)
                except asyncio.TimeoutError:
                    break
            batch = [self.queue.popleft() for _ in range(min(self.limit, len(self.queue)))]
            try:
                async with self.lock:
                    actions = await asyncio.to_thread(self.model.infer_context, [row[2] for row in batch])
                if len(actions) != len(batch):
                    raise RuntimeError("HWM0 returned the wrong number of action chunks")
                requests = len({row[1] for row in batch})
                if requests > 1:
                    self.mixed_batches += 1
                logger.info("HWM0 batch: rows=%d requests=%d", len(batch), requests)
                for (_, _, _, future), action in zip(batch, actions):
                    if not future.done():
                        future.set_result(action)
            except Exception as exc:
                logger.exception("HWM0 inference failed")
                for _, _, _, future in batch:
                    if not future.done():
                        future.set_exception(exc)
            finally:
                self.pending -= len(batch)


class Session(PolicyServer):
    def __init__(self, model, batcher):
        # The checkpoint is shared; legacy observation slots and replay state are per evaluation.
        local = copy(model)
        local.reset()
        super().__init__(local)
        self.batcher = batcher
        self._model_lock = batcher.lock

    async def _call_model_method(self, method, *args):
        if method == self.model.infer_context:
            return await self.batcher.submit(*args)
        return await super()._call_model_method(method, *args)


class FirstFrame:
    """Let the upstream WS handler process the HELLO used to select its session."""
    def __init__(self, socket, hello):
        self.socket = socket
        self.hello = hello

    def __getattr__(self, name):
        return getattr(self.socket, name)

    async def __aiter__(self):
        yield self.hello
        async for message in self.socket:
            yield message


class SharedServer(PolicyServer):
    def __init__(self, model, config, **options):
        super().__init__(model, config)
        self.batcher = ContextBatcher(model, **options)
        self.sessions = OrderedDict()

    async def _handle_connection(self, websocket):
        try:
            raw = await asyncio.wait_for(websocket.recv(), 15)
            hello = decode_envelope(raw)
            if hello.message_type != MessageType.HELLO or not hello.evaluation_id.strip():
                raise ValueError("expected HELLO with an evaluation ID")
        except ConnectionClosed:
            return
        except (WsError, ValueError, TypeError, asyncio.TimeoutError):
            await websocket.close(code=1002, reason="expected XPolicyLab HELLO")
            return
        key = hello.evaluation_id
        if key not in self.sessions:
            if len(self.sessions) >= 16:
                idle = next((k for k, s in self.sessions.items()
                             if s._active_connection is None and not s._inflight), None)
                if idle is None:
                    await websocket.close(code=1013, reason="all HWM0 evaluation slots are busy")
                    return
                del self.sessions[idle]
            self.sessions[key] = Session(self.model, self.batcher)
        self.sessions.move_to_end(key)
        await self.sessions[key]._handle_connection(FirstFrame(websocket, raw))


def warmup_row(model, offsets):
    memory = model.network.memory_config
    width, height = memory.image_size
    rgb = np.zeros((height, width, 3), dtype=np.uint8)
    row = {
        "image": [rgb] * 3,
        "state": np.zeros((1, 20), np.float32),
        "lang": "Stack the bowls.",
        "memory_images": [rgb] * len(offsets),
        "memory_frame_offsets": offsets,
        "memory_time_offsets_seconds": [t / memory.source_fps for t in offsets],
    }
    if model.network.joint_normalizer is not None:
        row["joint_state"] = np.zeros((1, 12), np.float32)
    return row


def warmup(model):
    """Run the deployed predictor before the first client starts its RPC timer."""
    memory = model.network.memory_config
    action_dim = model.network.action_model.action_dim
    windows = ((), memory.offsets) if memory.enabled else ((),)
    for size in sorted({1, model.inference_batch_size}):
        for offsets in windows:
            row = warmup_row(model, offsets)
            logger.info("Warming up HWM0: batch=%d history=%d", size, len(offsets))
            start = time.monotonic()
            _, actions = model.network.predict([row] * size)
            torch.cuda.synchronize()
            if actions.shape != (size, 48, action_dim) or not np.isfinite(actions).all():
                raise RuntimeError("HWM0 warmup returned invalid actions")
            logger.info("Warmup completed in %.1f s", time.monotonic() - start)


if __name__ == "__main__":
    from setup_policy_server import parse_args_and_config
    from .model import Model

    cfg = parse_args_and_config()
    logging.basicConfig(level=logging.INFO)
    model = Model(cfg)
    warmup(model)
    # Official RoboTwin workers/tasks use distinct WS evaluation IDs. Keep their
    # observations, history and replay caches separate even on a reused endpoint.
    server = SharedServer(model, PolicyServerConfig(host=cfg["host"], port=int(cfg["port"])))
    asyncio.run(server.serve_forever())
