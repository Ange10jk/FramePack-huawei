"""Expose the Decord calls used by VBench through PyAV on Ascend."""

from importlib.machinery import ModuleSpec
import sys
from types import ModuleType, SimpleNamespace

import av
import numpy as np


def install_decoder():
    bridge = "native"

    def set_bridge(name):
        nonlocal bridge
        bridge = name

    class VideoReader:
        def __init__(self, path, width=None, height=None, num_threads=1):
            resize = {"width": width, "height": height} if width and height else {}
            with av.open(str(path)) as container:
                stream = container.streams.video[0]
                stream.codec_context.thread_count = num_threads
                self.fps = float(stream.average_rate)
                self.frames = [frame.to_ndarray(format="rgb24", **resize) for frame in container.decode(stream)]

        def __len__(self):
            return len(self.frames)

        def get_avg_fps(self):
            return self.fps

        def get_batch(self, indices):
            frames = np.stack([self.frames[index] for index in indices])
            if bridge == "torch":
                import torch

                return torch.from_numpy(frames)
            return SimpleNamespace(asnumpy=lambda: frames)

    decord = ModuleType("decord")
    decord.__spec__ = ModuleSpec("decord", loader=None)
    decord.VideoReader = VideoReader
    decord.cpu = lambda device_id=0: device_id
    decord.bridge = SimpleNamespace(set_bridge=set_bridge)
    sys.modules["decord"] = decord
