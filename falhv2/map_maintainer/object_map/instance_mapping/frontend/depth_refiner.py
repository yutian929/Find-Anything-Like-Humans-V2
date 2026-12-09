"""Run fixed-shape LingBot RGB-D depth refinement with TensorRT."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch


@dataclass
class _DepthJob:
    image: torch.Tensor
    depth: torch.Tensor
    output: torch.Tensor
    shape: tuple[int, int]
    started: torch.cuda.Event | None
    ready: torch.cuda.Event | None


def _trt_dtype_to_torch(dtype: Any, trt) -> torch.dtype:
    if dtype == trt.DataType.FLOAT:
        return torch.float32
    if dtype == trt.DataType.HALF:
        return torch.float16
    if dtype == trt.DataType.INT32:
        return torch.int32
    if dtype == trt.DataType.INT8:
        return torch.int8
    if hasattr(trt.DataType, "BF16") and dtype == trt.DataType.BF16:
        return torch.bfloat16
    raise TypeError(f"Unsupported TensorRT dtype: {dtype}")


class TensorRTDepthRefiner:
    def __init__(self, engine_path: Path | str):
        try:
            import tensorrt as trt
        except ImportError as exc:
            raise RuntimeError("Depth refinement requires TensorRT") from exc
        if not torch.cuda.is_available():
            raise RuntimeError("TensorRT depth refinement requires CUDA")

        path = Path(engine_path).expanduser().resolve()
        if path.suffix != ".engine" or not path.is_file():
            raise FileNotFoundError(f"TensorRT engine not found: {path}")
        self.device = torch.device("cuda")
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(path.read_bytes())
        if self.engine is None:
            raise RuntimeError(f"Failed to deserialize TensorRT engine: {path}")
        self.context = self.engine.create_execution_context()
        if self.context is None:
            raise RuntimeError("Failed to create TensorRT execution context")

        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        inputs = [
            name for name in names
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT
        ]
        outputs = [
            name for name in names
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT
        ]
        if len(inputs) < 2 or not outputs:
            raise RuntimeError(f"Unexpected TensorRT I/O: inputs={inputs}, outputs={outputs}")
        self.image_name = "image" if "image" in inputs else inputs[0]
        self.depth_name = "depth" if "depth" in inputs else inputs[1]
        self.output_name = "depth_refined" if "depth_refined" in outputs else outputs[0]
        self.image_shape = tuple(self.engine.get_tensor_shape(self.image_name))
        self.depth_shape = tuple(self.engine.get_tensor_shape(self.depth_name))
        self.output_shape = tuple(self.engine.get_tensor_shape(self.output_name))
        if any(d <= 0 for d in self.image_shape + self.depth_shape + self.output_shape):
            raise RuntimeError("Depth refinement expects a fixed-shape TensorRT engine")
        self.image_dtype = _trt_dtype_to_torch(
            self.engine.get_tensor_dtype(self.image_name), trt
        )
        self.depth_dtype = _trt_dtype_to_torch(
            self.engine.get_tensor_dtype(self.depth_name), trt
        )
        self.output_dtype = _trt_dtype_to_torch(
            self.engine.get_tensor_dtype(self.output_name), trt
        )
        self.stream = torch.cuda.Stream(device=self.device)
        print(f"[depth-refine] loaded {path}")

    def submit(self, rgb: np.ndarray, depth_m: np.ndarray, *, timed: bool = False) -> _DepthJob:
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError(f"Expected HxWx3 RGB, got {rgb.shape}")
        if depth_m.ndim != 2 or rgb.shape[:2] != depth_m.shape:
            raise ValueError(f"Invalid RGB/depth shapes: {rgb.shape}, {depth_m.shape}")
        height, width = depth_m.shape
        if (height, width) != tuple(self.depth_shape[-2:]):
            raise RuntimeError(
                f"TensorRT engine expects {self.depth_shape[-1]}x{self.depth_shape[-2]}, "
                f"received {width}x{height}"
            )

        with torch.cuda.stream(self.stream):
            started = torch.cuda.Event(enable_timing=True) if timed else None
            ready = torch.cuda.Event(enable_timing=True) if timed else None
            if started is not None:
                started.record(self.stream)
            image = torch.from_numpy(np.ascontiguousarray(rgb)).to(
                self.device, dtype=self.image_dtype, non_blocking=True,
            ).permute(2, 0, 1).unsqueeze(0).div_(255.0).contiguous()
            depth = torch.from_numpy(np.ascontiguousarray(depth_m)).to(
                self.device, dtype=self.depth_dtype, non_blocking=True,
            ).unsqueeze(0).contiguous()
            output = torch.empty(
                self.output_shape, dtype=self.output_dtype, device=self.device
            ).contiguous()
            self.context.set_tensor_address(self.image_name, int(image.data_ptr()))
            self.context.set_tensor_address(self.depth_name, int(depth.data_ptr()))
            self.context.set_tensor_address(self.output_name, int(output.data_ptr()))
            if not self.context.execute_async_v3(self.stream.cuda_stream):
                raise RuntimeError("TensorRT depth refinement execution failed")
            if ready is not None:
                ready.record(self.stream)
        return _DepthJob(image, depth, output, (height, width), started, ready)

    def finish(self, job: _DepthJob) -> tuple[np.ndarray, float | None]:
        with torch.cuda.stream(self.stream):
            # The device-to-host copy on the same stream waits for TensorRT.
            refined = job.output.squeeze().detach().float().cpu().numpy()
        if refined.shape != job.shape:
            raise RuntimeError(f"Unexpected refined depth shape: {refined.shape}")
        refined = np.ascontiguousarray(
            np.nan_to_num(refined, nan=0.0, posinf=0.0, neginf=0.0),
            dtype=np.float32,
        )
        return refined, job.started.elapsed_time(job.ready) if job.started is not None else None
