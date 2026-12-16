import logging
import math
from collections.abc import Callable, Sequence
from typing import Literal, Self

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import PRNGKeyArray

logger = logging.getLogger(__name__)


def _warn_if_looks_channels_first(input_shape: tuple[int, int, int]):
    if input_shape[0] < min(input_shape[1:]):
        logger.warning(
            f"Input shape {input_shape} looks channels-first (C, H, W), but the CNN expects "
            "channels-last (H, W, C). Pass `channels_axis='first'` if this is intended."
        )


class CNN(eqx.Module):
    """Standard CNN architecture similar to the DQN Nature paper.

    Operates on 2D inputs.
    Assumes channels-last format (H, W, C) by default; set `channels_axis="first"` for (C, H, W).

    Flattens the output of the CNN into a 1d vector.
    """

    layers: list[eqx.nn.Conv2d]
    in_channels: int = eqx.field(static=True)
    out_features: int = eqx.field(static=True)
    channels_axis: Literal["first", "last"] = eqx.field(static=True)
    activation: Callable = eqx.field(static=True)

    def __init__(
        self,
        input_shape: tuple[int, int, int],
        *,
        key: PRNGKeyArray,
        out_channels: Sequence[int] = (32, 64, 64),
        kernel_sizes: Sequence[int] = (3, 3, 3),
        strides: Sequence[int] = (1, 1, 1),
        padding: Sequence[int] = (1, 1, 1),
        channels_axis: Literal["first", "last"] = "last",
        activation: Callable = jax.nn.relu,
    ):
        assert len(out_channels) == len(kernel_sizes) == len(strides) == len(padding), (
            f"Lengths of out_channels, kernel_sizes, strides, and padding must match. "
            f"Got {len(out_channels)}, {len(kernel_sizes)}, {len(strides)}, and {len(padding)}."
            f"This CNN implementation assumes _per layer_ ints for out_channels, kernel_sizes, strides, and padding."
        )

        self.channels_axis = channels_axis
        self.activation = activation

        if channels_axis == "last":
            _warn_if_looks_channels_first(input_shape)

        if self.channels_axis == "first":
            in_channels = input_shape[0]
        elif self.channels_axis == "last":
            in_channels = input_shape[-1]
        else:
            raise ValueError(f"Invalid channels axis: {self.channels_axis}")

        self.in_channels = in_channels

        self.layers = []
        keys = jax.random.split(key, len(out_channels))
        for i, out_channel in enumerate(out_channels):
            self.layers.append(
                eqx.nn.Conv2d(
                    in_channels,
                    out_channel,
                    kernel_size=kernel_sizes[i],
                    stride=strides[i],
                    padding=padding[i],
                    key=keys[i],
                )
            )
            in_channels = out_channel

        out_shape = jax.eval_shape(
            lambda x: self(x), jnp.zeros(input_shape, dtype=jnp.float32)
        ).shape
        assert len(out_shape) == 1 and out_shape[0] > 0, (
            f"Invalid CNN output (after flattening): {out_shape}. "
            "Perhaps the observation space shape is too small for the CNN architecture."
        )
        self.out_features = out_shape[0]

    def __call__(self, x, *, key: PRNGKeyArray | None = None):
        if self.channels_axis == "last":
            x = jnp.moveaxis(x, -1, 0)

        for layer in self.layers:
            x = self.activation(layer(x))
        x = jnp.reshape(x, -1)
        return x

    @classmethod
    def with_params(
        cls,
        *,
        out_channels: Sequence[int] = (32, 64, 64),
        kernel_sizes: Sequence[int] = (3, 3, 3),
        strides: Sequence[int] = (1, 1, 1),
        padding: Sequence[int] = (1, 1, 1),
        channels_axis: Literal["first", "last"] = "last",
        activation: Callable = jax.nn.relu,
    ) -> Callable[..., Self]:
        kwargs = {
            "out_channels": out_channels,
            "kernel_sizes": kernel_sizes,
            "strides": strides,
            "padding": padding,
            "activation": activation,
            "channels_axis": channels_axis,
        }
        return eqx.Partial(cls, **kwargs)


# Keeping this off the module as plain non-filtered operations cannot deal with them
_MAX_POOL = eqx.nn.MaxPool2d(3, stride=2, padding=1)


class AdaptiveCNN(eqx.Module):
    """A size-adaptive CNN.

    - Uses 3x3 'same' convs to not shrink tiny grids to zero.
    - When the first res (HxW) > `max_cells_full_res`, the first layer starts at half resolution, with a stride 2 first conv.
    - While HxW > `max_out_cells`, after each conv, we apply a MaxPool2d (3x3, stride 2) to reduce the grid size.
    - A final 1x1 conv picks the channel count so the flattened output stays near `max_out_features`,
    regardless of grid size (fewer channels for large maps, more for tiny ones).
    """

    layers: list[eqx.nn.Conv2d]
    channels_axis: Literal["first", "last"] = eqx.field(static=True)
    activation: Callable = eqx.field(static=True)
    out_features: int = eqx.field(static=True)
    _num_pooled: int = eqx.field(static=True)

    def __init__(
        self,
        input_shape: tuple[int, int, int],
        *,
        key: PRNGKeyArray,
        channels: Sequence[int] = (32, 64, 64),
        max_out_cells: int = 400,
        max_out_features: int = 4096,
        max_cells_full_res: int = 1024,
        channels_axis: Literal["first", "last"] = "last",
        activation: Callable = jax.nn.relu,
    ):
        self.channels_axis, self.activation = channels_axis, activation
        if channels_axis == "last":
            _warn_if_looks_channels_first(input_shape)
        if self.channels_axis == "first":
            c, h, w = input_shape
        elif self.channels_axis == "last":
            h, w, c = input_shape
        else:
            raise ValueError(f"Invalid channels axis: {self.channels_axis}")

        first_stride = 2 if h * w > max_cells_full_res else 1
        h, w = math.ceil(h / first_stride), math.ceil(w / first_stride)
        self._num_pooled = 0
        while h * w > max_out_cells:
            h, w = math.ceil(h / 2), math.ceil(w / 2)
            self._num_pooled += 1

        # We add extra conv layers if the image requires more pooling stages
        # than the number of channels provided (i.e. when images are large or max_out_cells is small)
        n_stages = max(len(channels), self._num_pooled)
        last_channel = channels[-1]
        if n_stages > len(channels):
            logger.info(
                f"Adding {n_stages - len(channels)} extra channels to match pooling stages"
            )
            channels = list(channels) + [last_channel] * (n_stages - len(channels))

        keys = jax.random.split(key, n_stages + 1)
        self.layers, in_channels = [], c
        for i, out_channels in enumerate(channels):
            stride = first_stride if i == 0 else 1
            self.layers.append(
                eqx.nn.Conv2d(
                    in_channels,
                    out_channels,
                    3,
                    stride=stride,
                    padding=1,
                    key=keys[i],
                )
            )
            in_channels = out_channels

        final_channels = min(max_out_features // (h * w), in_channels)
        self.layers.append(eqx.nn.Conv2d(in_channels, final_channels, 1, key=keys[-1]))
        self.out_features = final_channels * h * w  # flattened output size

    def __call__(self, x, *, key: PRNGKeyArray | None = None):
        if self.channels_axis == "last":
            x = jnp.moveaxis(x, -1, 0)
        for i, layer in enumerate(self.layers):
            x = self.activation(layer(x))
            if i < self._num_pooled:
                x = _MAX_POOL(x)
        return jnp.reshape(x, -1)

    @classmethod
    def with_params(
        cls,
        *,
        channels: Sequence[int] = (32, 64, 64),
        max_out_cells: int = 400,
        max_out_features: int = 4096,
        max_cells_full_res: int = 1024,
        channels_axis: Literal["first", "last"] = "last",
        activation: Callable = jax.nn.relu,
    ) -> Callable[..., Self]:
        kwargs = {
            "channels": channels,
            "max_out_cells": max_out_cells,
            "max_out_features": max_out_features,
            "max_cells_full_res": max_cells_full_res,
            "activation": activation,
            "channels_axis": channels_axis,
        }
        return eqx.Partial(cls, **kwargs)
