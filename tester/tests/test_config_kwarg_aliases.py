"""APIConfig 的 torch→paddle 关键字别名回归测试。"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tester.api_config.parameter_binding import bind_input_parameters  # noqa: E402
from tester.api_config.parser import APIConfig  # noqa: E402


def test_cumsum_dim_alias():
    config = APIConfig('paddle.cumsum(Tensor([2, 3],"float32"), dim=1, )')
    assert config.kwargs == {"axis": 1}
    tensor_config = APIConfig('paddle.Tensor.cumsum(Tensor([2, 3],"float32"), dim=0, )')
    assert tensor_config.kwargs == {"axis": 0}


def test_flip_dims_alias():
    config = APIConfig('paddle.flip(Tensor([2, 3],"float32"), dims=list[0,1], )')
    assert config.kwargs == {"axis": [0, 1]}
    tensor_config = APIConfig('paddle.Tensor.flip(Tensor([2, 3],"float32"), dims=list[1,], )')
    assert tensor_config.kwargs == {"axis": [1]}


def test_alias_does_not_affect_other_apis():
    config = APIConfig('paddle.sum(Tensor([2, 3],"float32"), dim=1, )')
    assert config.kwargs == {"dim": 1}


def test_binding_uses_normalized_axis():
    """参数绑定用 inspect.signature，看不到 Paddle 的 alias 装饰器；必须先在 APIConfig 归一化。"""
    import paddle

    for line, expected_axis in (
        ('paddle.cumsum(Tensor([2, 3],"float32"), dim=-1, )', -1),
        ('paddle.flip(Tensor([2, 3],"float32"), dims=list[-1,], )', [-1]),
    ):
        config = APIConfig(line)
        result = bind_input_parameters(
            config.api_name, config.args, config.kwargs, api=eval(config.api_name)
        )
        assert result.arguments["axis"] == expected_axis
        assert "dim" not in result.arguments and "dims" not in result.arguments
