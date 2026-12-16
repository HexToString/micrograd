# -*- coding: utf-8 -*-
"""Bricks."""
from abc import ABC
from abc import abstractmethod

import math
from itertools import chain

import torch
from torch import nn
from torch.nn import ReLU
from torch.nn import Sigmoid
from torch.nn import Softmax
from torch.nn import Softmax2d
from torch.nn import functional
from torch.nn.modules import conv


class NormalizationActivation(nn.Module, ABC):
    """Sequential Brick of Normalization, Activation.

    Tensorpilot-equivalent implementation.

    Args:
        has_norm (bool): whether has normalization layer.
        norm_training (bool): whether the normalization layer needs training
            parameter. This should be specified in normalization layer.
        has_act (bool): whether has activation layer.
    """

    def __init__(
        self,
        in_channels,
        has_norm=True,
        norm_training=True,
        has_act=True,
        **kwargs,
    ):
        """Init."""
        super().__init__(**kwargs)

        self.in_channels = in_channels
        self.has_norm = has_norm
        self.norm_training = norm_training
        self.has_act = has_act

        if self.has_norm:
            self.norm = self.create_normalization()

        if self.has_act:
            self.act = self.create_activation()

    def forward(self, inputs):
        """Forward."""
        feat = inputs
        if self.has_norm:
            feat = self.norm(feat)
        if self.has_act:
            feat = self.act(feat)
        return feat

    @abstractmethod
    def create_normalization(self):
        """Create the Normalization layer."""

    @abstractmethod
    def create_activation(self):
        """Create the Activation layer."""


class BatchNormReLU(NormalizationActivation):
    """Brick of BatchNorm + ReLU. Tensorpilot-equivalent implementation.

    Args:
        has_norm (bool): whether has normalization layer.
        momentum (float): momentum for the batch_norm moving average.
        epsilon (float): small float added to variance to avoid dividing by zero.
        beta_initializer(torch.Tensor): Initializer for the beta weight.
        gamma_initializer(torch.Tensor): Initializer for the gamma weight.
        has_act (bool): whether has activation layer.
    """

    def __init__(
        self,
        in_channels,
        has_norm=True,
        momentum=0.9,
        epsilon=1e-5,
        beta_initializer=None,
        gamma_initializer=None,
        has_act=True,
    ):
        """Init."""
        self.in_channels = in_channels
        self.momentum = momentum
        self.epsilon = epsilon
        self.beta_initializer = beta_initializer
        self.gamma_initializer = gamma_initializer
        # put the super().__init__ at last, since it will invoke the
        # create_normalization and create_activation at __init__.
        super().__init__(
            in_channels=in_channels,
            has_norm=has_norm,
            norm_training=True,
            has_act=has_act,
        )

    def create_normalization(self):
        """Create normalization."""
        norm = nn.BatchNorm2d(
            num_features=self.in_channels,
            eps=self.epsilon,
            momentum=1 - self.momentum,
            affine=self.norm_training,
        )
        if self.gamma_initializer is not None:
            norm.weight = nn.Parameter(self.gamma_initializer)
        if self.beta_initializer is not None:
            norm.bias = nn.Parameter(self.beta_initializer)

        return norm

    def create_activation(self):
        """Create actionvation."""
        return nn.ReLU()


class Conv2d(conv.Conv2d):
    """Wrapper of Conv2d to implement Tensorpilot-equivalent Conv2d."""

    _VALID_ACT = {
        "relu": ReLU,
        "softmax": Softmax,
        "softmax2d": Softmax2d,
        "sigmoid": Sigmoid,
    }
    _VALID_PADDING_STRING = (
        "flexible",
        "same",
        "symm",
        "valid",
    )

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        strides=(1, 1),
        padding="symm",
        padding_var=None,
        dilation_rate=(1, 1),
        groups=1,
        activation=None,
        use_bias=True,
        kernel_initializer=None,
        bias_initializer=None,
        train_mode=True,
        **kwargs,
    ):
        """Conv2d init.

        Omitted Args:
            name, kernel_regularizer, bias_regularizer, activity_regularizer,
            kernel_constraint, bias_constraint
        New Args：
            in_channels, filters -> out_channels
        """
        self._train_mode = train_mode
        kernel_size = (
            kernel_size
            if isinstance(kernel_size, tuple)
            else (kernel_size, kernel_size)
        )
        strides = strides if isinstance(strides, tuple) else (strides, strides)
        dilation_rate = (
            dilation_rate
            if isinstance(dilation_rate, tuple)
            else (
                dilation_rate,
                dilation_rate,
            )
        )
        self.tf_style_padding = padding.lower() if isinstance(padding, str) else padding
        if (
            isinstance(self.tf_style_padding, str)
            and self.tf_style_padding not in self._VALID_PADDING_STRING
        ):
            raise ValueError(f"Unsupported padding mode {self.tf_style_padding}!")
        self.padding_var = padding_var
        if padding != "flexible":
            self.padding_var = None
        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=strides,
            padding=0 if isinstance(padding, str) else padding,
            dilation=dilation_rate,
            groups=groups,
            bias=use_bias,
            **kwargs,
        )
        self.input_shape_all = None

        self.kernel_initializer = kernel_initializer
        if kernel_initializer is not None:
            if not isinstance(kernel_initializer, torch.Tensor):
                raise ValueError(
                    "kernel_initializer should be of type `torch.Tensor`, "
                    f"got {type(kernel_initializer)}."
                )
            self.weight = nn.Parameter(self.kernel_initializer)

        self.bias_initializer = bias_initializer
        if use_bias and bias_initializer is not None:
            if not isinstance(bias_initializer, torch.Tensor):
                raise ValueError(
                    "bias_initializer should be of type `torch.Tensor`, "
                    f"got {type(bias_initializer)}."
                )
            self.bias = nn.Parameter(self.bias_initializer)

        self.activation = activation
        if activation is not None:
            if activation not in self._VALID_ACT:
                raise ValueError(
                    f"Activation not in VALID_ACT {self._VALID_ACT.keys()}."
                )
            self.activation = self._VALID_ACT[activation]()

        self._custom_padding = None

    def _convert_padding(self, input):  # pylint: disable=redefined-builtin
        if isinstance(self.tf_style_padding, (int, tuple)):
            return input, self.tf_style_padding
        if self.tf_style_padding == "valid":
            return input, 0
        # padding mode for flexible, symm and same
        if self._custom_padding is None or self._train_mode:
            if self.tf_style_padding == "flexible":
                if not len(self.padding_var) == 2:
                    raise RuntimeError(
                        f"padding_var should be List of length 2, "
                        f"got {len(self.padding_var)}. {self.padding_var}"
                    )
                self._custom_padding = self.padding_var[:]
            else:
                if self.input_shape_all is None:
                    self.input_shape_all = input.shape[-2:]
                tf_like_padding = []
                tp_like_padding = []
                use_tp_like_padding = False
                for input_shape, kernel_size, stride, dilation in zip(
                    self.input_shape_all, self.kernel_size, self.stride, self.dilation
                ):
                    effective_kernel_size = (kernel_size - 1) * dilation + 1
                    if (
                        self.tf_style_padding == "symm"
                        and kernel_size > 1
                        and stride > 1
                        and kernel_size % 2 == 1
                        and dilation > 1
                    ):
                        use_tp_like_padding = True
                    tp_like_padding.append(
                        [effective_kernel_size // 2, effective_kernel_size // 2]
                    )
                    # input_shape could be `torch.Tensor` during tracing phase
                    # this may cause type mismatch error when converting TVM model.
                    if isinstance(input_shape, torch.Tensor):
                        input_shape = input_shape.item()
                    padding = max(
                        (math.ceil(input_shape / stride) - 1) * stride
                        + effective_kernel_size
                        - input_shape,
                        0,
                    )
                    tf_like_padding.append([padding // 2, padding - padding // 2])
                self._custom_padding = (
                    tp_like_padding if use_tp_like_padding else tf_like_padding
                )
            self._custom_padding.reverse()
            self._custom_padding = list(chain.from_iterable(self._custom_padding))
        if (
            self._custom_padding[0] == self._custom_padding[1]
            and self._custom_padding[2] == self._custom_padding[3]
        ):
            return input, (self._custom_padding[2], self._custom_padding[0])
        input = nn.ZeroPad2d(tuple(self._custom_padding))(input)
        return input, 0

    def _conv_forward(self, input, weight, bias):  # pylint: disable=redefined-builtin
        input, self.padding = self._convert_padding(input)
        return functional.conv2d(
            input, weight, bias, self.stride, self.padding, self.dilation, self.groups
        )

    def forward(self, input):  # pylint: disable=redefined-builtin
        """Forward method for Conv2d."""
        input = self._conv_forward(input, self.weight, self.bias)
        if self.activation is not None:
            return self.activation(input)
        return input


class Conv2DBatchNormReLU(BatchNormReLU):
    """Brick of Conv2d + BatchNorm + ReLU.

    Note that, we modify some parameters from the Conv2D to ease the process of
    building the networks.

    Tensorpilot-equivalent implementation.

    Args:
        in_channels (int): Input channels.
        out_channels (int): Output channels.
        kernel_size: An integer or tuple/list of 2 integers, specifying the
            height and width of the 2D convolution window. Can be a single integer
            to specify the same value for all spatial dimensions.
        strides: An integer or tuple/list of 2 integers, specifying the strides of
            the convolution along the height and width. Can be a single integer to
            specify the same value for all spatial dimensions.
        padding: one of `["valid", "same", "symm"]` (case-insensitive) or
            list of explicit padding in format
            [(pad_top, pad_bottom), (pad_left, pad_right)]. Specifying, "valid"
            and "same" is the tensorflow-style padding, while symm is the common
            padding used by Caffe and PyTorch, which won't cause the odd padding
            issue in "same" style.
        dilation_rate: an integer or tuple/list of 2 integers, specifying the
            dilation rate to use for dilated convolution. Can be a single integer to
            specify the same value for all spatial dimensions.
        groups: A positive integer specifying the number of groups in which the
            input is split along the channel axis. Each group is convolved
            separately with `filters / groups` filters. The output is the
            concatenation of all the `groups` results along the channel axis.
            Input channels and `filters` must both be divisible by `groups`.
        use_bias: Boolean, whether the layer uses a bias vector. None will trigger
            the automatically decision, which means use_bias is True if and only if
            has_norm = False.
        kernel_initializer: Initializer for the `kernel` weights matrix (see
            `keras.initializers`).
        bias_initializer: Initializer for the bias vector (see
            `keras.initializers`).
        has_norm (bool): whether has normalization layer.
        axis (int or None): the axis of the channel in bn. If None, the function
            will read the global setting on data_format to decide.
        norm_training (bool): whether the normalization layer needs training
            parameter.
        momentum (float): momentum for the batch_norm moving average.
        epsilon (float): small float added to variance to avoid dividing by zero.
        beta_initializer: Initializer for the beta weight.
        gamma_initializer: Initializer for the gamma weight.
        has_act (bool): whether has activation layer.
    """

    def __init__(  # pylint: disable=too-many-arguments.
        self,
        in_channels,
        out_channels,
        kernel_size,
        strides=(1, 1),
        padding="symm",
        dilation_rate=(1, 1),
        groups=1,
        use_bias=None,
        kernel_initializer=None,
        bias_initializer=None,
        has_norm=True,
        momentum=0.9,
        epsilon=1e-5,
        beta_initializer=None,
        gamma_initializer=None,
        has_act=True,
        padding_var=None,
        train_mode=True,
        **kwargs,
    ):
        """Init."""
        super().__init__(
            in_channels=out_channels,
            has_norm=has_norm,
            momentum=momentum,
            epsilon=epsilon,
            beta_initializer=beta_initializer,
            gamma_initializer=gamma_initializer,
            has_act=has_act,
            **kwargs,
        )

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.strides = strides
        self.padding = padding
        self.dilation_rate = dilation_rate
        self.groups = groups
        self.use_bias = not has_norm if use_bias is None else use_bias
        self.kernel_initializer = kernel_initializer
        self.bias_initializer = bias_initializer
        self.padding_var = padding_var
        self._train_mode = train_mode

        self.conv = self._create_convolution()

    def _create_convolution(self):
        """Create conv."""
        return Conv2d(
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            kernel_size=self.kernel_size,
            strides=self.strides,
            padding=self.padding,
            padding_var=self.padding_var,
            dilation_rate=self.dilation_rate,
            groups=self.groups,
            activation=None,
            use_bias=self.use_bias,
            kernel_initializer=self.kernel_initializer,
            bias_initializer=self.bias_initializer,
            train_mode=self._train_mode,
        )

    def forward(self, inputs):
        """Forward."""
        feat = self.conv(inputs)
        feat = super().forward(feat)
        return feat
