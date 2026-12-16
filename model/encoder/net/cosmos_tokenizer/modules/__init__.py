# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
from enum import Enum

from plannn3.model.encoder.net.cosmos_tokenizer.modules.distributions import (
    GaussianDistribution,
    IdentityDistribution,
)
from plannn3.model.encoder.net.cosmos_tokenizer.modules.layers2d import Decoder, Encoder, Encoder_Student, Decoder_Student


class EncoderType(Enum):
    Default = Encoder
    Student = Encoder_Student


class DecoderType(Enum):
    Default = Decoder
    Student = Decoder_Student


class ContinuousFormulation(Enum):
    VAE = GaussianDistribution
    AE = IdentityDistribution
