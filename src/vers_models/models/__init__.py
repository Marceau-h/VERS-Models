# SPDX-FileCopyrightText: 2025-present Marceau <git@marceau-h.fr>
#
# SPDX-License-Identifier: AGPL-3.0-or-later
from .BaseModel import BaseModel, InvalidConfigError
from .S2SMultiHeadAttn import S2SMultiHeadAttn
from .S2SNoAttn import S2SNoAttn
from .Transfo import Transfo

models: dict[str, type[BaseModel]] = {
    "base": BaseModel,  # type: ignore[type-abstract]
    "no_attn": S2SNoAttn,
    "transfo": Transfo,
    "multi_head_attn": S2SMultiHeadAttn,
}

__all__ = [
    "BaseModel",
    "InvalidConfigError",
    "S2SMultiHeadAttn",
    "S2SNoAttn",
    "Transfo",
    "models",
]
