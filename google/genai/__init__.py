# Copyright 2025 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

"""Google Gen AI SDK"""

from . import interactions
from . import key_router
from . import types
from . import version
from .client import Client
from .key_router import ApiKeyEntry
from .key_router import ApiKeyRouter
from .key_router import ErrorRetryRule
from .key_router import KeyRouterConfig
from .key_router import KeyRouterError
from .key_router import ModelRateLimits


__version__ = version.__version__

__all__ = [
    'ApiKeyEntry',
    'ApiKeyRouter',
    'Client',
    'ErrorRetryRule',
    'KeyRouterConfig',
    'KeyRouterError',
    'ModelRateLimits',
    'key_router',
]
