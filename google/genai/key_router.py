# Copyright 2026 Google LLC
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

"""API key routing utilities for Gemini Developer API clients."""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Callable, Mapping, Sequence
import dataclasses
import datetime as datetime_module
import email.utils
import hashlib
import math
import re
import threading
import time
from typing import Any, Optional, Union
from urllib.parse import urlparse
from zoneinfo import ZoneInfo


_DEFAULT_MODEL = '__global__'
_DEFAULT_LIMITS = '__default__'
_ROLLING_WINDOW_SECONDS = 60.0
_PACIFIC_TZ = ZoneInfo('America/Los_Angeles')
_MAX_ERRORS = 10
_COOLDOWN_DEFAULT_SECONDS = 60.0


class KeyRouterError(RuntimeError):
  """Raised when no API key can satisfy a routed request."""


@dataclasses.dataclass(frozen=True)
class ModelRateLimits:
  """Per-model API key limits.

  Attributes:
    rpm: Requests per minute.
    tpm: Tokens per minute.
    rpd: Requests per day.
    ipm: Images per minute.
    tpd: Tokens per day.
    concurrent: Maximum number of in-flight (parallel) requests allowed
      on this key/model at the same time.  ``None`` means unlimited.
  """

  rpm: Optional[int] = None
  tpm: Optional[int] = None
  rpd: Optional[int] = None
  ipm: Optional[int] = None
  tpd: Optional[int] = None
  concurrent: Optional[int] = None


RateLimitInput = Union[
    ModelRateLimits,
    Mapping[str, Optional[int]],
    Mapping[str, Union[ModelRateLimits, Mapping[str, Optional[int]]]],
]


@dataclasses.dataclass(frozen=True)
class ApiKeyEntry:
  """A key and its optional routing metadata."""

  api_key: str
  key_id: Optional[str] = None
  limits: Optional[RateLimitInput] = None
  enabled: bool = True
  metadata: Optional[Mapping[str, Any]] = None


@dataclasses.dataclass(frozen=True)
class ErrorRetryRule:
  """Describes how to handle a specific HTTP error code.

  Attributes:
    codes: HTTP status codes this rule applies to (e.g. [500, 502, 503]).
    max_retries: Maximum number of retry attempts for this error code.
    delay_seconds: Delay between retries in seconds.
    use_same_key: If True, retry on the *same* key. If False (default),
      rotate to the next available key before retrying.
    backoff_factor: Multiplier applied to *delay_seconds* after each
      successive retry (e.g. 2.0 for exponential backoff).  Defaults to
      1.0 (constant delay).
  """

  codes: tuple[int, ...] = ()
  max_retries: int = 1
  delay_seconds: float = 1.0
  use_same_key: bool = False
  backoff_factor: float = 1.0


@dataclasses.dataclass(frozen=True)
class KeyRouterConfig:
  """Configuration for API key routing.

  Attributes:
    max_wait_seconds: Maximum time to wait for a key to become available.
    retry_on_quota: Whether to retry on quota errors by trying another key.
    retry_on_blocked_key: Whether to retry on blocked key errors.
    strategy: Key selection strategy (only 'least_limited' is supported).
    wait_for_key: When True, rate-limit (429) errors will not be surfaced
      to the caller. Instead the router will wait until a key becomes
      available (up to *max_wait_seconds*). Only non-rate-limit errors
      are propagated.
    error_retry_rules: A sequence of ``ErrorRetryRule`` instances that
      define per-status-code retry behaviour.  Rules are evaluated in
      order; the first rule whose ``codes`` set contains the error's
      HTTP status code is used.  If no rule matches, the default
      behaviour applies (raise immediately for non-quota errors).
  """

  max_wait_seconds: float = 60.0
  retry_on_quota: bool = True
  retry_on_blocked_key: bool = True
  strategy: str = 'least_limited'
  wait_for_key: bool = False
  error_retry_rules: tuple[ErrorRetryRule, ...] = ()


@dataclasses.dataclass
class _UsageEvent:
  timestamp: float
  tokens: int
  images: int


@dataclasses.dataclass
class _DailyUsage:
  day: str
  requests: int = 0
  tokens: int = 0


@dataclasses.dataclass
class _ModelState:
  events: deque[_UsageEvent] = dataclasses.field(default_factory=deque)
  daily: Optional[_DailyUsage] = None
  cooldown_until: dict[str, float] = dataclasses.field(default_factory=dict)
  last_errors: deque[dict[str, Any]] = dataclasses.field(
      default_factory=lambda: deque(maxlen=_MAX_ERRORS)
  )
  consecutive_failures: int = 0
  active_requests: int = 0


@dataclasses.dataclass
class _KeyState:
  entry: ApiKeyEntry
  limits_by_model: dict[str, ModelRateLimits]
  default_limits: ModelRateLimits
  models: dict[str, _ModelState] = dataclasses.field(default_factory=dict)
  disabled_reason: Optional[str] = None


@dataclasses.dataclass
class KeyReservation:
  """A key reservation for one HTTP request."""

  key_id: str
  api_key: str
  model: str
  estimated_tokens: int
  estimated_images: int
  event: _UsageEvent
  usage_tokens_recorded: int = 0
  _released: bool = False


@dataclasses.dataclass
class _Candidate:
  key_id: str
  score: float
  state: _KeyState


@dataclasses.dataclass
class _Selection:
  reservation: Optional[KeyReservation]
  wait_seconds: Optional[float]
  reason: str
  blocked_by_daily: bool = False


def _normalize_model(model: Optional[str]) -> str:
  if not model:
    return _DEFAULT_MODEL
  model = model.strip()
  if not model:
    return _DEFAULT_MODEL
  if model.startswith('models/'):
    model = model[len('models/'):]
  if '/models/' in model:
    model = model.rsplit('/models/', 1)[1]
  return model.split(':', 1)[0]


def _coerce_limits(value: Optional[Union[ModelRateLimits, Mapping[str, Any]]]) -> ModelRateLimits:
  if value is None:
    return ModelRateLimits()
  if isinstance(value, ModelRateLimits):
    return value
  fields = {field.name for field in dataclasses.fields(ModelRateLimits)}
  return ModelRateLimits(
      **{key: value.get(key) for key in fields if key in value}
  )


def _normalize_limits(
    limits: Optional[RateLimitInput],
) -> tuple[dict[str, ModelRateLimits], ModelRateLimits]:
  if limits is None:
    return {}, ModelRateLimits()
  if isinstance(limits, ModelRateLimits):
    return {}, limits

  limit_fields = {field.name for field in dataclasses.fields(ModelRateLimits)}
  if any(key in limit_fields for key in limits.keys()):
    return {}, _coerce_limits(limits)  # type: ignore[arg-type]

  by_model: dict[str, ModelRateLimits] = {}
  default_limits = ModelRateLimits()
  for model, model_limits in limits.items():  # type: ignore[union-attr]
    normalized_model = _normalize_model(str(model))
    coerced_limits = _coerce_limits(model_limits)  # type: ignore[arg-type]
    if normalized_model == _DEFAULT_LIMITS:
      default_limits = coerced_limits
    else:
      by_model[normalized_model] = coerced_limits
  return by_model, default_limits


def _fingerprint(api_key: str) -> str:
  return 'key-' + hashlib.sha256(api_key.encode('utf-8')).hexdigest()[:12]


def _mask_api_key(api_key: str) -> str:
  if len(api_key) <= 8:
    return '*' * len(api_key)
  return f'{api_key[:4]}...{api_key[-4:]}'


def _now_day(now: float) -> str:
  return datetime_module.datetime.fromtimestamp(now, _PACIFIC_TZ).date().isoformat()


def _seconds_until_next_day(now: float) -> float:
  current = datetime_module.datetime.fromtimestamp(now, _PACIFIC_TZ)
  next_day = current.date() + datetime_module.timedelta(days=1)
  midnight = datetime_module.datetime.combine(
      next_day, datetime_module.time(), tzinfo=_PACIFIC_TZ
  )
  return max(0.0, midnight.timestamp() - now)


def _get_nested(data: Any, names: Sequence[str]) -> Any:
  for name in names:
    if isinstance(data, Mapping) and name in data:
      data = data[name]
    else:
      return None
  return data


def _find_usage_metadata(data: Any) -> Optional[Mapping[str, Any]]:
  if isinstance(data, Mapping):
    usage = data.get('usageMetadata') or data.get('usage_metadata')
    if isinstance(usage, Mapping):
      return usage
    for value in data.values():
      found = _find_usage_metadata(value)
      if found:
        return found
  elif isinstance(data, list):
    for item in data:
      found = _find_usage_metadata(item)
      if found:
        return found
  return None


def _usage_total_tokens(usage_metadata: Mapping[str, Any]) -> Optional[int]:
  total = usage_metadata.get('totalTokenCount')
  if total is None:
    total = usage_metadata.get('total_token_count')
  if isinstance(total, int):
    return total

  token_keys = (
      'promptTokenCount',
      'candidatesTokenCount',
      'toolUsePromptTokenCount',
      'thoughtsTokenCount',
      'prompt_token_count',
      'candidates_token_count',
      'tool_use_prompt_token_count',
      'thoughts_token_count',
  )
  subtotal = 0
  found = False
  for key in token_keys:
    value = usage_metadata.get(key)
    if isinstance(value, int):
      subtotal += value
      found = True
  return subtotal if found else None


def _parse_retry_after(value: Optional[str], now: float) -> Optional[float]:
  if not value:
    return None
  value = value.strip()
  try:
    return max(0.0, float(value))
  except ValueError:
    parsed = email.utils.parsedate_to_datetime(value)
    if parsed is None:
      return None
    if parsed.tzinfo is None:
      parsed = parsed.replace(tzinfo=datetime_module.timezone.utc)
    return max(0.0, parsed.timestamp() - now)


def _headers_get(headers: Any, name: str) -> Optional[str]:
  if not headers:
    return None
  getter = getattr(headers, 'get', None)
  if callable(getter):
    value = getter(name)
    if value is not None:
      return str(value)
    value = getter(name.lower())
    if value is not None:
      return str(value)
  if isinstance(headers, Mapping):
    for key, value in headers.items():
      if str(key).lower() == name.lower():
        return str(value)
  return None


def _error_status(error: BaseException) -> Optional[str]:
  return getattr(error, 'status', None)


def _error_code(error: BaseException) -> Optional[int]:
  return getattr(error, 'code', None)


def _error_message(error: BaseException) -> str:
  message = getattr(error, 'message', None)
  return str(message or error)


def _error_response_headers(error: BaseException) -> Any:
  response = getattr(error, 'response', None)
  return getattr(response, 'headers', None)


def _parse_retry_delay_from_error(error: BaseException) -> Optional[float]:
  """Extracts retryDelay from Gemini error body details (RetryInfo)."""
  message = str(error)
  # Try to find "Please retry in X.XXXs" pattern in message
  match = re.search(r'(?:retry\s+in\s+|retryDelay[\'"\s:]+)(\d+(?:\.\d+)?)\s*s', message, re.IGNORECASE)
  if match:
    try:
      return max(0.1, float(match.group(1)))
    except ValueError:
      pass
  # Try to parse from error body dict if available
  body = getattr(error, 'body', None)
  if isinstance(body, Mapping):
    error_data = body.get('error', body)
    details = error_data.get('details') if isinstance(error_data, Mapping) else None
    if isinstance(details, (list, tuple)):
      for detail in details:
        if isinstance(detail, Mapping):
          if 'RetryInfo' in str(detail.get('@type', '')):
            delay = detail.get('retryDelay', '')
            if isinstance(delay, str):
              delay_match = re.match(r'(\d+(?:\.\d+)?)\s*s', delay.strip())
              if delay_match:
                try:
                  return max(0.1, float(delay_match.group(1)))
                except ValueError:
                  pass
  return None


def is_quota_error(error: BaseException) -> bool:
  """Returns whether an API error is a quota/rate-limit error."""

  return _error_code(error) == 429 or _error_status(error) == 'RESOURCE_EXHAUSTED'


def is_blocked_key_error(error: BaseException) -> bool:
  """Returns whether an API error means the selected API key should be disabled."""

  if _error_code(error) != 403 and _error_status(error) != 'PERMISSION_DENIED':
    return False
  message = _error_message(error).lower()
  return (
      'api key' in message
      and any(
          word in message
          for word in (
              'invalid',
              'blocked',
              'disabled',
              'expired',
              'leaked',
              'not valid',
              'permission denied',
          )
      )
  )


def extract_model(path_or_url: str, request_data: Any = None) -> str:
  """Extracts the model name from a request path, URL, or body."""

  parsed_path = urlparse(path_or_url).path or path_or_url
  match = re.search(r'(?:^|/)(?:publishers/google/)?models/([^/?#:]+)', parsed_path)
  if match:
    return _normalize_model(match.group(1))
  match = re.search(r'(?:^|/)([^/?#:]+):(?:generateContent|streamGenerateContent|countTokens|embedContent)', parsed_path)
  if match:
    return _normalize_model(match.group(1))
  if isinstance(request_data, Mapping):
    body_model = request_data.get('model') or request_data.get('name')
    if isinstance(body_model, str):
      return _normalize_model(body_model)
    nested_model = _get_nested(request_data, ['config', 'model'])
    if isinstance(nested_model, str):
      return _normalize_model(nested_model)
  return _DEFAULT_MODEL


def estimate_tokens_and_images(request_data: Any) -> tuple[int, int]:
  """Returns a conservative local estimate for request tokens and images."""

  char_count = 0
  image_count = 0

  def visit(value: Any, parent_key: Optional[str] = None) -> None:
    nonlocal char_count, image_count
    if isinstance(value, str):
      if parent_key == 'data':
        char_count += min(len(value), 16384)
      else:
        char_count += len(value)
    elif isinstance(value, bytes):
      char_count += min(len(value), 16384)
    elif isinstance(value, Mapping):
      mime_type = value.get('mimeType') or value.get('mime_type')
      if isinstance(mime_type, str) and mime_type.startswith('image/'):
        image_count += 1
      for key, child in value.items():
        visit(child, str(key))
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
      for child in value:
        visit(child, parent_key)

  visit(request_data)
  return max(1, math.ceil(char_count / 4)), image_count


class ApiKeyRouter:
  """Routes Gemini Developer API requests across multiple API keys."""

  def __init__(
      self,
      api_keys: Optional[Sequence[Union[str, ApiKeyEntry]]] = None,
      config: Optional[Union[KeyRouterConfig, Mapping[str, Any]]] = None,
      *,
      clock: Optional[Callable[[], float]] = None,
      sleeper: Optional[Callable[[float], None]] = None,
  ):
    if config is None:
      self.config = KeyRouterConfig()
    elif isinstance(config, KeyRouterConfig):
      self.config = config
    else:
      self.config = KeyRouterConfig(**dict(config))
    if self.config.strategy != 'least_limited':
      raise ValueError('Only the "least_limited" key routing strategy is supported.')

    self._clock = clock or time.time
    self._sleeper = sleeper or time.sleep
    self._lock = threading.RLock()
    self._async_lock: Optional[asyncio.Lock] = None
    self._keys: dict[str, _KeyState] = {}
    self._key_ids_by_api_key: dict[str, str] = {}
    if api_keys:
      self.add_keys(api_keys)

  @property
  def default_api_key(self) -> Optional[str]:
    with self._lock:
      for state in self._keys.values():
        return state.entry.api_key
    return None

  def add_key(
      self,
      api_key: Union[str, ApiKeyEntry],
      *,
      key_id: Optional[str] = None,
      limits: Optional[RateLimitInput] = None,
      enabled: bool = True,
      metadata: Optional[Mapping[str, Any]] = None,
  ) -> str:
    """Adds one API key and returns its key id."""

    if isinstance(api_key, ApiKeyEntry):
      if any(value is not None for value in (key_id, limits, metadata)) or (
          enabled is not True
      ):
        raise ValueError(
            'Do not pass key_id, limits, enabled, or metadata with ApiKeyEntry.'
        )
      entry = api_key
    else:
      entry = ApiKeyEntry(
          api_key=api_key,
          key_id=key_id,
          limits=limits,
          enabled=enabled,
          metadata=metadata,
      )
    clean_api_key = entry.api_key.strip()
    if not clean_api_key:
      raise ValueError('API key must not be empty.')
    key_id = entry.key_id or _fingerprint(clean_api_key)
    limits_by_model, default_limits = _normalize_limits(entry.limits)
    stored_entry = dataclasses.replace(entry, api_key=clean_api_key, key_id=key_id)

    with self._lock:
      if clean_api_key in self._key_ids_by_api_key:
        raise ValueError('API key already exists in this router.')
      if key_id in self._keys:
        raise ValueError(f'API key id already exists: {key_id}')
      self._keys[key_id] = _KeyState(
          entry=stored_entry,
          limits_by_model=limits_by_model,
          default_limits=default_limits,
      )
      self._key_ids_by_api_key[clean_api_key] = key_id
    return key_id

  def add_keys(self, api_keys: Sequence[Union[str, ApiKeyEntry]]) -> list[str]:
    """Adds multiple API keys and returns their key ids."""

    return [self.add_key(api_key) for api_key in api_keys]

  def remove_key(self, key_id_or_api_key: str) -> None:
    """Removes one API key by key id or raw API key value."""

    with self._lock:
      key_id = self._resolve_key_id(key_id_or_api_key)
      state = self._keys.pop(key_id)
      self._key_ids_by_api_key.pop(state.entry.api_key, None)

  def remove_keys(self, key_ids_or_api_keys: Sequence[str]) -> None:
    """Removes multiple API keys by key id or raw API key value."""

    for key_id_or_api_key in key_ids_or_api_keys:
      self.remove_key(key_id_or_api_key)

  def enable_key(self, key_id_or_api_key: str) -> None:
    """Enables one API key."""

    with self._lock:
      state = self._keys[self._resolve_key_id(key_id_or_api_key)]
      state.entry = dataclasses.replace(state.entry, enabled=True)
      state.disabled_reason = None

  def disable_key(
      self,
      key_id_or_api_key: str,
      reason: Optional[str] = None,
  ) -> None:
    """Disables one API key."""

    with self._lock:
      state = self._keys[self._resolve_key_id(key_id_or_api_key)]
      state.entry = dataclasses.replace(state.entry, enabled=False)
      state.disabled_reason = reason

  def list_keys(self, masked: bool = True) -> list[dict[str, Any]]:
    """Returns configured keys without mutable limiter internals."""

    with self._lock:
      return [
          {
              'key_id': state.entry.key_id,
              'api_key': (
                  _mask_api_key(state.entry.api_key)
                  if masked
                  else state.entry.api_key
              ),
              'enabled': state.entry.enabled,
              'metadata': dict(state.entry.metadata or {}),
              'disabled_reason': state.disabled_reason,
              'limits': self._limits_snapshot(state),
          }
          for state in self._keys.values()
      ]

  def snapshot(self) -> dict[str, Any]:
    """Returns a point-in-time snapshot of router state."""

    now = self._clock()
    with self._lock:
      keys: list[dict[str, Any]] = []
      for key_id, key_state in self._keys.items():
        models: dict[str, Any] = {}
        for model, model_state in key_state.models.items():
          self._prune_events(model_state, now)
          daily = self._daily_usage(model_state, now)
          models[model] = {
              'recent_requests': len(model_state.events),
              'recent_tokens': sum(event.tokens for event in model_state.events),
              'recent_images': sum(event.images for event in model_state.events),
              'daily_requests': daily.requests,
              'daily_tokens': daily.tokens,
              'active_requests': model_state.active_requests,
              'cooldown_until': dict(model_state.cooldown_until),
              'last_errors': list(model_state.last_errors),
              'consecutive_failures': model_state.consecutive_failures,
          }
        keys.append({
            'key_id': key_id,
            'api_key': _mask_api_key(key_state.entry.api_key),
            'enabled': key_state.entry.enabled,
            'disabled_reason': key_state.disabled_reason,
            'models': models,
        })
    return {'keys': keys}

  def reserve(
      self,
      *,
      model: str,
      estimated_tokens: int = 1,
      estimated_images: int = 0,
      exclude_key_ids: Optional[set[str]] = None,
  ) -> KeyReservation:
    """Reserves capacity for one synchronous request."""

    started = self._clock()
    while True:
      with self._lock:
        selection = self._select(
            model=model,
            estimated_tokens=estimated_tokens,
            estimated_images=estimated_images,
            exclude_key_ids=exclude_key_ids or set(),
        )
        if selection.reservation is not None:
          return selection.reservation
        wait_seconds = self._bounded_wait(selection.wait_seconds, started)
      if wait_seconds is None:
        raise KeyRouterError(selection.reason)
      self._sleeper(wait_seconds)

  async def reserve_async(
      self,
      *,
      model: str,
      estimated_tokens: int = 1,
      estimated_images: int = 0,
      exclude_key_ids: Optional[set[str]] = None,
  ) -> KeyReservation:
    """Reserves capacity for one asynchronous request."""

    started = self._clock()
    while True:
      async_lock = self._get_async_lock()
      async with async_lock:
        with self._lock:
          selection = self._select(
              model=model,
              estimated_tokens=estimated_tokens,
              estimated_images=estimated_images,
              exclude_key_ids=exclude_key_ids or set(),
          )
          if selection.reservation is not None:
            return selection.reservation
          wait_seconds = self._bounded_wait(selection.wait_seconds, started)
      if wait_seconds is None:
        raise KeyRouterError(selection.reason)
      await asyncio.sleep(wait_seconds)

  def _release_once(self, reservation: KeyReservation) -> None:
    """Decrements active_requests exactly once per reservation (lock held)."""
    if reservation._released:
      return
    reservation._released = True
    key_state = self._keys.get(reservation.key_id)
    if key_state is None:
      return
    model_state = key_state.models.get(reservation.model)
    if model_state is not None and model_state.active_requests > 0:
      model_state.active_requests -= 1

  def release_reservation(self, reservation: KeyReservation) -> None:
    """Decrements the active request counter for a completed reservation."""
    with self._lock:
      self._release_once(reservation)

  def record_success(
      self,
      reservation: KeyReservation,
      response_body: Any = None,
  ) -> None:
    """Records a successful response and updates token usage if possible."""

    with self._lock:
      self._release_once(reservation)
      model_state = self._model_state(reservation.key_id, reservation.model)
      model_state.consecutive_failures = 0
      usage = _find_usage_metadata(response_body)
      if not usage:
        return
      total_tokens = _usage_total_tokens(usage)
      if total_tokens is None:
        return
      self._adjust_reserved_tokens(reservation, total_tokens)

  def record_error(
      self,
      reservation: KeyReservation,
      error: BaseException,
  ) -> None:
    """Records an error response for the reserved key/model."""

    now = self._clock()
    with self._lock:
      self._release_once(reservation)
      key_state = self._keys.get(reservation.key_id)
      if key_state is None:
        return
      model_state = self._model_state(reservation.key_id, reservation.model)
      model_state.consecutive_failures += 1
      model_state.last_errors.append({
          'timestamp': now,
          'code': _error_code(error),
          'status': _error_status(error),
          'message': _error_message(error),
      })
      if is_quota_error(error):
        retry_after = _parse_retry_after(
            _headers_get(_error_response_headers(error), 'retry-after'),
            now,
        )
        cooldown = retry_after
        if cooldown is None:
          # Try to extract retryDelay from error body (Gemini-style)
          cooldown = _parse_retry_delay_from_error(error)
        if cooldown is None:
          cooldown = min(
              _COOLDOWN_DEFAULT_SECONDS,
              float(2 ** min(model_state.consecutive_failures, 6)),
          )
        model_state.cooldown_until['quota'] = now + cooldown
      elif is_blocked_key_error(error):
        key_state.entry = dataclasses.replace(key_state.entry, enabled=False)
        key_state.disabled_reason = _error_message(error)

  def find_error_retry_rule(self, error: BaseException) -> Optional[ErrorRetryRule]:
    """Returns the first ``ErrorRetryRule`` matching *error*, or ``None``."""
    code = _error_code(error)
    if code is None:
      return None
    for rule in self.config.error_retry_rules:
      if code in rule.codes:
        return rule
    return None

  def _resolve_key_id(self, key_id_or_api_key: str) -> str:
    if key_id_or_api_key in self._keys:
      return key_id_or_api_key
    if key_id_or_api_key in self._key_ids_by_api_key:
      return self._key_ids_by_api_key[key_id_or_api_key]
    raise KeyError(f'API key not found: {key_id_or_api_key}')

  def _get_async_lock(self) -> asyncio.Lock:
    if self._async_lock is None:
      self._async_lock = asyncio.Lock()
    return self._async_lock

  def _limits_for_model(self, state: _KeyState, model: str) -> ModelRateLimits:
    return state.limits_by_model.get(_normalize_model(model), state.default_limits)

  def _model_state(self, key_id: str, model: str) -> _ModelState:
    return self._keys[key_id].models.setdefault(
        _normalize_model(model), _ModelState()
    )

  def _daily_usage(self, model_state: _ModelState, now: float) -> _DailyUsage:
    day = _now_day(now)
    if model_state.daily is None or model_state.daily.day != day:
      model_state.daily = _DailyUsage(day=day)
    return model_state.daily

  def _prune_events(self, model_state: _ModelState, now: float) -> None:
    cutoff = now - _ROLLING_WINDOW_SECONDS
    while model_state.events and model_state.events[0].timestamp <= cutoff:
      model_state.events.popleft()

  def _select(
      self,
      *,
      model: str,
      estimated_tokens: int,
      estimated_images: int,
      exclude_key_ids: set[str],
  ) -> _Selection:
    now = self._clock()
    normalized_model = _normalize_model(model)
    candidates: list[_Candidate] = []
    waits: list[float] = []
    all_daily_blocked = True  # True until we find a key NOT blocked by daily
    if not self._keys:
      return _Selection(None, None, 'No API keys are configured.')

    for key_id, key_state in self._keys.items():
      if key_id in exclude_key_ids:
        continue
      if not key_state.entry.enabled:
        continue
      model_state = key_state.models.setdefault(normalized_model, _ModelState())
      limits = self._limits_for_model(key_state, normalized_model)
      self._prune_events(model_state, now)
      cooldown_wait = self._cooldown_wait(model_state, now)
      if cooldown_wait is not None:
        all_daily_blocked = False
        waits.append(cooldown_wait)
        continue
      daily = self._daily_usage(model_state, now)
      daily_wait = self._daily_wait(limits, daily, estimated_tokens, now)
      if daily_wait is not None:
        waits.append(daily_wait)
        continue
      # Past this point the key is not blocked by daily limits
      all_daily_blocked = False
      # Check concurrent request limit
      if limits.concurrent is not None and model_state.active_requests >= limits.concurrent:
        # Cannot estimate a meaningful wait — use a short poll interval
        waits.append(0.25)
        continue
      rolling_wait = self._rolling_wait(
          limits,
          model_state,
          estimated_tokens,
          estimated_images,
          now,
      )
      if rolling_wait is not None:
        waits.append(rolling_wait)
        continue
      candidates.append(
          _Candidate(
              key_id=key_id,
              state=key_state,
              score=self._score(
                  limits,
                  model_state,
                  estimated_tokens,
                  estimated_images,
              ),
          )
      )

    if not candidates:
      wait = min(waits) if waits else None
      return _Selection(
          None, wait, 'No API key currently has capacity.',
          blocked_by_daily=all_daily_blocked,
      )

    selected = max(candidates, key=lambda candidate: candidate.score)
    model_state = selected.state.models.setdefault(normalized_model, _ModelState())
    event = _UsageEvent(
        timestamp=now,
        tokens=max(1, estimated_tokens),
        images=max(0, estimated_images),
    )
    model_state.events.append(event)
    model_state.active_requests += 1
    daily = self._daily_usage(model_state, now)
    daily.requests += 1
    daily.tokens += event.tokens
    return _Selection(
        KeyReservation(
            key_id=selected.key_id,
            api_key=selected.state.entry.api_key,
            model=normalized_model,
            estimated_tokens=event.tokens,
            estimated_images=event.images,
            event=event,
        ),
        None,
        '',
    )

  def _bounded_wait(
      self,
      wait_seconds: Optional[float],
      started: float,
  ) -> Optional[float]:
    if wait_seconds is None:
      return None
    elapsed = self._clock() - started
    remaining = self.config.max_wait_seconds - elapsed
    if remaining <= 0:
      return None
    if wait_seconds > remaining:
      return None
    return max(0.0, wait_seconds)

  def _cooldown_wait(
      self, model_state: _ModelState, now: float
  ) -> Optional[float]:
    active = [
        cooldown_until - now
        for cooldown_until in model_state.cooldown_until.values()
        if cooldown_until > now
    ]
    return min(active) if active else None

  def _daily_wait(
      self,
      limits: ModelRateLimits,
      daily: _DailyUsage,
      estimated_tokens: int,
      now: float,
  ) -> Optional[float]:
    if limits.rpd is not None and daily.requests + 1 > limits.rpd:
      return _seconds_until_next_day(now)
    if limits.tpd is not None and daily.tokens + estimated_tokens > limits.tpd:
      return _seconds_until_next_day(now)
    return None

  def _rolling_wait(
      self,
      limits: ModelRateLimits,
      model_state: _ModelState,
      estimated_tokens: int,
      estimated_images: int,
      now: float,
  ) -> Optional[float]:
    waits: list[float] = []
    if limits.rpm is not None and len(model_state.events) + 1 > limits.rpm:
      waits.append(model_state.events[0].timestamp + _ROLLING_WINDOW_SECONDS - now)
    token_total = sum(event.tokens for event in model_state.events)
    if limits.tpm is not None and token_total + estimated_tokens > limits.tpm:
      waits.extend(
          self._wait_until_under_limit(
              model_state.events,
              lambda event: event.tokens,
              limits.tpm - estimated_tokens,
              now,
          )
      )
    image_total = sum(event.images for event in model_state.events)
    if limits.ipm is not None and image_total + estimated_images > limits.ipm:
      waits.extend(
          self._wait_until_under_limit(
              model_state.events,
              lambda event: event.images,
              limits.ipm - estimated_images,
              now,
          )
      )
    positive_waits = [wait for wait in waits if wait > 0]
    return max(positive_waits) if positive_waits else None

  def _wait_until_under_limit(
      self,
      events: deque[_UsageEvent],
      value_fn: Callable[[_UsageEvent], int],
      allowed_existing_total: int,
      now: float,
  ) -> list[float]:
    if allowed_existing_total < 0:
      return [_ROLLING_WINDOW_SECONDS]
    total = sum(value_fn(event) for event in events)
    waits: list[float] = []
    for event in events:
      if total <= allowed_existing_total:
        break
      total -= value_fn(event)
      waits.append(event.timestamp + _ROLLING_WINDOW_SECONDS - now)
    return waits

  def _score(
      self,
      limits: ModelRateLimits,
      model_state: _ModelState,
      estimated_tokens: int,
      estimated_images: int,
  ) -> float:
    recent_requests = len(model_state.events)
    recent_tokens = sum(event.tokens for event in model_state.events)
    recent_images = sum(event.images for event in model_state.events)
    scores: list[float] = []
    if limits.rpm:
      scores.append((limits.rpm - recent_requests) / limits.rpm)
    if limits.tpm:
      scores.append((limits.tpm - recent_tokens - estimated_tokens) / limits.tpm)
    if limits.ipm:
      scores.append((limits.ipm - recent_images - estimated_images) / limits.ipm)
    if limits.concurrent:
      scores.append(
          (limits.concurrent - model_state.active_requests) / limits.concurrent
      )
    if not scores:
      return 1_000_000.0 - recent_requests
    return min(scores)

  def _adjust_reserved_tokens(
      self,
      reservation: KeyReservation,
      actual_tokens: int,
  ) -> None:
    delta = actual_tokens - reservation.event.tokens
    if delta == 0:
      return
    reservation.event.tokens = actual_tokens
    model_state = self._model_state(reservation.key_id, reservation.model)
    daily = self._daily_usage(model_state, self._clock())
    daily.tokens += delta
    reservation.usage_tokens_recorded = actual_tokens

  def earliest_available(
      self, model: str
  ) -> tuple[Optional[float], bool]:
    """Returns ``(wait_seconds, blocked_by_daily)``.

    * *wait_seconds* — seconds until the earliest key becomes available,
      or ``None`` when a key is available right now (or no key will ever
      become available).
    * *blocked_by_daily* — ``True`` when **every** enabled key is blocked
      solely by its daily request/token limit.  The caller can use this
      to fail fast instead of waiting hours.
    """
    now = self._clock()
    normalized_model = _normalize_model(model)
    waits: list[float] = []
    all_daily = True  # Track if ALL blocks are daily

    with self._lock:
      for key_state in self._keys.values():
        if not key_state.entry.enabled:
          continue
        model_state = key_state.models.get(normalized_model)
        if model_state is None:
          return None, False  # Key has no state for this model — available

        limits = self._limits_for_model(key_state, normalized_model)
        self._prune_events(model_state, now)

        # Check cooldown
        cooldown_wait = self._cooldown_wait(model_state, now)
        if cooldown_wait is not None and cooldown_wait > 0:
          all_daily = False
          waits.append(cooldown_wait)
          continue

        # Check daily limits
        daily = self._daily_usage(model_state, now)
        daily_wait = self._daily_wait(limits, daily, 1, now)
        if daily_wait is not None:
          waits.append(daily_wait)
          continue

        # Past daily — not daily-blocked
        all_daily = False

        # Check concurrent limit
        if limits.concurrent is not None and model_state.active_requests >= limits.concurrent:
          waits.append(0.25)
          continue

        # Check rolling window limits
        rolling_wait = self._rolling_wait(limits, model_state, 1, 0, now)
        if rolling_wait is not None:
          waits.append(rolling_wait)
          continue

        # This key is available right now
        return None, False

    if not waits:
      return None, False
    return min(waits), all_daily

  def _limits_snapshot(self, state: _KeyState) -> dict[str, Any]:
    snapshot = {
        _DEFAULT_LIMITS: dataclasses.asdict(state.default_limits),
    }
    for model, limits in state.limits_by_model.items():
      snapshot[model] = dataclasses.asdict(limits)
    return snapshot
