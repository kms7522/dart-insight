"""LLM 호출 모듈(0.7). AI 서버의 모든 LLM 호출은 `LlmClient.generate`를 거친다.

- 호출마다 제공자·모델·프롬프트 버전·호출 시각·토큰 수·추적 ID·걸린 시간·결과를 기록한다
  (로그와 `CallRecord`).
- 네트워크 오류·시간 초과처럼 일시적인 오류는 `max_retries`번까지 다시 시도한다.
- 결과는 JSON으로 받고, 형식·검증에 실패하거나 출력 토큰 한도에서 잘리면 문제를 알려 주며
  `max_output_retries`번까지 다시 생성한다(잘림은 #838).
  그래도 실패하면 `LlmOutputInvalid`로 끝낸다. 실패를 성공으로 처리하지 않는다.
- 제공자가 없거나(키 없음 포함) 호출이 끝내 실패하면 `LlmUnavailable`.
  부른 쪽이 분석을 실패로 끝낸다.
- 요청 하나에 쓰는 전체 시간은 `total_timeout_seconds`까지다. 시간이 다 되면 더 부르지 않는다
  (검증에 실패한 결과가 있었으면 `LlmOutputInvalid`, 아니면 `LlmUnavailable`).
- 사용자 정보는 프롬프트에 넣지 않는다. 공시 원문은 `app.llm.prompting.disclosure`로 감싼다.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from typing import Any

from app.core.config import LlmSettings
from app.core.context import current_trace_id
from app.llm.providers import (
    LlmRequest,
    Provider,
    ProviderError,
    ProviderQuotaError,
    ProviderRefusalError,
    ProviderTransientError,
    ProviderTruncatedError,
    create_provider,
)

logger = logging.getLogger("app.llm")
# 사용 한도(결제·지출 한도)를 다 썼을 때. 기다려도 풀리지 않아 다시 시도하지 않는다
QUOTA_MESSAGE = "AI 사용 한도에 도달해 지금은 AI를 쓸 수 없어요. 운영자가 한도를 올려야 해요."
# 다시 쓸 수 있는 시각을 알 때 덧붙이는 문장(한국 시간)
QUOTA_RESETS_AT = " {at}(한국 시간)부터 다시 쓸 수 있어요."
REFUSAL_MESSAGE = "AI가 이 요청에 답하지 않았어요. 질문을 바꿔 다시 시도해 주세요."
KST = timezone(timedelta(hours=9))
# 응답이 출력 토큰 한도에서 잘렸을 때 다시 생성하며 알리는 문제(#838)
TRUNCATED_PROBLEM = (
    "응답이 출력 토큰 한도에서 잘렸습니다. 생각은 짧게 하고 JSON만 간결하게 답하세요."
)

# 호출 결과(CallRecord.outcome)
OUTCOME_OK = "OK"
OUTCOME_INVALID_OUTPUT = "INVALID_OUTPUT"
OUTCOME_TRANSIENT_ERROR = "TRANSIENT_ERROR"
OUTCOME_ERROR = "ERROR"


class LlmError(Exception):
    def __init__(self, message: str, calls: list[CallRecord] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.calls = calls or []


class LlmUnavailable(LlmError):
    """LLM을 부를 수 없음: 제공자 미설정, 인증 실패, 다시 시도해도 실패."""


class LlmOutputInvalid(LlmError):
    """다시 생성해도 결과가 형식·검증을 통과하지 못함.

    last_output은 마지막으로 받은 JSON(읽을 수 있었다면)이다. 부른 쪽은 이 중 검증을 통과한
    부분만 쓰고 나머지는 '검토 필요'로 남길 수 있다. 통과하지 못한 부분을 성공처럼 쓰면 안 된다.
    """

    def __init__(
        self,
        message: str,
        problems: list[str],
        calls: list[CallRecord],
        last_output: Any = None,
    ) -> None:
        super().__init__(message, calls)
        self.problems = problems
        self.last_output = last_output


@dataclass(frozen=True)
class CallRecord:
    """LLM 호출 한 번의 기록. backend가 받아 분석과 함께 저장한다(비용 집계·감사용)."""

    task: str
    provider: str
    model: str
    prompt_version: str
    called_at: str
    trace_id: str
    input_tokens: int | None
    output_tokens: int | None
    latency_ms: int
    attempt: int
    outcome: str  # OUTCOME_*
    error: str | None = None
    # input_tokens 중 캐시에서 읽은 토큰, output_tokens 중 추론 토큰. 모르면 None(#633)
    cached_input_tokens: int | None = None
    reasoning_tokens: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "task": self.task,
            "provider": self.provider,
            "model": self.model,
            "promptVersion": self.prompt_version,
            "calledAt": self.called_at,
            "traceId": self.trace_id,
            "inputTokens": self.input_tokens,
            "outputTokens": self.output_tokens,
            "cachedInputTokens": self.cached_input_tokens,
            "reasoningTokens": self.reasoning_tokens,
            "latencyMs": self.latency_ms,
            "attempt": self.attempt,
            "outcome": self.outcome,
            "error": self.error,
        }


@dataclass(frozen=True)
class LlmResult[T]:
    value: T
    model: str
    prompt_version: str
    generated_at: str
    calls: list[CallRecord] = field(default_factory=list)


class OutputProblem(ValueError):
    """결과가 형식·검증을 통과하지 못함. problems는 다시 생성할 때 LLM에 알려 줄 문장."""

    def __init__(self, problems: list[str]) -> None:
        super().__init__("; ".join(problems))
        self.problems = problems


class LlmClient:
    def __init__(
        self,
        provider: Provider | None,
        settings: LlmSettings,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], datetime] = lambda: datetime.now(KST),
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self.provider = provider
        self.settings = settings
        self._sleep = sleep
        self._clock = clock
        self._monotonic = monotonic

    @classmethod
    def from_settings(cls, settings: LlmSettings) -> LlmClient:
        return cls(create_provider(settings), settings)

    @property
    def available(self) -> bool:
        return self.provider is not None

    def deadline(self) -> float:
        """지금부터 설정의 전체 시간(total_timeout_seconds)이 지나는 시각.

        여러 호출을 한 시간 예산으로 묶을 때 쓴다(에이전트 한 단계).
        """
        return self._monotonic() + self.settings.total_timeout_seconds

    def seconds_left(self, deadline: float) -> float:
        """deadline까지 남은 초. 지났으면 0 이하다."""
        return deadline - self._monotonic()

    def generate[T](
        self,
        request: LlmRequest,
        validate: Callable[[Any], T],
        max_output_retries: int | None = None,
    ) -> LlmResult[T]:
        """JSON 결과를 받아 validate로 검사해 값으로 바꾼다.

        validate는 문제가 있으면 OutputProblem을 던진다. 그러면 문제를 알려 주며 다시 생성한다.
        max_output_retries는 이 요청에서 다시 생성할 수 있는 횟수다. 설정값을 넘지 못하고,
        주지 않으면 설정값이다. 여러 번 생성을 한 예산으로 세는 쪽(ADR-0045)이 남은 횟수를 넘긴다.
        """
        if self.provider is None:
            raise LlmUnavailable("LLM 제공자가 설정되지 않았어요(LLM_PROVIDER).")
        task_model = self.settings.task_models.get(request.task)
        if task_model and request.model is None:
            # 작업별 모델(ADR-0059). 호출 기록에는 실제로 부른 모델이 남는다
            request = replace(request, model=task_model)
        task_effort = self.settings.task_efforts.get(request.task)
        if task_effort and request.reasoning_effort is None:
            # 작업별 추론 강도(ADR-0071). 생각을 줄여도 되는 작업(답 쓰기)만 낮춘다
            request = replace(request, reasoning_effort=task_effort)
        retries = self.settings.max_output_retries
        if max_output_retries is not None:
            retries = min(max(max_output_retries, 0), retries)
        calls: list[CallRecord] = []
        problems: list[str] = []
        last_output: Any = None
        current = request
        total = request.total_timeout_seconds or self.settings.total_timeout_seconds
        deadline = self._monotonic() + total
        for round_no in range(retries + 1):
            if problems:
                if self._monotonic() >= deadline:
                    break
                current = replace(request, user=request.user + _feedback(problems))
            try:
                text, record = self._call_with_retry(current, calls, deadline)
            except _Truncated:
                # 잘린 글은 JSON으로 읽을 수 없어 검증 실패처럼 다시 생성한다(#838)
                problems = [TRUNCATED_PROBLEM]
                logger.info("LLM 응답이 출력 토큰 한도에서 잘림(%d/%d)", round_no + 1, retries + 1)
                continue
            except LlmUnavailable:
                if not problems:
                    raise
                # 다시 생성하다 시간이 다 되거나 호출이 끝내 실패하면, 앞 결과로 검증 실패를 알린다
                # (부른 쪽이 통과한 항목은 쓰고 나머지만 검토 필요로 둘 수 있게)
                break
            try:
                parsed = _parse_json(text)
                last_output = parsed
                value = validate(parsed)
            except OutputProblem as e:
                problems = e.problems
                calls[-1] = replace(record, outcome=OUTCOME_INVALID_OUTPUT, error=str(e)[:500])
                _log(calls[-1])
                logger.info(
                    "LLM 결과 검증 실패(%d/%d): %s",
                    round_no + 1,
                    retries + 1,
                    e,
                )
                continue
            _log(record)
            return LlmResult(value, record.model, request.prompt_version, record.called_at, calls)
        raise LlmOutputInvalid(
            "다시 생성해도 결과가 검증을 통과하지 못했어요.", problems, calls, last_output
        )

    def _call_with_retry(
        self, request: LlmRequest, calls: list[CallRecord], deadline: float
    ) -> tuple[str, CallRecord]:
        assert self.provider is not None
        timeout = request.timeout_seconds or self.settings.timeout_seconds
        attempt = 0
        while True:
            attempt += 1
            remaining = deadline - self._monotonic()
            if remaining <= 0:
                raise LlmUnavailable(
                    "LLM 응답을 기다리는 시간이 다 됐어요. 잠시 뒤 다시 요청해 주세요.", calls
                )
            called_at = self._clock().strftime("%Y-%m-%dT%H:%M:%S")
            started = time.monotonic()
            try:
                response = self.provider.complete(request, min(timeout, remaining))
            except ProviderTransientError as e:
                record = self._record(
                    request, called_at, started, attempt, OUTCOME_TRANSIENT_ERROR, error=_short(e)
                )
                calls.append(record)
                _log(record)
                wait = min(2.0 * attempt, 10.0)
                if attempt > self.settings.max_retries or self._monotonic() + wait >= deadline:
                    raise LlmUnavailable(
                        "LLM 호출이 계속 실패했어요. 잠시 뒤 다시 요청해 주세요.", calls
                    ) from e
                self._sleep(wait)
                continue
            except ProviderTruncatedError as e:
                partial = e.response
                record = self._record(
                    request,
                    called_at,
                    started,
                    attempt,
                    OUTCOME_INVALID_OUTPUT,
                    model=partial.model,
                    input_tokens=partial.input_tokens,
                    output_tokens=partial.output_tokens,
                    error=_short(e),
                    cached_input_tokens=partial.cached_input_tokens,
                    reasoning_tokens=partial.reasoning_tokens,
                )
                calls.append(record)
                _log(record)
                raise _Truncated from e
            except ProviderError as e:
                record = self._record(
                    request, called_at, started, attempt, OUTCOME_ERROR, error=_short(e)
                )
                calls.append(record)
                _log(record)
                if isinstance(e, ProviderQuotaError):
                    raise LlmUnavailable(_quota_message(e), calls) from e
                if isinstance(e, ProviderRefusalError):
                    raise LlmUnavailable(REFUSAL_MESSAGE, calls) from e
                raise LlmUnavailable("LLM을 부르지 못했어요(설정·인증 확인 필요).", calls) from e
            record = self._record(
                request,
                called_at,
                started,
                attempt,
                OUTCOME_OK,
                model=response.model,
                input_tokens=response.input_tokens,
                output_tokens=response.output_tokens,
                cached_input_tokens=response.cached_input_tokens,
                reasoning_tokens=response.reasoning_tokens,
            )
            calls.append(record)
            return response.text, record

    def _record(
        self,
        request: LlmRequest,
        called_at: str,
        started: float,
        attempt: int,
        outcome: str,
        model: str | None = None,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
        error: str | None = None,
        cached_input_tokens: int | None = None,
        reasoning_tokens: int | None = None,
    ) -> CallRecord:
        assert self.provider is not None
        return CallRecord(
            task=request.task,
            provider=self.provider.name,
            model=model or request.model or self.provider.model,
            prompt_version=request.prompt_version,
            called_at=called_at,
            trace_id=current_trace_id(),
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=int((time.monotonic() - started) * 1000),
            attempt=attempt,
            outcome=outcome,
            error=error,
            cached_input_tokens=cached_input_tokens,
            reasoning_tokens=reasoning_tokens,
        )


def _parse_json(text: str) -> Any:
    stripped = text.strip()
    # 일부 모델이 코드 블록으로 감싸 돌려주는 경우를 벗긴다
    if stripped.startswith("```"):
        stripped = stripped.strip("`")
        if stripped.startswith("json"):
            stripped = stripped[4:]
    try:
        return json.loads(stripped)
    except json.JSONDecodeError as e:
        problem = f"JSON으로 읽을 수 없습니다({e.msg}). JSON 객체 하나만 답하세요."
        raise OutputProblem([problem]) from e


class _Truncated(Exception):
    """_call_with_retry가 잘린 응답을 기록한 뒤 generate에 다시 생성하라고 알리는 신호."""


def _feedback(problems: list[str]) -> str:
    lines = "\n".join(f"- {p}" for p in problems[:20])
    head = "이전 응답에 아래 문제가 있었습니다. 고쳐서 JSON 객체 하나만 다시 답하세요."
    return f"\n\n{head}\n{lines}"


def _short(e: Exception) -> str:
    return f"{type(e).__name__}: {e}"[:300]


def _log(record: CallRecord) -> None:
    logger.info(
        "LLM 호출 task=%s provider=%s model=%s prompt=%s attempt=%d tokens=%s/%s %dms %s%s",
        record.task,
        record.provider,
        record.model,
        record.prompt_version,
        record.attempt,
        record.input_tokens,
        record.output_tokens,
        record.latency_ms,
        record.outcome,
        f" ({record.error})" if record.error else "",
    )


def _quota_message(error: ProviderQuotaError) -> str:
    if error.resets_at is None:
        return QUOTA_MESSAGE
    at = error.resets_at.astimezone(KST).strftime("%Y-%m-%d %H:%M")
    return QUOTA_MESSAGE + QUOTA_RESETS_AT.format(at=at)
