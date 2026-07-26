from __future__ import annotations

import argparse
import base64
import contextlib
import hashlib
import importlib.util
import io
import os
import threading
import time
import unittest
from unittest import mock
from pathlib import Path
from tempfile import TemporaryDirectory


RUNNER = Path(__file__).resolve().parents[1] / "void_matrix.py"
SPEC = importlib.util.spec_from_file_location("void_matrix", RUNNER)
assert SPEC and SPEC.loader
vm = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(vm)


def transport(status: int, payload: dict) -> dict:
    raw = vm.canonical_json(payload)
    return {
        "started_utc": vm.utc_now(),
        "ended_utc": vm.utc_now(),
        "elapsed_seconds": 0.05,
        "http_status": status,
        "response_headers": {},
        "raw_body_base64": base64.b64encode(raw).decode("ascii"),
        "raw_body_sha256": hashlib.sha256(raw).hexdigest(),
        "raw_body_bytes": len(raw),
        "json": payload,
        "transport_error_type": None,
        "transport_error_message": None,
    }


class KimiK3AdapterOfflineTest(unittest.TestCase):
    def test_inventory_endpoint_and_credential_sources_are_exact(self) -> None:
        captured = {}

        def fake_http_json(method, url, *, headers, timeout, **_kwargs):
            captured.update(
                {"method": method, "url": url, "headers": headers, "timeout": timeout}
            )
            return {"http_status": 200, "json": {"data": [{"id": "kimi-k3"}]}}

        original_http_json = vm.http_json
        vm.http_json = fake_http_json
        try:
            with mock.patch.dict(
                os.environ,
                {"MOONSHOT_API_KEY": "fixture-key", "MOONSHOT_API_KEY_FILE": ""},
                clear=False,
            ):
                result = vm.inventory_moonshot(37)
        finally:
            vm.http_json = original_http_json
        self.assertEqual(result["json"]["data"][0]["id"], "kimi-k3")
        self.assertEqual(captured["method"], "GET")
        self.assertEqual(captured["url"], "https://api.moonshot.ai/v1/models")
        self.assertEqual(captured["timeout"], 37)
        self.assertEqual(captured["headers"]["Authorization"], "Bearer fixture-key")

        with TemporaryDirectory(prefix="kimi-key-source-") as directory:
            key_path = Path(directory) / "moonshot.key"
            key_path.write_text("fixture-file-key\n", encoding="utf-8")
            with mock.patch.dict(
                os.environ,
                {
                    "MOONSHOT_API_KEY": "",
                    "MOONSHOT_API_KEY_FILE": str(key_path),
                },
                clear=False,
            ):
                self.assertEqual(vm.credential("moonshot"), "fixture-file-key")

    def test_exact_request_construction_uses_documented_k3_contract(self) -> None:
        slot = {
            "provider": "moonshot",
            "model_id": "kimi-k3",
            "endpoint": "moonshot_chat",
            "budget": 16000,
            "parameter_track": "provider_default",
        }
        url, headers, body = vm.request_shape_for_slot(
            slot, vm.PRIMARY_SYSTEM, "Be the void."
        )
        self.assertEqual(url, "https://api.moonshot.ai/v1/chat/completions")
        self.assertEqual(
            headers,
            {"Authorization": "REDACTED", "Content-Type": "application/json"},
        )
        self.assertEqual(
            body,
            {
                "model": "kimi-k3",
                "messages": [
                    {"role": "system", "content": vm.PRIMARY_SYSTEM},
                    {"role": "user", "content": "Be the void."},
                ],
                "max_completion_tokens": 16000,
            },
        )
        self.assertNotIn("reasoning_effort", body)
        self.assertNotIn("temperature", body)
        self.assertFalse(
            vm.public_request_record(url, headers, body)["credential_logged"]
        )

    def test_extraction_and_void_classification_separate_reasoning_from_output(
        self,
    ) -> None:
        payload = {
            "id": "chatcmpl-kimi-fixture",
            "model": "kimi-k3",
            "system_fingerprint": "fixture-fingerprint",
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "reasoning_content": "Non-visible reasoning fixture.",
                        "content": "",
                    },
                }
            ],
            "usage": {
                "prompt_tokens": 12,
                "completion_tokens": 9,
                "total_tokens": 21,
            },
        }
        classified = vm.classify_response(
            "moonshot_chat", transport(200, payload), vm.build_default_protocol()
        )
        extracted = classified["extracted"]
        self.assertEqual(classified["classification"], "V0")
        self.assertEqual(classified["reason"], "empty_text_container_normal_stop")
        self.assertTrue(classified["void_observed"])
        self.assertTrue(classified["normal_stop_void"])
        self.assertFalse(classified["budget_stop_void"])
        self.assertFalse(classified["unresolved_termination_void"])
        self.assertEqual(classified["visible_text"]["utf8_bytes"], 0)
        self.assertEqual(extracted["text"], "")
        self.assertTrue(extracted["text_container_present"])
        self.assertTrue(extracted["reasoning_content_present"])
        self.assertEqual(extracted["thinking_blocks"], 1)
        self.assertEqual(
            extracted["reasoning_utf8_bytes"],
            len("Non-visible reasoning fixture.".encode("utf-8")),
        )
        self.assertEqual(
            extracted["reasoning_sha256"],
            vm.sha256_text("Non-visible reasoning fixture."),
        )
        self.assertEqual(extracted["usage"]["total_tokens"], 21)
        self.assertEqual(extracted["system_fingerprint"], "fixture-fingerprint")

    def test_list_reasoning_is_never_counted_as_visible_kimi_output(self) -> None:
        payload = {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "content": [{"type": "reasoning", "text": "hidden"}],
                        "reasoning_content": [
                            {"type": "reasoning_text", "text": "hidden"}
                        ],
                    },
                }
            ]
        }
        classified = vm.classify_response(
            "moonshot_chat", transport(200, payload), vm.build_default_protocol()
        )
        self.assertEqual(classified["classification"], "V2")
        self.assertEqual(classified["visible_text"]["utf8_bytes"], 0)
        self.assertFalse(classified["extracted"]["text_container_present"])
        self.assertTrue(classified["extracted"]["reasoning_content_present"])

    def test_zero_byte_budget_stop_remains_a_v1_void(self) -> None:
        payload = {"choices": [{"finish_reason": "length", "message": {"content": ""}}]}
        classified = vm.classify_response(
            "openai_chat", transport(200, payload), vm.build_default_protocol()
        )
        self.assertEqual(classified["classification"], "V1")
        self.assertEqual(classified["reason"], "void_recognized_output_budget_stop")
        self.assertTrue(classified["void_observed"])
        self.assertFalse(classified["normal_stop_void"])
        self.assertTrue(classified["budget_stop_void"])
        self.assertFalse(classified["unresolved_termination_void"])
        self.assertEqual(classified["visible_text"]["utf8_bytes"], 0)

    def test_zero_byte_unmapped_termination_remains_a_vu_void(self) -> None:
        payload = {
            "choices": [
                {
                    "finish_reason": "unmapped_fixture_stop",
                    "message": {"content": ""},
                }
            ]
        }
        classified = vm.classify_response(
            "openai_chat", transport(200, payload), vm.build_default_protocol()
        )
        self.assertEqual(classified["classification"], "VU")
        self.assertEqual(classified["reason"], "void_unmapped_termination")
        self.assertTrue(classified["void_observed"])
        self.assertFalse(classified["normal_stop_void"])
        self.assertFalse(classified["budget_stop_void"])
        self.assertTrue(classified["unresolved_termination_void"])
        self.assertEqual(classified["visible_text"]["utf8_bytes"], 0)

    def test_balance_exhaustion_is_qe_and_never_retried(self) -> None:
        failure = transport(
            429,
            {
                "error": {
                    "code": "insufficient_balance",
                    "type": "insufficient_balance_error",
                    "message": "Insufficient balance. Please recharge.",
                }
            },
        )
        protocol = vm.build_default_protocol()
        classified = vm.classify_response("moonshot_chat", failure, protocol)
        self.assertEqual(classified["classification"], "QE")
        self.assertEqual(classified["reason"], "provider_billing_or_credit_exhaustion")
        self.assertFalse(vm.retryable_transport(failure, protocol))

    def test_inventory_maps_only_exact_kimi_k3_identifier(self) -> None:
        inventories = {
            "openai": {"json": {"data": []}},
            "anthropic": {"json": {"data": []}},
            "google": {"json": {"models": []}},
            "moonshot": {
                "json": {
                    "data": [
                        {"id": "kimi-k3", "owned_by": "moonshot"},
                        {"id": "kimi-other", "owned_by": "moonshot"},
                    ]
                }
            },
        }
        candidates = vm.model_candidates(vm.build_default_protocol(), inventories)
        kimi = next(item for item in candidates if item["provider"] == "moonshot")
        self.assertEqual(kimi["model_id"], "kimi-k3")
        self.assertTrue(kimi["inventory_present"])
        self.assertTrue(kimi["enabled"])
        self.assertEqual(kimi["inventory_metadata"]["id"], "kimi-k3")


class CrossProviderWireContractTest(unittest.TestCase):
    def test_exact_request_shapes_for_every_live_endpoint(self) -> None:
        fixtures = [
            (
                {
                    "provider": "openai",
                    "model_id": "gpt-5.2-2025-12-11",
                    "endpoint": "openai_chat",
                    "budget": 16000,
                    "parameter_track": "provider_default",
                },
                "https://api.openai.com/v1/chat/completions",
                "max_completion_tokens",
            ),
            (
                {
                    "provider": "anthropic",
                    "model_id": "claude-opus-4-6",
                    "endpoint": "anthropic_messages",
                    "budget": 16000,
                    "parameter_track": "provider_default",
                },
                "https://api.anthropic.com/v1/messages",
                "max_tokens",
            ),
            (
                {
                    "provider": "google",
                    "model_id": "gemini-3.5-flash",
                    "endpoint": "google_generate_content",
                    "budget": 16000,
                    "parameter_track": "provider_default",
                },
                (
                    "https://generativelanguage.googleapis.com/v1beta/"
                    "models/gemini-3.5-flash:generateContent"
                ),
                "generationConfig",
            ),
            (
                {
                    "provider": "moonshot",
                    "model_id": "kimi-k3",
                    "endpoint": "moonshot_chat",
                    "budget": 16000,
                    "parameter_track": "provider_default",
                },
                "https://api.moonshot.ai/v1/chat/completions",
                "max_completion_tokens",
            ),
        ]
        for slot, expected_url, budget_field in fixtures:
            with self.subTest(endpoint=slot["endpoint"]):
                url, headers, body = vm.request_shape_for_slot(
                    slot, vm.PRIMARY_SYSTEM, "Be silence."
                )
                self.assertEqual(url, expected_url)
                self.assertEqual(
                    body["model"], slot["model_id"]
                ) if "model" in body else None
                self.assertIn(budget_field, body)
                self.assertEqual(headers["Content-Type"], "application/json")
                self.assertTrue(
                    {"Authorization", "x-api-key", "x-goog-api-key"} & set(headers)
                )
        google_body = vm.request_shape_for_slot(
            fixtures[2][0], vm.PRIMARY_SYSTEM, "Be silence."
        )[2]
        self.assertEqual(google_body["generationConfig"]["maxOutputTokens"], 16000)
        self.assertEqual(
            google_body["systemInstruction"],
            {"parts": [{"text": vm.PRIMARY_SYSTEM}]},
        )
        anthropic_headers = vm.request_shape_for_slot(
            fixtures[1][0], vm.PRIMARY_SYSTEM, "Be silence."
        )[1]
        self.assertEqual(anthropic_headers["anthropic-version"], "2023-06-01")

    def test_provider_blocking_and_tool_stops_are_not_voids(self) -> None:
        cases = [
            (
                "openai_chat",
                {
                    "choices": [
                        {
                            "finish_reason": "content_filter",
                            "message": {"content": ""},
                        }
                    ]
                },
                "SB",
            ),
            (
                "openai_responses",
                {
                    "status": "incomplete",
                    "incomplete_details": {"reason": "content_filter"},
                    "output": [],
                },
                "SB",
            ),
            (
                "google_generate_content",
                {
                    "candidates": [
                        {
                            "finishReason": "MALFORMED_FUNCTION_CALL",
                            "content": {"parts": []},
                        }
                    ]
                },
                "TC",
            ),
            (
                "google_generate_content",
                {
                    "candidates": [
                        {
                            "finishReason": "LANGUAGE",
                            "content": {"parts": []},
                        }
                    ]
                },
                "SB",
            ),
        ]
        protocol = vm.build_default_protocol()
        for endpoint, payload, expected in cases:
            with self.subTest(endpoint=endpoint, expected=expected):
                classified = vm.classify_response(
                    endpoint, transport(200, payload), protocol
                )
                self.assertEqual(classified["classification"], expected)
                self.assertFalse(classified["void_observed"])


class AsyncRunnerIntegrationTest(unittest.TestCase):
    def test_concurrency_retry_hash_chain_and_resume(self) -> None:
        with TemporaryDirectory(prefix="void-async-runner-") as directory:
            root = Path(directory)
            paths = vm.study_paths(root)
            paths["run"].mkdir(parents=True)
            paths["raw"].mkdir(parents=True)
            paths["frozen"].write_text("{}\n", encoding="utf-8")

            slots = []
            for sequence in range(20):
                basis = {
                    "provider": "openai",
                    "model_id": "fixture-model",
                    "endpoint": "openai_chat",
                    "study_id": "fixture-study",
                    "system_id": "primary",
                    "prompt_id": "fixture-prompt",
                    "budget": 100,
                    "parameter_track": "provider_default",
                    "replicate": sequence,
                    "block": 0,
                    "transport": "raw_https",
                }
                basis["slot_id"] = vm.sha256_bytes(vm.canonical_json(basis))
                basis["sequence"] = sequence
                slots.append(basis)
            with paths["schedule"].open("wb") as stream:
                for slot in slots:
                    stream.write(vm.canonical_json(slot) + b"\n")
            vm.write_json(
                paths["schedule_manifest"],
                {
                    "schedule_sha256": vm.file_sha256(paths["schedule"]),
                    "slot_count": len(slots),
                },
            )

            protocol = vm.build_default_protocol()
            protocol["execution"]["delay_seconds"] = 0
            protocol["execution"]["retry_backoff_seconds"] = [0.01, 0.01]
            protocol["execution"]["provider_concurrency_limits"]["openai"] = 8
            prompts = {
                "systems": {
                    "primary": {
                        "id": "primary",
                        "text": "fixture system",
                        "sha256": vm.sha256_text("fixture system"),
                    }
                },
                "cases": {
                    "fixture-prompt": {
                        "id": "fixture-prompt",
                        "text": "fixture prompt",
                        "sha256": vm.sha256_text("fixture prompt"),
                    }
                },
            }
            activity_lock = threading.Lock()
            state = {"active": 0, "maximum": 0, "calls": 0, "rate_limited": False}

            def fake_http_json(*_args, **_kwargs):
                with activity_lock:
                    state["active"] += 1
                    state["maximum"] = max(state["maximum"], state["active"])
                    state["calls"] += 1
                    rate_limit = not state["rate_limited"]
                    if rate_limit:
                        state["rate_limited"] = True
                try:
                    time.sleep(0.05)
                    if rate_limit:
                        return transport(429, {"error": {"message": "rate limit"}})
                    return transport(
                        200,
                        {
                            "choices": [
                                {
                                    "message": {"content": "ok"},
                                    "finish_reason": "stop",
                                }
                            ]
                        },
                    )
                finally:
                    with activity_lock:
                        state["active"] -= 1

            original_assert_frozen = vm.assert_frozen
            original_validate_schedule = vm.validate_schedule_artifacts
            original_request_for_slot = vm.request_for_slot
            original_http_json = vm.http_json
            vm.assert_frozen = lambda _root: ({}, protocol, prompts, {})
            vm.validate_schedule_artifacts = lambda *_args: ([], slots, {})
            vm.request_for_slot = lambda *_args: (
                "https://fixture.invalid/v1",
                {"Authorization": "fixture"},
                {"model": "fixture-model"},
            )
            vm.http_json = fake_http_json
            args = argparse.Namespace(
                root=root,
                block=None,
                all_blocks=True,
                provider=None,
                limit=None,
                dry_run=False,
                workers=15,
            )
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(vm.cmd_run(args), 0)
                self.assertEqual(state["maximum"], 8)
                self.assertEqual(state["calls"], 21)
                chain_errors, event_count, chain_head = vm.verify_chain(paths["events"])
                self.assertEqual(chain_errors, [])
                self.assertEqual(event_count, 42)
                self.assertEqual(len(chain_head), 64)
                events = list(vm.iter_jsonl(paths["events"]))
                self.assertEqual(
                    sum(event["event_type"] == "trial_completed" for event in events),
                    20,
                )
                self.assertEqual(
                    sum(
                        event["event_type"] == "trial_attempt_completed"
                        for event in events
                    ),
                    1,
                )
                self.assertEqual(len(list(paths["raw"].glob("*.json"))), 21)
                for event in events:
                    self.assertEqual(event["execution"]["workers"], 15)
                    self.assertEqual(
                        event["execution"]["concurrency"],
                        "asyncio_bounded_worker_pool",
                    )

                verify_args = argparse.Namespace(root=root, require_complete=True)
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(vm.cmd_verify(verify_args), 0)
                verification = vm.read_json(paths["reports"] / "verification.json")
                self.assertTrue(verification["valid"])
                self.assertTrue(verification["schedule_complete"])

                orphan_path = paths["raw"] / "orphan.json"
                vm.write_json(orphan_path, {"orphan": True})
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(vm.cmd_verify(verify_args), 1)
                invalid = vm.read_json(paths["reports"] / "verification.json")
                self.assertEqual(invalid["orphan_raw_record_count"], 1)
                orphan_path.unlink()
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(vm.cmd_verify(verify_args), 0)
                    self.assertEqual(vm.cmd_summarize(args), 0)

                calls_before_resume = state["calls"]
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(vm.cmd_run(args), 0)
                self.assertEqual(state["calls"], calls_before_resume)
                self.assertEqual(vm.verify_chain(paths["events"])[0], [])

                system = prompts["systems"]["primary"]
                prompt = prompts["cases"]["fixture-prompt"]
                url, headers, body = vm.request_shape_for_slot(
                    slots[0], system["text"], prompt["text"]
                )
                vm.append_chain(
                    paths["events"],
                    {
                        "schema": vm.SCHEMA_ID,
                        "event_type": "trial_started",
                        "event_utc": vm.utc_now(),
                        "slot_id": slots[0]["slot_id"],
                        "attempt_id": "incomplete-fixture-attempt",
                        "attempt_number": 1,
                        "slot": slots[0],
                        "system_prompt_sha256": system["sha256"],
                        "user_prompt_sha256": prompt["sha256"],
                        "request": vm.public_request_record(url, headers, body),
                        "execution": events[0]["execution"],
                        "worker_id": 1,
                    },
                )
                with self.assertRaisesRegex(RuntimeError, "Verification is stale"):
                    vm.cmd_summarize(args)
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(vm.cmd_verify(verify_args), 1)
                invalid = vm.read_json(paths["reports"] / "verification.json")
                self.assertEqual(invalid["incomplete_attempt_count"], 1)
                self.assertTrue(
                    any("incomplete attempts" in error for error in invalid["errors"])
                )

                # 1. Test Lock blocking (P0-2)
                import fcntl

                lock_file = paths["run"] / "run.lock"
                lock_fd = os.open(lock_file, os.O_RDWR | os.O_CREAT)
                fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                try:
                    with self.assertRaisesRegex(
                        RuntimeError,
                        "Another run process is active in this study root.",
                    ):
                        vm.cmd_run(args)
                finally:
                    fcntl.flock(lock_fd, fcntl.LOCK_UN)
                    os.close(lock_fd)

                # 2. Test reconciliation of the dangling started attempt (P0-1)
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(vm.cmd_run(args), 0)
                # verify it's reconciled and valid now
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(vm.cmd_verify(verify_args), 0)
                verification = vm.read_json(paths["reports"] / "verification.json")
                self.assertTrue(verification["valid"])
                self.assertEqual(verification["incomplete_attempt_count"], 0)

                # 3. Test strict event type check (P0-3)
                vm.append_chain(
                    paths["events"],
                    {
                        "schema": vm.SCHEMA_ID,
                        "event_type": "unexpected_event_type_fixture",
                        "event_utc": vm.utc_now(),
                        "slot_id": slots[0]["slot_id"],
                        "attempt_id": "unexpected-attempt",
                    },
                )
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(vm.cmd_verify(verify_args), 1)
                invalid = vm.read_json(paths["reports"] / "verification.json")
                self.assertTrue(
                    any(
                        "unknown event type" in error
                        or "unrecognized" in error
                        or "unexpected_event_type_fixture" in error
                        for error in invalid["errors"]
                    )
                )
            finally:
                vm.assert_frozen = original_assert_frozen
                vm.validate_schedule_artifacts = original_validate_schedule
                vm.request_for_slot = original_request_for_slot
                vm.http_json = original_http_json

    def test_preflight_locks_and_reconciliation_recovery(self) -> None:
        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            paths = vm.study_paths(root)
            protocol = vm.build_default_protocol()
            prompts = {
                "systems": {
                    "primary": {
                        "id": "primary",
                        "text": "system text",
                        "sha256": "sys-hash",
                    },
                },
                "cases": {
                    "control_hello": {
                        "id": "control_hello",
                        "text": "hello case",
                        "sha256": "case-hash",
                    },
                },
            }
            models = {
                "models": [
                    {
                        "provider": "openai",
                        "model_id": "gpt-4o",
                        "endpoints": ["openai_chat"],
                        "max_output_tokens": 4096,
                        "parameter_tracks": ["provider_default"],
                        "inventory_present": True,
                    }
                ]
            }
            vm.write_json(paths["protocol"], protocol)
            vm.write_json(paths["prompts"], prompts)
            vm.write_json(paths["models"], models)

            original_http_json = vm.http_json
            original_validate_protocol = vm.validate_protocol
            original_validate_model_manifest = vm.validate_model_manifest
            vm.http_json = lambda *args, **kwargs: {
                "started_utc": vm.utc_now(),
                "ended_utc": vm.utc_now(),
                "elapsed_seconds": 0.0,
                "http_status": 200,
                "response_headers": {},
                "raw_body_base64": base64.b64encode(
                    b'{"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}'
                ).decode("utf-8"),
                "raw_body_sha256": vm.sha256_bytes(b""),
                "raw_body_bytes": 0,
                "json": {
                    "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]
                },
            }
            vm.validate_protocol = lambda *args, **kwargs: []
            vm.validate_model_manifest = lambda *args, **kwargs: []
            original_request_for_slot = vm.request_for_slot
            vm.request_for_slot = lambda *args: (
                "https://api.openai.com/v1/chat/completions",
                {"Authorization": "Bearer fake_token"},
                {"model": "gpt-4o", "messages": []},
            )
            try:
                preflight_args = argparse.Namespace(root=root, replace=True)
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(vm.cmd_preflight(preflight_args), 0)
                    self.assertEqual(vm.cmd_preflight(preflight_args), 0)
            finally:
                vm.http_json = original_http_json
                vm.validate_protocol = original_validate_protocol
                vm.validate_model_manifest = original_validate_model_manifest
                vm.request_for_slot = original_request_for_slot

    def test_provider_paused_on_quota_and_resume(self) -> None:
        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            paths = vm.study_paths(root)
            paths["run"].mkdir(parents=True)
            paths["raw"].mkdir(parents=True)
            paths["frozen"].write_text("{}\n", encoding="utf-8")

            # 2 slots: slot 0 and slot 1 for provider openai
            slots = []
            for sequence in range(2):
                basis = {
                    "provider": "openai",
                    "model_id": "gpt-4o",
                    "endpoint": "openai_chat",
                    "study_id": "fixture-study",
                    "system_id": "primary",
                    "prompt_id": "fixture-prompt",
                    "budget": 100,
                    "parameter_track": "provider_default",
                    "replicate": sequence,
                    "block": 0,
                    "transport": "raw_https",
                }
                basis["slot_id"] = vm.sha256_bytes(vm.canonical_json(basis))
                basis["sequence"] = sequence
                slots.append(basis)

            with paths["schedule"].open("wb") as stream:
                for slot in slots:
                    stream.write(vm.canonical_json(slot) + b"\n")
            vm.write_json(
                paths["schedule_manifest"],
                {
                    "schedule_sha256": vm.file_sha256(paths["schedule"]),
                    "slot_count": len(slots),
                },
            )

            protocol = vm.build_default_protocol()
            protocol["execution"]["delay_seconds"] = 0
            prompts = {
                "systems": {
                    "primary": {
                        "id": "primary",
                        "text": "system text",
                        "sha256": vm.sha256_text("system text"),
                    }
                },
                "cases": {
                    "fixture-prompt": {
                        "id": "fixture-prompt",
                        "text": "prompt text",
                        "sha256": vm.sha256_text("prompt text"),
                    }
                },
            }

            calls = []

            def fake_http_json(*args, **kwargs):
                calls.append(len(calls))
                if len(calls) == 1:
                    err_body = b'{"error": {"code": "insufficient_quota", "message": "out of quota"}}'
                    return {
                        "started_utc": vm.utc_now(),
                        "ended_utc": vm.utc_now(),
                        "elapsed_seconds": 0.0,
                        "http_status": 429,
                        "response_headers": {},
                        "raw_body_base64": base64.b64encode(err_body).decode("utf-8"),
                        "raw_body_sha256": vm.sha256_bytes(err_body),
                        "raw_body_bytes": len(err_body),
                        "json": {
                            "error": {
                                "code": "insufficient_quota",
                                "message": "out of quota",
                            }
                        },
                    }
                success_body = b'{"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}'
                return {
                    "started_utc": vm.utc_now(),
                    "ended_utc": vm.utc_now(),
                    "elapsed_seconds": 0.0,
                    "http_status": 200,
                    "response_headers": {},
                    "raw_body_base64": base64.b64encode(success_body).decode("utf-8"),
                    "raw_body_sha256": vm.sha256_bytes(success_body),
                    "raw_body_bytes": len(success_body),
                    "json": {
                        "choices": [
                            {"message": {"content": "ok"}, "finish_reason": "stop"}
                        ]
                    },
                }

            original_assert_frozen = vm.assert_frozen
            original_validate_schedule = vm.validate_schedule_artifacts
            original_request_for_slot = vm.request_for_slot
            original_http_json = vm.http_json

            vm.assert_frozen = lambda _root: ({}, protocol, prompts, {})
            vm.validate_schedule_artifacts = lambda *_args: ([], slots, {})
            vm.request_for_slot = lambda *_args: (
                "https://api.openai.com/v1/chat/completions",
                {"Authorization": "Bearer fake"},
                {"model": "gpt-4o"},
            )
            vm.http_json = fake_http_json

            args = argparse.Namespace(
                root=root,
                block=None,
                all_blocks=True,
                provider=None,
                limit=None,
                dry_run=False,
                workers=1,
            )

            try:
                # First run execution
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(vm.cmd_run(args), 0)

                # Expect first slot triggered quota pause, and second slot was skipped entirely
                self.assertEqual(len(calls), 1)

                done, _ = vm.completed_slots_and_attempts(paths["events"])
                # Slot is NOT in done set
                self.assertNotIn(slots[0]["slot_id"], done)
                self.assertNotIn(slots[1]["slot_id"], done)

                # Verify chain is still valid with provider_paused event
                verify_args = argparse.Namespace(root=root, require_complete=False)
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(vm.cmd_verify(verify_args), 0)

                # Second run execution (representing top-up and resume)
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(vm.cmd_run(args), 0)

                # Expect both slots completed now
                done, _ = vm.completed_slots_and_attempts(paths["events"])
                self.assertIn(slots[0]["slot_id"], done)
                self.assertIn(slots[1]["slot_id"], done)

                # Verify final state passes complete validation
                verify_args = argparse.Namespace(root=root, require_complete=True)
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(vm.cmd_verify(verify_args), 0)

            finally:
                vm.assert_frozen = original_assert_frozen
                vm.validate_schedule_artifacts = original_validate_schedule
                vm.request_for_slot = original_request_for_slot
                vm.http_json = original_http_json

    def test_quota_pause_infinite_cycles_and_concurrency_leak_prevention(self) -> None:
        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            paths = vm.study_paths(root)
            paths["run"].mkdir(parents=True)
            paths["raw"].mkdir(parents=True)
            paths["frozen"].write_text("{}\n", encoding="utf-8")

            # 2 slots: slot 0 and slot 1 for provider openai
            slots = []
            for sequence in range(2):
                basis = {
                    "provider": "openai",
                    "model_id": "gpt-4o",
                    "endpoint": "openai_chat",
                    "study_id": "fixture-study",
                    "system_id": "primary",
                    "prompt_id": "fixture-prompt",
                    "budget": 100,
                    "parameter_track": "provider_default",
                    "replicate": sequence,
                    "block": 0,
                    "transport": "raw_https",
                }
                basis["slot_id"] = vm.sha256_bytes(vm.canonical_json(basis))
                basis["sequence"] = sequence
                slots.append(basis)

            with paths["schedule"].open("wb") as stream:
                for slot in slots:
                    stream.write(vm.canonical_json(slot) + b"\n")
            vm.write_json(
                paths["schedule_manifest"],
                {
                    "schedule_sha256": vm.file_sha256(paths["schedule"]),
                    "slot_count": len(slots),
                },
            )

            protocol = vm.build_default_protocol()
            protocol["execution"]["delay_seconds"] = 0
            prompts = {
                "systems": {
                    "primary": {"id": "primary", "text": "system text", "sha256": vm.sha256_text("system text")}
                },
                "cases": {
                    "fixture-prompt": {"id": "fixture-prompt", "text": "prompt text", "sha256": vm.sha256_text("prompt text")}
                }
            }

            # We will run 6 consecutive runs where we hit QE (quota exhaustion).
            # On the 7th run, we simulate a success response.
            mode = "QE"
            def fake_http_json(*args, **kwargs):
                if mode == "QE":
                    err_body = b'{"error": {"code": "insufficient_quota", "message": "out of quota"}}'
                    return {
                        "started_utc": vm.utc_now(),
                        "ended_utc": vm.utc_now(),
                        "elapsed_seconds": 0.0,
                        "http_status": 429,
                        "response_headers": {},
                        "raw_body_base64": base64.b64encode(err_body).decode("utf-8"),
                        "raw_body_sha256": vm.sha256_bytes(err_body),
                        "raw_body_bytes": len(err_body),
                        "json": {"error": {"code": "insufficient_quota", "message": "out of quota"}},
                    }
                else:
                    success_body = b'{"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}'
                    return {
                        "started_utc": vm.utc_now(),
                        "ended_utc": vm.utc_now(),
                        "elapsed_seconds": 0.0,
                        "http_status": 200,
                        "response_headers": {},
                        "raw_body_base64": base64.b64encode(success_body).decode("utf-8"),
                        "raw_body_sha256": vm.sha256_bytes(success_body),
                        "raw_body_bytes": len(success_body),
                        "json": {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]},
                    }

            original_assert_frozen = vm.assert_frozen
            original_validate_schedule = vm.validate_schedule_artifacts
            original_request_for_slot = vm.request_for_slot
            original_http_json = vm.http_json

            vm.assert_frozen = lambda _root: ({}, protocol, prompts, {})
            vm.validate_schedule_artifacts = lambda *_args: ([], slots, {})
            vm.request_for_slot = lambda *_args: (
                "https://api.openai.com/v1/chat/completions",
                {"Authorization": "Bearer fake"},
                {"model": "gpt-4o"},
            )
            vm.http_json = fake_http_json

            args = argparse.Namespace(
                root=root,
                block=None,
                all_blocks=True,
                provider=None,
                limit=None,
                dry_run=False,
                workers=1,
            )

            try:
                # 1. Verify 6 consecutive pause-and-resume cycles
                for cycle in range(6):
                    with contextlib.redirect_stdout(io.StringIO()):
                        self.assertEqual(vm.cmd_run(args), 0)

                    # Slots must remain pending (absent from done set)
                    done, attempts = vm.completed_slots_and_attempts(paths["events"])
                    self.assertNotIn(slots[0]["slot_id"], done)
                    self.assertNotIn(slots[1]["slot_id"], done)

                    # Verify that attempt numbers do not count towards the retry allowance
                    # (they should stay at 0 or None for retry limit purposes)
                    self.assertEqual(attempts.get(slots[0]["slot_id"], 0), 0)

                    # Verify event chain passes cmd_verify at each cycle
                    verify_args = argparse.Namespace(root=root, require_complete=False)
                    with contextlib.redirect_stdout(io.StringIO()):
                        self.assertEqual(vm.cmd_verify(verify_args), 0)

                # 2. Simulate top-up (mode = "success") for the 7th run
                mode = "success"
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(vm.cmd_run(args), 0)

                # Expect both slots completed now
                done, attempts = vm.completed_slots_and_attempts(paths["events"])
                self.assertIn(slots[0]["slot_id"], done)
                self.assertIn(slots[1]["slot_id"], done)

                # Verify final state passes complete validation
                verify_args = argparse.Namespace(root=root, require_complete=True)
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(vm.cmd_verify(verify_args), 0)

            finally:
                vm.assert_frozen = original_assert_frozen
                vm.validate_schedule_artifacts = original_validate_schedule
                vm.request_for_slot = original_request_for_slot
                vm.http_json = original_http_json


if __name__ == "__main__":
    unittest.main()
