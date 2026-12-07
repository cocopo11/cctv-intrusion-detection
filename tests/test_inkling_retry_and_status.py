"""Unit and API tests for Inkling output stabilization, bounded retry, and status alignment."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
for _p in (str(REPO_ROOT), str(TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from inkling_frames_describe import (  # noqa: E402
    MAX_PROMPT_DETECTIONS,
    build_detection_input_block,
    build_frame_prompt,
    clamp_max_new_tokens,
    execute_frame_with_retry,
    parse_description_response,
    run_parser_unit_tests,
    summarize_description_frames,
)
from pipeline_schema import SCHEMA_VERSION, validate_descriptions  # noqa: E402
from web.job_store import JobStore  # noqa: E402
from web.review_server import HEAVY_MODULES, create_app  # noqa: E402

# Exact truncated output captured from v2 kf_04 (finish_reason="length", 512 tokens)
STAGE20_V2_KF04_TRUNCATED_RAW = (
    '{"observation":"차량 내부에서 바라본 흐린 날의 직선 도로 전방 시야. 앞 차선에는 검은색 차량이 중앙 차선에 정지/저속 주행 중이고, '
    '그 뒤쪽 중앙에는 밝은 색 차량이 보이며, 오른쪽 차선 전방에는 어두운 차량이 주행 중이다. 도로 좌우에는 나무와 가로수가 줄지어 있고, '
    '오른쪽에는 주택가 건물과 잔디 구역이 보인다. 좌측 도로변에는 흰색 차량이 주차/정차해 있고, 왼쪽 멀리 도로변에도 차량이 보인다. '
    '대시보드와 앞유리 하단이 프레임 하단에 보이며 시야는 약간 흐릿하다.",'
    '"review_notes":"YOLO 6건은 대체로 전방 차량과 좌측 도로변 차량 위치와 대응된다. #1(검은 차량), #2(오른쪽 어두운 차량), '
    '#3(중앙 밝은 차량)은 신뢰도 높고 위치가 타당하나, #3은 전방 중앙 차량과 겹쳐 보일 수 있어 차선 구분 확인 필요. '
    '#4는 좌측 도로변 흰색 차량으로 보이나 좌표가 도로 가장자리/나무 아래에 가깝게 잡혀 있어 오탐 가능성 검토. '
    '#5, #6은 좌측 도로변 차량으로 보이나 작고 흐릿해 신뢰도가 낮고 추적 ID 안정성 확인 필요. '
    '전반적으로 누락은 크지 않으나 좌측 도로변 차량 3건은 서로 가까운 영역에 걸쳐 중복 탐지 가능성이 있으므로 검수 권'
)

VALID_JSON_RAW = (
    '{"observation":"흐린 날의 2차로 전방 도로에 중앙 검은 차량과 우측 어두운 차량이 주행 중이며 좌측 도로변에 정차 차량이 보인다.",'
    '"review_notes":"전방 주행 차량군(#1~#3)과 좌측 도로변 차량군(#4~#6)은 위치와 대체로 대응한다. '
    '#4~#6은 소형·저신뢰 영역이므로 중복·오탐 여부를 확인해야 한다."}<|end_message|>'
)


def _sample_video() -> dict[str, Any]:
    return {
        "path": "samples/driving_01.mp4",
        "abs_path": str((REPO_ROOT / "samples" / "driving_01.mp4").resolve()),
        "width": 1164,
        "height": 874,
        "fps": 20.0,
        "frame_count": 600,
        "duration_s": 30.0,
    }


def _sample_keyframe(idx: int = 4, frame_index: int = 540, n_dets: int = 6) -> dict[str, Any]:
    dets = [
        {
            "class_id": 2,
            "class_name": "car",
            "confidence": round(max(0.4, 0.95 - i * 0.01), 4),
            "bbox_xyxy": [100.0 + i * 5.0, 370.0, 150.0 + i * 5.0, 410.0],
            "track_id": 100 + i,
        }
        for i in range(n_dets)
    ]
    return {
        "index": idx,
        "frame_index": frame_index,
        "time_s": round(frame_index / 20.0, 3),
        "raw_image": f"keyframes/raw/kf_{idx:02d}_f{frame_index:06d}.jpg",
        "review_image": f"keyframes/review/kf_{idx:02d}_f{frame_index:06d}.jpg",
        "detection_count": len(dets),
        "detections": dets,
    }


class TestInklingParsingAndPrompt(unittest.TestCase):
    """Test strict JSON/truncation parsing, token clamp, and detection-list accounting."""

    def test_no_heavy_modules_imported(self) -> None:
        self.assertEqual(set(HEAVY_MODULES) & set(sys.modules), set())

    def test_builtin_parser_unit_cases(self) -> None:
        results = run_parser_unit_tests()
        self.assertGreaterEqual(len(results), 6)
        self.assertTrue(all(r["passed"] for r in results))

    def test_stage20_v2_kf04_truncated_json_never_repaired(self) -> None:
        obs, rev, status, err = parse_description_response(
            STAGE20_V2_KF04_TRUNCATED_RAW, truncated=True
        )
        self.assertEqual(status, "failed")
        self.assertIsNone(obs)
        self.assertIsNone(rev)
        self.assertIn("truncated", (err or "").lower())

        # Even if truncated flag were omitted, unclosed JSON must still fail (no '}' patching)
        obs2, rev2, status2, _ = parse_description_response(
            STAGE20_V2_KF04_TRUNCATED_RAW, truncated=False
        )
        self.assertEqual(status2, "failed")
        self.assertIsNone(obs2)
        self.assertIsNone(rev2)

    def test_valid_json_parses_cleanly(self) -> None:
        obs, rev, status, err = parse_description_response(VALID_JSON_RAW, truncated=False)
        self.assertEqual(status, "ok")
        self.assertIsNone(err)
        self.assertTrue(obs and rev)

    def test_detection_input_accounting_no_silent_omission(self) -> None:
        video = _sample_video()

        # Under cap (17 detections): all passed, 0 omitted
        kf17 = _sample_keyframe(idx=1, frame_index=180, n_dets=17)
        _, meta17 = build_detection_input_block(video, kf17)
        self.assertEqual(meta17["total_count"], 17)
        self.assertEqual(meta17["passed_count"], 17)
        self.assertEqual(meta17["omitted_count"], 0)
        self.assertFalse(meta17["truncated_for_budget"])
        self.assertEqual(meta17["selection_rule"], "all_detections_confidence_desc")

        # Over cap (35 detections): 30 passed, 5 omitted, explicit anti-false-miss prompt notice
        kf35 = _sample_keyframe(idx=2, frame_index=300, n_dets=35)
        block35, meta35 = build_detection_input_block(video, kf35)
        self.assertEqual(meta35["total_count"], 35)
        self.assertEqual(meta35["passed_count"], MAX_PROMPT_DETECTIONS)
        self.assertEqual(meta35["omitted_count"], 5)
        self.assertTrue(meta35["truncated_for_budget"])
        self.assertEqual(meta35["selection_rule"], f"top_{MAX_PROMPT_DETECTIONS}_by_confidence_desc")
        self.assertIn("전달되지 않은 5건을 탐지 누락(미탐지)으로 판단하지 마세요", block35)

        prompt35 = build_frame_prompt(video, kf35)
        self.assertIn("전달 30건 / 생략 5건", prompt35)
        self.assertIn("이미 탐지됨", prompt35)

    def test_token_budget_clamp_fits_max_model_len(self) -> None:
        self.assertEqual(clamp_max_new_tokens(768, 4096, 17), 768)
        self.assertEqual(clamp_max_new_tokens(896, 4096, 30), 896)
        self.assertLessEqual(clamp_max_new_tokens(2000, 3000, 30), 3000 - (1150 + 52 * 30 + 128))


class TestInklingBoundedRetryEngine(unittest.TestCase):
    """Test 1-retry cap, recovery audit trail, final failure preservation, and summary counts."""

    def test_first_attempt_ok_calls_model_once(self) -> None:
        kf = _sample_keyframe()
        video = _sample_video()
        _, det_meta = build_detection_input_block(video, kf)
        prompt = build_frame_prompt(video, kf)
        calls: list[tuple[int, float]] = []

        def _gen(prompt_text: str, max_tok: int, temp: float) -> dict[str, Any]:
            calls.append((max_tok, temp))
            return {
                "raw_output": VALID_JSON_RAW,
                "finish_reason": "stop",
                "prompt_tokens": 1240,
                "generated_tokens": 220,
                "inference_s": 1.85,
            }

        rec = execute_frame_with_retry(
            keyframe=kf,
            base_prompt=prompt,
            detection_input=det_meta,
            generate_fn=_gen,
            initial_max_tokens=768,
            retry_max_tokens=896,
            temperature=0.2,
            retry_temperature=0.1,
            reasoning_effort="none",
            allow_retry=True,
        )
        self.assertEqual(len(calls), 1)
        self.assertEqual(rec["resolution"], "first_attempt_ok")
        self.assertEqual(rec["attempt_count"], 1)
        self.assertFalse(rec["retry_used"])
        self.assertIsNone(rec["initial_failure_reason"])
        self.assertEqual(rec["parse_status"], "ok")
        self.assertFalse(rec["truncated"])
        self.assertEqual(len(rec["attempts"]), 1)

    def test_retry_recovered_preserves_initial_failure_history(self) -> None:
        kf = _sample_keyframe()
        video = _sample_video()
        _, det_meta = build_detection_input_block(video, kf)
        prompt = build_frame_prompt(video, kf)
        calls: list[dict[str, Any]] = []

        def _gen(prompt_text: str, max_tok: int, temp: float) -> dict[str, Any]:
            calls.append({"max_tok": max_tok, "temp": temp, "has_retry_hint": "재시도 지시" in prompt_text})
            if len(calls) == 1:
                return {
                    "raw_output": STAGE20_V2_KF04_TRUNCATED_RAW,
                    "finish_reason": "length",
                    "prompt_tokens": 1271,
                    "generated_tokens": 512,
                    "inference_s": 5.2,
                }
            return {
                "raw_output": VALID_JSON_RAW,
                "finish_reason": "stop",
                "prompt_tokens": 1355,
                "generated_tokens": 210,
                "inference_s": 2.1,
            }

        rec = execute_frame_with_retry(
            keyframe=kf,
            base_prompt=prompt,
            detection_input=det_meta,
            generate_fn=_gen,
            initial_max_tokens=768,
            retry_max_tokens=896,
            temperature=0.2,
            retry_temperature=0.1,
            reasoning_effort="none",
            allow_retry=True,
        )
        self.assertEqual(len(calls), 2)
        self.assertFalse(calls[0]["has_retry_hint"])
        self.assertTrue(calls[1]["has_retry_hint"])
        self.assertEqual(calls[1]["max_tok"], 896)
        self.assertEqual(calls[1]["temp"], 0.1)

        self.assertEqual(rec["resolution"], "retry_recovered")
        self.assertEqual(rec["attempt_count"], 2)
        self.assertTrue(rec["retry_used"])
        self.assertEqual(rec["parse_status"], "ok")
        self.assertFalse(rec["truncated"])
        self.assertIsNotNone(rec["observation"])
        self.assertIsNotNone(rec["review_notes"])
        self.assertIsNotNone(rec["initial_failure_reason"])
        self.assertIn("length", rec["initial_failure_reason"])
        self.assertEqual(rec["total_prompt_tokens"], 1271 + 1355)
        self.assertEqual(rec["total_generated_tokens"], 512 + 210)
        self.assertEqual(len(rec["attempts"]), 2)
        self.assertFalse(rec["attempts"][0]["accepted"])
        self.assertTrue(rec["attempts"][0]["truncated"])
        self.assertEqual(rec["attempts"][0]["raw_output"], STAGE20_V2_KF04_TRUNCATED_RAW)
        self.assertTrue(rec["attempts"][1]["accepted"])

    def test_failed_after_retry_enforces_hard_cap_and_keeps_failure(self) -> None:
        kf = _sample_keyframe()
        video = _sample_video()
        _, det_meta = build_detection_input_block(video, kf)
        prompt = build_frame_prompt(video, kf)
        call_count = 0

        def _always_truncate(_prompt_text: str, max_tok: int, _temp: float) -> dict[str, Any]:
            nonlocal call_count
            call_count += 1
            return {
                "raw_output": STAGE20_V2_KF04_TRUNCATED_RAW,
                "finish_reason": "length",
                "prompt_tokens": 1271,
                "generated_tokens": max_tok,
                "inference_s": 3.0,
            }

        rec = execute_frame_with_retry(
            keyframe=kf,
            base_prompt=prompt,
            detection_input=det_meta,
            generate_fn=_always_truncate,
            initial_max_tokens=768,
            retry_max_tokens=896,
            temperature=0.2,
            retry_temperature=0.1,
            reasoning_effort="none",
            allow_retry=True,
        )
        # Hard cap: 1 initial + 1 retry = 2 calls max
        self.assertEqual(call_count, 2)
        self.assertEqual(rec["resolution"], "failed_after_retry")
        self.assertEqual(rec["attempt_count"], 2)
        self.assertTrue(rec["retry_used"])
        self.assertEqual(rec["parse_status"], "failed")
        self.assertTrue(rec["truncated"])
        self.assertIsNone(rec["observation"])
        self.assertIsNone(rec["review_notes"])

        # When allow_retry=False (run retry cap reached), calls once -> failed_no_retry
        call_count = 0
        rec_no_retry = execute_frame_with_retry(
            keyframe=kf,
            base_prompt=prompt,
            detection_input=det_meta,
            generate_fn=_always_truncate,
            initial_max_tokens=768,
            retry_max_tokens=896,
            temperature=0.2,
            retry_temperature=0.1,
            reasoning_effort="none",
            allow_retry=False,
        )
        self.assertEqual(call_count, 1)
        self.assertEqual(rec_no_retry["resolution"], "failed_no_retry")
        self.assertEqual(rec_no_retry["attempt_count"], 1)


class TestStatusAlignmentAndReviewOnFailedFrame(unittest.TestCase):
    """Verify API, JobStore, schema validation, and human review saving on partial/failed Inkling runs."""

    def test_partial_run_api_job_store_and_review_save(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            runs_root = tmp_path / "runs" / "drive_review"
            reviews_root = tmp_path / "runs" / "user_reviews"
            uploads_root = tmp_path / "runs" / "uploads"
            jobs_db = tmp_path / "runs" / "jobs" / "jobs.sqlite3"

            run_id = "20261205_200000_partial_test"
            run_dir = runs_root / run_id
            (run_dir / "inkling").mkdir(parents=True, exist_ok=True)
            (run_dir / "logs").mkdir(parents=True, exist_ok=True)

            video = _sample_video()
            kfs = [
                _sample_keyframe(idx=0, frame_index=60, n_dets=3),
                _sample_keyframe(idx=1, frame_index=180, n_dets=4),
                _sample_keyframe(idx=2, frame_index=300, n_dets=6),
            ]
            (run_dir / "keyframes.json").write_text(
                json.dumps(
                    {
                        "schema_version": SCHEMA_VERSION,
                        "video": video,
                        "selection": {"method": "uniform", "max_keyframes": 3, "target_times_s": [3.0, 9.0, 15.0]},
                        "keyframes": kfs,
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            # Build 3 frames: first_attempt_ok, retry_recovered, failed_after_retry
            f0 = execute_frame_with_retry(
                keyframe=kfs[0],
                base_prompt=build_frame_prompt(video, kfs[0]),
                detection_input=build_detection_input_block(video, kfs[0])[1],
                generate_fn=lambda _p, _m, _t: {
                    "raw_output": VALID_JSON_RAW,
                    "finish_reason": "stop",
                    "prompt_tokens": 1150,
                    "generated_tokens": 200,
                    "inference_s": 1.5,
                },
                initial_max_tokens=768,
                retry_max_tokens=896,
                temperature=0.2,
                retry_temperature=0.1,
                reasoning_effort="none",
                allow_retry=True,
            )
            f1_calls = 0

            def _gen_f1(_p: str, _m: int, _t: float) -> dict[str, Any]:
                nonlocal f1_calls
                f1_calls += 1
                if f1_calls == 1:
                    return {
                        "raw_output": STAGE20_V2_KF04_TRUNCATED_RAW,
                        "finish_reason": "length",
                        "prompt_tokens": 1271,
                        "generated_tokens": 512,
                        "inference_s": 4.0,
                    }
                return {
                    "raw_output": VALID_JSON_RAW,
                    "finish_reason": "stop",
                    "prompt_tokens": 1340,
                    "generated_tokens": 210,
                    "inference_s": 1.8,
                }

            f1 = execute_frame_with_retry(
                keyframe=kfs[1],
                base_prompt=build_frame_prompt(video, kfs[1]),
                detection_input=build_detection_input_block(video, kfs[1])[1],
                generate_fn=_gen_f1,
                initial_max_tokens=768,
                retry_max_tokens=896,
                temperature=0.2,
                retry_temperature=0.1,
                reasoning_effort="none",
                allow_retry=True,
            )
            f2 = execute_frame_with_retry(
                keyframe=kfs[2],
                base_prompt=build_frame_prompt(video, kfs[2]),
                detection_input=build_detection_input_block(video, kfs[2])[1],
                generate_fn=lambda _p, m, _t: {
                    "raw_output": STAGE20_V2_KF04_TRUNCATED_RAW,
                    "finish_reason": "length",
                    "prompt_tokens": 1271,
                    "generated_tokens": m,
                    "inference_s": 4.2,
                },
                initial_max_tokens=768,
                retry_max_tokens=896,
                temperature=0.2,
                retry_temperature=0.1,
                reasoning_effort="none",
                allow_retry=True,
            )
            frames = [f0, f1, f2]
            desc_doc = {
                "schema_version": SCHEMA_VERSION,
                "model": {
                    "model_id": "thinkingmachines/Inkling-2-Mini",
                    "engine": "vllm",
                    "engine_version": "test",
                    "max_model_len": 4096,
                    "gpu_memory_utilization": 0.86,
                    "max_new_tokens": 768,
                    "reasoning_effort": "none",
                    "temperature": 0.2,
                },
                "retry_policy": {
                    "max_retries_per_frame": 1,
                    "max_attempts_per_frame": 2,
                    "max_retries_per_run": 3,
                    "initial_max_new_tokens": 768,
                    "retry_max_new_tokens": 896,
                    "retry_temperature": 0.1,
                    "max_generated_tokens_per_run": 3 * 768 + 3 * 896,
                },
                "summary": summarize_description_frames(frames),
                "model_load_count": 1,
                "model_load_s": 30.0,
                "total_inference_s": 15.7,
                "gpu": {
                    "torch_max_allocated_mib": 20000.0,
                    "nvidia_smi_baseline_mib": 2800,
                    "nvidia_smi_peak_mib": 30300,
                },
                "frames": frames,
            }
            self.assertEqual(validate_descriptions(desc_doc), [])
            (run_dir / "inkling" / "descriptions.json").write_text(
                json.dumps(desc_doc, ensure_ascii=False), encoding="utf-8"
            )
            for fr in frames:
                (run_dir / "inkling" / f"kf_{fr['index']:02d}.json").write_text(
                    json.dumps({"schema_version": SCHEMA_VERSION, **fr}, ensure_ascii=False),
                    encoding="utf-8",
                )

            summary_doc = {
                "schema_version": SCHEMA_VERSION,
                "run_id": run_id,
                "run_dir": str(run_dir),
                "started_at": "2026-12-05T11:00:00+00:00",
                "finished_at": "2026-12-05T11:01:00+00:00",
                "status": "partial",
                "input": {"video": video},
                "config": {"dry_run": False, "model_id": "yolo11n_drive_v2_exp"},
                "steps": {
                    "video_check": {"status": "ok", "duration_s": 0.3},
                    "yolo": {"status": "ok", "duration_s": 12.0},
                    "gpu_release_after_yolo": {"status": "ok", "duration_s": 0.1},
                    "inkling": {
                        "status": "partial",
                        "duration_s": 45.0,
                        "returncode": 2,
                        "first_attempt_ok": 1,
                        "retry_recovered": 1,
                        "final_failed": 1,
                        "error": "Inkling 설명 일부 실패 (성공 2/3, 재시도 복구 1, 최종 실패 1/3)",
                    },
                    "gpu_release_after_inkling": {"status": "ok", "duration_s": 0.1},
                },
                "outputs": {
                    "run_config": "run_config.json",
                    "detections": None,
                    "keyframes": "keyframes.json",
                    "inkling_descriptions": "inkling/descriptions.json",
                    "logs": [],
                },
                "timing": {
                    "total_s": 60.0,
                    "yolo_model_load_s": 0.1,
                    "yolo_inference_s": 9.0,
                    "yolo_step_s": 12.0,
                    "inkling_model_load_s": 30.0,
                    "inkling_inference_s": 15.7,
                    "inkling_step_s": 45.0,
                },
                "gpu": {
                    "baseline_mib": 2800,
                    "yolo_peak_mib": 3500,
                    "inkling_peak_mib": 30300,
                    "after_yolo_mib": 2800,
                    "after_inkling_mib": 2800,
                },
            }
            (run_dir / "summary.json").write_text(json.dumps(summary_doc, ensure_ascii=False), encoding="utf-8")

            app = create_app(
                runs_root=runs_root,
                project_root=REPO_ROOT,
                reviews_root=reviews_root,
                uploads_root=uploads_root,
                jobs_db=jobs_db,
            )
            client = app.test_client()

            # 1) Run list & detail expose degraded Inkling stats cleanly
            runs = client.get("/api/runs").get_json()["data"]
            self.assertEqual(len(runs), 1)
            self.assertEqual(runs[0]["status"], "partial")
            self.assertEqual(runs[0]["inkling_health"]["first_attempt_ok_count"], 1)
            self.assertEqual(runs[0]["inkling_health"]["retry_recovered_count"], 1)
            self.assertEqual(runs[0]["inkling_health"]["final_failed_count"], 1)
            self.assertTrue(runs[0]["inkling_health"]["has_degraded"])

            detail = client.get(f"/api/runs/{run_id}").get_json()["data"]
            ink_meta = detail["model_meta"]["inkling"]
            self.assertEqual(ink_meta["first_attempt_ok_count"], 1)
            self.assertEqual(ink_meta["retry_recovered_count"], 1)
            self.assertEqual(ink_meta["final_failed_count"], 1)
            self.assertTrue(ink_meta["has_degraded_inkling"])

            # 2) Keyframes API exposes per-frame resolution, attempts, and initial failure history
            kf_api = client.get(f"/api/runs/{run_id}/keyframes").get_json()["data"]
            self.assertEqual(kf_api[0]["inkling"]["resolution"], "first_attempt_ok")
            self.assertEqual(kf_api[1]["inkling"]["resolution"], "retry_recovered")
            self.assertIn("length", kf_api[1]["inkling"]["initial_failure_reason"])
            self.assertEqual(len(kf_api[1]["inkling"]["attempts"]), 2)
            self.assertEqual(kf_api[2]["inkling"]["resolution"], "failed_after_retry")
            self.assertIsNone(kf_api[2]["inkling"]["observation"])

            # 3) Human review saving STILL works on the failed kf_02 (frame_index=300)
            put_res = client.put(
                f"/api/runs/{run_id}/reviews/300",
                json={"status": "needs_fix", "memo": "AI 설명 실패했으나 YOLO 결과 직접 확인함"},
            )
            self.assertEqual(put_res.status_code, 200)
            saved_item = put_res.get_json()["data"]["item"]
            self.assertEqual(saved_item["status"], "needs_fix")
            self.assertEqual(saved_item["memo"], "AI 설명 실패했으나 YOLO 결과 직접 확인함")

            # 4) JobStore observed_stage reports partial Inkling counts accurately
            store = JobStore(jobs_db=jobs_db, runs_root=runs_root, project_root=REPO_ROOT)
            obs = store._build_observed_stage(run_id, "partial")
            self.assertEqual(obs["steps"]["inkling"], "partial")
            self.assertEqual(obs["inkling_ok_frames"], 2)
            self.assertEqual(obs["inkling_retry_recovered_frames"], 1)
            self.assertEqual(obs["inkling_failed_frames"], 1)
            self.assertIn("부분 완료", obs["summary_text"])


if __name__ == "__main__":
    unittest.main()
