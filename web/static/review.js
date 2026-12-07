(function () {
  "use strict";

  const IS_MOCK = new URLSearchParams(window.location.search).get("mock") === "1";
  const STEP_ORDER = [
    "video_check",
    "yolo",
    "gpu_release_after_yolo",
    "inkling",
    "gpu_release_after_inkling",
  ];
  const STEP_LABELS = {
    video_check: "1. 영상 검증",
    yolo: "2. YOLO 탐지·추적",
    gpu_release_after_yolo: "3. YOLO 후 GPU 해제",
    inkling: "4. Inkling 설명 생성",
    gpu_release_after_inkling: "5. Inkling 후 GPU 해제",
  };
  const REVIEW_STATUS_LABELS = {
    unreviewed: "미검수",
    reviewed: "검수 완료",
    needs_fix: "수정 필요",
    on_hold: "보류",
  };
  const REVIEW_STATUS_BADGE_CLASSES = {
    unreviewed: "badge-slate",
    reviewed: "badge-success",
    needs_fix: "badge-amber",
    on_hold: "badge-blue",
  };

  const state = {
    runs: [],
    activeRunId: null,
    runDetail: null,
    keyframes: [],
    tracksMap: new Map(),
    reviewsData: null,
    reviewsByFrame: new Map(),
    draftStatus: "unreviewed",
    draftMemo: "",
    isSavingReview: false,
    reviewSaveState: "idle",
    reviewSaveMessage: "저장 대기",
    uploadLimits: {
      max_upload_mb: 200,
      max_video_duration_s: 180,
      allowed_extensions: [".mp4"],
    },
    jobs: [],
    models: [],
    defaultModelId: "yolo11n_coco_default",
    selectedModelId: "yolo11n_coco_default",
    jobsPollTimer: null,
    isPollingJobs: false,
    isSubmittingUpload: false,
    currentIdempotencyKey: null,
    currentSignature: null,
    activeKfIdx: 0,
    selectedDetIdx: null,
    compareMode: "side-by-side",
    singleTarget: "raw",
    overlayEnabled: true,
    activeLogName: "pipeline",
    pendingSeekTime: null,
    warnings: [],
  };

  function $(id) {
    return document.getElementById(id);
  }

  function escapeHtml(value) {
    if (value === null || value === undefined) return "";
    return String(value)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function fmtVal(value, suffix) {
    if (value === null || value === undefined || value === "") return "-";
    return suffix ? `${value}${suffix}` : String(value);
  }

  function fmtNum(value, digits, suffix) {
    if (value === null || value === undefined || Number.isNaN(Number(value))) return "-";
    const text = Number(value).toFixed(digits);
    return suffix ? `${text}${suffix}` : text;
  }

  function fmtPct(value) {
    if (value === null || value === undefined || Number.isNaN(Number(value))) return "0%";
    const rounded = Math.round(Number(value) * 10) / 10;
    return Number.isInteger(rounded) ? `${rounded}%` : `${rounded.toFixed(1)}%`;
  }

  function fmtTime(isoStr) {
    if (!isoStr) return "-";
    const d = new Date(isoStr);
    if (Number.isNaN(d.getTime())) return String(isoStr);
    const pad = (n) => String(n).padStart(2, "0");
    return (
      `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())} ` +
      `${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`
    );
  }

  function statusBadgeClass(status) {
    switch (status) {
      case "success":
      case "succeeded":
      case "ok":
        return "badge-success";
      case "running":
        return "badge-blue";
      case "partial":
      case "skipped":
      case "aborted":
        return "badge-amber";
      case "failed":
      case "error":
        return "badge-failed";
      default:
        return "badge-slate";
    }
  }

  async function apiGet(apiPath, mockPath) {
    const url = IS_MOCK ? mockPath : apiPath;
    const resp = await fetch(url, { cache: "no-store" });
    let payload = null;
    try {
      payload = await resp.json();
    } catch (_) {
      throw new Error(`응답 JSON 파싱 실패 (${resp.status})`);
    }
    if (!resp.ok || (payload && payload.error)) {
      const msg = payload && payload.error && payload.error.message
        ? payload.error.message
        : `HTTP ${resp.status}`;
      const err = new Error(msg);
      err.code = payload && payload.error ? payload.error.code : `HTTP_${resp.status}`;
      throw err;
    }
    if (payload && Array.isArray(payload.warnings) && payload.warnings.length > 0) {
      for (const w of payload.warnings) {
        if (!state.warnings.includes(w)) state.warnings.push(w);
      }
      renderGlobalBanner();
    }
    return payload ? payload.data : null;
  }

  async function apiPost(apiPath, body) {
    const resp = await fetch(apiPath, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    let payload = null;
    try {
      payload = await resp.json();
    } catch (_) {
      throw new Error(`응답 JSON 파싱 실패 (${resp.status})`);
    }
    if (!resp.ok || (payload && payload.error)) {
      const msg = payload && payload.error && payload.error.message
        ? payload.error.message
        : `HTTP ${resp.status}`;
      const err = new Error(msg);
      err.code = payload && payload.error ? payload.error.code : `HTTP_${resp.status}`;
      throw err;
    }
    if (payload && Array.isArray(payload.warnings) && payload.warnings.length > 0) {
      for (const w of payload.warnings) {
        if (!state.warnings.includes(w)) state.warnings.push(w);
      }
      renderGlobalBanner();
    }
    return payload ? payload.data : null;
  }

  function uploadWithProgress(file, onProgress) {
    return new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open("POST", "/api/uploads", true);
      xhr.upload.onprogress = (ev) => {
        if (ev.lengthComputable && ev.total > 0) {
          const pct = Math.min(100, Math.round((ev.loaded / ev.total) * 100));
          onProgress(pct, ev.loaded, ev.total);
        }
      };
      xhr.onerror = () => {
        reject(new Error("네트워크 오류로 영상 업로드에 실패했습니다."));
      };
      xhr.onload = () => {
        let payload = null;
        try {
          payload = JSON.parse(xhr.responseText);
        } catch (_) {
          reject(new Error(`업로드 응답 파싱 실패 (${xhr.status})`));
          return;
        }
        if (xhr.status < 200 || xhr.status >= 300 || (payload && payload.error)) {
          const msg = payload && payload.error && payload.error.message
            ? payload.error.message
            : `업로드 실패 (HTTP ${xhr.status})`;
          reject(new Error(msg));
          return;
        }
        resolve(payload ? payload.data : null);
      };
      const formData = new FormData();
      formData.append("file", file);
      xhr.send(formData);
    });
  }

  async function apiPut(apiPath, body) {
    const resp = await fetch(apiPath, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    let payload = null;
    try {
      payload = await resp.json();
    } catch (_) {
      throw new Error(`응답 JSON 파싱 실패 (${resp.status})`);
    }
    if (!resp.ok || (payload && payload.error)) {
      const msg = payload && payload.error && payload.error.message
        ? payload.error.message
        : `HTTP ${resp.status}`;
      const err = new Error(msg);
      err.code = payload && payload.error ? payload.error.code : `HTTP_${resp.status}`;
      throw err;
    }
    if (payload && Array.isArray(payload.warnings) && payload.warnings.length > 0) {
      for (const w of payload.warnings) {
        if (!state.warnings.includes(w)) state.warnings.push(w);
      }
      renderGlobalBanner();
    }
    return payload ? payload.data : null;
  }

  async function apiPost(apiPath, body) {
    const resp = await fetch(apiPath, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    let payload = null;
    try {
      payload = await resp.json();
    } catch (_) {
      throw new Error(`응답 JSON 파싱 실패 (${resp.status})`);
    }
    if (!resp.ok || (payload && payload.error)) {
      const msg = payload && payload.error && payload.error.message
        ? payload.error.message
        : `HTTP ${resp.status}`;
      const err = new Error(msg);
      err.code = payload && payload.error ? payload.error.code : `HTTP_${resp.status}`;
      throw err;
    }
    if (payload && Array.isArray(payload.warnings) && payload.warnings.length > 0) {
      for (const w of payload.warnings) {
        if (!state.warnings.includes(w)) state.warnings.push(w);
      }
      renderGlobalBanner();
    }
    return payload ? payload.data : null;
  }

  function uploadWithProgress(file, onProgress) {
    return new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open("POST", "/api/uploads", true);
      xhr.upload.onprogress = (ev) => {
        if (ev.lengthComputable && ev.total > 0) {
          const pct = Math.min(100, Math.round((ev.loaded / ev.total) * 100));
          onProgress(pct, ev.loaded, ev.total);
        }
      };
      xhr.onerror = () => {
        reject(new Error("네트워크 오류로 영상 업로드에 실패했습니다."));
      };
      xhr.onload = () => {
        let payload = null;
        try {
          payload = JSON.parse(xhr.responseText);
        } catch (_) {
          reject(new Error(`업로드 응답 파싱 실패 (${xhr.status})`));
          return;
        }
        if (xhr.status < 200 || xhr.status >= 300 || (payload && payload.error)) {
          const msg = payload && payload.error && payload.error.message
            ? payload.error.message
            : `업로드 실패 (HTTP ${xhr.status})`;
          reject(new Error(msg));
          return;
        }
        resolve(payload ? payload.data : null);
      };
      const formData = new FormData();
      formData.append("file", file);
      xhr.send(formData);
    });
  }

  function renderGlobalBanner(errorText) {
    const banner = $("global-banner");
    const msgs = [...state.warnings];
    if (errorText) msgs.unshift(errorText);
    if (msgs.length === 0) {
      banner.classList.add("hidden");
      banner.textContent = "";
      return;
    }
    banner.classList.remove("hidden");
    banner.innerHTML = msgs.map((m) => `<div>• ${escapeHtml(m)}</div>`).join("");
  }

  async function loadHealth() {
    const badge = $("health-badge");
    if (IS_MOCK) {
      $("mock-mode-badge").classList.remove("hidden");
    }
    try {
      const data = await apiGet("/api/health", "/static/mock/health.json");
      if (data && data.model_loaded === false) {
        badge.textContent = "GPU 모델 비로딩 (읽기 전용)";
        badge.className = "badge badge-success";
      } else {
        badge.textContent = "상태 확인됨 (읽기 전용)";
        badge.className = "badge badge-amber";
      }
      if (data && data.upload_limits) {
        state.uploadLimits = data.upload_limits;
        const lim = data.upload_limits;
        const exts = Array.isArray(lim.allowed_extensions) && lim.allowed_extensions.length > 0
          ? lim.allowed_extensions.map((e) => e.replace(".", "").toUpperCase()).join("/")
          : "MP4";
        $("upload-limits-label").textContent =
          `${exts} · 최대 ${fmtVal(lim.max_upload_mb ?? 200)}MB · 최대 ${fmtVal(lim.max_video_duration_s ?? 180)}초`;
      }
    } catch (err) {
      badge.textContent = `헬스 체크 오류: ${err.message}`;
      badge.className = "badge badge-amber";
    }
  }

  const SELECTED_MODEL_STORAGE_KEY = "cctv_selected_yolo_model_id";

  function updateSelectedModelHint() {
    const hintEl = $("job-model-hint");
    const selectEl = $("job-model-select");
    if (!hintEl || !selectEl) return;
    const mid = selectEl.value || state.defaultModelId;
    state.selectedModelId = mid;
    try {
      window.localStorage.setItem(SELECTED_MODEL_STORAGE_KEY, mid);
    } catch (_) {
      // Ignore storage restrictions
    }
    const found = state.models.find((m) => m.model_id === mid);
    if (!found) {
      hintEl.textContent = "선택된 모델 정보를 확인할 수 없습니다.";
      return;
    }
    const shaShort = found.expected_sha256 ? found.expected_sha256.slice(0, 12) : "-";
    if (!found.available) {
      hintEl.textContent = `[사용 불가] ${found.unavailable_message || found.unavailable_reason || "가중치 확인 실패"}`;
      hintEl.style.color = "#dc2626";
    } else {
      const expTag = found.experimental ? "[실험] " : "[기본] ";
      hintEl.textContent = `${expTag}${found.description || found.label} · 버전 ${found.version || "-"} · SHA-256 ${shaShort}...`;
      hintEl.style.color = "";
    }
  }

  async function loadModels() {
    const selectEl = $("job-model-select");
    if (!selectEl) return;
    if (IS_MOCK) {
      state.models = [
        {
          model_id: "yolo11n_coco_default",
          label: "기본 모델 (YOLO11n COCO)",
          short_label: "기본 모델",
          version: "yolo11n-coco-v1",
          experimental: false,
          is_default: true,
          expected_sha256: "0ebbc80d4a76",
          description: "사전학습 COCO 80클래스 기본 모델",
          available: true,
        },
      ];
      updateSelectedModelHint();
      return;
    }
    try {
      const data = await apiGet("/api/models", null);
      const models = data && Array.isArray(data.models) ? data.models : [];
      state.models = models;
      if (data && data.default_model_id) {
        state.defaultModelId = data.default_model_id;
      }
      if (models.length > 0) {
        let savedModelId = null;
        try {
          savedModelId = window.localStorage.getItem(SELECTED_MODEL_STORAGE_KEY);
        } catch (_) {
          savedModelId = null;
        }
        const prev = savedModelId || selectEl.value;
        selectEl.innerHTML = models
          .map((m) => {
            const unavail = m.available ? "" : ` [사용 불가: ${m.unavailable_reason || "오류"}]`;
            return `<option value="${escapeHtml(m.model_id)}">${escapeHtml(m.label)}${escapeHtml(unavail)}</option>`;
          })
          .join("");
        const hasPrev = models.some((m) => m.model_id === prev);
        selectEl.value = hasPrev ? prev : state.defaultModelId;
      }
      updateSelectedModelHint();
    } catch (err) {
      const hintEl = $("job-model-hint");
      if (hintEl) hintEl.textContent = `모델 목록 조회 오류: ${err.message}`;
    }
  }

  function renderRunsList() {
    const container = $("runs-list");
    $("runs-count").textContent = String(state.runs.length);
    if (state.runs.length === 0) {
      container.innerHTML = '<div class="empty-card">표시할 실행 폴더가 없습니다.</div>';
      return;
    }
    container.innerHTML = state.runs
      .map((run) => {
        const activeCls = run.run_id === state.activeRunId ? " active" : "";
        const dryBadge = run.dry_run
          ? '<span class="badge badge-dryrun">dry-run</span>'
          : "";
        const ym = run.yolo_model || null;
        const modelBadge = ym && ym.model_label
          ? `<span class="badge ${ym.experimental ? "badge-amber" : "badge-slate"}">${escapeHtml(ym.experimental ? "주행 특화 v2 — 실험" : (ym.legacy ? "기본(이전)" : "기본 모델"))}</span>`
          : "";
        const ih = run.inkling_health || null;
        let inkHealthBadge = "";
        if (ih && ih.final_failed_count > 0) {
          inkHealthBadge = `<span class="badge badge-failed">설명 실패 ${ih.final_failed_count}건</span>`;
        } else if (ih && ih.retry_recovered_count > 0) {
          inkHealthBadge = `<span class="badge badge-amber">재시도 복구 ${ih.retry_recovered_count}건</span>`;
        }
        const runStatusCls = ih && ih.final_failed_count > 0 && run.status === "success"
          ? "badge-amber"
          : statusBadgeClass(run.status);
        const runStatusLabel = ih && ih.final_failed_count > 0 && run.status === "success"
          ? "partial(설명 실패)"
          : run.status;
        const rp = run.review_progress;
        let reviewBadge = "";
        if (rp && rp.total_keyframes > 0) {
          const inPct = rp.status_input_pct ?? rp.progress_pct ?? 0;
          const compPct = rp.completed_pct ?? (
            rp.counts && rp.counts.reviewed !== undefined
              ? Math.round((rp.counts.reviewed / rp.total_keyframes) * 1000) / 10
              : 0
          );
          reviewBadge = `<span class="badge ${compPct >= 100 ? "badge-success" : "badge-slate"}">입력 ${fmtPct(inPct)} · 완료 ${fmtPct(compPct)}</span>`;
        }
        return `
          <button type="button" class="run-item${activeCls}" data-run-id="${escapeHtml(run.run_id)}">
            <div class="run-item-top">
              <span class="run-id-text">${escapeHtml(run.run_id)}</span>
              <span class="inline-badges">
                ${modelBadge}
                ${dryBadge}
                ${inkHealthBadge}
                <span class="badge ${runStatusCls}">${escapeHtml(runStatusLabel)}</span>
              </span>
            </div>
            <div class="run-item-meta">
              <span>영상: ${escapeHtml(run.video_name || run.video_path || "-")} ${reviewBadge}</span>
              <span>시작: ${escapeHtml(fmtTime(run.started_at))} · ${fmtNum(run.total_s, 1, "s")}</span>
            </div>
          </button>
        `;
      })
      .join("");
  }

  function renderKvList(el, pairs) {
    el.innerHTML = pairs
      .map(([k, v]) => `<dt>${escapeHtml(k)}</dt><dd>${escapeHtml(v)}</dd>`)
      .join("");
  }

  function renderMetaAndSteps() {
    const detail = state.runDetail;
    if (!detail) return;

    const summary = detail.summary || {};
    const cfg = detail.run_config || summary.config || {};
    const video = detail.video || (summary.input && summary.input.video) || {};
    const modelMeta = detail.model_meta || {};
    const yoloMeta = modelMeta.yolo || {};
    const inkMeta = modelMeta.inkling || null;
    const inkModel = (inkMeta && inkMeta.model) || {};

    $("current-run-title").textContent = detail.run_id || "-";
    $("current-run-subtitle").textContent =
      `시작: ${fmtTime(summary.started_at)} · 종료: ${fmtTime(summary.finished_at)}`;

    const badges = [];
    const yoloSummary = modelMeta.yolo_summary || null;
    if (yoloSummary && yoloSummary.model_label) {
      badges.push(
        `<span id="run-model-badge" class="badge ${yoloSummary.experimental ? "badge-amber" : "badge-blue"}">${escapeHtml(yoloSummary.model_label)}</span>`
      );
    }
    if (detail.dry_run) badges.push('<span class="badge badge-dryrun">dry-run</span>');
    const inkDegraded = Boolean(inkMeta && inkMeta.has_degraded_inkling);
    const headerStatusLabel = inkDegraded && detail.status === "success"
      ? "partial (일부 설명 실패)"
      : (detail.status || "unknown");
    const headerStatusCls = inkDegraded && detail.status === "success"
      ? "badge-amber"
      : statusBadgeClass(detail.status);
    badges.push(
      `<span id="run-status-badge" class="badge ${headerStatusCls}">${escapeHtml(headerStatusLabel)}</span>`
    );
    if (inkDegraded) {
      badges.push(
        `<span class="badge badge-failed">Inkling 최종 실패 ${inkMeta.final_failed_count}건</span>`
      );
    } else if (inkMeta && (inkMeta.retry_recovered_count ?? 0) > 0) {
      badges.push(
        `<span class="badge badge-amber">Inkling 재시도 복구 ${inkMeta.retry_recovered_count}건</span>`
      );
    }
    const val = detail.validation || {};
    const valErrors = ["detections", "keyframes", "descriptions", "summary"].reduce(
      (acc, key) => acc + (Array.isArray(val[key]) ? val[key].length : 0),
      0
    );
    if (valErrors > 0) {
      badges.push(`<span class="badge badge-amber">스키마 경고 ${valErrors}건</span>`);
    }
    $("current-run-badges").innerHTML = badges.join("");

    renderKvList($("video-meta-dl"), [
      ["경로", fmtVal(video.path)],
      ["해상도", video.width && video.height ? `${video.width} × ${video.height}` : "-"],
      ["FPS", fmtNum(video.fps, 4)],
      ["길이", fmtNum(video.duration_s, 3, "s")],
      ["프레임 수", fmtVal(video.frame_count)],
    ]);

    const yoloClasses = Array.isArray(yoloMeta.classes)
      ? yoloMeta.classes.join(", ")
      : yoloMeta.classes && typeof yoloMeta.classes === "object"
        ? Object.values(yoloMeta.classes).join(", ")
        : fmtVal(cfg.classes);

    const ySum = modelMeta.yolo_summary || {};
    const shaVal = ySum.weights_sha256 || yoloMeta.weights_sha256 || cfg.weights_sha256 || null;
    renderKvList($("yolo-config-dl"), [
      ["모델", fmtVal(ySum.model_label || yoloMeta.model_label || cfg.model_label || yoloMeta.weights || cfg.model)],
      ["model_id / 버전", `${fmtVal(ySum.model_id || yoloMeta.model_id || cfg.model_id)} / ${fmtVal(ySum.model_version || yoloMeta.model_version || cfg.model_version)}`],
      ["weights", fmtVal(yoloMeta.weights || cfg.model)],
      ["SHA-256", shaVal ? `${String(shaVal).slice(0, 16)}...` : "미기록 (이전 실행)"],
      ["classes", yoloClasses || "-"],
      ["conf / iou", `${fmtVal(yoloMeta.conf ?? cfg.conf)} / ${fmtVal(yoloMeta.iou ?? cfg.iou)}`],
      ["imgsz / tracker", `${fmtVal(yoloMeta.imgsz ?? cfg.imgsz)} / ${fmtVal(yoloMeta.tracker || "bytetrack.yaml")}`],
    ]);

    const retryPolicy = (inkMeta && inkMeta.retry_policy) || null;
    const retryPolicyText = retryPolicy
      ? `최대 ${retryPolicy.max_retries_per_frame}회 / retry ${retryPolicy.retry_max_new_tokens} tok`
      : "미기록 (이전 실행)";
    renderKvList($("inkling-config-dl"), [
      ["model", fmtVal(inkModel.model_id || cfg.inkling_model)],
      ["max_model_len", fmtVal(inkModel.max_model_len ?? cfg.max_model_len)],
      ["gpu_util", fmtVal(inkModel.gpu_memory_utilization ?? cfg.gpu_memory_utilization)],
      ["max_new_tokens", fmtVal(inkModel.max_new_tokens ?? cfg.inkling_max_new_tokens)],
      ["재시도 정책", retryPolicyText],
      ["reasoning_effort", fmtVal(inkModel.reasoning_effort ?? cfg.reasoning_effort)],
    ]);

    // Inkling quality summary badges
    const qBadges = [];
    if (inkMeta) {
      const frameCnt = inkMeta.frame_count ?? 0;
      const firstOk = inkMeta.first_attempt_ok_count ?? 0;
      const retryOk = inkMeta.retry_recovered_count ?? 0;
      const finalFail = inkMeta.final_failed_count ?? 0;
      const truncCnt = inkMeta.truncated_count ?? 0;
      const failCnt = inkMeta.parse_failed_count ?? 0;
      const errCnt = inkMeta.error_count ?? 0;
      const skipCnt = inkMeta.skipped_count ?? 0;
      qBadges.push(
        `<span class="badge ${firstOk > 0 && finalFail === 0 && retryOk === 0 ? "badge-success" : "badge-slate"}">최초 성공 ${firstOk}건</span>`
      );
      qBadges.push(
        `<span class="badge ${retryOk > 0 ? "badge-amber" : "badge-slate"}">재시도 성공 ${retryOk}건</span>`
      );
      qBadges.push(
        `<span class="badge ${finalFail > 0 ? "badge-failed" : "badge-slate"}">최종 실패 ${finalFail}건</span>`
      );
      qBadges.push(
        `<span class="badge ${truncCnt > 0 ? "badge-amber" : "badge-slate"}">출력 잘림 ${truncCnt}건</span>`
      );
      qBadges.push(
        `<span class="badge ${failCnt > 0 ? "badge-amber" : "badge-slate"}">파싱 실패 ${failCnt}건</span>`
      );
      if (errCnt > 0) {
        qBadges.push(`<span class="badge badge-failed">프레임 오류 ${errCnt}건</span>`);
      }
      if (skipCnt > 0) {
        qBadges.push(`<span class="badge badge-blue">건너뜀 ${skipCnt}건</span>`);
      }
      if (frameCnt > 0 && finalFail > 0) {
        qBadges.push('<span class="badge badge-amber">일부 설명 실패 · YOLO/검수 정상</span>');
      }
    } else {
      qBadges.push('<span class="badge badge-slate">Inkling 요약 없음</span>');
    }
    $("inkling-quality-badges").innerHTML = qBadges.join("");

    // 5 Steps
    const steps = summary.steps || {};
    $("steps-grid").innerHTML = STEP_ORDER.map((stepKey) => {
      const s = steps[stepKey] || { status: "skipped", duration_s: null };
      const failedCls = s.status === "failed" || s.status === "error" ? " is-failed" : "";
      const rcText = s.returncode !== undefined && s.returncode !== null ? ` · rc=${s.returncode}` : "";
      const memText =
        s.memory_used_mib !== undefined && s.memory_used_mib !== null
          ? ` · ${s.memory_used_mib} MiB`
          : "";
      const errHtml = s.error ? `<div class="step-card-error">${escapeHtml(s.error)}</div>` : "";
      return `
        <div class="step-card${failedCls}">
          <div class="step-card-title">${escapeHtml(STEP_LABELS[stepKey] || stepKey)}</div>
          <div><span class="badge ${statusBadgeClass(s.status)}">${escapeHtml(s.status || "-")}</span></div>
          <div class="step-card-meta">${fmtNum(s.duration_s, 3, "s")}${escapeHtml(rcText)}${escapeHtml(memText)}</div>
          ${errHtml}
        </div>
      `;
    }).join("");

    const timing = summary.timing || {};
    renderKvList($("timing-dl"), [
      ["전체 소요", fmtNum(timing.total_s, 3, "s")],
      ["YOLO 로드 / 추론", `${fmtNum(timing.yolo_model_load_s, 3, "s")} / ${fmtNum(timing.yolo_inference_s, 3, "s")}`],
      ["Inkling 로드 / 추론", `${fmtNum(timing.inkling_model_load_s, 3, "s")} / ${fmtNum(timing.inkling_inference_s, 3, "s")}`],
    ]);

    const gpu = summary.gpu || {};
    renderKvList($("gpu-dl"), [
      ["기준 VRAM", fmtNum(gpu.baseline_mib, 0, " MiB")],
      ["YOLO 피크 / 후", `${fmtNum(gpu.yolo_peak_mib, 0, " MiB")} / ${fmtNum(gpu.after_yolo_mib, 0, " MiB")}`],
      ["Inkling 피크 / 후", `${fmtNum(gpu.inkling_peak_mib, 0, " MiB")} / ${fmtNum(gpu.after_inkling_mib, 0, " MiB")}`],
    ]);
  }

  function renderStatsPanel() {
    const container = $("stats-content");
    const sv = state.runDetail ? state.runDetail.stats_view : null;
    if (!sv) {
      container.innerHTML =
        '<div class="empty-card">이 실행에는 통계 산출물(detections.json)이 없습니다.</div>';
      return;
    }

    const tLen = sv.track_length || {};
    const majorityMap = sv.majority_class_counts || {};
    const perClass = Array.isArray(sv.per_class) ? sv.per_class : [];
    const multiIds = Array.isArray(sv.multi_class_ids) ? sv.multi_class_ids : [];
    const multiCount = sv.multi_class_id_count ?? multiIds.length;

    const multiIdListText = multiIds.map((item) => `#${item.track_id}`).join(", ");
    const pairSet = new Set();
    for (const item of multiIds) {
      const clsNames = Object.keys(item.classes || {}).sort();
      if (clsNames.length >= 2) pairSet.add(clsNames.join("↔"));
    }
    const pairText = pairSet.size > 0 ? Array.from(pairSet).join(", ") : "클래스 간";
    const footnoteText =
      multiCount > 0
        ? `클래스 변동 ID ${multiCount}개 (${pairText} 중복 집계${multiIdListText ? `: ${multiIdListText}` : ""})`
        : "클래스 변동 ID 없음 (중복 집계 0개)";

    const rowsHtml = perClass
      .map((row) => {
        const majCount =
          row.majority_id_count !== undefined ? row.majority_id_count : majorityMap[row.class];
        return `
          <tr>
            <td><strong>${escapeHtml(row.class)}</strong></td>
            <td>${fmtVal(row.detections)}</td>
            <td>${fmtVal(row.ids_seen_as_class)}</td>
            <td>${fmtVal(majCount)}</td>
          </tr>
        `;
      })
      .join("");

    container.innerHTML = `
      <div class="stats-summary-cards">
        <div class="stat-kpi">
          <div class="stat-kpi-label">고유 추적 ID (트래커 기준)</div>
          <div class="stat-kpi-value">${fmtVal(sv.tracker_unique_ids)}</div>
          <div class="stat-kpi-sub">track_id 미부여 ${fmtVal(sv.detections_without_track_id ?? 0)}건</div>
        </div>
        <div class="stat-kpi">
          <div class="stat-kpi-label">탐지 프레임 / 총 탐지 건수</div>
          <div class="stat-kpi-value">${fmtVal(sv.frames_with_detections)} / ${fmtVal(sv.total_detections)}</div>
          <div class="stat-kpi-sub">전체 프레임 ${fmtVal(sv.frames_processed)}개</div>
        </div>
        <div class="stat-kpi">
          <div class="stat-kpi-label">짧은 트랙 (≤5프레임)</div>
          <div class="stat-kpi-value">${fmtVal(sv.short_tracks_le_5)}개</div>
          <div class="stat-kpi-sub">가림·재진입 시 새 ID 부여 가능</div>
        </div>
        <div class="stat-kpi">
          <div class="stat-kpi-label">트랙 길이 (min / median / max)</div>
          <div class="stat-kpi-value">${fmtVal(tLen.min)} / ${fmtVal(tLen.median)} / ${fmtVal(tLen.max)}</div>
          <div class="stat-kpi-sub">프레임 단위</div>
        </div>
      </div>

      <table class="data-table">
        <thead>
          <tr>
            <th>클래스</th>
            <th>탐지 건수</th>
            <th>클래스별 ID 출현 수 (중복 포함)</th>
            <th>참고 (ID별 최빈 클래스)</th>
          </tr>
        </thead>
        <tbody>${rowsHtml}</tbody>
        <tfoot>
          <tr>
            <td>합계</td>
            <td>${fmtVal(sv.total_detections)}</td>
            <td>${fmtVal(sv.class_id_sum)}</td>
            <td>${fmtVal(sv.tracker_unique_ids)}</td>
          </tr>
        </tfoot>
      </table>
      <p class="stats-footnote">${escapeHtml(footnoteText)}</p>
    `;
  }

  function renderVideoAndKeyframes() {
    const detail = state.runDetail;
    const videoInfo = detail ? detail.video : null;
    const videoEl = $("driving-video");
    const unavailableEl = $("video-unavailable");

    if (videoInfo && videoInfo.available && videoInfo.url) {
      unavailableEl.classList.add("hidden");
      videoEl.classList.remove("hidden");
      if (videoEl.getAttribute("src") !== videoInfo.url) {
        videoEl.setAttribute("src", videoInfo.url);
        videoEl.load();
      }
    } else {
      videoEl.removeAttribute("src");
      videoEl.classList.add("hidden");
      unavailableEl.classList.remove("hidden");
    }

    const strip = $("keyframes-strip");
    if (!state.keyframes || state.keyframes.length === 0) {
      strip.innerHTML = '<div class="empty-card">추출된 대표 프레임이 없습니다.</div>';
      $("active-kf-badge").textContent = "대표 프레임 없음";
      $("exact-frame-readout").textContent = "현재 frame_index: -";
      return;
    }

    strip.innerHTML = state.keyframes
      .map((kf, idx) => {
        const activeCls = idx === state.activeKfIdx ? " active" : "";
        const thumbUrl = kf.review_url || kf.raw_url || "";
        const revItem = state.reviewsByFrame.get(kf.frame_index);
        const revStatus = revItem ? revItem.status : "unreviewed";
        const revLabel = REVIEW_STATUS_LABELS[revStatus] || revStatus;
        const revCls = REVIEW_STATUS_BADGE_CLASSES[revStatus] || "badge-slate";
        const inkRes = kf.inkling ? kf.inkling.resolution : null;
        let aiBadge = "";
        if (inkRes === "first_attempt_ok") {
          aiBadge = '<span class="badge badge-success">AI 최초 성공</span>';
        } else if (inkRes === "retry_recovered") {
          aiBadge = '<span class="badge badge-amber">AI 재시도 성공</span>';
        } else if (inkRes === "failed_after_retry" || inkRes === "failed_no_retry") {
          aiBadge = '<span class="badge badge-failed">AI 최종 실패</span>';
        } else if (inkRes === "skipped") {
          aiBadge = '<span class="badge badge-blue">AI 건너뜀</span>';
        }
        return `
          <button type="button" class="kf-btn${activeCls}" data-kf-index="${idx}">
            <img src="${escapeHtml(thumbUrl)}" alt="kf_${String(kf.index).padStart(2, "0")} 썸네일">
            <div class="kf-btn-title">kf_${String(kf.index).padStart(2, "0")} (${fmtVal(kf.detection_count)}건)</div>
            <div class="kf-btn-meta">t=${fmtNum(kf.time_s, 3, "s")} | frame=${fmtVal(kf.frame_index)}</div>
            <div class="kf-btn-badges">
              <span class="badge ${revCls}">${escapeHtml(revLabel)}</span>
              ${aiBadge}
            </div>
          </button>
        `;
      })
      .join("");
  }

  function syncCompareLayout() {
    const grid = $("compare-grid");
    const paneRaw = $("pane-raw");
    const paneReview = $("pane-review");
    const switchGroup = $("single-switch-group");

    document.querySelectorAll("[data-compare-mode]").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.compareMode === state.compareMode);
    });
    document.querySelectorAll("[data-single-target]").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.singleTarget === state.singleTarget);
    });

    if (state.compareMode === "side-by-side") {
      grid.className = "compare-grid mode-side-by-side";
      switchGroup.classList.add("hidden");
      paneRaw.classList.remove("hidden");
      paneReview.classList.remove("hidden");
    } else {
      grid.className = "compare-grid mode-toggle";
      switchGroup.classList.remove("hidden");
      paneRaw.classList.toggle("hidden", state.singleTarget !== "raw");
      paneReview.classList.toggle("hidden", state.singleTarget !== "review");
    }
  }

  function renderBboxCanvas() {
    const canvas = $("bbox-canvas");
    const img = $("raw-frame-img");
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    if (img.naturalWidth > 0 && img.naturalHeight > 0) {
      if (canvas.width !== img.naturalWidth) canvas.width = img.naturalWidth;
      if (canvas.height !== img.naturalHeight) canvas.height = img.naturalHeight;
    }

    ctx.clearRect(0, 0, canvas.width, canvas.height);

    const kf = state.keyframes[state.activeKfIdx];
    if (!state.overlayEnabled || !kf || !Array.isArray(kf.detections) || canvas.width === 0) {
      return;
    }

    const scale = Math.max(1, canvas.width / 1164);
    const fontSize = Math.round(14 * scale);
    ctx.font = `600 ${fontSize}px -apple-system, BlinkMacSystemFont, sans-serif`;
    ctx.textBaseline = "top";

    const drawOne = (det, idx, isSelected) => {
      const bbox = det.bbox_xyxy;
      if (!Array.isArray(bbox) || bbox.length !== 4) return;
      const x1 = Number(bbox[0]);
      const y1 = Number(bbox[1]);
      const x2 = Number(bbox[2]);
      const y2 = Number(bbox[3]);
      const w = x2 - x1;
      const h = y2 - y1;
      if (w <= 0 || h <= 0) return;

      const track = det.track_id !== null && det.track_id !== undefined
        ? state.tracksMap.get(det.track_id)
        : null;
      const isMulti = Boolean(track && track.multi_class);

      if (isSelected) {
        ctx.fillStyle = "rgba(34, 211, 238, 0.18)";
        ctx.fillRect(x1, y1, w, h);
        ctx.lineWidth = Math.max(4, 5 * scale);
        ctx.strokeStyle = "#facc15";
        ctx.strokeRect(x1, y1, w, h);
        ctx.lineWidth = Math.max(2, 2.5 * scale);
        ctx.strokeStyle = "#06b6d4";
        ctx.strokeRect(x1, y1, w, h);
      } else {
        ctx.lineWidth = Math.max(1.5, 2 * scale);
        ctx.strokeStyle = isMulti ? "#f59e0b" : "#38bdf8";
        ctx.strokeRect(x1, y1, w, h);
      }

      const idPart = det.track_id !== null && det.track_id !== undefined ? ` ID:${det.track_id}` : "";
      const confPart = det.confidence !== undefined ? ` ${Number(det.confidence).toFixed(2)}` : "";
      const label = `#${idx + 1} ${det.class_name}${confPart}${idPart}`;

      const padX = Math.round(5 * scale);
      const padY = Math.round(3 * scale);
      const textWidth = ctx.measureText(label).width;
      const boxW = textWidth + padX * 2;
      const boxH = fontSize + padY * 2;
      const labelY = y1 - boxH >= 0 ? y1 - boxH : y1;

      ctx.fillStyle = isSelected ? "#0891b2" : "rgba(15, 23, 42, 0.78)";
      ctx.fillRect(x1, labelY, boxW, boxH);
      ctx.fillStyle = isSelected ? "#fef08a" : "#f8fafc";
      ctx.fillText(label, x1 + padX, labelY + padY);
    };

    kf.detections.forEach((det, idx) => {
      if (idx !== state.selectedDetIdx) drawOne(det, idx, false);
    });
    if (
      state.selectedDetIdx !== null &&
      state.selectedDetIdx >= 0 &&
      state.selectedDetIdx < kf.detections.length
    ) {
      drawOne(kf.detections[state.selectedDetIdx], state.selectedDetIdx, true);
    }
  }

  function renderCompareViewer() {
    const kf = state.keyframes[state.activeKfIdx];
    const emptyEl = $("compare-empty");
    const gridEl = $("compare-grid");
    const rawImg = $("raw-frame-img");
    const reviewImg = $("review-frame-img");

    if (!kf) {
      emptyEl.classList.remove("hidden");
      gridEl.classList.add("hidden");
      rawImg.removeAttribute("src");
      reviewImg.removeAttribute("src");
      renderBboxCanvas();
      return;
    }

    emptyEl.classList.add("hidden");
    gridEl.classList.remove("hidden");

    const kfLabel = `kf_${String(kf.index).padStart(2, "0")} · frame=${kf.frame_index} · t=${fmtNum(kf.time_s, 3, "s")}`;
    $("active-kf-badge").textContent = kfLabel;
    $("exact-frame-readout").textContent = `현재 frame_index: ${kf.frame_index} (t=${fmtNum(kf.time_s, 3, "s")})`;
    $("raw-caption-meta").textContent = kfLabel;
    $("review-caption-meta").textContent = kfLabel;

    rawImg.src = kf.raw_url || "";
    reviewImg.src = kf.review_url || "";
    if (rawImg.complete && rawImg.naturalWidth > 0) {
      renderBboxCanvas();
    }
    syncCompareLayout();
  }

  function renderDetectionsTable() {
    const wrap = $("detections-table-wrap");
    const kf = state.keyframes[state.activeKfIdx];
    const dets = kf && Array.isArray(kf.detections) ? kf.detections : [];
    $("det-count-badge").textContent = `${dets.length}건`;

    if (!kf || dets.length === 0) {
      wrap.innerHTML = '<div class="empty-card">선택된 프레임에 YOLO 탐지 결과가 없습니다.</div>';
      return;
    }

    const rowsHtml = dets
      .map((det, idx) => {
        const track = det.track_id !== null && det.track_id !== undefined
          ? state.tracksMap.get(det.track_id)
          : null;
        const isMulti = Boolean(track && track.multi_class);
        const multiClasses = track && track.classes ? Object.keys(track.classes).join("/") : "";
        const multiBadge = isMulti
          ? `<span class="badge badge-amber">변동 (${escapeHtml(multiClasses)})</span>`
          : '<span class="badge badge-slate">고정</span>';
        const rangeText = track
          ? `${fmtNum(track.first_time_s, 2, "s")}~${fmtNum(track.last_time_s, 2, "s")} (f${track.first_frame}~${track.last_frame})`
          : "-";
        const bboxText = Array.isArray(det.bbox_xyxy)
          ? det.bbox_xyxy.map((v) => Number(v).toFixed(1)).join(", ")
          : "-";
        const selCls = idx === state.selectedDetIdx ? " is-selected" : "";

        return `
          <tr class="det-row${selCls}" data-det-idx="${idx}">
            <td><strong>#${idx + 1}</strong></td>
            <td>${escapeHtml(det.class_name)}</td>
            <td>${fmtNum(det.confidence, 4)}</td>
            <td>${det.track_id !== null && det.track_id !== undefined ? `#${det.track_id}` : "-"}</td>
            <td><code>[${escapeHtml(bboxText)}]</code></td>
            <td>${multiBadge}</td>
            <td>${escapeHtml(rangeText)}</td>
          </tr>
        `;
      })
      .join("");

    wrap.innerHTML = `
      <table class="data-table">
        <thead>
          <tr>
            <th>#</th>
            <th>클래스</th>
            <th>신뢰도</th>
            <th>추적 ID</th>
            <th>BBox (x1,y1,x2,y2)</th>
            <th>변동 ID</th>
            <th>트랙 구간</th>
          </tr>
        </thead>
        <tbody>${rowsHtml}</tbody>
      </table>
    `;
  }

  function renderInklingPanel() {
    const metaBadges = $("inkling-meta-badges");
    const content = $("inkling-content");
    const kf = state.keyframes[state.activeKfIdx];
    const ink = kf ? kf.inkling : null;

    if (!kf || !ink) {
      metaBadges.innerHTML = "";
      content.innerHTML = '<div class="empty-card">이 실행 또는 프레임에는 Inkling 분석 결과가 없습니다.</div>';
      return;
    }

    if (ink.status === "skipped") {
      metaBadges.innerHTML = '<span class="badge badge-blue">건너뜀 (dry-run)</span>';
      content.innerHTML =
        '<div class="empty-card">건너뜀 (dry-run): `--dry-run` 모드로 실행되어 Inkling 모델 추론을 수행하지 않았습니다.</div>';
      return;
    }

    const resolution = ink.resolution || (
      ink.parse_status === "ok" && !ink.truncated && ink.status === "ok"
        ? "first_attempt_ok"
        : "failed_no_retry"
    );
    const attemptCount = ink.attempt_count || (Array.isArray(ink.attempts) ? ink.attempts.length : 1);
    const detIn = ink.detection_input || null;

    let resBadgeHtml = '<span class="badge badge-slate">상태 미확인</span>';
    if (resolution === "first_attempt_ok") {
      resBadgeHtml = `<span id="inkling-resolution-badge" class="badge badge-success">최초 성공 (${attemptCount}회 시도)</span>`;
    } else if (resolution === "retry_recovered") {
      resBadgeHtml = `<span id="inkling-resolution-badge" class="badge badge-amber">재시도 후 성공 (${attemptCount}회 시도)</span>`;
    } else if (resolution === "failed_after_retry") {
      resBadgeHtml = `<span id="inkling-resolution-badge" class="badge badge-failed">최종 실패 (재시도 ${attemptCount}회 후 실패)</span>`;
    } else if (resolution === "failed_no_retry") {
      resBadgeHtml = `<span id="inkling-resolution-badge" class="badge badge-failed">최종 실패 (파싱/생성 실패)</span>`;
    }

    const badges = [
      resBadgeHtml,
      `<span class="badge ${ink.parse_status === "ok" ? "badge-success" : "badge-failed"}">parse: ${escapeHtml(ink.parse_status)}</span>`,
      `<span class="badge badge-slate">finish: ${escapeHtml(ink.finish_reason || "-")}</span>`,
      `<span class="badge ${ink.truncated ? "badge-amber" : "badge-slate"}">truncated: ${ink.truncated ? "true (잘림 주의)" : "false"}</span>`,
      `<span class="badge badge-slate">tokens: ${fmtVal(ink.prompt_tokens)} → ${fmtVal(ink.generated_tokens)}</span>`,
      `<span class="badge badge-slate">${fmtNum(ink.inference_s, 3, "s")}</span>`,
    ];
    if (detIn && detIn.total_count !== undefined) {
      const omitText = detIn.omitted_count > 0 ? ` · 생략 ${detIn.omitted_count}` : "";
      badges.push(
        `<span class="badge ${detIn.omitted_count > 0 ? "badge-amber" : "badge-slate"}">탐지 전달 ${detIn.passed_count}/${detIn.total_count}${omitText}</span>`
      );
    }
    metaBadges.innerHTML = badges.join("");

    const attempts = Array.isArray(ink.attempts) ? ink.attempts : [];
    const renderAttemptsRawHtml = (openByDefault) => {
      if (attempts.length > 1) {
        const blocks = attempts.map((att) => {
          const attLabel = att.accepted ? "채택됨 (성공)" : "실패";
          const samp = att.sampling || {};
          const metaLine = `finish=${att.finish_reason || "-"} · truncated=${Boolean(att.truncated)} · tokens=${fmtVal(att.prompt_tokens)}→${fmtVal(att.generated_tokens)} · max_new_tokens=${fmtVal(samp.max_new_tokens)} · ${fmtNum(att.inference_s, 2, "s")}`;
          const errLine = att.failure_reason ? `<div class="muted-text">사유: ${escapeHtml(att.failure_reason)}</div>` : "";
          return `
            <div class="attempt-raw-block">
              <div class="attempt-raw-header"><strong>시도 #${att.attempt} — ${attLabel}</strong> <span class="muted-text">${escapeHtml(metaLine)}</span></div>
              ${errLine}
              <pre class="raw-output-pre">${escapeHtml(att.raw_output || "(원문 없음)")}</pre>
            </div>
          `;
        }).join("");
        return `
          <details class="raw-output-details"${openByDefault ? " open" : ""}>
            <summary>시도별 출력 원문 보기 (총 ${attempts.length}회 시도 · 최초 실패 이력 포함)</summary>
            ${blocks}
          </details>
        `;
      }
      return `
        <details class="raw-output-details"${openByDefault ? " open" : ""}>
          <summary>출력 원문 (raw_output)</summary>
          <pre class="raw-output-pre">${escapeHtml(ink.raw_output || "(원문 없음)")}</pre>
        </details>
      `;
    };

    const isFinalFailed = (
      ink.status === "error" ||
      ink.parse_status === "failed" ||
      resolution === "failed_after_retry" ||
      resolution === "failed_no_retry"
    );

    if (isFinalFailed) {
      const failDetails = attempts.length > 0
        ? attempts
            .map((a) => `시도 #${a.attempt}: ${a.failure_reason || a.parse_error || "실패"} (finish=${a.finish_reason || "-"}, tokens=${fmtVal(a.prompt_tokens)}→${fmtVal(a.generated_tokens)})`)
            .join("\n")
        : (ink.error || ink.parse_error || "Inkling JSON 출력 검증에 실패했습니다.");
      content.innerHTML = `
        <div class="inkling-cards">
          <div class="inkling-card inkling-error-card" id="inkling-final-failure-card">
            <h3>Inkling 설명 생성 최종 실패 (${attemptCount}회 시도)</h3>
            <p class="inkling-error-pre">${escapeHtml(failDetails)}</p>
            <p class="muted-text">잘린 JSON을 임의로 보정하지 않고 실패 상태를 유지했습니다. 좌측 YOLO 탐지 목록·BBox 비교 및 아래 ‘사람 검수 기록’ 저장은 정상 사용할 수 있습니다.</p>
          </div>
          ${renderAttemptsRawHtml(true)}
        </div>
      `;
      return;
    }

    const retryHistoryHtml = resolution === "retry_recovered"
      ? `
        <div class="inkling-card inkling-retry-history-card" id="inkling-retry-history-card">
          <h3>1차 시도 실패 이력 (재시도로 복구됨)</h3>
          <p>${escapeHtml(ink.initial_failure_reason || "1차 시도 출력 검증 실패 후 2차 시도에서 유효 JSON으로 복구되었습니다.")}</p>
        </div>
      `
      : "";

    const obsText = ink.observation || "(파싱된 관찰 내용이 없습니다)";
    const revText = ink.review_notes || "(파싱된 검수 참고 의견이 없습니다)";

    content.innerHTML = `
      <div class="inkling-cards">
        ${retryHistoryHtml}
        <div class="inkling-card observation-card">
          <h3>관찰 내용 (모델 생성)</h3>
          <p>${escapeHtml(obsText)}</p>
        </div>
        <div class="inkling-card review-card">
          <h3>검수 참고 의견 — AI 제안, 사람 확인 필요</h3>
          <p>${escapeHtml(revText)}</p>
        </div>
        ${renderAttemptsRawHtml(false)}
      </div>
    `;
  }

  function computeReviewProgress(items) {
    const counts = { unreviewed: 0, reviewed: 0, needs_fix: 0, on_hold: 0 };
    for (const item of items) {
      const st = item && counts[item.status] !== undefined ? item.status : "unreviewed";
      counts[st] += 1;
    }
    const total = items.length;
    const statusInputCount = counts.reviewed + counts.needs_fix + counts.on_hold;
    const statusInputPct = total > 0 ? Math.round((statusInputCount / total) * 1000) / 10 : 0;
    const completedCount = counts.reviewed;
    const completedPct = total > 0 ? Math.round((completedCount / total) * 1000) / 10 : 0;
    return {
      total_keyframes: total,
      decided_count: statusInputCount,
      status_input_count: statusInputCount,
      status_input_pct: statusInputPct,
      progress_pct: statusInputPct,
      completed_count: completedCount,
      completed_pct: completedPct,
      counts,
    };
  }

  function loadMockReviewsWithStorage(runId, baseData) {
    const storageKey = `cctv_review_mock_${runId}`;
    let storedMap = {};
    try {
      const raw = window.localStorage.getItem(storageKey);
      if (raw) storedMap = JSON.parse(raw) || {};
    } catch (_) {
      storedMap = {};
    }

    const items = baseData && Array.isArray(baseData.items)
      ? baseData.items.map((it) => ({ ...it }))
      : state.keyframes.map((kf) => ({
          run_id: runId,
          keyframe_index: kf.index,
          frame_index: kf.frame_index,
          time_s: kf.time_s,
          status: "unreviewed",
          memo: "",
          updated_at: null,
          saved: false,
        }));

    for (let i = 0; i < items.length; i += 1) {
      const savedEntry = storedMap[String(items[i].frame_index)];
      if (savedEntry) {
        items[i] = { ...items[i], ...savedEntry, saved: true };
      }
    }
    const available = baseData ? Boolean(baseData.available) : items.length > 0;
    return {
      run_id: runId,
      available,
      storage_file: baseData ? baseData.storage_file : `mock/${runId}/reviews.json`,
      progress: available ? computeReviewProgress(items) : null,
      items,
    };
  }

  function syncFormFromActiveKeyframe() {
    const kf = state.keyframes[state.activeKfIdx];
    const saved = kf ? state.reviewsByFrame.get(kf.frame_index) : null;
    state.draftStatus = saved && saved.status ? saved.status : "unreviewed";
    state.draftMemo = saved && typeof saved.memo === "string" ? saved.memo : "";
    if (saved && saved.saved && saved.updated_at) {
      state.reviewSaveState = "saved";
      state.reviewSaveMessage = `저장 완료 (${fmtTime(saved.updated_at)})`;
    } else {
      state.reviewSaveState = "idle";
      state.reviewSaveMessage = "저장 대기";
    }
    const memoEl = $("review-memo-input");
    if (memoEl && memoEl.value !== state.draftMemo) {
      memoEl.value = state.draftMemo;
    }
  }

  function renderHumanReviewControlsState() {
    const kf = state.keyframes[state.activeKfIdx];
    const saved = kf ? state.reviewsByFrame.get(kf.frame_index) : null;
    const savedStatus = saved && saved.status ? saved.status : "unreviewed";
    const savedMemo = saved && typeof saved.memo === "string" ? saved.memo : "";
    const isDirty = Boolean(kf) && (state.draftStatus !== savedStatus || state.draftMemo !== savedMemo);

    document.querySelectorAll(".review-status-btn").forEach((btn) => {
      const active = btn.dataset.reviewStatus === state.draftStatus;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-pressed", active ? "true" : "false");
    });

    $("review-memo-count").textContent = `${state.draftMemo.length} / 4000`;
    $("review-dirty-badge").classList.toggle("hidden", !isDirty);

    const saveStateEl = $("review-save-state");
    saveStateEl.setAttribute("data-save-state", state.reviewSaveState);
    saveStateEl.textContent = state.reviewSaveMessage;

    const saveBtn = $("review-save-btn");
    if (saveBtn) {
      saveBtn.disabled = state.isSavingReview || !kf || !state.reviewsData || !state.reviewsData.available;
    }
  }

  function renderHumanReviewPanel() {
    const kf = state.keyframes[state.activeKfIdx];
    const targetLabel = $("review-target-label");
    const unavailableEl = $("review-unavailable");
    const formBody = $("review-form-body");
    const progressText = $("review-progress-text");
    const progressBar = $("review-progress-bar");
    const statusInputText = $("status-input-pct");
    const statusInputBar = $("status-input-bar");
    const completedText = $("review-completed-pct");
    const completedBar = $("review-completed-bar");
    const countsWrap = $("review-status-counts");

    const rd = state.reviewsData;
    const progress = rd && rd.progress ? rd.progress : null;

    if (progress) {
      const c = progress.counts || {};
      const total = Number(progress.total_keyframes || 0);
      const inCount = Number(progress.status_input_count ?? progress.decided_count ?? 0);
      const inPct = Number(progress.status_input_pct ?? progress.progress_pct ?? 0);
      const compCount = Number(progress.completed_count ?? c.reviewed ?? 0);
      const compPct = Number(
        progress.completed_pct ?? (total > 0 ? Math.round((compCount / total) * 1000) / 10 : 0)
      );

      statusInputText.textContent = `상태 입력률 ${fmtPct(inPct)} (${inCount} / ${total})`;
      statusInputBar.style.width = `${Math.max(0, Math.min(100, inPct))}%`;
      completedText.textContent = `검수 완료율 ${fmtPct(compPct)} (${compCount} / ${total})`;
      completedBar.style.width = `${Math.max(0, Math.min(100, compPct))}%`;
      progressText.textContent = `상태 입력률 ${fmtPct(inPct)} · 검수 완료율 ${fmtPct(compPct)}`;
      progressBar.style.width = `${Math.max(0, Math.min(100, inPct))}%`;

      countsWrap.innerHTML = `
        <span class="badge badge-slate">미검수 ${fmtVal(c.unreviewed ?? 0)}</span>
        <span class="badge badge-success">검수 완료 ${fmtVal(c.reviewed ?? 0)}</span>
        <span class="badge badge-amber">수정 필요 ${fmtVal(c.needs_fix ?? 0)}</span>
        <span class="badge badge-blue">보류 ${fmtVal(c.on_hold ?? 0)}</span>
      `;
    } else {
      statusInputText.textContent = "상태 입력률 0% (0 / 0)";
      statusInputBar.style.width = "0%";
      completedText.textContent = "검수 완료율 0% (0 / 0)";
      completedBar.style.width = "0%";
      progressText.textContent = "상태 입력률 0% · 검수 완료율 0%";
      progressBar.style.width = "0%";
      countsWrap.innerHTML = `
        <span class="badge badge-slate">미검수 0</span>
        <span class="badge badge-success">검수 완료 0</span>
        <span class="badge badge-amber">수정 필요 0</span>
        <span class="badge badge-blue">보류 0</span>
      `;
    }

    if (!rd || !rd.available || !kf) {
      targetLabel.textContent = state.activeRunId ? `${state.activeRunId} · 대표 프레임 없음` : "-";
      unavailableEl.classList.remove("hidden");
      formBody.classList.add("hidden");
      return;
    }

    targetLabel.textContent =
      `${state.activeRunId} · kf_${String(kf.index).padStart(2, "0")} · frame_index=${kf.frame_index} · t=${fmtNum(kf.time_s, 3, "s")}`;
    unavailableEl.classList.add("hidden");
    formBody.classList.remove("hidden");
    renderHumanReviewControlsState();
  }

  async function saveCurrentReview() {
    if (state.isSavingReview) return;
    const kf = state.keyframes[state.activeKfIdx];
    const runId = state.activeRunId;
    if (!runId || !kf || !state.reviewsData || !state.reviewsData.available) return;

    state.isSavingReview = true;
    state.reviewSaveState = "saving";
    state.reviewSaveMessage = "저장 중...";
    renderHumanReviewControlsState();

    try {
      let savedResult = null;
      if (IS_MOCK) {
        const nowIso = new Date().toISOString();
        const item = {
          run_id: runId,
          keyframe_index: kf.index,
          frame_index: kf.frame_index,
          time_s: kf.time_s,
          status: state.draftStatus,
          memo: state.draftMemo,
          updated_at: nowIso,
          saved: true,
        };
        const items = (state.reviewsData.items || []).map((it) =>
          it.frame_index === kf.frame_index ? item : it
        );
        if (!items.some((it) => it.frame_index === kf.frame_index)) {
          items.push(item);
        }
        const progress = computeReviewProgress(items);
        try {
          const storageKey = `cctv_review_mock_${runId}`;
          const prev = JSON.parse(window.localStorage.getItem(storageKey) || "{}") || {};
          prev[String(kf.frame_index)] = item;
          window.localStorage.setItem(storageKey, JSON.stringify(prev));
        } catch (_) {
          // Ignore localStorage quota/availability errors
        }
        savedResult = { item, progress };
      } else {
        const encId = encodeURIComponent(runId);
        savedResult = await apiPut(`/api/runs/${encId}/reviews/${kf.frame_index}`, {
          status: state.draftStatus,
          memo: state.draftMemo,
        });
      }

      if (savedResult && savedResult.item) {
        const updatedItem = savedResult.item;
        state.reviewsByFrame.set(updatedItem.frame_index, updatedItem);
        if (Array.isArray(state.reviewsData.items)) {
          const idx = state.reviewsData.items.findIndex(
            (it) => it.frame_index === updatedItem.frame_index
          );
          if (idx >= 0) state.reviewsData.items[idx] = updatedItem;
          else state.reviewsData.items.push(updatedItem);
        }
        if (savedResult.progress) {
          state.reviewsData.progress = savedResult.progress;
          const runEntry = state.runs.find((r) => r.run_id === runId);
          if (runEntry) runEntry.review_progress = savedResult.progress;
        }
        state.draftStatus = updatedItem.status;
        state.draftMemo = updatedItem.memo || "";
        state.reviewSaveState = "saved";
        state.reviewSaveMessage = `저장 완료 (${fmtTime(updatedItem.updated_at)})`;
      }
      renderRunsList();
      renderVideoAndKeyframes();
      renderHumanReviewPanel();
    } catch (err) {
      state.reviewSaveState = "error";
      state.reviewSaveMessage = `저장 실패: ${err.message}`;
      renderHumanReviewControlsState();
    } finally {
      state.isSavingReview = false;
      renderHumanReviewControlsState();
    }
  }

  async function loadActiveLog() {
    const panel = $("logs-panel");
    const viewer = $("log-viewer");
    const badge = $("log-meta-badge");
    if (!panel.open) {
      badge.textContent = "접힘";
      return;
    }
    if (!state.activeRunId) {
      viewer.textContent = "실행이 선택되지 않았습니다.";
      return;
    }

    const encId = encodeURIComponent(state.activeRunId);
    const logName = state.activeLogName;
    viewer.textContent = `${logName}.log 불러오는 중...`;
    try {
      const data = await apiGet(
        `/api/runs/${encId}/logs/${logName}?lines=200`,
        `/static/mock/logs_${state.activeRunId}_${logName}.json`
      );
      const lines = (data && Array.isArray(data.lines) ? data.lines : []).join("\n");
      viewer.textContent = lines || "(로그 내용이 비어 있습니다)";
      const truncLabel = data && data.truncated ? " · tail 200줄 절단" : "";
      badge.textContent = `${logName}.log (${fmtVal(data ? data.total_lines : 0)}줄${truncLabel})`;
    } catch (err) {
      viewer.textContent = `로그를 불러올 수 없습니다: ${err.message}`;
      badge.textContent = `${logName}.log 없음`;
    }
  }

  function selectKeyframe(idx, shouldSeekVideo) {
    if (!state.keyframes || state.keyframes.length === 0) return;
    if (idx < 0 || idx >= state.keyframes.length) idx = 0;
    state.activeKfIdx = idx;
    state.selectedDetIdx = null;

    document.querySelectorAll(".kf-btn").forEach((btn) => {
      btn.classList.toggle("active", Number(btn.dataset.kfIndex) === idx);
    });

    renderCompareViewer();
    renderDetectionsTable();
    renderInklingPanel();
    syncFormFromActiveKeyframe();
    renderHumanReviewPanel();

    if (shouldSeekVideo) {
      const kf = state.keyframes[idx];
      const videoEl = $("driving-video");
      if (videoEl && videoEl.getAttribute("src") && kf) {
        if (videoEl.readyState >= 1) {
          try {
            videoEl.currentTime = Number(kf.time_s) || 0;
            videoEl.pause();
          } catch (_) {
            // Ignore seek failure before media ready
          }
        } else {
          state.pendingSeekTime = Number(kf.time_s) || 0;
        }
      }
    }
  }

  async function selectRun(runId) {
    state.activeRunId = runId;
    state.activeKfIdx = 0;
    state.selectedDetIdx = null;
    state.pendingSeekTime = null;
    state.warnings = [];
    renderGlobalBanner();
    renderRunsList();

    const encId = encodeURIComponent(runId);
    const [detailRes, kfRes, tracksRes, reviewsRes] = await Promise.allSettled([
      apiGet(`/api/runs/${encId}`, `/static/mock/run_${runId}.json`),
      apiGet(`/api/runs/${encId}/keyframes`, `/static/mock/keyframes_${runId}.json`),
      apiGet(`/api/runs/${encId}/tracks`, `/static/mock/tracks_${runId}.json`),
      apiGet(`/api/runs/${encId}/reviews`, `/static/mock/${runId}/reviews.json`),
    ]);

    if (detailRes.status === "rejected") {
      renderGlobalBanner(`실행 상세 조회 실패: ${detailRes.reason.message}`);
      state.runDetail = null;
      state.keyframes = [];
      state.tracksMap = new Map();
      state.reviewsData = null;
      state.reviewsByFrame = new Map();
      renderStatsPanel();
      renderVideoAndKeyframes();
      renderCompareViewer();
      renderDetectionsTable();
      renderInklingPanel();
      syncFormFromActiveKeyframe();
      renderHumanReviewPanel();
      return;
    }

    state.runDetail = detailRes.value;
    state.keyframes = kfRes.status === "fulfilled" && Array.isArray(kfRes.value) ? kfRes.value : [];
    const tracks = tracksRes.status === "fulfilled" && Array.isArray(tracksRes.value) ? tracksRes.value : [];
    state.tracksMap = new Map(tracks.map((t) => [t.track_id, t]));

    if (reviewsRes.status === "fulfilled" && reviewsRes.value) {
      state.reviewsData = IS_MOCK
        ? loadMockReviewsWithStorage(runId, reviewsRes.value)
        : reviewsRes.value;
    } else if (IS_MOCK) {
      state.reviewsData = loadMockReviewsWithStorage(runId, null);
    } else {
      state.reviewsData = {
        run_id: runId,
        available: false,
        storage_file: null,
        progress: null,
        items: [],
      };
    }
    const revItems = Array.isArray(state.reviewsData.items) ? state.reviewsData.items : [];
    state.reviewsByFrame = new Map(revItems.map((it) => [it.frame_index, it]));
    const runEntry = state.runs.find((r) => r.run_id === runId);
    if (runEntry && state.reviewsData.progress !== undefined) {
      runEntry.review_progress = state.reviewsData.progress;
      renderRunsList();
    }

    renderMetaAndSteps();
    renderStatsPanel();
    renderVideoAndKeyframes();
    if (state.keyframes.length > 0) {
      selectKeyframe(0, false);
    } else {
      renderCompareViewer();
      renderDetectionsTable();
      renderInklingPanel();
      syncFormFromActiveKeyframe();
      renderHumanReviewPanel();
    }

    if ($("logs-panel").open) {
      loadActiveLog();
    }
  }

  function bindEvents() {
    $("runs-list").addEventListener("click", (ev) => {
      const btn = ev.target.closest("[data-run-id]");
      if (!btn) return;
      const runId = btn.dataset.runId;
      if (runId && runId !== state.activeRunId) {
        selectRun(runId);
      }
    });

    $("keyframes-strip").addEventListener("click", (ev) => {
      const btn = ev.target.closest("[data-kf-index]");
      if (!btn) return;
      selectKeyframe(Number(btn.dataset.kfIndex), true);
    });

    document.querySelectorAll("[data-compare-mode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.compareMode = btn.dataset.compareMode;
        syncCompareLayout();
      });
    });

    document.querySelectorAll("[data-single-target]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.singleTarget = btn.dataset.singleTarget;
        syncCompareLayout();
      });
    });

    $("bbox-overlay-toggle").addEventListener("change", (ev) => {
      state.overlayEnabled = Boolean(ev.target.checked);
      renderBboxCanvas();
    });

    $("raw-frame-img").addEventListener("load", () => {
      renderBboxCanvas();
    });

    $("detections-table-wrap").addEventListener("click", (ev) => {
      const row = ev.target.closest("[data-det-idx]");
      if (!row) return;
      const idx = Number(row.dataset.detIdx);
      state.selectedDetIdx = state.selectedDetIdx === idx ? null : idx;
      document.querySelectorAll(".det-row").forEach((tr) => {
        tr.classList.toggle("is-selected", Number(tr.dataset.detIdx) === state.selectedDetIdx);
      });
      renderBboxCanvas();
    });

    $("driving-video").addEventListener("loadedmetadata", () => {
      const videoEl = $("driving-video");
      if (state.pendingSeekTime !== null) {
        try {
          videoEl.currentTime = state.pendingSeekTime;
          videoEl.pause();
        } catch (_) {
          // Ignore seek error
        }
        state.pendingSeekTime = null;
      }
    });

    $("logs-panel").addEventListener("toggle", () => {
      loadActiveLog();
    });

    document.querySelectorAll("[data-log-name]").forEach((tab) => {
      tab.addEventListener("click", () => {
        state.activeLogName = tab.dataset.logName;
        document.querySelectorAll("[data-log-name]").forEach((btn) => {
          btn.classList.toggle("active", btn.dataset.logName === state.activeLogName);
        });
        if (!$("logs-panel").open) {
          $("logs-panel").open = true;
        }
        loadActiveLog();
      });
    });

    document.querySelectorAll(".review-status-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        if (state.isSavingReview) return;
        state.draftStatus = btn.dataset.reviewStatus || "unreviewed";
        renderHumanReviewControlsState();
      });
    });

    $("review-memo-input").addEventListener("input", (ev) => {
      state.draftMemo = ev.target.value;
      renderHumanReviewControlsState();
    });

    $("review-save-btn").addEventListener("click", () => {
      saveCurrentReview();
    });

    const resetIdempotency = () => {
      state.currentSignature = null;
      state.currentIdempotencyKey = null;
    };
    ["video-upload-input", "job-model-select", "job-classes-input", "job-conf-input", "job-max-kf-input", "job-skip-inkling"].forEach(
      (id) => {
        const el = $(id);
        if (el) el.addEventListener("change", resetIdempotency);
      }
    );
    const modelSelectEl = $("job-model-select");
    if (modelSelectEl) {
      modelSelectEl.addEventListener("change", () => {
        updateSelectedModelHint();
      });
    }

    $("upload-submit-btn").addEventListener("click", () => {
      handleUploadAndSubmit();
    });

    $("jobs-refresh-btn").addEventListener("click", () => {
      loadJobs();
    });

    $("jobs-list").addEventListener("click", (ev) => {
      const btn = ev.target.closest("[data-open-run-id]");
      if (!btn) return;
      const runId = btn.dataset.openRunId;
      if (runId) {
        openJobRun(runId);
      }
    });
  }

  function setUploadUiState(uploadState, progressText, progressPct, statusMsg) {
    $("upload-progress-text").textContent = progressText;
    $("upload-progress-bar").style.width = `${Math.max(0, Math.min(100, Number(progressPct || 0)))}%`;
    const msgEl = $("upload-status-msg");
    msgEl.setAttribute("data-upload-state", uploadState);
    msgEl.textContent = statusMsg;
  }

  function getStableIdempotencyKey(signature) {
    if (state.currentSignature === signature && state.currentIdempotencyKey) {
      return state.currentIdempotencyKey;
    }
    const rand = Math.random().toString(36).slice(2, 10);
    const key = `job_${Date.now()}_${rand}`;
    state.currentSignature = signature;
    state.currentIdempotencyKey = key;
    return key;
  }

  async function handleUploadAndSubmit() {
    if (state.isSubmittingUpload) return;
    const fileInput = $("video-upload-input");
    const file = fileInput && fileInput.files && fileInput.files[0];
    if (!file) {
      setUploadUiState("error", "대기", 0, "업로드할 MP4 파일을 선택하세요.");
      return;
    }

    const modelId = ($("job-model-select") && $("job-model-select").value) || state.defaultModelId;
    const selectedModel = state.models.find((m) => m.model_id === modelId);
    if (selectedModel && !selectedModel.available) {
      setUploadUiState(
        "error",
        "대기",
        0,
        `선택한 모델을 사용할 수 없습니다: ${selectedModel.unavailable_message || selectedModel.unavailable_reason}`
      );
      return;
    }

    const classes = $("job-classes-input").value.trim() || "person,bicycle,car,motorcycle,bus,truck";
    const conf = Number($("job-conf-input").value);
    const maxKeyframes = Number($("job-max-kf-input").value);
    const skipInkling = Boolean($("job-skip-inkling").checked);

    if (Number.isNaN(conf) || conf <= 0 || conf >= 1) {
      setUploadUiState("error", "대기", 0, "conf 값은 0 초과 1 미만이어야 합니다.");
      return;
    }
    if (!Number.isInteger(maxKeyframes) || maxKeyframes < 1 || maxKeyframes > 20) {
      setUploadUiState("error", "대기", 0, "max_keyframes는 1~20 사이의 정수여야 합니다.");
      return;
    }

    const signature = `${file.name}:${file.size}:${file.lastModified}:${modelId}:${classes}:${conf}:${maxKeyframes}:${skipInkling}`;
    const idempotencyKey = getStableIdempotencyKey(signature);

    state.isSubmittingUpload = true;
    $("upload-submit-btn").disabled = true;
    setUploadUiState("uploading", "업로드 중 0%", 0, `${file.name} 업로드 시작...`);

    try {
      if (IS_MOCK) {
        setUploadUiState(
          "done",
          "업로드 완료 100%",
          100,
          `[MOCK] 업로드 및 분석 요청 완료 (${file.name}, idempotency_key=${idempotencyKey})`
        );
        const existing = state.jobs.find((j) => j.idempotency_key === idempotencyKey);
        if (!existing) {
          const newJob = {
            job_id: `mock_job_${Date.now()}`,
            idempotency_key: idempotencyKey,
            upload_id: `mock_up_${Date.now()}`,
            original_filename: file.name,
            status: "succeeded",
            status_label: "성공",
            run_id: "20261201_230426_driving_01",
            run_available: true,
            error_message: null,
            created_at: new Date().toISOString(),
            finished_at: new Date().toISOString(),
            observed_stage: {
              summary_text: "완료 (목업 시뮬레이션)",
              steps: { video_check: "ok", yolo: "ok", inkling: skipInkling ? "skipped" : "ok", summary: "ok" },
              inkling_saved_frames: skipInkling ? 0 : 5,
              inkling_target_frames: skipInkling ? 0 : 5,
            },
          };
          state.jobs.unshift(newJob);
          renderJobsList();
        }
        return;
      }

      const uploadData = await uploadWithProgress(file, (pct) => {
        setUploadUiState("uploading", `업로드 중 ${pct}%`, pct, `${file.name} 전송 중 (${pct}%)...`);
      });
      setUploadUiState("uploading", "업로드 완료 100%", 100, "업로드 완료. 분석 작업을 등록하는 중...");

      const jobResp = await apiPost("/api/jobs", {
        upload_id: uploadData.upload_id,
        idempotency_key: idempotencyKey,
        config: {
          model_id: modelId,
          classes,
          conf,
          max_keyframes: maxKeyframes,
          skip_inkling: skipInkling,
          dry_run: false,
        },
      });
      const job = jobResp && jobResp.job ? jobResp.job : null;
      const dedupText = jobResp && jobResp.deduplicated ? " (중복 요청 방지: 기존 작업 연결)" : "";
      const jobIdText = job ? job.job_id : "-";
      setUploadUiState(
        "done",
        "업로드 완료 100%",
        100,
        `분석 작업 등록 완료${dedupText}: ${jobIdText}`
      );
      await loadJobs();
    } catch (err) {
      setUploadUiState("error", "실패", 0, `요청 실패: ${err.message}`);
    } finally {
      state.isSubmittingUpload = false;
      $("upload-submit-btn").disabled = false;
    }
  }

  function jobStepBadge(label, stepStatus) {
    const st = stepStatus || "pending";
    return `<span class="badge ${statusBadgeClass(st)}">${escapeHtml(label)}: ${escapeHtml(st)}</span>`;
  }

  function renderJobsList() {
    const container = $("jobs-list");
    if (!Array.isArray(state.jobs) || state.jobs.length === 0) {
      container.innerHTML = '<div class="empty-card">등록된 분석 작업이 없습니다.</div>';
      return;
    }

    container.innerHTML = state.jobs
      .map((job) => {
        const obs = job.observed_stage || {};
        const steps = obs.steps || {};
        const savedK = obs.inkling_saved_frames ?? 0;
        const targetN = obs.inkling_target_frames ?? 0;
        const okK = obs.inkling_ok_frames;
        const retryK = obs.inkling_retry_recovered_frames ?? 0;
        const failK = obs.inkling_failed_frames ?? 0;
        let inkLabel = "Inkling 설명";
        if (targetN > 0 && okK !== null && okK !== undefined) {
          if (failK > 0) {
            inkLabel = `Inkling 설명 (성공 ${okK}/${targetN} · 실패 ${failK})`;
          } else if (retryK > 0) {
            inkLabel = `Inkling 설명 (성공 ${okK}/${targetN} · 재시도 복구 ${retryK})`;
          } else {
            inkLabel = `Inkling 설명 (성공 ${okK}/${targetN}장)`;
          }
        } else if (targetN > 0) {
          inkLabel = `Inkling 설명 (저장 ${savedK}/${targetN}장)`;
        }
        const errHtml = job.error_message
          ? `<div class="job-error-msg">오류: ${escapeHtml(job.error_message)}</div>`
          : "";
        const openBtn = job.run_available && job.run_id
          ? `<button type="button" class="btn-open-job-run" data-open-run-id="${escapeHtml(job.run_id)}">결과·검수 화면 열기</button>`
          : "";

        const jModel = job.model || {};
        const jModelLabel = jModel.short_label || jModel.label || "기본 모델";
        const jModelCls = jModel.experimental ? "badge-amber" : "badge-slate";
        const jModelSha = jModel.weights_sha256 ? ` · sha256=${String(jModel.weights_sha256).slice(0, 10)}` : "";

        return `
          <div class="job-card" data-job-id="${escapeHtml(job.job_id)}">
            <div class="job-card-top">
              <div class="job-card-title">
                <strong>${escapeHtml(job.job_id)}</strong>
                <span>${escapeHtml(job.original_filename || "-")}</span>
                <span class="badge ${jModelCls}">${escapeHtml(jModelLabel)}</span>
                <span class="badge ${statusBadgeClass(job.status)}">${escapeHtml(job.status_label || job.status)}</span>
              </div>
              <div>${openBtn}</div>
            </div>
            <div class="job-card-meta">
              생성: ${escapeHtml(fmtTime(job.created_at))} · 완료: ${escapeHtml(fmtTime(job.finished_at))}${escapeHtml(jModelSha)} · ${escapeHtml(obs.summary_text || "-")}
            </div>
            <div class="job-stage-badges">
              ${jobStepBadge("입력 확인", steps.video_check)}
              ${jobStepBadge("YOLO 탐지·추적", steps.yolo)}
              ${jobStepBadge(inkLabel, steps.inkling)}
              ${jobStepBadge("결과 집계", steps.summary)}
            </div>
            ${errHtml}
          </div>
        `;
      })
      .join("");
  }

  function syncJobsPolling() {
    const hasActive = state.jobs.some((j) => j.status === "queued" || j.status === "running");
    const pollBadge = $("jobs-poll-badge");
    if (hasActive && !IS_MOCK) {
      pollBadge.textContent = "자동 폴링 중 (2.5s)";
      pollBadge.className = "badge badge-blue";
      if (!state.jobsPollTimer) {
        state.jobsPollTimer = window.setInterval(() => {
          loadJobs();
        }, 2500);
      }
    } else {
      pollBadge.textContent = "자동 폴링 대기";
      pollBadge.className = "badge badge-slate";
      if (state.jobsPollTimer) {
        window.clearInterval(state.jobsPollTimer);
        state.jobsPollTimer = null;
      }
    }
  }

  async function loadJobs() {
    if (state.isPollingJobs) return;
    state.isPollingJobs = true;
    try {
      const jobs = await apiGet("/api/jobs?limit=20", "/static/mock/jobs.json");
      state.jobs = Array.isArray(jobs) ? jobs : [];
      renderJobsList();
      syncJobsPolling();

      const hasNewCompletedRun = state.jobs.some(
        (j) => j.run_available && j.run_id && !state.runs.some((r) => r.run_id === j.run_id)
      );
      if (hasNewCompletedRun) {
        await loadRuns(false);
      }
    } catch (err) {
      $("jobs-list").innerHTML = `<div class="empty-card">작업 목록 조회 오류: ${escapeHtml(err.message)}</div>`;
    } finally {
      state.isPollingJobs = false;
    }
  }

  async function loadRuns(autoSelectFirst) {
    const runs = await apiGet("/api/runs", "/static/mock/runs.json");
    state.runs = Array.isArray(runs) ? runs : [];
    renderRunsList();
    if (autoSelectFirst && state.runs.length > 0) {
      await selectRun(state.runs[0].run_id);
    }
  }

  async function openJobRun(runId) {
    try {
      await loadRuns(false);
    } catch (_) {
      // Proceed to selectRun directly if refresh fails
    }
    await selectRun(runId);
    const targetPanel = $("meta-config-panel");
    if (targetPanel && typeof targetPanel.scrollIntoView === "function") {
      targetPanel.scrollIntoView({ behavior: "smooth", block: "start" });
    }
  }

  async function init() {
    bindEvents();
    await loadHealth();
    await loadModels();
    try {
      await loadRuns(true);
    } catch (err) {
      renderGlobalBanner(`실행 목록 로드 실패: ${err.message}`);
      $("runs-list").innerHTML = '<div class="empty-card">실행 목록을 불러오지 못했습니다.</div>';
    }
    await loadJobs();
  }

  document.addEventListener("DOMContentLoaded", init);
})();
