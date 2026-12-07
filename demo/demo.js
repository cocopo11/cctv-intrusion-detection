(function () {
  "use strict";

  const STORAGE_NAMESPACE = "cctv_public_demo_review";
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
    manifest: null,
    demoFormatVersion: "2.0",
    runs: [],
    bundleCache: new Map(),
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
    reviewSaveMessage: "저장 대기 (이 브라우저에 저장)",
    activeKfIdx: 0,
    selectedDetIdx: null,
    compareMode: "side-by-side",
    singleTarget: "raw",
    overlayEnabled: true,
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
      case "combined_verified":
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

  function statusDisplayLabel(status) {
    if (status === "combined_verified") return "결합 검증 완료";
    return status || "unknown";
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

  async function fetchStaticJson(relPath) {
    const resp = await fetch(relPath, { cache: "no-store" });
    if (!resp.ok) {
      throw new Error(`정적 데이터 로드 실패 (${resp.status}): ${relPath}`);
    }
    try {
      return await resp.json();
    } catch (_) {
      throw new Error(`JSON 파싱 실패: ${relPath}`);
    }
  }

  function storagePrefix(runId) {
    const ver = state.demoFormatVersion || "2.0";
    return `${STORAGE_NAMESPACE}:v${ver}:${runId}:`;
  }

  function frameStorageKey(runId, frameIndex) {
    return `${storagePrefix(runId)}frame:${frameIndex}`;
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

  function loadReviewsFromLocalStorageForFrames(runId, keyframesList) {
    const items = (keyframesList || []).map((kf) => {
      const base = {
        run_id: runId,
        demo_format_version: state.demoFormatVersion,
        keyframe_index: kf.index,
        frame_index: kf.frame_index,
        time_s: kf.time_s,
        status: "unreviewed",
        memo: "",
        updated_at: null,
        saved: false,
      };
      try {
        const raw = window.localStorage.getItem(frameStorageKey(runId, kf.frame_index));
        if (raw) {
          const parsed = JSON.parse(raw);
          if (parsed && typeof parsed === "object") {
            const validStatus =
              REVIEW_STATUS_LABELS[parsed.status] !== undefined ? parsed.status : "unreviewed";
            return {
              ...base,
              status: validStatus,
              memo: typeof parsed.memo === "string" ? parsed.memo.slice(0, 4000) : "",
              updated_at: parsed.updated_at || null,
              saved: true,
            };
          }
        }
      } catch (_) {
        // Storage unavailable or malformed entry: fall back to clean unreviewed state.
      }
      return base;
    });

    const available = items.length > 0;
    return {
      run_id: runId,
      available,
      progress: available ? computeReviewProgress(items) : null,
      items,
    };
  }

  function loadReviewsFromLocalStorage(runId) {
    return loadReviewsFromLocalStorageForFrames(runId, state.keyframes);
  }

  function renderKvList(el, pairs) {
    if (!el) return;
    el.innerHTML = pairs
      .map(([k, v]) => `<dt>${escapeHtml(k)}</dt><dd>${escapeHtml(v)}</dd>`)
      .join("");
  }

  function renderFinetuneSummaryPanel() {
    const panel = $("finetune-summary-panel");
    const scopeEl = $("finetune-scope-text");
    const contentEl = $("finetune-summary-content");
    const ft = state.manifest && state.manifest.finetune_benchmark_summary;
    if (!panel || !contentEl) return;
    if (!ft) {
      panel.classList.add("hidden");
      return;
    }
    panel.classList.remove("hidden");
    if (scopeEl) scopeEl.textContent = ft.scope || "";

    const rowsHtml = (ft.models || [])
      .map((m) => {
        const isV2 = m.model_id === "yolo11n_drive_v2_exp";
        const rowCls = isV2 ? ' class="ft-highlight-row"' : "";
        return `
          <tr${rowCls}>
            <td><strong>${escapeHtml(m.name)}</strong></td>
            <td>${fmtNum(m.map50, 4)}</td>
            <td><strong>${fmtNum(m.map50_95, 4)}</strong></td>
            <td>${fmtNum(m.precision_04, 4)} / <strong>${fmtNum(m.recall_04, 4)}</strong> / ${fmtNum(m.f1_04, 4)}</td>
            <td>${fmtVal(m.tp)} / ${fmtVal(m.fp)} / ${fmtVal(m.fn)}</td>
          </tr>
        `;
      })
      .join("");

    const limitsHtml = (ft.known_limitations || [])
      .map((item) => `<li>${escapeHtml(item)}</li>`)
      .join("");

    contentEl.innerHTML = `
      <div class="table-scroll">
        <table class="data-table">
          <thead>
            <tr>
              <th>모델 (미사용 test_v2 1,000장 · GT 12,264)</th>
              <th>mAP50</th>
              <th>mAP50-95</th>
              <th>conf=0.4 Micro P / R / F1</th>
              <th>conf=0.4 TP / FP / FN</th>
            </tr>
          </thead>
          <tbody>${rowsHtml}</tbody>
        </table>
      </div>
      <p class="stats-footnote">${escapeHtml(ft.not_official_benchmark_note || "")}</p>
      <ul class="limitations-list">${limitsHtml}</ul>
    `;
  }

  function renderModelSwitchBar() {
    const wrap = $("model-switch-buttons");
    if (!wrap) return;
    if (!state.runs || state.runs.length === 0) {
      wrap.innerHTML = "";
      return;
    }
    wrap.innerHTML = state.runs
      .map((run) => {
        const active = run.run_id === state.activeRunId;
        const expBadge = run.experimental
          ? '<span class="badge badge-amber">실험</span>'
          : '<span class="badge badge-blue">기본값</span>';
        const statsText =
          run.total_detections !== undefined && run.tracker_unique_ids !== undefined
            ? `탐지 ${fmtVal(run.total_detections)}건 · 관측 ID ${fmtVal(run.tracker_unique_ids)}개`
            : "";
        return `
          <button
            type="button"
            role="tab"
            aria-selected="${active ? "true" : "false"}"
            class="model-switch-btn${active ? " active" : ""}"
            data-run-id="${escapeHtml(run.run_id)}"
          >
            <div class="model-switch-btn-top">
              <strong>${escapeHtml(run.display_label || run.run_id)}</strong>
              ${expBadge}
            </div>
            <div class="model-switch-btn-sub">${escapeHtml(statsText)}</div>
          </button>
        `;
      })
      .join("");
  }

  function renderSourceMetaCard() {
    const m = state.manifest;
    if (!m) return;
    const src = m.sample_source || {};
    const detail = state.runDetail || {};
    const prov = detail.provenance || null;
    $("demo-format-badge").textContent = `데이터 v${m.demo_format_version || "2.0"}`;
    const pairs = [
      ["데이터 형식", `v${fmtVal(m.demo_format_version)}`],
      ["샘플 데이터셋", fmtVal(src.dataset)],
      ["라이선스", fmtVal(src.license)],
      ["공유 영상", fmtVal(src.filename)],
      ["원본 키프레임 공유", src.shared_raw_keyframes ? "5장 공유 (SHA-256 일치)" : "개별 저장"],
      ["저장 방식", "모델별 localStorage 분리"],
    ];
    if (prov) {
      pairs.splice(0, 0, ["YOLO 출처 실행", fmtVal(prov.yolo_source_run_id)]);
      pairs.splice(1, 0, ["Inkling 재생성 출처", fmtVal(prov.inkling_source_run_id)]);
    } else if (m.source_run_id) {
      pairs.splice(0, 0, ["출처 실행 ID", fmtVal(m.source_run_id)]);
    }
    renderKvList($("source-meta-dl"), pairs);
  }

  function renderRunsList() {
    const container = $("runs-list");
    $("runs-count").textContent = String(state.runs.length);
    if (state.runs.length === 0) {
      container.innerHTML = '<div class="empty-card">표시할 샘플 실행이 없습니다.</div>';
      return;
    }
    container.innerHTML = state.runs
      .map((run) => {
        const activeCls = run.run_id === state.activeRunId ? " active" : "";
        const modelBadge = run.experimental
          ? '<span class="badge badge-amber">주행 특화 v2 — 실험</span>'
          : '<span class="badge badge-blue">기본 모델</span>';
        const rp = run.review_progress;
        let reviewBadge = "";
        if (rp && rp.total_keyframes > 0) {
          const inPct = rp.status_input_pct ?? 0;
          const compPct = rp.completed_pct ?? 0;
          reviewBadge = `<span class="badge ${compPct >= 100 ? "badge-success" : "badge-slate"}">입력 ${fmtPct(inPct)} · 완료 ${fmtPct(compPct)}</span>`;
        }
        const failBadge =
          run.inkling_final_failed && run.inkling_final_failed > 0
            ? `<span class="badge badge-failed">설명 실패 ${run.inkling_final_failed}건</span>`
            : "";
        const timeLine =
          run.total_s !== null && run.total_s !== undefined
            ? `소요: ${fmtNum(run.total_s, 1, "s")}`
            : `YOLO ${fmtNum(run.yolo_step_s, 1, "s")} · Inkling ${fmtNum(run.inkling_step_s, 1, "s")} (분리 결합)`;
        return `
          <button type="button" class="run-item${activeCls}" data-run-id="${escapeHtml(run.run_id)}">
            <div class="run-item-top">
              <span class="run-id-text">${escapeHtml(run.short_label || run.run_id)}</span>
              <span class="inline-badges">
                ${modelBadge}
                ${failBadge}
                <span class="badge ${statusBadgeClass(run.status)}">${escapeHtml(statusDisplayLabel(run.status))}</span>
              </span>
            </div>
            <div class="run-item-meta">
              <span>영상: ${escapeHtml(run.video_name || "-")} ${reviewBadge}</span>
              <span>${escapeHtml(timeLine)}</span>
            </div>
          </button>
        `;
      })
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
    const yoloSum = modelMeta.yolo_summary || {};
    const inkMeta = modelMeta.inkling || null;
    const inkModel = (inkMeta && inkMeta.model) || {};
    const prov = detail.provenance || null;

    $("current-run-title").textContent = detail.display_label || detail.run_id || "-";
    $("current-run-subtitle").textContent = prov && prov.combined_artifacts
      ? `YOLO 출처: ${prov.yolo_source_run_id} · Inkling 재생성 출처: ${prov.inkling_source_run_id} · 데이터 v${detail.demo_format_version || state.demoFormatVersion}`
      : `사전 분석 시작: ${fmtTime(summary.started_at)} · 종료: ${fmtTime(summary.finished_at)} · 데이터 v${detail.demo_format_version || state.demoFormatVersion}`;

    const badges = [
      `<span id="demo-active-model-badge" class="badge ${detail.experimental ? "badge-amber" : "badge-blue"}">${escapeHtml(detail.short_label || detail.run_id)}</span>`,
      `<span class="badge ${statusBadgeClass(detail.status)}">${escapeHtml(statusDisplayLabel(detail.status))}</span>`,
    ];
    if (inkMeta && (inkMeta.final_failed_count ?? 0) > 0) {
      badges.push(`<span class="badge badge-failed">Inkling 최종 실패 ${inkMeta.final_failed_count}건</span>`);
    } else if (inkMeta && (inkMeta.retry_recovered_count ?? 0) > 0) {
      badges.push(`<span class="badge badge-amber">Inkling 재시도 복구 ${inkMeta.retry_recovered_count}건</span>`);
    }
    $("current-run-badges").innerHTML = badges.join("");

    const provBox = $("provenance-callout");
    if (provBox) {
      if (prov && prov.combined_artifacts) {
        provBox.classList.remove("hidden");
        const shaShort = prov.keyframes_sha256 ? String(prov.keyframes_sha256).slice(0, 16) : "-";
        provBox.innerHTML = `
          <strong>결합 산출물 출처 안내:</strong>
          YOLO 탐지·추적(<code>${escapeHtml(prov.yolo_source_run_id)}</code>)과
          출력 안정화 설정으로 재생성한 Inkling 설명(<code>${escapeHtml(prov.inkling_source_run_id)}</code>)을
          <code>keyframes.json</code> SHA-256(<code>${escapeHtml(shaShort)}...</code>) 일치 검증 후 결합했습니다.
          ${escapeHtml(prov.timing_note || "")}
        `;
      } else {
        provBox.classList.add("hidden");
        provBox.textContent = "";
      }
    }

    renderKvList($("video-meta-dl"), [
      ["샘플 경로", fmtVal(video.path)],
      ["해상도", video.width && video.height ? `${video.width} × ${video.height}` : "-"],
      ["FPS", fmtNum(video.fps, 4)],
      ["길이", fmtNum(video.duration_s, 3, "s")],
      ["프레임 수", fmtVal(video.frame_count)],
    ]);

    const yoloClasses = Array.isArray(yoloMeta.classes)
      ? yoloMeta.classes.join(", ")
      : yoloMeta.classes && typeof yoloMeta.classes === "object"
        ? Object.entries(yoloMeta.classes).map(([k, v]) => `${k}:${v}`).join(", ")
        : fmtVal(cfg.classes);

    const shaVal = yoloSum.weights_sha256 || yoloMeta.weights_sha256 || cfg.weights_sha256 || null;
    renderKvList($("yolo-config-dl"), [
      ["model_id / 버전", `${fmtVal(yoloSum.model_id || cfg.model_id)} / ${fmtVal(yoloSum.model_version || cfg.model_version)}`],
      ["weights", fmtVal(yoloMeta.weights || cfg.model)],
      ["SHA-256", shaVal ? `${String(shaVal).slice(0, 16)}...` : "미기록"],
      ["classes", yoloClasses || "-"],
      ["conf / iou", `${fmtVal(yoloMeta.conf ?? cfg.conf)} / ${fmtVal(yoloMeta.iou ?? cfg.iou)}`],
      ["imgsz / tracker", `${fmtVal(yoloMeta.imgsz ?? cfg.imgsz)} / ${fmtVal(yoloMeta.tracker || "bytetrack.yaml")}`],
    ]);

    const retryPolicy = (inkMeta && inkMeta.retry_policy) || null;
    const retryPolicyText = retryPolicy
      ? `최대 ${retryPolicy.max_retries_per_frame}회 / retry ${retryPolicy.retry_max_new_tokens} tok`
      : "미기록";
    renderKvList($("inkling-config-dl"), [
      ["model", fmtVal(inkModel.model_id || cfg.inkling_model)],
      ["max_model_len", fmtVal(inkModel.max_model_len ?? cfg.max_model_len)],
      ["gpu_util", fmtVal(inkModel.gpu_memory_utilization ?? cfg.gpu_memory_utilization)],
      ["max_new_tokens", fmtVal(inkModel.max_new_tokens ?? cfg.inkling_max_new_tokens)],
      ["재시도 정책", retryPolicyText],
      ["reasoning_effort", fmtVal(inkModel.reasoning_effort ?? cfg.reasoning_effort)],
    ]);

    const qBadges = [];
    if (inkMeta) {
      const firstOk = inkMeta.first_attempt_ok_count ?? 0;
      const retryOk = inkMeta.retry_recovered_count ?? 0;
      const finalFail = inkMeta.final_failed_count ?? 0;
      const truncCnt = inkMeta.truncated_count ?? 0;
      const failCnt = inkMeta.parse_failed_count ?? 0;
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
    }
    $("inkling-quality-badges").innerHTML = qBadges.join("");

    const steps = summary.steps || {};
    $("steps-grid").innerHTML = STEP_ORDER.map((stepKey) => {
      const s = steps[stepKey] || { status: "skipped", duration_s: null };
      const failedCls = s.status === "failed" || s.status === "error" ? " is-failed" : "";
      const rcText = s.returncode !== undefined && s.returncode !== null ? ` · rc=${s.returncode}` : "";
      const memText =
        s.memory_used_mib !== undefined && s.memory_used_mib !== null
          ? ` · ${s.memory_used_mib} MiB`
          : "";
      const srcNote = s.source_run_id ? `<div class="step-card-meta">출처: ${escapeHtml(s.source_run_id)}</div>` : "";
      const errHtml = s.error ? `<div class="step-card-error">${escapeHtml(s.error)}</div>` : "";
      return `
        <div class="step-card${failedCls}">
          <div class="step-card-title">${escapeHtml(STEP_LABELS[stepKey] || stepKey)}</div>
          <div><span class="badge ${statusBadgeClass(s.status)}">${escapeHtml(s.status || "-")}</span></div>
          <div class="step-card-meta">${fmtNum(s.duration_s, 3, "s")}${escapeHtml(rcText)}${escapeHtml(memText)}</div>
          ${srcNote}
          ${errHtml}
        </div>
      `;
    }).join("");

    const timing = summary.timing || {};
    const totalTimingStr =
      timing.total_s !== null && timing.total_s !== undefined
        ? fmtNum(timing.total_s, 3, "s")
        : "미산출 (분리 실행 결합 — 단계별 실측 참고)";
    renderKvList($("timing-dl"), [
      ["전체 연속 소요", totalTimingStr],
      ["YOLO 단계 (로드 / 추론)", `${fmtNum(timing.yolo_step_s, 3, "s")} (${fmtNum(timing.yolo_model_load_s, 3, "s")} / ${fmtNum(timing.yolo_inference_s, 3, "s")})`],
      ["Inkling 단계 (로드 / 추론)", `${fmtNum(timing.inkling_step_s, 3, "s")} (${fmtNum(timing.inkling_model_load_s, 3, "s")} / ${fmtNum(timing.inkling_inference_s, 3, "s")})`],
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
      container.innerHTML = '<div class="empty-card">통계 데이터가 없습니다.</div>';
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
        ? `클래스 변동 ID ${multiCount}개 (${pairText} 중복 집계${multiIdListText ? `: ${multiIdListText}` : ""}) — 고유 추적 ID ${sv.tracker_unique_ids}개는 트래커 관측치이며 실제 차량 대수나 IDF1/HOTA가 아닙니다.`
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
          <div class="stat-kpi-value" id="kpi-unique-ids">${fmtVal(sv.tracker_unique_ids)}</div>
          <div class="stat-kpi-sub">track_id 미부여 ${fmtVal(sv.detections_without_track_id ?? 0)}건</div>
        </div>
        <div class="stat-kpi">
          <div class="stat-kpi-label">탐지 프레임 / 총 탐지 건수</div>
          <div class="stat-kpi-value" id="kpi-total-dets">${fmtVal(sv.frames_with_detections)} / ${fmtVal(sv.total_detections)}</div>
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

      <div class="table-scroll">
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
      </div>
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

      const track =
        det.track_id !== null && det.track_id !== undefined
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

    const modelShort = (state.runDetail && state.runDetail.short_label) || state.activeRunId || "";
    const kfLabel = `${modelShort} · kf_${String(kf.index).padStart(2, "0")} · frame=${kf.frame_index} · t=${fmtNum(kf.time_s, 3, "s")}`;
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
        const track =
          det.track_id !== null && det.track_id !== undefined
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
      content.innerHTML = '<div class="empty-card">이 프레임에는 Inkling 분석 결과가 없습니다.</div>';
      return;
    }

    const resolution = ink.resolution || (
      ink.parse_status === "ok" && !ink.truncated && ink.status === "ok"
        ? "first_attempt_ok"
        : "failed_no_retry"
    );
    const attemptCount = ink.attempt_count || (Array.isArray(ink.attempts) ? ink.attempts.length : 1);
    const detIn = ink.detection_input || null;

    let resBadgeHtml = '<span id="inkling-resolution-badge" class="badge badge-slate">상태 미확인</span>';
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
        ${ink.prompt ? `
          <details class="raw-output-details">
            <summary>추론 입력 프롬프트 보기</summary>
            <pre class="raw-output-pre">${escapeHtml(ink.prompt)}</pre>
          </details>
        ` : ""}
      </div>
    `;
  }

  function syncFormFromActiveKeyframe() {
    const kf = state.keyframes[state.activeKfIdx];
    const saved = kf ? state.reviewsByFrame.get(kf.frame_index) : null;
    state.draftStatus = saved && saved.status ? saved.status : "unreviewed";
    state.draftMemo = saved && typeof saved.memo === "string" ? saved.memo : "";
    if (saved && saved.saved && saved.updated_at) {
      state.reviewSaveState = "saved";
      state.reviewSaveMessage = `이 브라우저에 저장 완료 (${fmtTime(saved.updated_at)})`;
    } else {
      state.reviewSaveState = "idle";
      state.reviewSaveMessage = "저장 대기 (이 브라우저에 저장)";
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
      const inCount = Number(progress.status_input_count ?? 0);
      const inPct = Number(progress.status_input_pct ?? 0);
      const compCount = Number(progress.completed_count ?? 0);
      const compPct = Number(progress.completed_pct ?? 0);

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
    }

    if (!rd || !rd.available || !kf) {
      targetLabel.textContent = state.activeRunId ? `${state.activeRunId} · 대표 프레임 없음` : "-";
      unavailableEl.classList.remove("hidden");
      formBody.classList.add("hidden");
      return;
    }

    const modelShort = (state.runDetail && state.runDetail.short_label) || state.activeRunId;
    targetLabel.textContent =
      `${modelShort} · kf_${String(kf.index).padStart(2, "0")} · frame_index=${kf.frame_index} · t=${fmtNum(kf.time_s, 3, "s")}`;
    unavailableEl.classList.add("hidden");
    formBody.classList.remove("hidden");
    renderHumanReviewControlsState();
  }

  function saveCurrentReview() {
    if (state.isSavingReview) return;
    const kf = state.keyframes[state.activeKfIdx];
    const runId = state.activeRunId;
    if (!runId || !kf || !state.reviewsData || !state.reviewsData.available) return;

    state.isSavingReview = true;
    state.reviewSaveState = "saving";
    state.reviewSaveMessage = "이 브라우저에 저장 중...";
    renderHumanReviewControlsState();

    const nowIso = new Date().toISOString();
    const record = {
      run_id: runId,
      demo_format_version: state.demoFormatVersion,
      keyframe_index: kf.index,
      frame_index: kf.frame_index,
      time_s: kf.time_s,
      status: state.draftStatus,
      memo: state.draftMemo,
      updated_at: nowIso,
      saved: true,
    };

    try {
      const key = frameStorageKey(runId, kf.frame_index);
      const serialized = JSON.stringify(record);
      window.localStorage.setItem(key, serialized);
      const readBack = window.localStorage.getItem(key);
      if (readBack !== serialized) {
        throw new Error("브라우저 저장소 쓰기 확인에 실패했습니다.");
      }

      state.reviewsByFrame.set(kf.frame_index, record);
      const items = (state.reviewsData.items || []).map((it) =>
        it.frame_index === kf.frame_index ? record : it
      );
      if (!items.some((it) => it.frame_index === kf.frame_index)) {
        items.push(record);
      }
      state.reviewsData.items = items;
      state.reviewsData.progress = computeReviewProgress(items);
      const runEntry = state.runs.find((r) => r.run_id === runId);
      if (runEntry) runEntry.review_progress = state.reviewsData.progress;

      state.draftStatus = record.status;
      state.draftMemo = record.memo;
      state.reviewSaveState = "saved";
      state.reviewSaveMessage = `이 브라우저에 저장 완료 (${fmtTime(record.updated_at)})`;

      renderRunsList();
      renderVideoAndKeyframes();
      renderHumanReviewPanel();
    } catch (err) {
      const reason = err && err.message ? err.message : "브라우저 저장소 접근 불가";
      state.reviewSaveState = "error";
      state.reviewSaveMessage = `저장 실패 (입력한 메모는 유지됩니다): ${reason}`;
      renderHumanReviewControlsState();
    } finally {
      state.isSavingReview = false;
      renderHumanReviewControlsState();
    }
  }

  function resetDemoReviews() {
    const runId = state.activeRunId;
    if (!runId) return;

    const prefix = storagePrefix(runId);
    try {
      const keysToRemove = [];
      for (let i = 0; i < window.localStorage.length; i += 1) {
        const k = window.localStorage.key(i);
        if (k && k.startsWith(prefix)) {
          keysToRemove.push(k);
        }
      }
      for (const kf of state.keyframes) {
        const fk = frameStorageKey(runId, kf.frame_index);
        if (!keysToRemove.includes(fk)) keysToRemove.push(fk);
      }
      for (const k of keysToRemove) {
        window.localStorage.removeItem(k);
      }

      state.reviewsData = loadReviewsFromLocalStorage(runId);
      state.reviewsByFrame = new Map(
        (state.reviewsData.items || []).map((it) => [it.frame_index, it])
      );
      const runEntry = state.runs.find((r) => r.run_id === runId);
      if (runEntry) runEntry.review_progress = state.reviewsData.progress;

      syncFormFromActiveKeyframe();
      state.reviewSaveState = "idle";
      state.reviewSaveMessage = "현재 모델의 체험 기록만 초기화했습니다 (다른 모델·기존 기록 유지)";
      renderRunsList();
      renderVideoAndKeyframes();
      renderHumanReviewPanel();
    } catch (err) {
      const reason = err && err.message ? err.message : "브라우저 저장소 접근 불가";
      state.reviewSaveState = "error";
      state.reviewSaveMessage = `초기화 실패: ${reason}`;
      renderHumanReviewControlsState();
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

  async function loadRunBundle(runEntry) {
    const runId = runEntry.run_id;
    if (state.bundleCache.has(runId)) {
      return state.bundleCache.get(runId);
    }
    const urls = runEntry.data_urls || {
      run_detail: "./data/run_detail.json",
      keyframes: "./data/keyframes.json",
      tracks: "./data/tracks.json",
    };
    const [detail, keyframes, tracks] = await Promise.all([
      fetchStaticJson(urls.run_detail),
      fetchStaticJson(urls.keyframes),
      fetchStaticJson(urls.tracks),
    ]);
    const bundle = {
      detail,
      keyframes: Array.isArray(keyframes) ? keyframes : [],
      tracks: Array.isArray(tracks) ? tracks : [],
    };
    state.bundleCache.set(runId, bundle);
    return bundle;
  }

  async function selectDemoRun(runId, preserveFrame) {
    const runEntry = state.runs.find((r) => r.run_id === runId);
    if (!runEntry) return;

    const prevKf = preserveFrame && state.keyframes[state.activeKfIdx]
      ? state.keyframes[state.activeKfIdx]
      : null;
    const prevFrameIndex = prevKf ? prevKf.frame_index : null;
    const prevIdx = state.activeKfIdx;

    const bundle = await loadRunBundle(runEntry);
    state.activeRunId = runId;
    state.runDetail = bundle.detail;
    state.keyframes = bundle.keyframes;
    state.tracksMap = new Map(bundle.tracks.map((t) => [t.track_id, t]));
    state.selectedDetIdx = null;

    state.reviewsData = loadReviewsFromLocalStorage(runId);
    state.reviewsByFrame = new Map(
      (state.reviewsData.items || []).map((it) => [it.frame_index, it])
    );
    runEntry.review_progress = state.reviewsData.progress;

    let targetIdx = 0;
    if (preserveFrame && prevFrameIndex !== null) {
      const matched = state.keyframes.findIndex((k) => k.frame_index === prevFrameIndex);
      targetIdx = matched >= 0 ? matched : Math.min(prevIdx, Math.max(0, state.keyframes.length - 1));
    }

    renderModelSwitchBar();
    renderSourceMetaCard();
    renderRunsList();
    renderMetaAndSteps();
    renderStatsPanel();
    renderVideoAndKeyframes();
    selectKeyframe(targetIdx, false);
  }

  function bindEvents() {
    const onRunSwitchClick = (ev) => {
      const btn = ev.target.closest("[data-run-id]");
      if (!btn) return;
      const runId = btn.dataset.runId;
      if (runId && runId !== state.activeRunId) {
        selectDemoRun(runId, true).catch((err) => {
          renderGlobalBanner(`모델 결과 전환 실패: ${err.message}`);
        });
      }
    };
    $("runs-list").addEventListener("click", onRunSwitchClick);
    const switchWrap = $("model-switch-buttons");
    if (switchWrap) switchWrap.addEventListener("click", onRunSwitchClick);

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

    $("review-reset-btn").addEventListener("click", () => {
      resetDemoReviews();
    });
  }

  async function init() {
    bindEvents();
    try {
      const manifest = await fetchStaticJson("./data/manifest.json");
      state.manifest = manifest;
      state.demoFormatVersion = String(manifest.demo_format_version || "1.0");
      state.runs = Array.isArray(manifest.runs) ? manifest.runs : [];
      if (state.runs.length === 0) {
        throw new Error("manifest.json에 표시할 실행 항목이 없습니다.");
      }

      renderFinetuneSummaryPanel();

      // Preload all bundles so sidebar progress & model switching are instantaneous.
      await Promise.all(
        state.runs.map(async (runEntry) => {
          const b = await loadRunBundle(runEntry);
          const rev = loadReviewsFromLocalStorageForFrames(runEntry.run_id, b.keyframes);
          runEntry.review_progress = rev.progress;
        })
      );

      const defaultId =
        manifest.default_run_id && state.runs.some((r) => r.run_id === manifest.default_run_id)
          ? manifest.default_run_id
          : state.runs[0].run_id;
      await selectDemoRun(defaultId, false);
    } catch (err) {
      renderGlobalBanner(`공개 데모 데이터 로드 실패: ${err.message}`);
      $("runs-list").innerHTML = '<div class="empty-card">샘플 데이터를 불러오지 못했습니다.</div>';
    }
  }

  document.addEventListener("DOMContentLoaded", init);
})();
