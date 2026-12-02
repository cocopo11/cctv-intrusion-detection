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
    demoFormatVersion: "1.0",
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
    const ver = state.demoFormatVersion || "1.0";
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

  function loadReviewsFromLocalStorage(runId) {
    const items = state.keyframes.map((kf) => {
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

  function renderKvList(el, pairs) {
    el.innerHTML = pairs
      .map(([k, v]) => `<dt>${escapeHtml(k)}</dt><dd>${escapeHtml(v)}</dd>`)
      .join("");
  }

  function renderSourceMetaCard() {
    const m = state.manifest;
    if (!m) return;
    const src = m.sample_source || {};
    $("demo-format-badge").textContent = `데이터 v${m.demo_format_version || "1.0"}`;
    $("banner-source-run").textContent = m.source_run_id || "-";
    renderKvList($("source-meta-dl"), [
      ["출처 실행 ID", fmtVal(m.source_run_id)],
      ["데이터 형식", `v${fmtVal(m.demo_format_version)}`],
      ["스키마 버전", fmtVal(m.pipeline_schema_version)],
      ["샘플 데이터셋", fmtVal(src.dataset)],
      ["라이선스", fmtVal(src.license)],
      ["저장 방식", "이 브라우저 (localStorage)"],
    ]);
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
        const rp = run.review_progress;
        let reviewBadge = "";
        if (rp && rp.total_keyframes > 0) {
          const inPct = rp.status_input_pct ?? 0;
          const compPct = rp.completed_pct ?? 0;
          reviewBadge = `<span class="badge ${compPct >= 100 ? "badge-success" : "badge-slate"}">입력 ${fmtPct(inPct)} · 완료 ${fmtPct(compPct)}</span>`;
        }
        return `
          <button type="button" class="run-item${activeCls}" data-run-id="${escapeHtml(run.run_id)}">
            <div class="run-item-top">
              <span class="run-id-text">${escapeHtml(run.run_id)}</span>
              <span class="inline-badges">
                <span class="badge ${statusBadgeClass(run.status)}">${escapeHtml(run.status)}</span>
              </span>
            </div>
            <div class="run-item-meta">
              <span>영상: ${escapeHtml(run.video_name || "-")} ${reviewBadge}</span>
              <span>사전 분석: ${escapeHtml(fmtTime(run.started_at))} · ${fmtNum(run.total_s, 1, "s")}</span>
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
    const inkMeta = modelMeta.inkling || null;
    const inkModel = (inkMeta && inkMeta.model) || {};

    $("current-run-title").textContent = detail.run_id || "-";
    $("current-run-subtitle").textContent =
      `사전 분석 시작: ${fmtTime(summary.started_at)} · 종료: ${fmtTime(summary.finished_at)} · 데이터 형식 v${detail.demo_format_version || state.demoFormatVersion}`;

    const badges = [
      `<span class="badge ${statusBadgeClass(detail.status)}">${escapeHtml(detail.status || "unknown")}</span>`,
      `<span class="badge badge-blue">사전 분석 샘플</span>`,
    ];
    $("current-run-badges").innerHTML = badges.join("");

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
        ? Object.values(yoloMeta.classes).join(", ")
        : fmtVal(cfg.classes);

    renderKvList($("yolo-config-dl"), [
      ["weights", fmtVal(yoloMeta.weights || cfg.model)],
      ["classes", yoloClasses || "-"],
      ["conf / iou", `${fmtVal(yoloMeta.conf ?? cfg.conf)} / ${fmtVal(yoloMeta.iou ?? cfg.iou)}`],
      ["imgsz", fmtVal(yoloMeta.imgsz ?? cfg.imgsz)],
      ["tracker", fmtVal(yoloMeta.tracker || "bytetrack.yaml")],
    ]);

    renderKvList($("inkling-config-dl"), [
      ["model", fmtVal(inkModel.model_id || cfg.inkling_model)],
      ["max_model_len", fmtVal(inkModel.max_model_len ?? cfg.max_model_len)],
      ["gpu_util", fmtVal(inkModel.gpu_memory_utilization ?? cfg.gpu_memory_utilization)],
      ["max_new_tokens", fmtVal(inkModel.max_new_tokens ?? cfg.inkling_max_new_tokens)],
      ["reasoning_effort", fmtVal(inkModel.reasoning_effort ?? cfg.reasoning_effort)],
    ]);

    const qBadges = [];
    if (inkMeta) {
      const truncCnt = inkMeta.truncated_count ?? 0;
      const failCnt = inkMeta.parse_failed_count ?? 0;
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
        ? `클래스 변동 ID ${multiCount}개 (${pairText} 중복 집계${multiIdListText ? `: ${multiIdListText}` : ""}) — 고유 추적 ID ${sv.tracker_unique_ids}개는 트래커 기준이며 실제 차량 대수가 아닙니다.`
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
        return `
          <button type="button" class="kf-btn${activeCls}" data-kf-index="${idx}">
            <img src="${escapeHtml(thumbUrl)}" alt="kf_${String(kf.index).padStart(2, "0")} 썸네일">
            <div class="kf-btn-title">kf_${String(kf.index).padStart(2, "0")} (${fmtVal(kf.detection_count)}건)</div>
            <div class="kf-btn-meta">t=${fmtNum(kf.time_s, 3, "s")} | frame=${fmtVal(kf.frame_index)}</div>
            <div class="kf-btn-badges">
              <span class="badge ${revCls}">${escapeHtml(revLabel)}</span>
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

    const badges = [
      `<span class="badge ${ink.parse_status === "ok" ? "badge-success" : "badge-amber"}">parse: ${escapeHtml(ink.parse_status)}</span>`,
      `<span class="badge badge-slate">finish: ${escapeHtml(ink.finish_reason || "-")}</span>`,
      `<span class="badge ${ink.truncated ? "badge-amber" : "badge-slate"}">truncated: ${ink.truncated ? "true (잘림 주의)" : "false"}</span>`,
      `<span class="badge badge-slate">tokens: ${fmtVal(ink.prompt_tokens)} → ${fmtVal(ink.generated_tokens)}</span>`,
      `<span class="badge badge-slate">${fmtNum(ink.inference_s, 3, "s")}</span>`,
    ];
    metaBadges.innerHTML = badges.join("");

    const obsText = ink.observation || "(파싱된 관찰 내용이 없습니다)";
    const revText = ink.review_notes || "(파싱된 검수 참고 의견이 없습니다)";

    content.innerHTML = `
      <div class="inkling-cards">
        <div class="inkling-card observation-card">
          <h3>관찰 내용 (모델 생성)</h3>
          <p>${escapeHtml(obsText)}</p>
        </div>
        <div class="inkling-card review-card">
          <h3>검수 참고 의견 — AI 제안, 사람 확인 필요</h3>
          <p>${escapeHtml(revText)}</p>
        </div>
        <details class="raw-output-details">
          <summary>출력 원문 (raw_output)</summary>
          <pre class="raw-output-pre">${escapeHtml(ink.raw_output || "(원문 없음)")}</pre>
        </details>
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

    targetLabel.textContent =
      `${state.activeRunId} · kf_${String(kf.index).padStart(2, "0")} · frame_index=${kf.frame_index} · t=${fmtNum(kf.time_s, 3, "s")}`;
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
      // Do NOT mark saved and preserve user's unsaved memo/status in the form.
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
      state.reviewSaveMessage = "이 데모의 체험 기록을 초기화했습니다 (이 브라우저에 저장)";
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

  function bindEvents() {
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
      const [manifest, detail, keyframes, tracks] = await Promise.all([
        fetchStaticJson("./data/manifest.json"),
        fetchStaticJson("./data/run_detail.json"),
        fetchStaticJson("./data/keyframes.json"),
        fetchStaticJson("./data/tracks.json"),
      ]);

      state.manifest = manifest;
      state.demoFormatVersion = String(manifest.demo_format_version || "1.0");
      state.runs = Array.isArray(manifest.runs) ? manifest.runs : [];
      state.activeRunId = detail.run_id || manifest.source_run_id;
      state.runDetail = detail;
      state.keyframes = Array.isArray(keyframes) ? keyframes : [];
      state.tracksMap = new Map(
        (Array.isArray(tracks) ? tracks : []).map((t) => [t.track_id, t])
      );

      state.reviewsData = loadReviewsFromLocalStorage(state.activeRunId);
      state.reviewsByFrame = new Map(
        (state.reviewsData.items || []).map((it) => [it.frame_index, it])
      );
      const runEntry = state.runs.find((r) => r.run_id === state.activeRunId);
      if (runEntry) runEntry.review_progress = state.reviewsData.progress;

      renderSourceMetaCard();
      renderRunsList();
      renderMetaAndSteps();
      renderStatsPanel();
      renderVideoAndKeyframes();
      selectKeyframe(0, false);
    } catch (err) {
      renderGlobalBanner(`공개 데모 데이터 로드 실패: ${err.message}`);
      $("runs-list").innerHTML = '<div class="empty-card">샘플 데이터를 불러오지 못했습니다.</div>';
    }
  }

  document.addEventListener("DOMContentLoaded", init);
})();
