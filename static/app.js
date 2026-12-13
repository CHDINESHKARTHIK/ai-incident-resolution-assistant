(() => {
  "use strict";

  const MAX_UPLOAD_BYTES = 5 * 1024 * 1024;
  const SVG_NS = "http://www.w3.org/2000/svg";

  const state = {
    uploadedDocs: [],
    isUploading: false,
    isAnalyzing: false,
    isAnalyzingDiagnostics: false,
    lastIncident: null,
  };

  const els = {
    backendStatus: document.getElementById("backend-status"),
    backendStatusText: document.getElementById("backend-status-text"),
    dropZone: document.getElementById("drop-zone"),
    fileInput: document.getElementById("sop-file-input"),
    browseBtn: document.getElementById("browse-sop-btn"),
    sopCountBadge: document.getElementById("sop-count-badge"),
    uploadProgress: document.getElementById("upload-progress"),
    uploadProgressLabel: document.getElementById("upload-progress-label"),
    uploadFeedback: document.getElementById("upload-feedback"),
    uploadedContainer: document.getElementById("uploaded-sops-container"),
    uploadedList: document.getElementById("uploaded-sops-list"),
    resolveForm: document.getElementById("resolve-form"),
    incidentIdInput: document.getElementById("incident-id"),
    incidentDescInput: document.getElementById("incident-description"),
    resolveFeedback: document.getElementById("resolve-feedback"),
    analyzeHint: document.getElementById("analyze-hint"),
    analyzeBtn: document.getElementById("analyze-btn"),
    analyzeBtnLabel: document.getElementById("analyze-btn-label"),
    guidanceSection: document.getElementById("guidance-section"),
    guidanceSubtitle: document.getElementById("guidance-subtitle"),
    guidanceIncidentBadge: document.getElementById("guidance-incident-badge"),
    guidanceStatusBadge: document.getElementById("guidance-status-badge"),
    guidanceBody: document.getElementById("guidance-body"),
    evidenceSection: document.getElementById("evidence-section"),
    evidenceCountBadge: document.getElementById("evidence-count-badge"),
    evidenceList: document.getElementById("evidence-list"),
    diagnosticSection: document.getElementById("diagnostic-section"),
    diagnosticContextBadge: document.getElementById("diagnostic-context-badge"),
    diagnosticForm: document.getElementById("diagnostic-form"),
    commandContextInput: document.getElementById("command-context"),
    diagnosticOutputInput: document.getElementById("diagnostic-output"),
    diagnosticProgress: document.getElementById("diagnostic-progress"),
    diagnosticFeedback: document.getElementById("diagnostic-feedback"),
    analyzeDiagnosticsBtn: document.getElementById("analyze-diagnostics-btn"),
    analyzeDiagnosticsBtnLabel: document.getElementById("analyze-diagnostics-btn-label"),
    followupGuidanceSection: document.getElementById("followup-guidance-section"),
    followupGuidanceSubtitle: document.getElementById("followup-guidance-subtitle"),
    followupIncidentBadge: document.getElementById("followup-incident-badge"),
    followupStatusBadge: document.getElementById("followup-status-badge"),
    followupGuidanceBody: document.getElementById("followup-guidance-body"),
    followupEvidenceSection: document.getElementById("followup-evidence-section"),
    followupEvidenceCountBadge: document.getElementById("followup-evidence-count-badge"),
    followupEvidenceList: document.getElementById("followup-evidence-list"),
  };

  function createSvgIcon(paths, className) {
    const svg = document.createElementNS(SVG_NS, "svg");
    svg.setAttribute("viewBox", "0 0 24 24");
    svg.setAttribute("fill", "none");
    svg.setAttribute("stroke", "currentColor");
    svg.setAttribute("stroke-width", "1.8");
    svg.setAttribute("stroke-linecap", "round");
    svg.setAttribute("stroke-linejoin", "round");
    svg.setAttribute("aria-hidden", "true");
    if (className) {
      svg.setAttribute("class", className);
    }
    for (const def of paths) {
      const node = document.createElementNS(SVG_NS, def.tag);
      for (const [attr, val] of Object.entries(def.attrs)) {
        node.setAttribute(attr, val);
      }
      svg.appendChild(node);
    }
    return svg;
  }

  function createFileSvg(className) {
    return createSvgIcon(
      [
        { tag: "path", attrs: { d: "M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z" } },
        { tag: "polyline", attrs: { points: "14 2 14 8 20 8" } },
      ],
      className
    );
  }

  function createChevronSvg(className) {
    return createSvgIcon(
      [{ tag: "polyline", attrs: { points: "6 9 12 15 18 9" } }],
      className
    );
  }

  function showAlert(el, message, type) {
    el.textContent = message;
    el.className = `alert alert-${type}`;
    el.hidden = false;
  }

  function hideAlert(el) {
    el.textContent = "";
    el.hidden = true;
  }

  function extractApiErrorDetail(payload, fallbackMessage) {
    if (!payload) {
      return fallbackMessage;
    }
    if (typeof payload.detail === "string" && payload.detail.trim()) {
      return payload.detail;
    }
    if (Array.isArray(payload.detail) && payload.detail.length > 0) {
      const messages = payload.detail
        .map((item) => (item && typeof item.msg === "string" ? item.msg : ""))
        .filter(Boolean);
      if (messages.length > 0) {
        return messages.join(" ");
      }
    }
    return fallbackMessage;
  }

  function updateDiagnosticButtonState() {
    const disabled = !state.lastIncident || state.isAnalyzingDiagnostics;
    els.analyzeDiagnosticsBtn.disabled = disabled;

    if (state.isAnalyzingDiagnostics) {
      els.analyzeDiagnosticsBtn.classList.add("btn-loading");
      els.analyzeDiagnosticsBtnLabel.textContent = "Analyzing Diagnostics...";
      els.diagnosticProgress.hidden = false;
    } else {
      els.analyzeDiagnosticsBtn.classList.remove("btn-loading");
      els.analyzeDiagnosticsBtnLabel.textContent = "Analyze Diagnostic Output";
      els.diagnosticProgress.hidden = true;
    }
  }

  function updateAnalyzeButtonState() {
    const hasSop = state.uploadedDocs.length > 0;
    els.analyzeBtn.disabled = !hasSop || state.isUploading || state.isAnalyzing;

    if (state.isAnalyzing) {
      els.analyzeBtn.classList.add("btn-loading");
      els.analyzeBtnLabel.textContent = "Analyzing Incident...";
    } else {
      els.analyzeBtn.classList.remove("btn-loading");
      els.analyzeBtnLabel.textContent = "Analyze Incident";
    }

    if (!hasSop) {
      els.analyzeHint.textContent = "Upload at least one SOP PDF to enable incident analysis.";
    } else {
      const totalChunks = state.uploadedDocs.reduce((sum, doc) => sum + Number(doc.chunks || 0), 0);
      els.analyzeHint.textContent =
        `Ready to analyze against ${state.uploadedDocs.length} SOP${state.uploadedDocs.length === 1 ? "" : "s"} (${totalChunks} chunks indexed).`;
    }
  }

  async function checkBackendHealth() {
    try {
      const response = await fetch("/health", { method: "GET" });
      if (!response.ok) {
        throw new Error("Health endpoint returned non-200 status");
      }
      const data = await response.json();
      if (data && data.status === "healthy") {
        els.backendStatus.className = "status-pill status-connected";
        els.backendStatusText.textContent = "Backend Connected";
        return;
      }
      throw new Error("Unexpected health payload");
    } catch (_err) {
      els.backendStatus.className = "status-pill status-disconnected";
      els.backendStatusText.textContent = "Backend Unavailable";
    }
  }

  function renderUploadedSops() {
    const count = state.uploadedDocs.length;
    els.sopCountBadge.textContent = `${count} SOP${count === 1 ? "" : "s"} loaded`;

    if (count === 0) {
      els.uploadedContainer.hidden = true;
      els.uploadedList.replaceChildren();
      updateAnalyzeButtonState();
      return;
    }

    els.uploadedContainer.hidden = false;
    const fragment = document.createDocumentFragment();

    for (const doc of state.uploadedDocs) {
      const li = document.createElement("li");
      li.className = "uploaded-sop-item";

      const main = document.createElement("div");
      main.className = "uploaded-sop-main";
      main.appendChild(createFileSvg("uploaded-sop-icon"));

      const nameSpan = document.createElement("span");
      nameSpan.className = "uploaded-sop-name";
      nameSpan.textContent = doc.filename;
      main.appendChild(nameSpan);

      const meta = document.createElement("div");
      meta.className = "uploaded-sop-meta";

      const pagesBadge = document.createElement("span");
      pagesBadge.className = "meta-badge";
      pagesBadge.textContent = `${doc.pages} ${doc.pages === 1 ? "page" : "pages"}`;

      const chunksBadge = document.createElement("span");
      chunksBadge.className = "meta-badge";
      chunksBadge.textContent = `${doc.chunks} ${doc.chunks === 1 ? "chunk" : "chunks"}`;

      const statusBadge = document.createElement("span");
      statusBadge.className = "meta-badge meta-badge-success";
      statusBadge.textContent = doc.status || "uploaded";

      meta.append(pagesBadge, chunksBadge, statusBadge);
      li.append(main, meta);
      fragment.appendChild(li);
    }

    els.uploadedList.replaceChildren(fragment);
    updateAnalyzeButtonState();
  }

  async function handleFileUpload(file) {
    if (!file || state.isUploading) {
      return;
    }

    hideAlert(els.uploadFeedback);

    if (!file.name.toLowerCase().endsWith(".pdf")) {
      showAlert(els.uploadFeedback, "Only PDF files (.pdf) are accepted.", "error");
      return;
    }

    if (file.size === 0) {
      showAlert(els.uploadFeedback, "The selected PDF file is empty.", "error");
      return;
    }

    if (file.size > MAX_UPLOAD_BYTES) {
      showAlert(els.uploadFeedback, "File size exceeds the 5 MB upload limit.", "error");
      return;
    }

    state.isUploading = true;
    els.dropZone.classList.add("is-uploading");
    els.uploadProgressLabel.textContent = `Uploading and indexing "${file.name}"...`;
    els.uploadProgress.hidden = false;
    updateAnalyzeButtonState();

    try {
      const formData = new FormData();
      formData.append("file", file);

      const response = await fetch("/upload-sop", {
        method: "POST",
        body: formData,
      });

      let payload = null;
      try {
        payload = await response.json();
      } catch (_jsonErr) {
        payload = null;
      }

      if (!response.ok) {
        const detail = payload && typeof payload.detail === "string"
          ? payload.detail
          : "Failed to upload and process the PDF.";
        showAlert(els.uploadFeedback, detail, "error");
        return;
      }

      state.uploadedDocs.push(payload);
      renderUploadedSops();
      showAlert(
        els.uploadFeedback,
        `Uploaded "${payload.filename}" (${payload.pages} pages, ${payload.chunks} chunks indexed).`,
        "success"
      );
    } catch (_err) {
      showAlert(
        els.uploadFeedback,
        "Unable to reach the backend while uploading the PDF.",
        "error"
      );
    } finally {
      state.isUploading = false;
      els.dropZone.classList.remove("is-uploading");
      els.uploadProgress.hidden = true;
      els.fileInput.value = "";
      updateAnalyzeButtonState();
    }
  }

  function appendFormattedInlineText(container, text) {
    const tokenPattern = /(\*\*[^*]+\*\*|`[^`]+`)/g;
    let lastIndex = 0;
    let match;

    while ((match = tokenPattern.exec(text)) !== null) {
      if (match.index > lastIndex) {
        container.appendChild(document.createTextNode(text.slice(lastIndex, match.index)));
      }
      const token = match[0];
      if (token.startsWith("**") && token.endsWith("**")) {
        const strong = document.createElement("strong");
        strong.className = "guidance-strong";
        strong.textContent = token.slice(2, -2);
        container.appendChild(strong);
      } else if (token.startsWith("`") && token.endsWith("`")) {
        const code = document.createElement("code");
        code.className = "inline-code";
        code.textContent = token.slice(1, -1);
        container.appendChild(code);
      }
      lastIndex = tokenPattern.lastIndex;
    }

    if (lastIndex < text.length) {
      container.appendChild(document.createTextNode(text.slice(lastIndex)));
    }
  }

  function classifyGuidanceSection(headingText) {
    const lower = headingText.toLowerCase();
    if (lower.includes("observation")) {
      return "guidance-block-section guidance-block-observations";
    }
    if (lower.includes("interpretation")) {
      return "guidance-block-section guidance-block-interpretation";
    }
    if (lower.includes("documented") || lower.includes("sop") || lower.includes("fact")) {
      return "guidance-block-section guidance-block-facts";
    }
    if (lower.includes("evidence gap") || lower.includes("still needed") || lower.includes("information")) {
      return "guidance-block-section guidance-block-gaps";
    }
    if (lower.includes("suggestion") || lower.includes("diagnostic") || lower.includes("next") || lower.includes("action")) {
      return "guidance-block-section guidance-block-suggestions";
    }
    return "guidance-block-section";
  }

  function parseSectionHeading(line) {
    const hashMatch = line.match(/^#{1,4}\s+(.+)$/);
    if (hashMatch) {
      return hashMatch[1].replace(/\*\*/g, "").replace(/:$/, "").trim();
    }
    const boldNumberedMatch = line.match(/^\*\*(\d+\.\s+[^*]+?):?\*\*$/);
    if (boldNumberedMatch) {
      return boldNumberedMatch[1].trim();
    }
    const plainNumberedHeading = line.match(
      /^(\d+\.\s+(?:Diagnostic Observations|Interpretation of Diagnostic Output|Documented Facts from SOP Evidence|Recommended Next Safe Read-Only Steps|Evidence Gaps \/ Information Still Needed)):?$/i
    );
    if (plainNumberedHeading) {
      return plainNumberedHeading[1].trim();
    }
    return null;
  }

  function renderGuidanceText(rawGuidance, targetBodyEl) {
    const container = document.createDocumentFragment();
    const lines = String(rawGuidance || "").split(/\r?\n/);

    let currentSection = null;
    let currentList = null;
    let currentListTag = null;

    function getTargetContainer() {
      return currentSection || container;
    }

    function flushList() {
      if (currentList) {
        getTargetContainer().appendChild(currentList);
        currentList = null;
        currentListTag = null;
      }
    }

    for (const rawLine of lines) {
      const line = rawLine.trim();

      if (!line) {
        flushList();
        continue;
      }

      if (/^---+$/.test(line)) {
        flushList();
        const hr = document.createElement("hr");
        hr.className = "guidance-divider";
        container.appendChild(hr);
        currentSection = null;
        continue;
      }

      const headingText = parseSectionHeading(line);
      if (headingText) {
        flushList();
        const sectionBox = document.createElement("div");
        sectionBox.className = classifyGuidanceSection(headingText);

        const headingEl = document.createElement("h3");
        headingEl.className = "guidance-heading";
        headingEl.textContent = headingText;
        sectionBox.appendChild(headingEl);

        container.appendChild(sectionBox);
        currentSection = sectionBox;
        continue;
      }

      const orderedMatch = line.match(/^\d+\.\s+(.+)$/);
      if (orderedMatch) {
        if (currentListTag !== "ol") {
          flushList();
          currentList = document.createElement("ol");
          currentList.className = "guidance-list";
          currentListTag = "ol";
        }
        const li = document.createElement("li");
        appendFormattedInlineText(li, orderedMatch[1]);
        currentList.appendChild(li);
        continue;
      }

      const bulletMatch = line.match(/^[-*]\s+(.+)$/);
      if (bulletMatch) {
        if (currentListTag !== "ul") {
          flushList();
          currentList = document.createElement("ul");
          currentList.className = "guidance-list";
          currentListTag = "ul";
        }
        const li = document.createElement("li");
        appendFormattedInlineText(li, bulletMatch[1]);
        currentList.appendChild(li);
        continue;
      }

      flushList();
      const p = document.createElement("p");
      p.className = "guidance-paragraph";
      appendFormattedInlineText(p, line);
      getTargetContainer().appendChild(p);
    }

    flushList();
    targetBodyEl.replaceChildren(container);
  }

  function renderEvidenceSources(sources, targetSectionEl, targetListEl, targetCountBadgeEl) {
    const count = Array.isArray(sources) ? sources.length : 0;
    targetCountBadgeEl.textContent = `${count} ${count === 1 ? "source" : "sources"}`;

    if (count === 0) {
      targetSectionEl.hidden = true;
      targetListEl.replaceChildren();
      return;
    }

    const fragment = document.createDocumentFragment();

    sources.forEach((src, index) => {
      const details = document.createElement("details");
      details.className = "evidence-item";
      if (index === 0) {
        details.open = true;
      }

      const summary = document.createElement("summary");
      summary.className = "evidence-summary";

      const left = document.createElement("div");
      left.className = "evidence-summary-left";
      left.appendChild(createFileSvg("evidence-file-icon"));

      const filenameSpan = document.createElement("span");
      filenameSpan.className = "evidence-filename";
      filenameSpan.textContent = src.filename || "unknown.pdf";
      left.appendChild(filenameSpan);

      const meta = document.createElement("div");
      meta.className = "evidence-summary-meta";

      const pageBadge = document.createElement("span");
      pageBadge.className = "meta-badge";
      pageBadge.textContent = `Page ${src.page}`;

      const chunkBadge = document.createElement("span");
      chunkBadge.className = "meta-badge meta-badge-mono";
      chunkBadge.textContent = `Chunk #${src.chunk_id}`;

      const scoreBadge = document.createElement("span");
      scoreBadge.className = "score-badge";
      const scoreNum = Number(src.similarity_score || 0);
      scoreBadge.textContent = `Similarity ${scoreNum.toFixed(3)}`;

      meta.append(pageBadge, chunkBadge, scoreBadge, createChevronSvg("chevron-icon"));
      summary.append(left, meta);

      const content = document.createElement("div");
      content.className = "evidence-content";

      const pre = document.createElement("pre");
      pre.className = "evidence-text";
      pre.textContent = src.text || "";

      content.appendChild(pre);
      details.append(summary, content);
      fragment.appendChild(details);
    });

    targetListEl.replaceChildren(fragment);
    targetSectionEl.hidden = false;
  }

  function renderPanelResponse(
    data,
    {
      sectionEl,
      subtitleEl,
      incidentBadgeEl,
      statusBadgeEl,
      bodyEl,
      evidenceSectionEl,
      evidenceListEl,
      evidenceCountBadgeEl,
      insufficientSubtitle,
      defaultSuccessSubtitle,
    }
  ) {
    sectionEl.hidden = false;

    if (data.incident_id) {
      incidentBadgeEl.textContent = data.incident_id;
      incidentBadgeEl.hidden = false;
    } else {
      incidentBadgeEl.textContent = "";
      incidentBadgeEl.hidden = true;
    }

    if (data.status === "insufficient_evidence") {
      statusBadgeEl.textContent = "insufficient_evidence";
      statusBadgeEl.className = "meta-badge meta-badge-warning";
      subtitleEl.textContent = insufficientSubtitle;

      const notice = document.createElement("div");
      notice.className = "insufficient-box";
      notice.textContent =
        data.message || "Insufficient SOP evidence found for the supplied input.";
      bodyEl.replaceChildren(notice);
      renderEvidenceSources([], evidenceSectionEl, evidenceListEl, evidenceCountBadgeEl);
      return;
    }

    statusBadgeEl.textContent = data.status || "guidance_generated";
    statusBadgeEl.className = "meta-badge meta-badge-success";
    subtitleEl.textContent = data.message || defaultSuccessSubtitle;

    renderGuidanceText(data.guidance || "", bodyEl);
    renderEvidenceSources(
      data.sources || [],
      evidenceSectionEl,
      evidenceListEl,
      evidenceCountBadgeEl
    );
  }

  function renderResolveResponse(data, submittedIncidentId, submittedDescription) {
    renderPanelResponse(data, {
      sectionEl: els.guidanceSection,
      subtitleEl: els.guidanceSubtitle,
      incidentBadgeEl: els.guidanceIncidentBadge,
      statusBadgeEl: els.guidanceStatusBadge,
      bodyEl: els.guidanceBody,
      evidenceSectionEl: els.evidenceSection,
      evidenceListEl: els.evidenceList,
      evidenceCountBadgeEl: els.evidenceCountBadge,
      insufficientSubtitle: "No matching SOP evidence met retrieval thresholds",
      defaultSuccessSubtitle: "Troubleshooting guidance generated from retrieved SOP evidence.",
    });

    state.lastIncident = {
      incidentId: data.incident_id ?? submittedIncidentId ?? null,
      description: submittedDescription,
      guidance: data.guidance || null,
    };

    els.diagnosticContextBadge.textContent =
      state.lastIncident.incidentId || "Active Incident";
    els.diagnosticSection.hidden = false;
    hideAlert(els.diagnosticFeedback);
    els.followupGuidanceSection.hidden = true;
    els.followupEvidenceSection.hidden = true;
    updateDiagnosticButtonState();
  }

  function renderFollowupResponse(data) {
    renderPanelResponse(data, {
      sectionEl: els.followupGuidanceSection,
      subtitleEl: els.followupGuidanceSubtitle,
      incidentBadgeEl: els.followupIncidentBadge,
      statusBadgeEl: els.followupStatusBadge,
      bodyEl: els.followupGuidanceBody,
      evidenceSectionEl: els.followupEvidenceSection,
      evidenceListEl: els.followupEvidenceList,
      evidenceCountBadgeEl: els.followupEvidenceCountBadge,
      insufficientSubtitle: "No matching SOP evidence met retrieval thresholds for the diagnostic output",
      defaultSuccessSubtitle:
        "Follow-up troubleshooting guidance generated from diagnostic output and SOP evidence.",
    });
  }

  async function handleResolveSubmit(event) {
    event.preventDefault();
    if (state.isAnalyzing || state.uploadedDocs.length === 0) {
      return;
    }

    hideAlert(els.resolveFeedback);

    const description = els.incidentDescInput.value.trim();
    if (!description) {
      showAlert(
        els.resolveFeedback,
        "Please enter an incident description before running analysis.",
        "error"
      );
      els.incidentDescInput.focus();
      return;
    }

    const incidentId = els.incidentIdInput.value.trim();
    const requestBody = {
      incident_id: incidentId || null,
      description,
      top_k: 3,
    };

    state.isAnalyzing = true;
    updateAnalyzeButtonState();

    try {
      const response = await fetch("/resolve", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify(requestBody),
      });

      let payload = null;
      try {
        payload = await response.json();
      } catch (_jsonErr) {
        payload = null;
      }

      if (!response.ok) {
        const detail = extractApiErrorDetail(
          payload,
          "Incident analysis failed. Please verify backend availability and try again."
        );
        showAlert(els.resolveFeedback, detail, "error");
        return;
      }

      renderResolveResponse(payload, incidentId || null, description);
    } catch (_err) {
      showAlert(
        els.resolveFeedback,
        "Unable to reach the backend service for incident analysis.",
        "error"
      );
    } finally {
      state.isAnalyzing = false;
      updateAnalyzeButtonState();
    }
  }

  async function handleDiagnosticSubmit(event) {
    event.preventDefault();
    if (state.isAnalyzingDiagnostics || !state.lastIncident) {
      return;
    }

    hideAlert(els.diagnosticFeedback);

    const diagnosticOutput = els.diagnosticOutputInput.value.trim();
    if (!diagnosticOutput) {
      showAlert(
        els.diagnosticFeedback,
        "Please paste diagnostic output before running follow-up analysis.",
        "error"
      );
      els.diagnosticOutputInput.focus();
      return;
    }

    const commandContext = els.commandContextInput.value.trim();
    const requestBody = {
      incident_id: state.lastIncident.incidentId,
      description: state.lastIncident.description,
      command_context: commandContext || null,
      diagnostic_output: diagnosticOutput,
      previous_guidance: state.lastIncident.guidance || null,
      top_k: 3,
    };

    state.isAnalyzingDiagnostics = true;
    updateDiagnosticButtonState();

    try {
      const response = await fetch("/analyze-diagnostics", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify(requestBody),
      });

      let payload = null;
      try {
        payload = await response.json();
      } catch (_jsonErr) {
        payload = null;
      }

      if (!response.ok) {
        const detail = extractApiErrorDetail(
          payload,
          "Diagnostic analysis failed. Your input has been preserved so you can retry."
        );
        showAlert(els.diagnosticFeedback, detail, "error");
        return;
      }

      renderFollowupResponse(payload);
    } catch (_err) {
      showAlert(
        els.diagnosticFeedback,
        "Unable to reach the backend service. Your diagnostic output is preserved so you can retry.",
        "error"
      );
    } finally {
      state.isAnalyzingDiagnostics = false;
      updateDiagnosticButtonState();
    }
  }

  function wireEvents() {
    els.browseBtn.addEventListener("click", (event) => {
      event.stopPropagation();
      if (!state.isUploading) {
        els.fileInput.click();
      }
    });

    els.dropZone.addEventListener("click", () => {
      if (!state.isUploading) {
        els.fileInput.click();
      }
    });

    els.dropZone.addEventListener("keydown", (event) => {
      if ((event.key === "Enter" || event.key === " ") && !state.isUploading) {
        event.preventDefault();
        els.fileInput.click();
      }
    });

    els.fileInput.addEventListener("change", () => {
      const file = els.fileInput.files && els.fileInput.files[0];
      if (file) {
        handleFileUpload(file);
      }
    });

    els.dropZone.addEventListener("dragover", (event) => {
      event.preventDefault();
      if (!state.isUploading) {
        els.dropZone.classList.add("is-dragover");
      }
    });

    els.dropZone.addEventListener("dragleave", () => {
      els.dropZone.classList.remove("is-dragover");
    });

    els.dropZone.addEventListener("drop", (event) => {
      event.preventDefault();
      els.dropZone.classList.remove("is-dragover");
      if (state.isUploading) {
        return;
      }
      const file = event.dataTransfer && event.dataTransfer.files && event.dataTransfer.files[0];
      if (file) {
        handleFileUpload(file);
      }
    });

    els.resolveForm.addEventListener("submit", handleResolveSubmit);
    els.diagnosticForm.addEventListener("submit", handleDiagnosticSubmit);
  }

  document.addEventListener("DOMContentLoaded", () => {
    wireEvents();
    updateAnalyzeButtonState();
    updateDiagnosticButtonState();
    checkBackendHealth();
  });
})();
