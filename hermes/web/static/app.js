/*
 * Hermes web UI.
 *
 * The page talks to the local Hermes server through a small JSON API and
 * receives live agent events over Server-Sent Events (SSE). Every value that
 * comes from the model or the workspace is inserted with textContent or
 * escaped before rendering, never as raw HTML.
 */
(function () {
  "use strict";

  const TOKEN = document.querySelector('meta[name="hermes-token"]').content;
  const md = window.HermesMarkdown;
  const MUTATING = new Set(["write_file", "edit_file", "execute_shell", "write_memory"]);

  const $ = (id) => document.getElementById(id);
  const ui = {
    sessionList: $("session-list"),
    newSession: $("new-session"),
    title: $("session-title"),
    model: $("model-badge"),
    usage: $("usage"),
    mode: $("mode-select"),
    stop: $("stop"),
    banner: $("banner"),
    chat: $("chat"),
    empty: $("empty-state"),
    composer: $("composer"),
    input: $("input"),
    send: $("send"),
    timeline: $("timeline"),
    statCalls: $("stat-calls"),
    statTools: $("stat-tools"),
    statTokens: $("stat-tokens"),
    statCost: $("stat-cost"),
    fileTree: $("file-tree"),
    workspaceRoot: $("workspace-root"),
    viewer: $("file-viewer"),
    viewerPath: $("file-viewer-path"),
    viewerContent: $("file-viewer-content"),
  };

  const state = {
    info: null,
    sessionId: null,
    source: null,
    running: false,
    streaming: null, // {el, text, frame}
    thinking: null,
    tools: new Map(), // call_id -> chip element
    timelineRows: new Map(),
    calls: 0,
    toolCount: 0,
    pendingMode: null,
  };

  // --- helpers -----------------------------------------------------------

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = text;
    return node;
  }

  async function api(path, options) {
    const init = Object.assign({ headers: {} }, options || {});
    init.headers["X-Hermes-Token"] = TOKEN;
    if (init.body && typeof init.body !== "string") {
      init.headers["Content-Type"] = "application/json";
      init.body = JSON.stringify(init.body);
    }
    const response = await fetch(path, init);
    if (!response.ok) {
      let detail = response.statusText;
      try { detail = (await response.json()).detail || detail; } catch (_) { /* not JSON */ }
      throw new Error(detail);
    }
    return response.status === 204 ? null : response.json();
  }

  function formatTokens(n) {
    if (n >= 1e6) return (n / 1e6).toFixed(1) + "M";
    if (n >= 1e3) return (n / 1e3).toFixed(1) + "k";
    return String(n || 0);
  }
  function formatCost(c) {
    c = c || 0;
    return c < 1 ? "$" + c.toFixed(4) : "$" + c.toFixed(2);
  }
  function formatDuration(ms) {
    return ms >= 1000 ? (ms / 1000).toFixed(1) + "s" : ms + "ms";
  }
  function timeAgo(iso) {
    const seconds = (Date.now() - new Date(iso).getTime()) / 1000;
    if (seconds < 60) return "just now";
    if (seconds < 3600) return Math.floor(seconds / 60) + "m ago";
    if (seconds < 86400) return Math.floor(seconds / 3600) + "h ago";
    return Math.floor(seconds / 86400) + "d ago";
  }
  function clock(iso) {
    const date = iso ? new Date(iso) : new Date();
    return date.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
  }

  function describeCall(name, args) {
    args = args || {};
    if (name === "execute_shell") return args.command || "";
    if (name === "write_memory") return (args.content || "").length + " characters";
    if (args.path !== undefined) return args.path;
    if (name === "list_files") return ".";
    const keys = Object.keys(args);
    return keys.length ? JSON.stringify(args) : "";
  }

  function scrollChat(force) {
    const nearBottom = ui.chat.scrollHeight - ui.chat.scrollTop - ui.chat.clientHeight < 160;
    if (force || nearBottom) ui.chat.scrollTop = ui.chat.scrollHeight;
  }

  function showBanner(text, kind) {
    ui.banner.textContent = text;
    ui.banner.className = "banner " + (kind || "");
    ui.banner.hidden = !text;
  }

  // --- chat rendering ----------------------------------------------------

  function addMessage(role, content) {
    ui.empty.hidden = true;
    const wrapper = el("div", "message " + role);
    const body = el("div", "message-body");
    if (role === "user") body.textContent = content;
    else body.innerHTML = md.render(content);
    wrapper.appendChild(body);
    ui.chat.appendChild(wrapper);
    scrollChat(role === "user");
    return wrapper;
  }

  function addNote(text, kind) {
    ui.empty.hidden = true;
    const note = el("div", "note " + (kind || ""), text);
    ui.chat.appendChild(note);
    scrollChat();
    return note;
  }

  function showThinking() {
    hideThinking();
    const node = el("div", "thinking");
    node.append(el("span", "dot"), el("span", "dot"), el("span", "dot"));
    node.setAttribute("aria-label", "Hermes is thinking");
    ui.chat.appendChild(node);
    state.thinking = node;
    scrollChat();
  }
  function hideThinking() {
    if (state.thinking) state.thinking.remove();
    state.thinking = null;
  }

  function streamText(fragment) {
    hideThinking();
    if (!state.streaming) {
      const node = addMessage("assistant", "");
      node.classList.add("streaming");
      state.streaming = { el: node, text: "", frame: 0 };
    }
    const stream = state.streaming;
    stream.text += fragment;
    if (!stream.frame) {
      stream.frame = requestAnimationFrame(function () {
        stream.frame = 0;
        stream.el.querySelector(".message-body").innerHTML = md.render(stream.text);
        scrollChat();
      });
    }
  }

  function finishText(content) {
    hideThinking();
    if (state.streaming) {
      cancelAnimationFrame(state.streaming.frame);
      state.streaming.el.querySelector(".message-body").innerHTML = md.render(content);
      state.streaming.el.classList.remove("streaming");
      state.streaming = null;
    } else {
      addMessage("assistant", content);
    }
  }

  function toolChip(callId, name, args) {
    ui.empty.hidden = true;
    const chip = el("div", "tool running");
    const header = el("button", "tool-header");
    header.type = "button";
    header.append(
      el("span", "tool-status"),
      el("span", "tool-name", name),
      el("span", "tool-detail", describeCall(name, args)),
      el("span", "tool-time")
    );
    const details = el("div", "tool-details");
    details.hidden = true;
    if (name === "write_file" && args && typeof args.content === "string") {
      details.append(el("div", "label", "Content"), el("pre", "code", args.content));
    } else if (args && Object.keys(args).length) {
      details.append(el("div", "label", "Arguments"), el("pre", "code", JSON.stringify(args, null, 2)));
    }
    header.addEventListener("click", function () { details.hidden = !details.hidden; });
    chip.append(header, details);
    ui.chat.appendChild(chip);
    state.tools.set(callId, chip);
    scrollChat();
    return chip;
  }

  function finishTool(callId, ok, result, durationMs) {
    const chip = state.tools.get(callId);
    if (!chip) return;
    chip.classList.remove("running");
    chip.classList.add(ok ? "ok" : "failed");
    if (durationMs !== undefined && durationMs !== null) {
      chip.querySelector(".tool-time").textContent = formatDuration(durationMs);
    }
    if (result !== null && result !== undefined) {
      const details = chip.querySelector(".tool-details");
      details.append(el("div", "label", ok ? "Result" : "Error"), el("pre", "code", result));
      if (!ok) details.hidden = false;
    }
  }

  function renderDiff(text) {
    const pre = el("pre", "code diff");
    text.split("\n").forEach(function (line) {
      let cls = "";
      if (line.startsWith("+++") || line.startsWith("---")) cls = "diff-file";
      else if (line.startsWith("+")) cls = "diff-add";
      else if (line.startsWith("-")) cls = "diff-del";
      else if (line.startsWith("@@") || line.startsWith("\\")) cls = "diff-hunk";
      pre.appendChild(el("span", cls, line + "\n"));
    });
    return pre;
  }

  function approvalCard(request) {
    const card = el("div", "approval");
    card.dataset.requestId = request.request_id;
    const preview = request.preview || { kind: "text", title: request.tool, content: "" };
    const head = el("div", "approval-head");
    head.append(el("span", "approval-icon", "!"), el("span", "approval-title", preview.title));
    card.appendChild(head);

    if (preview.kind === "diff") card.appendChild(renderDiff(preview.content));
    else if (preview.kind === "command") card.appendChild(el("pre", "code command", "$ " + preview.content));
    else card.appendChild(el("pre", "code", preview.content));

    const feedback = el("input", "feedback");
    feedback.type = "text";
    feedback.placeholder = "Optional: tell Hermes what to do instead (sent if you deny)";
    const actions = el("div", "approval-actions");
    const approve = el("button", "button primary", "Approve");
    const always = el("button", "button", "Always allow " + request.tool);
    const deny = el("button", "button danger-outline", "Deny");
    [approve, always, deny].forEach(function (b) { b.type = "button"; });
    actions.append(approve, always, deny);
    card.append(feedback, actions);

    function answer(decision) {
      [approve, always, deny, feedback].forEach(function (b) { b.disabled = true; });
      api("/api/sessions/" + state.sessionId + "/approvals/" + request.request_id, {
        method: "POST",
        body: { decision: decision, feedback: feedback.value || null },
      }).catch(function (error) {
        [approve, always, deny, feedback].forEach(function (b) { b.disabled = false; });
        showBanner("Could not send your answer: " + error.message, "error");
      });
    }
    approve.addEventListener("click", function () { answer("approve"); });
    always.addEventListener("click", function () { answer("always"); });
    deny.addEventListener("click", function () { answer("deny"); });
    feedback.addEventListener("keydown", function (event) {
      if (event.key === "Enter") { event.preventDefault(); answer("deny"); }
    });

    ui.chat.appendChild(card);
    scrollChat(true);
    approve.focus({ preventScroll: true });
    if (document.hidden) document.title = "Approval needed · Hermes";
  }

  function resolveApproval(requestId, decision, feedback) {
    const card = ui.chat.querySelector('.approval[data-request-id="' + requestId + '"]');
    if (!card) return;
    card.classList.add("resolved", decision === "deny" ? "denied" : "approved");
    card.querySelectorAll("button, input").forEach(function (node) { node.disabled = true; });
    const labels = { approve: "Approved", always: "Approved (always for this tool)", deny: "Denied" };
    let text = labels[decision] || decision;
    if (feedback) text += " · “" + feedback + "”";
    card.querySelector(".approval-actions").replaceChildren(el("span", "approval-result", text));
    card.querySelector(".feedback").remove();
    document.title = "Hermes";
  }

  // --- activity timeline -------------------------------------------------

  function describeCompaction(e) {
    const parts = [];
    if (e.trimmed_results) parts.push("cleared " + e.trimmed_results + " old tool output" + (e.trimmed_results === 1 ? "" : "s"));
    if (e.summarized_messages) parts.push("summarised " + e.summarized_messages + " older message" + (e.summarized_messages === 1 ? "" : "s"));
    return parts.join(" and ") + " (~" + formatTokens(e.tokens_before) + " → ~" + formatTokens(e.tokens_after) + " tokens)";
  }

  function timelineRow(key, icon, label, detail, time, kind) {
    const row = el("li", "timeline-row " + (kind || ""));
    row.append(
      el("span", "timeline-icon", icon),
      el("div", "timeline-text"),
      el("span", "timeline-time", clock(time))
    );
    row.children[1].append(el("div", "timeline-label", label), el("div", "timeline-detail", detail || ""));
    ui.timeline.prepend(row);
    if (key) state.timelineRows.set(key, row);
    while (ui.timeline.children.length > 300) ui.timeline.lastChild.remove();
    return row;
  }
  function updateRow(key, detail, kind) {
    const row = state.timelineRows.get(key);
    if (!row) return;
    if (detail !== undefined) row.querySelector(".timeline-detail").textContent = detail;
    if (kind) row.classList.add(kind);
  }

  function updateStats(meta) {
    ui.statCalls.textContent = String(state.calls);
    ui.statTools.textContent = String(state.toolCount);
    if (meta) {
      ui.statTokens.textContent = formatTokens(meta.total_tokens);
      ui.statCost.textContent = formatCost(meta.cost_usd);
    }
  }

  // --- events ------------------------------------------------------------

  function applyMeta(meta) {
    if (!meta) return;
    ui.title.textContent = meta.title;
    ui.usage.textContent = meta.total_tokens
      ? formatTokens(meta.total_tokens) + " tokens · ≈" + formatCost(meta.cost_usd)
      : "";
    updateStats(meta);
    const item = ui.sessionList.querySelector('[data-id="' + meta.id + '"] .session-title');
    if (item) item.textContent = meta.title;
  }

  function setRunning(running) {
    state.running = running;
    ui.stop.hidden = !running;
    ui.send.disabled = running;
    ui.input.placeholder = running
      ? "Hermes is working…"
      : "Ask Hermes to do something…  (Enter to send, Shift+Enter for a new line)";
    if (!running) hideThinking();
  }

  // Applies an event to the timeline. Used for live events and for replaying
  // a saved session's trace.
  function timelineEvent(e) {
    switch (e.type) {
      case "turn_started":
        timelineRow(null, "❯", "Request", e.user_message.slice(0, 120), e.time, "turn");
        break;
      case "llm_call_started":
        break;
      case "llm_call_finished":
        state.calls += 1;
        timelineRow(null, "◆", e.purpose === "summary" ? "Context summary" : "Model call #" + e.step,
          formatTokens(e.input_tokens) + " in · " + formatTokens(e.output_tokens) + " out · " +
          formatDuration(e.duration_ms), e.time, "llm");
        break;
      case "tool_call_started":
        state.toolCount += 1;
        timelineRow("tool-" + e.call_id, "●", e.name, describeCall(e.name, e.arguments), e.time, "tool");
        break;
      case "tool_call_finished":
        updateRow("tool-" + e.call_id, undefined, e.ok ? "ok" : "failed");
        timelineRow(null, e.ok ? "✓" : "✗", e.name + (e.ok ? " finished" : " failed"),
          formatDuration(e.duration_ms) + " · " + (e.result || "").split("\n")[0].slice(0, 90), e.time,
          e.ok ? "ok" : "failed");
        break;
      case "approval_requested":
        timelineRow(null, "?", "Approval requested", e.preview.title, e.time, "approval");
        break;
      case "approval_resolved":
        timelineRow(null, e.decision === "deny" ? "✗" : "✓",
          e.decision === "deny" ? "Denied" : "Approved", e.feedback || "", e.time,
          e.decision === "deny" ? "failed" : "ok");
        break;
      case "context_compressed":
        timelineRow(null, "≡", "Context shortened", describeCompaction(e), e.time);
        break;
      case "context_warning":
        timelineRow(null, "!", "Context warning", e.message, e.time, "failed");
        break;
      case "turn_failed":
        timelineRow(null, "✗", "Turn failed", e.error, e.time, "failed");
        break;
      default:
        return;
    }
    updateStats();
  }

  function handleEvent(e) {
    if (e.session) applyMeta(e.session);
    timelineEvent(e);
    switch (e.type) {
      case "turn_started":
        setRunning(true);
        break;
      case "llm_call_started":
        showThinking();
        break;
      case "text_delta":
        streamText(e.text);
        break;
      case "assistant_message":
        finishText(e.content);
        break;
      case "tool_call_started":
        hideThinking();
        toolChip(e.call_id, e.name, e.arguments);
        break;
      case "approval_requested":
        approvalCard(e);
        break;
      case "approval_resolved":
        resolveApproval(e.request_id, e.decision, e.feedback);
        break;
      case "tool_call_finished":
        finishTool(e.call_id, e.ok, e.result, e.duration_ms);
        if (e.ok && MUTATING.has(e.name)) refreshFiles();
        break;
      case "context_compressed":
        addNote("Context: " + describeCompaction(e) + ".");
        break;
      case "context_warning":
        addNote(e.message, "warning");
        break;
      case "turn_finished":
        hideThinking();
        if (e.answer && (e.answer.startsWith("Stopped") )) addNote(e.answer, "warning");
        break;
      case "turn_failed":
      case "error":
        hideThinking();
        addNote((e.error || e.message), "error");
        break;
      case "idle":
        setRunning(false);
        loadSessions();
        break;
    }
  }

  function connect(sessionId) {
    if (state.source) state.source.close();
    const source = new EventSource("/api/sessions/" + encodeURIComponent(sessionId) +
      "/events?token=" + encodeURIComponent(TOKEN));
    source.onmessage = function (message) {
      if (state.sessionId !== sessionId) return;
      handleEvent(JSON.parse(message.data));
    };
    source.onopen = function () {
      if (ui.banner.classList.contains("connection")) showBanner("");
    };
    source.onerror = function () {
      showBanner("Connection to Hermes lost. Reconnecting…", "warning connection");
    };
    state.source = source;
  }

  // --- sessions ----------------------------------------------------------

  function resetView() {
    ui.chat.querySelectorAll(".message, .tool, .approval, .note, .thinking").forEach(function (n) { n.remove(); });
    ui.empty.hidden = false;
    ui.timeline.replaceChildren();
    state.tools.clear();
    state.timelineRows.clear();
    state.streaming = null;
    state.thinking = null;
    state.calls = 0;
    state.toolCount = 0;
    updateStats({ total_tokens: 0, cost_usd: 0 });
  }

  async function loadSessions() {
    let sessions;
    try { sessions = await api("/api/sessions"); } catch (error) { return; }
    ui.sessionList.replaceChildren();
    if (!sessions.length) {
      ui.sessionList.appendChild(el("div", "muted small pad", "No sessions yet."));
      return;
    }
    sessions.forEach(function (meta) {
      const item = el("div", "session-item" + (meta.id === state.sessionId ? " active" : ""));
      item.dataset.id = meta.id;
      item.tabIndex = 0;
      const text = el("div", "session-text");
      text.append(
        el("div", "session-title", meta.title),
        el("div", "session-meta", timeAgo(meta.updated_at) + " · " + formatTokens(meta.total_tokens) + " tokens")
      );
      const remove = el("button", "session-delete", "×");
      remove.type = "button";
      remove.title = "Delete session";
      remove.addEventListener("click", async function (event) {
        event.stopPropagation();
        if (!confirm("Delete “" + meta.title + "”? This cannot be undone.")) return;
        await api("/api/sessions/" + meta.id, { method: "DELETE" });
        if (meta.id === state.sessionId) newSession();
        loadSessions();
      });
      item.append(text, remove);
      item.addEventListener("click", function () { openSession(meta.id); });
      item.addEventListener("keydown", function (event) { if (event.key === "Enter") openSession(meta.id); });
      ui.sessionList.appendChild(item);
    });
  }

  async function openSession(sessionId) {
    let snapshot;
    try {
      snapshot = await api("/api/sessions/" + encodeURIComponent(sessionId));
    } catch (error) {
      showBanner("Could not open the session: " + error.message, "error");
      return;
    }
    state.sessionId = snapshot.session.id;
    history.replaceState(null, "", "#" + state.sessionId);
    resetView();
    renderSnapshot(snapshot);
    connect(state.sessionId);
    loadTrace(state.sessionId);
    ui.sessionList.querySelectorAll(".session-item").forEach(function (item) {
      item.classList.toggle("active", item.dataset.id === state.sessionId);
    });
  }

  function renderSnapshot(snapshot) {
    applyMeta(snapshot.session);
    ui.model.textContent = snapshot.provider + " · " + snapshot.model;
    ui.mode.value = snapshot.mode;
    snapshot.transcript.forEach(function (item) {
      if (item.kind === "user" || item.kind === "assistant") addMessage(item.kind, item.content);
      else if (item.kind === "note") addNote(item.content);
      else if (item.kind === "tool") {
        toolChip(item.call_id, item.name, item.arguments);
        if (item.ok !== null) finishTool(item.call_id, item.ok, item.result, null);
      }
    });
    snapshot.pending_approvals.forEach(approvalCard);
    setRunning(snapshot.running);
    if (snapshot.running) showThinking();
    scrollChat(true);
  }

  async function loadTrace(sessionId) {
    let trace;
    try { trace = await api("/api/sessions/" + encodeURIComponent(sessionId) + "/trace"); } catch (_) { return; }
    if (state.sessionId !== sessionId) return;
    trace.forEach(timelineEvent);
  }

  function newSession() {
    if (state.source) state.source.close();
    state.source = null;
    state.sessionId = null;
    history.replaceState(null, "", "#");
    resetView();
    setRunning(false);
    ui.title.textContent = "New session";
    ui.usage.textContent = "";
    if (state.info) {
      ui.model.textContent = state.info.provider + " · " + state.info.model;
      ui.mode.value = state.pendingMode || state.info.mode;
    }
    ui.sessionList.querySelectorAll(".session-item").forEach(function (i) { i.classList.remove("active"); });
    ui.input.focus();
  }

  async function send(text) {
    text = text.trim();
    if (!text || state.running) return;
    try {
      if (!state.sessionId) {
        const snapshot = await api("/api/sessions", { method: "POST" });
        state.sessionId = snapshot.session.id;
        history.replaceState(null, "", "#" + state.sessionId);
        if (state.pendingMode && state.pendingMode !== snapshot.mode) {
          await api("/api/sessions/" + state.sessionId, { method: "PATCH", body: { mode: state.pendingMode } });
        }
        connect(state.sessionId);
        await loadSessions();
      }
      addMessage("user", text);
      setRunning(true);
      showThinking();
      ui.input.value = "";
      autosize();
      await api("/api/sessions/" + state.sessionId + "/messages", { method: "POST", body: { content: text } });
    } catch (error) {
      setRunning(false);
      addNote("Could not send the message: " + error.message, "error");
    }
  }

  // --- files -------------------------------------------------------------

  let refreshTimer = 0;
  function refreshFiles() {
    clearTimeout(refreshTimer);
    refreshTimer = setTimeout(loadFiles, 250);
  }

  async function loadFiles() {
    let tree;
    try { tree = await api("/api/workspace/tree"); } catch (_) { return; }
    ui.workspaceRoot.textContent = tree.root;
    ui.fileTree.replaceChildren();
    if (!tree.entries.length) {
      ui.fileTree.appendChild(el("li", "muted small pad", "The workspace is empty."));
      return;
    }
    renderEntries(tree.entries, ui.fileTree);
  }

  function renderEntries(entries, parent) {
    entries.forEach(function (entry) {
      const item = el("li", "file-entry " + entry.type);
      const label = el("button", "file-label");
      label.type = "button";
      label.append(el("span", "file-icon", entry.type === "dir" ? "▸" : "•"), el("span", "file-name", entry.name));
      item.appendChild(label);
      if (entry.type === "dir") {
        const children = el("ul", "file-children");
        children.hidden = !!entry.collapsed;
        if (!entry.collapsed) label.querySelector(".file-icon").textContent = "▾";
        renderEntries(entry.children, children);
        label.addEventListener("click", function () {
          children.hidden = !children.hidden;
          label.querySelector(".file-icon").textContent = children.hidden ? "▸" : "▾";
        });
        item.appendChild(children);
      } else {
        label.addEventListener("click", function () { openFile(entry.path); });
      }
      parent.appendChild(item);
    });
  }

  async function openFile(path) {
    try {
      const file = await api("/api/workspace/file?path=" + encodeURIComponent(path));
      ui.viewerPath.textContent = file.path + (file.truncated ? " (truncated)" : "");
      ui.viewerContent.textContent = file.binary ? "(binary file, " + file.size + " bytes)" : file.content;
      ui.viewer.hidden = false;
    } catch (error) {
      showBanner("Could not open " + path + ": " + error.message, "error");
    }
  }

  // --- wiring ------------------------------------------------------------

  function autosize() {
    ui.input.style.height = "auto";
    ui.input.style.height = Math.min(ui.input.scrollHeight, 220) + "px";
  }

  ui.composer.addEventListener("submit", function (event) {
    event.preventDefault();
    send(ui.input.value);
  });
  ui.input.addEventListener("keydown", function (event) {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      send(ui.input.value);
    }
  });
  ui.input.addEventListener("input", autosize);
  ui.newSession.addEventListener("click", newSession);
  ui.stop.addEventListener("click", function () {
    if (state.sessionId) api("/api/sessions/" + state.sessionId + "/cancel", { method: "POST" });
  });
  ui.mode.addEventListener("change", async function () {
    state.pendingMode = ui.mode.value;
    if (!state.sessionId) return;
    try {
      await api("/api/sessions/" + state.sessionId, { method: "PATCH", body: { mode: ui.mode.value } });
    } catch (error) {
      showBanner("Could not change the mode: " + error.message, "error");
    }
  });
  document.querySelectorAll(".suggestion").forEach(function (button) {
    button.addEventListener("click", function () {
      ui.input.value = button.textContent;
      autosize();
      ui.input.focus();
    });
  });
  document.querySelectorAll(".tab").forEach(function (tab) {
    tab.addEventListener("click", function () {
      document.querySelectorAll(".tab").forEach(function (t) { t.classList.toggle("active", t === tab); });
      $("tab-activity").hidden = tab.dataset.tab !== "activity";
      $("tab-files").hidden = tab.dataset.tab !== "files";
      if (tab.dataset.tab === "files") loadFiles();
    });
  });
  $("refresh-files").addEventListener("click", loadFiles);
  $("file-viewer-close").addEventListener("click", function () { ui.viewer.hidden = true; });
  document.addEventListener("visibilitychange", function () {
    if (!document.hidden) document.title = "Hermes";
  });

  async function init() {
    try {
      state.info = await api("/api/info");
    } catch (error) {
      showBanner("Hermes is not reachable: " + error.message, "error");
      return;
    }
    if (state.info.sandbox_problem) showBanner(state.info.sandbox_problem, "warning");
    await loadSessions();
    const fromHash = location.hash.slice(1);
    if (fromHash) await openSession(fromHash);
    else newSession();
  }

  init();
})();
