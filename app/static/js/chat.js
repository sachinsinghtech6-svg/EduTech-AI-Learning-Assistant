"use strict";

document.addEventListener("DOMContentLoaded", () => {
  const root = document.querySelector("[data-chat-root]");
  if (!root) return;

  const messagesPanel = root.querySelector("[data-chat-messages]");
  const initialEmptyState = root.querySelector("[data-chat-empty]");
  const composer = root.querySelector("[data-chat-form]");
  const questionInput = root.querySelector("[data-question-input]");
  const sendButton = root.querySelector("[data-send-button]");
  const countLabel = root.querySelector("[data-character-count]");
  const inputError = root.querySelector("[data-input-error]");
  const alertBox = root.querySelector("[data-chat-alert]");
  const generationStatus = root.querySelector("[data-generation-status]");
  const conversationList = root.querySelector("[data-conversation-list]");
  const conversationStatus = root.querySelector("[data-conversation-status]");
  const sidebar = root.querySelector("#chatHistory");
  const historyToggle = root.querySelector("[data-history-toggle]");
  const previewBase = root.dataset.previewBase || "/documents/";
  const maxQuestionChars = Number(root.dataset.maxQuestionChars) || 2000;
  const safeEmptyState = initialEmptyState ? initialEmptyState.cloneNode(true) : null;

  let activeConversationId = root.dataset.activeConversation || null;
  let csrfToken = null;
  let isSending = false;
  let currentMessages = [];
  let retryTurn = null;

  class ChatApiError extends Error {
    constructor(message, status, code) {
      super(message);
      this.status = status;
      this.code = code;
    }
  }

  function randomUuid() {
    if (window.crypto && typeof window.crypto.randomUUID === "function") {
      return window.crypto.randomUUID();
    }
    const bytes = new Uint8Array(16);
    if (window.crypto && typeof window.crypto.getRandomValues === "function") {
      window.crypto.getRandomValues(bytes);
    } else {
      for (let index = 0; index < bytes.length; index += 1) bytes[index] = Math.floor(Math.random() * 256);
    }
    bytes[6] = (bytes[6] & 0x0f) | 0x40;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;
    const hex = Array.from(bytes, (value) => value.toString(16).padStart(2, "0")).join("");
    return `${hex.slice(0, 8)}-${hex.slice(8, 12)}-${hex.slice(12, 16)}-${hex.slice(16, 20)}-${hex.slice(20)}`;
  }

  async function readJson(response) {
    try {
      return await response.json();
    } catch (_error) {
      return null;
    }
  }

  async function requestJson(url, options = {}) {
    let response;
    try {
      response = await fetch(url, {
        credentials: "same-origin",
        cache: "no-store",
        ...options,
        headers: { Accept: "application/json", ...(options.headers || {}) },
      });
    } catch (_error) {
      throw new ChatApiError("A network error interrupted the request. Check your connection and try again.", 0, "network_error");
    }
    const payload = await readJson(response);
    if (!response.ok) {
      const error = payload && payload.error ? payload.error : {};
      throw new ChatApiError(
        error.message || "EduTech could not complete that request. Please try again.",
        response.status,
        error.code || "request_failed",
      );
    }
    return payload || {};
  }

  async function getCsrfToken(forceRefresh = false) {
    if (csrfToken && !forceRefresh) return csrfToken;
    const payload = await requestJson(root.dataset.csrfUrl);
    if (!payload.csrf_token) throw new ChatApiError("Your session token could not be refreshed. Sign in again.", 401, "csrf_missing");
    csrfToken = payload.csrf_token;
    return csrfToken;
  }

  function clearAlert() {
    if (!alertBox) return;
    alertBox.replaceChildren();
    alertBox.hidden = true;
    alertBox.className = "chat-alert";
  }

  function showAlert(message, options = {}) {
    if (!alertBox) return;
    clearAlert();
    alertBox.classList.add(options.kind === "info" ? "is-info" : "is-error");
    const copy = document.createElement("p");
    copy.className = "chat-alert-copy";
    copy.textContent = message;
    alertBox.append(copy);

    if (options.signIn) {
      const link = document.createElement("a");
      link.className = "btn btn-sm btn-outline-primary";
      link.href = root.dataset.loginUrl;
      link.textContent = "Sign in again";
      alertBox.append(link);
    } else if (options.retry) {
      const button = document.createElement("button");
      button.className = "btn btn-sm btn-outline-primary";
      button.type = "button";
      button.textContent = "Retry question";
      button.addEventListener("click", () => {
        if (retryTurn) sendTurn(retryTurn, true);
      });
      alertBox.append(button);
    }
    alertBox.hidden = false;
  }

  function setExpiredSession(message) {
    showAlert(message || "Your sign-in session has expired. Sign in to continue.", { signIn: true });
  }

  function setInputError(message) {
    if (!inputError) return;
    inputError.textContent = message || "";
    inputError.hidden = !message;
    if (message && questionInput) questionInput.setAttribute("aria-invalid", "true");
    else if (questionInput) questionInput.removeAttribute("aria-invalid");
  }

  function updateSendState() {
    if (sendButton) sendButton.disabled = isSending || !questionInput.value.trim();
    if (countLabel) countLabel.textContent = `${questionInput.value.length} / ${maxQuestionChars}`;
  }

  function safeId(value) {
    return String(value).replace(/[^a-zA-Z0-9_-]/g, "-");
  }

  function displayTime(value) {
    if (!value) return "";
    const date = new Date(value);
    if (Number.isNaN(date.getTime())) return "";
    return new Intl.DateTimeFormat(undefined, { month: "short", day: "numeric" }).format(date);
  }

  function emptyMessagePanel() {
    currentMessages = [];
    messagesPanel.replaceChildren();
    if (safeEmptyState) messagesPanel.append(safeEmptyState.cloneNode(true));
  }

  function appendInline(parent, text, messageId) {
    const tokenPattern = /(\[S\d+\]|`[^`\n]+`|\*\*[^*\n]+\*\*|~~[^~\n]+~~|\*[^*\n]+\*)/g;
    const parts = text.split(tokenPattern);
    parts.forEach((part) => {
      if (!part) return;
      if (/^\[S\d+\]$/.test(part)) {
        const button = document.createElement("button");
        button.type = "button";
        button.className = "inline-citation";
        button.textContent = part;
        button.dataset.openSource = part.slice(1, -1);
        button.dataset.messageId = safeId(messageId);
        button.setAttribute("aria-label", `Show source ${part.slice(1, -1)}`);
        parent.append(button);
      } else if (part.startsWith("`") && part.endsWith("`")) {
        const code = document.createElement("code");
        code.textContent = part.slice(1, -1);
        parent.append(code);
      } else if (part.startsWith("**") && part.endsWith("**")) {
        const strong = document.createElement("strong");
        strong.textContent = part.slice(2, -2);
        parent.append(strong);
      } else if (part.startsWith("~~") && part.endsWith("~~")) {
        const deleted = document.createElement("del");
        deleted.textContent = part.slice(2, -2);
        parent.append(deleted);
      } else if (part.startsWith("*") && part.endsWith("*")) {
        const emphasis = document.createElement("em");
        emphasis.textContent = part.slice(1, -1);
        parent.append(emphasis);
      } else {
        parent.append(document.createTextNode(part));
      }
    });
  }

  function renderMarkdown(container, markdown, messageId) {
    const lines = String(markdown || "").replace(/\r\n?/g, "\n").split("\n");
    let paragraph = [];
    let list = null;
    let listType = null;
    let codeLines = null;

    const flushParagraph = () => {
      if (!paragraph.length) return;
      const block = document.createElement("p");
      block.className = "answer-paragraph";
      paragraph.forEach((line, index) => {
        if (index) block.append(document.createElement("br"));
        appendInline(block, line, messageId);
      });
      container.append(block);
      paragraph = [];
    };
    const flushList = () => {
      list = null;
      listType = null;
    };
    const flushCode = () => {
      if (!codeLines) return;
      const pre = document.createElement("pre");
      pre.className = "answer-code-block";
      const code = document.createElement("code");
      code.textContent = codeLines.join("\n");
      pre.append(code);
      container.append(pre);
      codeLines = null;
    };

    lines.forEach((line) => {
      if (/^\s*```/.test(line)) {
        flushParagraph();
        flushList();
        if (codeLines) flushCode();
        else codeLines = [];
        return;
      }
      if (codeLines) {
        codeLines.push(line);
        return;
      }
      if (!line.trim()) {
        flushParagraph();
        flushList();
        return;
      }

      const heading = /^(#{1,4})\s+(.+)$/.exec(line);
      if (heading) {
        flushParagraph();
        flushList();
        const level = Math.min(4, heading[1].length + 1);
        const element = document.createElement(`h${level}`);
        element.className = "answer-heading";
        appendInline(element, heading[2], messageId);
        container.append(element);
        return;
      }

      const unordered = /^\s*[-*]\s+(.+)$/.exec(line);
      const ordered = /^\s*\d+[.)]\s+(.+)$/.exec(line);
      const requestedType = unordered ? "ul" : (ordered ? "ol" : null);
      if (requestedType) {
        flushParagraph();
        if (listType !== requestedType) {
          flushList();
          list = document.createElement(requestedType);
          list.className = "answer-list";
          listType = requestedType;
          container.append(list);
        }
        const item = document.createElement("li");
        appendInline(item, (unordered || ordered)[1], messageId);
        list.append(item);
        return;
      }
      flushList();
      paragraph.push(line);
    });

    flushParagraph();
    flushList();
    flushCode();
  }

  function addCitationCards(messageElement, citations, messageId) {
    if (!Array.isArray(citations) || !citations.length) return;
    const section = document.createElement("section");
    section.className = "citation-section";
    const heading = document.createElement("h3");
    heading.className = "citation-section-title";
    heading.textContent = `Sources (${citations.length})`;
    section.append(heading);

    citations.forEach((source) => {
      if (!source || typeof source.source_id !== "string") return;
      const details = document.createElement("details");
      details.className = "citation-card";
      details.id = `message-${safeId(messageId)}-source-${safeId(source.source_id)}`;
      const summary = document.createElement("summary");
      const label = document.createElement("span");
      label.className = "citation-label";
      label.textContent = source.source_id;
      const title = document.createElement("span");
      title.className = "citation-title";
      title.textContent = String(source.filename || "Study document");
      const page = document.createElement("span");
      page.className = "citation-page";
      page.textContent = source.page !== undefined && source.page !== null ? `Page ${source.page}` : "Page unavailable";
      summary.append(label, title, page);
      details.append(summary);

      const body = document.createElement("div");
      body.className = "citation-card-body";
      const excerpt = document.createElement("blockquote");
      excerpt.className = "citation-excerpt";
      excerpt.textContent = String(source.excerpt || "No excerpt was saved for this source.");
      body.append(excerpt);
      if (Number.isInteger(Number(source.document_id)) && Number(source.document_id) > 0) {
        const pageStart = Number.parseInt(String(source.page || "1").split(/[–-]/)[0], 10) || 1;
        const base = previewBase.endsWith("/") ? previewBase : `${previewBase}/`;
        const previewUrl = new URL(`${base}${Number(source.document_id)}/preview`, window.location.origin);
        previewUrl.searchParams.set("page", String(pageStart));
        const link = document.createElement("a");
        link.className = "citation-preview-link";
        link.href = previewUrl.href;
        link.dataset.previewLink = "true";
        link.textContent = "Open protected page preview";
        body.append(link);
      }
      const sourceStatus = document.createElement("p");
      sourceStatus.className = "citation-preview-status";
      sourceStatus.setAttribute("role", "status");
      sourceStatus.setAttribute("aria-live", "polite");
      body.append(sourceStatus);
      details.append(body);
      section.append(details);
    });
    if (section.querySelector(".citation-card")) messageElement.append(section);
  }

  function buildMessage(message, index) {
    const role = message.role === "user" ? "user" : "assistant";
    const messageId = message.id ?? `local-${Date.now()}-${index}`;
    const article = document.createElement("article");
    article.className = `chat-message chat-message-${role}`;
    article.dataset.messageId = safeId(messageId);

    const header = document.createElement("div");
    header.className = "chat-message-header";
    const speaker = document.createElement("span");
    speaker.className = "chat-message-speaker";
    speaker.textContent = role === "user" ? "You" : "EduTech";
    header.append(speaker);
    if (message.created_at) {
      const time = document.createElement("time");
      time.className = "chat-message-time";
      time.dateTime = String(message.created_at);
      time.textContent = displayTime(message.created_at);
      header.append(time);
    }
    article.append(header);

    if (role === "user") {
      const bubble = document.createElement("div");
      bubble.className = "user-message-bubble";
      bubble.textContent = String(message.content || "");
      article.append(bubble);
      return article;
    }

    const answer = document.createElement("div");
    answer.className = "assistant-answer";
    renderMarkdown(answer, message.content, messageId);
    article.append(answer);

    if (message.retrieval && message.retrieval.context_used === false) {
      const note = document.createElement("p");
      note.className = "insufficient-context-note";
      note.textContent = "No relevant passage was found in your processed PDFs for this question.";
      article.append(note);
    }
    addCitationCards(article, message.citations, messageId);
    return article;
  }

  function renderMessages(messages) {
    currentMessages = Array.isArray(messages) ? messages : [];
    messagesPanel.replaceChildren();
    if (!currentMessages.length) {
      if (safeEmptyState) messagesPanel.append(safeEmptyState.cloneNode(true));
      return;
    }
    currentMessages.forEach((message, index) => {
      if (message.role !== "user" && message.role !== "assistant") return;
      messagesPanel.append(buildMessage(message, index));
    });
    messagesPanel.scrollTop = messagesPanel.scrollHeight;
  }

  function updateUrl(conversationId) {
    const url = new URL(root.dataset.chatUrl, window.location.origin);
    if (conversationId) url.searchParams.set("conversation_id", String(conversationId));
    window.history.replaceState({}, "", `${url.pathname}${url.search}`);
  }

  function renderConversationList(conversations) {
    conversationList.replaceChildren();
    if (!Array.isArray(conversations) || !conversations.length) {
      const empty = document.createElement("p");
      empty.className = "conversation-list-empty";
      empty.textContent = "Your saved chats will appear here.";
      conversationList.append(empty);
      conversationStatus.textContent = "No conversations yet.";
      return;
    }
    conversationStatus.textContent = `${conversations.length} saved conversation${conversations.length === 1 ? "" : "s"}`;
    conversations.forEach((conversation) => {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "conversation-item";
      button.dataset.conversationId = String(conversation.id);
      button.classList.toggle("is-active", String(conversation.id) === String(activeConversationId));
      button.setAttribute("aria-current", String(conversation.id) === String(activeConversationId) ? "true" : "false");

      const title = document.createElement("span");
      title.className = "conversation-item-title";
      title.textContent = String(conversation.title || "New conversation");
      const meta = document.createElement("span");
      meta.className = "conversation-item-meta";
      const count = Number(conversation.message_count) || 0;
      meta.textContent = `${displayTime(conversation.updated_at)}${count ? ` · ${Math.ceil(count / 2)} turn${count > 2 ? "s" : ""}` : ""}`;
      button.append(title, meta);
      conversationList.append(button);
    });
  }

  async function loadConversationList() {
    conversationStatus.textContent = "Loading conversations…";
    try {
      const data = await requestJson(root.dataset.conversationsUrl);
      renderConversationList(data.conversations || []);
    } catch (error) {
      if (error.status === 401) {
        setExpiredSession();
        conversationStatus.textContent = "Sign in to load conversations.";
        return;
      }
      conversationStatus.textContent = "Could not load conversations.";
      showAlert(error.message, { retry: false });
    }
  }

  async function openConversation(conversationId, options = {}) {
    const id = Number(conversationId);
    if (!Number.isInteger(id) || id < 1) return;
    clearAlert();
    activeConversationId = String(id);
    if (options.updateUrl !== false) updateUrl(id);
    renderConversationListFromCurrentSelection();
    messagesPanel.setAttribute("aria-busy", "true");
    messagesPanel.replaceChildren();
    const loading = document.createElement("p");
    loading.className = "chat-loading-history";
    loading.textContent = "Opening your saved conversation…";
    messagesPanel.append(loading);
    try {
      const payload = await requestJson(`${root.dataset.conversationBase}${id}/messages`);
      renderMessages(payload.messages || []);
      if (window.matchMedia("(max-width: 767.98px)").matches) closeHistoryDrawer();
      questionInput.focus({ preventScroll: true });
    } catch (error) {
      if (error.status === 401) setExpiredSession();
      else if (error.status === 404) showAlert("This conversation is no longer available.");
      else showAlert(error.message, { retry: false });
      activeConversationId = null;
      updateUrl(null);
      emptyMessagePanel();
    } finally {
      messagesPanel.removeAttribute("aria-busy");
      loadConversationList();
    }
  }

  function renderConversationListFromCurrentSelection() {
    conversationList.querySelectorAll(".conversation-item").forEach((item) => {
      const selected = item.dataset.conversationId === String(activeConversationId);
      item.classList.toggle("is-active", selected);
      item.setAttribute("aria-current", selected ? "true" : "false");
    });
  }

  function closeHistoryDrawer() {
    if (!sidebar || !historyToggle) return;
    sidebar.classList.remove("is-open");
    sidebar.setAttribute("aria-hidden", "true");
    sidebar.inert = true;
    historyToggle.setAttribute("aria-expanded", "false");
  }

  function appendLocalTurn(question, result) {
    const timestamp = new Date().toISOString();
    const next = [
      ...currentMessages,
      { id: `local-user-${Date.now()}`, role: "user", content: question, created_at: timestamp },
      {
        id: `local-assistant-${Date.now() + 1}`,
        role: "assistant",
        content: result.answer,
        citations: result.citations || [],
        retrieval: result.retrieval || {},
        model_identifier: result.model_identifier,
        created_at: timestamp,
      },
    ];
    renderMessages(next);
  }

  async function postTurn(turn, refreshedCsrf = false) {
    const url = activeConversationId
      ? `${root.dataset.createUrl}${activeConversationId}/messages`
      : root.dataset.createUrl;
    const token = await getCsrfToken(refreshedCsrf);
    const response = await fetch(url, {
      method: "POST",
      credentials: "same-origin",
      cache: "no-store",
      headers: {
        Accept: "application/json",
        "Content-Type": "application/json",
        "X-CSRFToken": token,
        "Idempotency-Key": turn.key,
      },
      body: JSON.stringify({ question: turn.question }),
    }).catch(() => {
      throw new ChatApiError("A network error interrupted the request. Check your connection and retry.", 0, "network_error");
    });
    const payload = await readJson(response);
    if (!response.ok) {
      const details = payload && payload.error ? payload.error : {};
      const error = new ChatApiError(
        details.message || "EduTech could not complete that request. Please try again.",
        response.status,
        details.code || "request_failed",
      );
      if (error.code === "csrf_failed" && !refreshedCsrf) {
        csrfToken = null;
        return postTurn(turn, true);
      }
      throw error;
    }
    return payload;
  }

  async function sendTurn(turn, isRetry = false) {
    if (isSending) return;
    isSending = true;
    retryTurn = turn;
    clearAlert();
    setInputError("");
    generationStatus.hidden = false;
    questionInput.disabled = true;
    sendButton.disabled = true;
    sendButton.setAttribute("aria-busy", "true");

    try {
      const result = await postTurn(turn);
      if (!result || !result.success || !result.conversation_id || typeof result.answer !== "string") {
        throw new ChatApiError("The assistant returned an incomplete response. Retry the question.", 502, "invalid_response");
      }
      activeConversationId = String(result.conversation_id);
      updateUrl(activeConversationId);
      retryTurn = null;
      questionInput.value = "";
      updateSendState();
      appendLocalTurn(turn.question, result);
      await loadConversationList();
      try {
        const saved = await requestJson(`${root.dataset.conversationBase}${activeConversationId}/messages`);
        renderMessages(saved.messages || []);
      } catch (_historyError) {
        // Keep the successful answer on screen if a follow-up history refresh fails.
      }
    } catch (error) {
      if (error.status === 401) {
        setExpiredSession();
        retryTurn = null;
      } else if (error.code === "question_too_long" || error.code === "empty_question") {
        setInputError(error.message);
        retryTurn = null;
      } else {
        const mayRetry = error.status === 0 || error.status === 408 || error.status === 429 || error.status >= 500;
        showAlert(error.message, { retry: mayRetry });
      }
      if (isRetry && error.status === 0) {
        // The same idempotency key remains available for another attempt.
        retryTurn = turn;
      }
    } finally {
      isSending = false;
      generationStatus.hidden = true;
      questionInput.disabled = false;
      sendButton.removeAttribute("aria-busy");
      updateSendState();
      if (!questionInput.value.trim()) questionInput.focus({ preventScroll: true });
    }
  }

  function createNewChat() {
    activeConversationId = null;
    retryTurn = null;
    clearAlert();
    setInputError("");
    questionInput.value = "";
    updateUrl(null);
    updateSendState();
    emptyMessagePanel();
    renderConversationListFromCurrentSelection();
    closeHistoryDrawer();
    questionInput.focus({ preventScroll: true });
  }

  conversationList.addEventListener("click", (event) => {
    const item = event.target.closest("[data-conversation-id]");
    if (item) openConversation(item.dataset.conversationId);
  });

  root.querySelector("[data-new-chat]").addEventListener("click", createNewChat);
  if (historyToggle) {
    const isMobile = window.matchMedia("(max-width: 767.98px)").matches;
    sidebar.setAttribute("aria-hidden", String(isMobile));
    sidebar.inert = isMobile;
    historyToggle.addEventListener("click", () => {
      const open = sidebar.classList.toggle("is-open");
      sidebar.setAttribute("aria-hidden", open ? "false" : "true");
      sidebar.inert = !open;
      historyToggle.setAttribute("aria-expanded", String(open));
      if (open) conversationList.querySelector(".conversation-item")?.focus();
    });
    window.addEventListener("resize", () => {
      if (!window.matchMedia("(max-width: 767.98px)").matches) {
        sidebar.classList.remove("is-open");
        sidebar.removeAttribute("aria-hidden");
        sidebar.inert = false;
        historyToggle.setAttribute("aria-expanded", "false");
      } else if (!sidebar.classList.contains("is-open")) {
        sidebar.setAttribute("aria-hidden", "true");
        sidebar.inert = true;
      }
    });
  }

  messagesPanel.addEventListener("click", async (event) => {
    const sourceButton = event.target.closest("[data-open-source]");
    if (sourceButton) {
      const target = document.getElementById(
        `message-${sourceButton.dataset.messageId}-source-${safeId(sourceButton.dataset.openSource)}`,
      );
      if (target) {
        target.open = true;
        target.scrollIntoView({ behavior: "smooth", block: "nearest" });
        target.querySelector("summary")?.focus({ preventScroll: true });
      }
      return;
    }

    const previewLink = event.target.closest("[data-preview-link]");
    if (!previewLink) return;
    event.preventDefault();
    const cardBody = previewLink.closest(".citation-card-body");
    const status = cardBody && cardBody.querySelector(".citation-preview-status");
    if (status) status.textContent = "Checking that this source is still available…";
    previewLink.setAttribute("aria-busy", "true");
    try {
      const response = await fetch(previewLink.href, {
        credentials: "same-origin",
        cache: "no-store",
        headers: { Accept: "text/html" },
      });
      if (response.redirected) {
        if (status) status.textContent = "Your session may have expired. Sign in again to open this source.";
      } else if (response.status === 404) {
        if (status) status.textContent = "This PDF is no longer available in your library.";
      } else if (response.ok) {
        window.location.assign(previewLink.href);
      } else if (status) {
        status.textContent = "The source preview is temporarily unavailable. Try again later.";
      }
    } catch (_error) {
      if (status) status.textContent = "A network error prevented the source preview from opening.";
    } finally {
      previewLink.removeAttribute("aria-busy");
    }
  });

  composer.addEventListener("submit", (event) => {
    event.preventDefault();
    const question = questionInput.value.trim();
    if (!question) {
      setInputError("Enter a question before sending.");
      questionInput.focus();
      return;
    }
    if (question.length > maxQuestionChars) {
      setInputError(`Keep your question to ${maxQuestionChars} characters or fewer.`);
      questionInput.focus();
      return;
    }
    setInputError("");
    sendTurn({ question, key: randomUuid() });
  });

  questionInput.addEventListener("input", () => {
    setInputError("");
    updateSendState();
  });
  questionInput.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      if (!sendButton.disabled) composer.requestSubmit();
    }
  });

  updateSendState();
  loadConversationList().then(() => {
    if (activeConversationId) openConversation(activeConversationId, { updateUrl: false });
    else emptyMessagePanel();
  });
});
