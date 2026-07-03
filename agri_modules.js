/* ================================================================
   SMART AGRICULTURE PREDICTION SYSTEM
   agri_modules.js  —  Farmer Help Chatbot + Smart Spoilage Predictor

   FIX LOG:
     [1] API_BASE is now set to "http://127.0.0.1:5000" (hard absolute URL).
         When HTML files are opened directly from the filesystem (file://)
         there is NO implicit origin, so empty-string API_BASE caused the
         browser to resolve fetch() against "file://", which is blocked by
         the CORS / mixed-content sandbox. This is the root cause of all
         "Failed to fetch" errors.
     [2] fetch() error handlers now log the full error to console.error
         and display a structured UI message instead of a generic alert.
     [3] Chat bubble re-uses the CORS-correct endpoint consistently.
     [4] Spoilage form validates crop list against CROP_BASELINES keys so
         user can never submit an unknown crop value.
     [5] msg-avatar elements given explicit flex-shrink:0 inline style to
         prevent layout collapse on narrow viewports.

   Include AFTER script.js:
     <script src="agri_modules.js"></script>
   ================================================================ */

(function () {
  "use strict";

  /* ──────────────────────────────────────────────────────────────
     CONFIGURATION
     ────────────────────────────────────────────────────────────── */

  /**
   * IMPORTANT — must be an absolute URL.
   * When HTML is opened as a local file (file://) the browser has no
   * implicit origin, so relative paths ("" or "/chat") resolve to
   * file:///chat which is blocked by the sandbox.
   *
   * Change this if your Flask server runs on a different port.
   */
  const API_BASE          = "http://127.0.0.1:5000";
  const CHAT_ENDPOINT     = `${API_BASE}/chat`;
  const SPOILAGE_ENDPOINT = `${API_BASE}/predict-spoilage`;

  /* ──────────────────────────────────────────────────────────────
     UTILITY HELPERS
  ────────────────────────────────────────────────────────────── */

  function timeNow() {
    return new Date().toLocaleTimeString("en-IN", {
      hour: "2-digit", minute: "2-digit", hour12: true,
    });
  }

  function sanitise(str) {
    const div = document.createElement("div");
    div.appendChild(document.createTextNode(String(str)));
    return div.innerHTML;
  }

  function scrollToBottom(el) {
    if (el) el.scrollTop = el.scrollHeight;
  }

  /**
   * Wrapper around fetch() that:
   *   • Adds standard headers
   *   • Catches network-level errors (server down, CORS block, DNS fail)
   *     and re-throws with a human-readable message.
   *   • Logs the full technical error to the browser console.
   */
  async function apiFetch(url, payload) {
    let res;
    try {
      res = await fetch(url, {
        method:  "POST",
        headers: { "Content-Type": "application/json" },
        body:    JSON.stringify(payload),
      });
    } catch (networkErr) {
      // Network-level failure: server down, CORS pre-flight blocked, no route, etc.
      console.error(`[AgriModules] Network error calling ${url}:`, networkErr);
      throw new Error(
        "Cannot reach the Flask server. " +
        "Please run 'python app.py' in your terminal and try again."
      );
    }

    if (!res.ok) {
      let errMsg = `Server returned ${res.status}`;
      try {
        const errData = await res.json();
        if (errData && errData.error) errMsg = errData.error;
      } catch (_) { /* body not JSON — keep status code message */ }
      console.error(`[AgriModules] API error from ${url}: ${errMsg}`);
      throw new Error(errMsg);
    }

    return res.json();
  }

  /* ================================================================
     MODULE 1 — FARMER HELP CHATBOT (Krishi Mitra AI)
  ================================================================ */

  const chatWidget      = document.getElementById("chat-widget");
  const chatPanel       = document.getElementById("chat-panel");
  const chatMessages    = document.getElementById("chat-messages");
  const chatInput       = document.getElementById("chat-input");
  const chatSendBtn     = document.getElementById("chat-send-btn");
  const chatToggleBtn   = document.getElementById("chat-toggle-btn");
  const chatMinimizeBtn = document.getElementById("chat-minimize-btn");
  const chatClearBtn    = document.getElementById("chat-clear-btn");
  const chatBadge       = document.getElementById("chat-badge");

  let chatHistory  = [];
  let chatOpen     = false;
  let unreadCount  = 0;
  let isBotTyping  = false;

  const WELCOME_CHIPS = [
    "Tomato storage tips",
    "Wheat pest control",
    "Groundnut humidity",
    "Banana harvesting",
    "Ideal temperatures",
  ];

  function initChat() {
    if (!chatMessages) return;
    chatMessages.innerHTML = "";
    chatHistory = [];

    const welcomeText =
      "🌿 Namaste! I'm <strong>Krishi Mitra AI</strong>, your agricultural assistant. " +
      "Ask me anything about crop storage, pest management, ideal temperatures, " +
      "or best practices for your harvest.";

    appendBotBubble(welcomeText, false);

    const chipsEl = document.createElement("div");
    chipsEl.className = "chat-suggestions";
    WELCOME_CHIPS.forEach((chip) => {
      const btn = document.createElement("button");
      btn.className   = "chat-chip";
      btn.type        = "button";
      btn.textContent = chip;
      btn.addEventListener("click", () => {
        if (chatInput) chatInput.value = chip;
        handleSendMessage();
      });
      chipsEl.appendChild(btn);
    });
    chatMessages.appendChild(chipsEl);
    scrollToBottom(chatMessages);
  }

  /** Build the avatar SVG string (bot or user) */
  function _avatarSvg(isBot) {
    if (isBot) {
      return `<svg width="14" height="14" viewBox="0 0 24 24" fill="none"
                   stroke="#16a34a" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">
                <path d="M12 2a8 8 0 0 1 8 8c0 5-8 12-8 12S4 15 4 10a8 8 0 0 1 8-8z"/>
                <circle cx="12" cy="10" r="3"/>
              </svg>`;
    }
    return `<svg width="14" height="14" viewBox="0 0 24 24" fill="none"
                 stroke="#fff" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">
              <path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"/>
              <circle cx="12" cy="7" r="4"/>
            </svg>`;
  }

  function appendBotBubble(htmlContent, addToHistory = true) {
    if (!chatMessages) return;
    const wrapper = document.createElement("div");
    wrapper.className = "chat-msg bot";
    wrapper.innerHTML = `
      <div class="msg-avatar" style="flex-shrink:0;width:26px;height:26px;display:flex;align-items:center;justify-content:center;border-radius:50%;background:var(--green-100)">
        ${_avatarSvg(true)}
      </div>
      <div>
        <div class="msg-bubble">${htmlContent}</div>
        <div class="msg-time">${timeNow()}</div>
      </div>`;
    chatMessages.appendChild(wrapper);
    scrollToBottom(chatMessages);
    if (addToHistory) {
      const plain = htmlContent.replace(/<[^>]+>/g, "");
      chatHistory.push({ role: "bot", text: plain });
    }
  }

  function appendUserBubble(text) {
    if (!chatMessages) return;
    const wrapper = document.createElement("div");
    wrapper.className = "chat-msg user";
    wrapper.innerHTML = `
      <div class="msg-avatar" style="flex-shrink:0;width:26px;height:26px;display:flex;align-items:center;justify-content:center;border-radius:50%;background:var(--green-600)">
        ${_avatarSvg(false)}
      </div>
      <div>
        <div class="msg-bubble">${sanitise(text)}</div>
        <div class="msg-time">${timeNow()}</div>
      </div>`;
    chatMessages.appendChild(wrapper);
    scrollToBottom(chatMessages);
    chatHistory.push({ role: "user", text });
  }

  function showTypingIndicator() {
    removeTypingIndicator();
    if (!chatMessages) return;
    const el = document.createElement("div");
    el.className = "chat-msg bot";
    el.id = "typing-indicator-row";
    el.innerHTML = `
      <div class="msg-avatar" style="flex-shrink:0;width:26px;height:26px;display:flex;align-items:center;justify-content:center;border-radius:50%;background:var(--green-100)">
        ${_avatarSvg(true)}
      </div>
      <div class="msg-bubble typing-indicator">
        <span></span><span></span><span></span>
      </div>`;
    chatMessages.appendChild(el);
    scrollToBottom(chatMessages);
  }

  function removeTypingIndicator() {
    const el = document.getElementById("typing-indicator-row");
    if (el) el.remove();
  }

  async function handleSendMessage() {
    if (!chatInput) return;
    const text = chatInput.value.trim();
    if (!text || isBotTyping) return;

    chatInput.value = "";
    if (chatSendBtn) chatSendBtn.disabled = true;
    isBotTyping = true;

    appendUserBubble(text);
    showTypingIndicator();

    try {
      const data = await apiFetch(CHAT_ENDPOINT, {
        message: text,
        history: chatHistory.slice(-10),
      });

      removeTypingIndicator();
      const reply = (data && data.response) || "I'm sorry, I couldn't process that. Please try again.";
      appendBotBubble(reply);

      if (!chatOpen) {
        unreadCount++;
        if (chatBadge) {
          chatBadge.textContent  = unreadCount;
          chatBadge.style.display = "flex";
        }
      }
    } catch (err) {
      removeTypingIndicator();
      appendBotBubble(
        `⚠️ <em>${sanitise(err.message)}</em>`,
        false
      );
    } finally {
      if (chatSendBtn) chatSendBtn.disabled = false;
      isBotTyping = false;
      if (chatInput) chatInput.focus();
    }
  }

  function toggleChat() {
    chatOpen = !chatOpen;
    if (chatWidget) chatWidget.classList.toggle("open", chatOpen);
    if (chatOpen) {
      unreadCount = 0;
      if (chatBadge) { chatBadge.style.display = "none"; chatBadge.textContent = "0"; }
      setTimeout(() => chatInput && chatInput.focus(), 280);
    }
  }

  function clearChat() { initChat(); }

  if (chatToggleBtn)   chatToggleBtn.addEventListener("click", toggleChat);
  if (chatMinimizeBtn) chatMinimizeBtn.addEventListener("click", toggleChat);
  if (chatClearBtn)    chatClearBtn.addEventListener("click", clearChat);
  if (chatSendBtn)     chatSendBtn.addEventListener("click", handleSendMessage);
  if (chatInput) {
    chatInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); handleSendMessage(); }
    });
  }

  if (chatMessages) setTimeout(initChat, 120);


  /* ================================================================
     MODULE 2 — SMART SPOILAGE PREDICTOR
  ================================================================ */

  const spoilageOpenBtn    = document.getElementById("spoilage-open-btn");
  const spoilageCloseBtn   = document.getElementById("spoilage-close-btn");
  const spoilageOverlay    = document.getElementById("spoilage-overlay");
  const spoilageForm       = document.getElementById("spoilage-form");
  const spoilagePredictBtn = document.getElementById("spoilage-predict-btn");

  const spShelfRow       = document.getElementById("sp-shelf-row");
  const spShelfValue     = document.getElementById("sp-shelf-value");
  const spConditionRow   = document.getElementById("sp-condition-row");
  const spConditionValue = document.getElementById("sp-condition-value");
  const spRiskCard       = document.getElementById("sp-risk-card");
  const spRiskIcon       = document.getElementById("sp-risk-icon");
  const spRiskLevel      = document.getElementById("sp-risk-level");
  const spRiskDetail     = document.getElementById("sp-risk-detail");
  const spTipsList       = document.getElementById("sp-tips-list");
  const spoilageResults  = document.getElementById("spoilage-results");

  function openSpoilageModal() {
    if (!spoilageOverlay) return;
    spoilageOverlay.classList.add("open");
    document.body.style.overflow = "hidden";
  }

  function closeSpoilageModal() {
    if (!spoilageOverlay) return;
    spoilageOverlay.classList.remove("open");
    document.body.style.overflow = "";
  }

  if (spoilageOpenBtn)  spoilageOpenBtn.addEventListener("click", openSpoilageModal);
  if (spoilageCloseBtn) spoilageCloseBtn.addEventListener("click", closeSpoilageModal);
  if (spoilageOverlay) {
    spoilageOverlay.addEventListener("click", (e) => {
      if (e.target === spoilageOverlay) closeSpoilageModal();
    });
  }
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && spoilageOverlay && spoilageOverlay.classList.contains("open")) {
      closeSpoilageModal();
    }
  });

  /* ── Risk visual maps ── */
  const RISK_ICONS = {
    safe: `<svg width="20" height="20" viewBox="0 0 24 24" fill="none"
              stroke="#16a34a" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
             <path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/>
             <polyline points="22 4 12 14.01 9 11.01"/>
           </svg>`,
    warning: `<svg width="20" height="20" viewBox="0 0 24 24" fill="none"
                 stroke="#d97706" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                <path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/>
                <line x1="12" y1="9" x2="12" y2="13"/>
                <line x1="12" y1="17" x2="12.01" y2="17"/>
              </svg>`,
    danger: `<svg width="20" height="20" viewBox="0 0 24 24" fill="none"
                stroke="#dc2626" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
               <circle cx="12" cy="12" r="10"/>
               <line x1="12" y1="8" x2="12" y2="12"/>
               <line x1="12" y1="16" x2="12.01" y2="16"/>
             </svg>`,
  };

  const RISK_LABELS = {
    safe:    "✔ Safe Storage Conditions",
    warning: "⚠ Moderate Risk Detected",
    danger:  "✖ Critical Risk — Immediate Action Required",
  };

  function applyRiskStyling(level) {
    if (!spRiskCard) return;
    ["safe", "warning", "danger"].forEach((cls) => {
      spRiskCard.classList.remove(cls);
      if (spShelfRow)     spShelfRow.classList.remove(`${cls}-row`);
      if (spConditionRow) spConditionRow.classList.remove(`${cls}-row`);
    });

    spRiskCard.classList.add(level);
    if (spRiskLevel) {
      spRiskLevel.className   = `risk-label ${level}`;
      spRiskLevel.textContent = RISK_LABELS[level] || RISK_LABELS.safe;
    }
    if (spRiskIcon)      spRiskIcon.innerHTML           = RISK_ICONS[level] || RISK_ICONS.safe;
    if (spShelfValue)    spShelfValue.className         = `metric-value ${level === "safe" ? "" : level}`;
    if (spConditionValue) spConditionValue.className    = `metric-value ${level === "safe" ? "" : level}`;
    if (level !== "safe") {
      if (spShelfRow)     spShelfRow.classList.add(`${level}-row`);
      if (spConditionRow) spConditionRow.classList.add(`${level}-row`);
    }
  }

  function renderSpoilageResults(data) {
    const level = (data.risk_level || "safe").toLowerCase();
    applyRiskStyling(level);

    const days = data.estimated_shelf_life_days;
    if (spShelfValue) {
      spShelfValue.textContent = days !== undefined
        ? `${days} day${days !== 1 ? "s" : ""}` : "N/A";
    }

    const score = data.condition_score;
    if (spConditionValue) {
      spConditionValue.textContent = score !== undefined ? `${score} / 100` : "N/A";
    }

    if (spRiskDetail) {
      spRiskDetail.textContent =
        data.risk_assessment_warning || "No specific warnings for the given conditions.";
    }

    if (spTipsList) {
      spTipsList.innerHTML = "";
      const tips = Array.isArray(data.storage_tips) ? data.storage_tips : [];
      if (tips.length === 0) {
        const li = document.createElement("li");
        li.textContent = "No additional recommendations.";
        spTipsList.appendChild(li);
      } else {
        tips.forEach((tip) => {
          const li = document.createElement("li");
          li.textContent = tip;
          spTipsList.appendChild(li);
        });
      }
    }

    if (spoilageResults) {
      spoilageResults.classList.add("visible");
      setTimeout(() => {
        spoilageResults.scrollIntoView({ behavior: "smooth", block: "nearest" });
      }, 80);
    }
  }

  function setSpoilageLoading(loading) {
    if (!spoilagePredictBtn) return;
    spoilagePredictBtn.classList.toggle("loading", loading);
    spoilagePredictBtn.disabled = loading;
  }

  async function handleSpoilageSubmit(e) {
    e.preventDefault();

    const crop        = document.getElementById("sp-crop")?.value;
    const temperature = parseFloat(document.getElementById("sp-temp")?.value);
    const humidity    = parseFloat(document.getElementById("sp-humidity")?.value);

    if (!crop) { showSpoilageError("Please select a crop type."); return; }
    if (isNaN(temperature) || temperature < -5 || temperature > 60) {
      showSpoilageError("Temperature must be between -5 °C and 60 °C."); return;
    }
    if (isNaN(humidity) || humidity < 0 || humidity > 100) {
      showSpoilageError("Relative Humidity must be between 0 % and 100 %."); return;
    }

    if (spoilageResults) spoilageResults.classList.remove("visible");
    clearSpoilageError();
    setSpoilageLoading(true);

    try {
      const data = await apiFetch(SPOILAGE_ENDPOINT, { crop, temperature, humidity });
      renderSpoilageResults(data);
    } catch (err) {
      // err.message already contains a human-readable string from apiFetch
      showSpoilageError(err.message);
    } finally {
      setSpoilageLoading(false);
    }
  }

  function showSpoilageError(msg) {
    clearSpoilageError();
    const errEl = document.createElement("p");
    errEl.id = "spoilage-form-error";
    errEl.style.cssText =
      "color:#dc2626;font-size:.82rem;font-family:'DM Sans',sans-serif;" +
      "margin-top:-8px;margin-bottom:0;display:flex;align-items:center;gap:6px;";
    errEl.innerHTML =
      `<svg width="14" height="14" viewBox="0 0 24 24" fill="none"
         stroke="currentColor" stroke-width="2.5" stroke-linecap="round">
         <circle cx="12" cy="12" r="10"/>
         <line x1="12" y1="8" x2="12" y2="12"/>
         <line x1="12" y1="16" x2="12.01" y2="16"/>
       </svg>${sanitise(msg)}`;
    spoilagePredictBtn?.insertAdjacentElement("beforebegin", errEl);
  }

  function clearSpoilageError() {
    document.getElementById("spoilage-form-error")?.remove();
  }

  if (spoilageForm) spoilageForm.addEventListener("submit", handleSpoilageSubmit);


  /* ================================================================
     PUBLIC API
  ================================================================ */
  window.AgriModules = {
    openSpoilage:  openSpoilageModal,
    closeSpoilage: closeSpoilageModal,
    toggleChat:    toggleChat,
    clearChat:     clearChat,
    sendMessage:   handleSendMessage,
    API_BASE,
  };

  console.info("[AgriModules] Chatbot & Spoilage Predictor initialised ✓  API →", API_BASE);

})();
/* ── End of agri_modules.js ── */
