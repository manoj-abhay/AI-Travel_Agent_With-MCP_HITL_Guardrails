/* =========================================================
   AI Travel Agent — frontend logic (plain JavaScript, no framework)

   The page is a small state machine. Every screen is drawn
   from `state.phase`:

     idle ──► planning ──► review ──► finalizing ──► final
                 │            │  ▲
                 │            ▼  │
                 │          revising   (request changes → new draft)
                 ▼
              blocked      (the safety check refused the request)
   ========================================================= */

const API = {
  plan: "/api/travel",
  approve: "/api/travel/approve",
  health: "/health",
};

// The backend can take a while (several LLM calls + MCP tools).
const REQUEST_TIMEOUT_MS = 3 * 60 * 1000;
const HEALTH_INTERVAL_MS = 60 * 1000;
const STORAGE_KEY = "ai_travel_agent_session";

const AGENT_NAMES = {
  flight_agent: "Flights",
  hotel_agent: "Hotels",
  weather_agent: "Weather",
  budget_agent: "Budget",
  itinerary_agent: "Itinerary",
};

const SPECIALISTS = ["flight_agent", "hotel_agent", "weather_agent", "budget_agent"];

const NOTE_SECTIONS = [
  { key: "flight_results", title: "Flights" },
  { key: "hotel_results", title: "Hotels" },
  { key: "weather_results", title: "Weather" },
  { key: "budget_results", title: "Budget" },
];

const STOPS = ["safety", "supervisor", "research", "draft", "review", "final"];

/* ---------- App state ---------- */
const state = {
  phase: "idle",   // idle | planning | review | revising | finalizing | final | blocked
  data: null,      // the last successful response from the backend
  markdown: "",    // the plan currently shown, as markdown
  startedAt: 0,    // for the elapsed-time counter
  timer: null,
};

/* ---------- Element lookup ---------- */
const $ = (id) => document.getElementById(id);

const el = {
  form: $("tripForm"),
  input: $("userInput"),
  inputCount: $("inputCount"),
  sendBtn: $("sendBtn"),
  newTripBtn: $("newTripBtn"),
  newTripBtn2: $("newTripBtn2"),
  examples: document.querySelectorAll(".example"),
  errorBox: $("errorBox"),

  routeSection: $("routeSection"),
  routeTrack: document.querySelector(".route-track"),
  routeStatus: $("routeStatus"),
  plane: $("plane"),

  blockedNotice: $("blockedNotice"),
  blockedReason: $("blockedReason"),

  tripSection: $("tripSection"),
  tripOrigin: $("tripOrigin"),
  tripDestination: $("tripDestination"),
  tripDuration: $("tripDuration"),
  tripBudget: $("tripBudget"),
  tripStyle: $("tripStyle"),
  agentChips: $("agentChips"),
  supervisorReasoning: $("supervisorReasoning"),

  planTitle: $("planTitle"),
  planSub: $("planSub"),
  resultBox: $("resultBox"),
  copyBtn: $("copyBtn"),
  pdfBtn: $("pdfBtn"),
  jumpToReview: $("jumpToReview"),

  reviewPanel: $("reviewPanel"),
  approvalRequest: $("approvalRequest"),
  feedback: $("approvalFeedback"),
  feedbackCount: $("feedbackCount"),
  approveBtn: $("approveBtn"),
  reviseBtn: $("reviseBtn"),
  threadInfo: $("threadInfo"),
  donePanel: $("donePanel"),

  notesSection: $("notesSection"),
  notesList: $("notesList"),

  healthPill: $("healthPill"),
  healthText: $("healthText"),
};

/* =========================================================
   Small helpers
   ========================================================= */

function show(element) {
  element.classList.remove("hidden");
}

function hide(element) {
  element.classList.add("hidden");
}

function formatElapsed(ms) {
  const seconds = Math.floor(ms / 1000);
  const minutes = Math.floor(seconds / 60);
  return `${minutes}:${String(seconds % 60).padStart(2, "0")}`;
}

function textOrDefault(value, fallback = "Not given") {
  if (Array.isArray(value)) {
    return value.length ? value.join(", ") : fallback;
  }
  const text = String(value ?? "").trim();
  return text || fallback;
}

function slugify(text) {
  return String(text || "trip")
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-|-$/g, "") || "trip";
}

/* localStorage can be full, disabled or blocked: never let it break the page */
function saveSession() {
  try {
    if (state.phase === "review" || state.phase === "final") {
      localStorage.setItem(
        STORAGE_KEY,
        JSON.stringify({ phase: state.phase, data: state.data })
      );
    } else {
      localStorage.removeItem(STORAGE_KEY);
    }
  } catch (error) {
    /* storage not available: the page still works, it just won't restore */
  }
}

function loadSession() {
  try {
    const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) || "null");
    if (saved && saved.data && saved.data.thread_id) {
      return saved;
    }
  } catch (error) {
    /* ignore broken or unavailable storage */
  }
  return null;
}

/* ---------- Errors ---------- */
function showError(message) {
  el.errorBox.textContent = message;
  show(el.errorBox);
  el.errorBox.scrollIntoView({ behavior: "smooth", block: "center" });
}

function hideError() {
  el.errorBox.textContent = "";
  hide(el.errorBox);
}

/* ---------- Markdown → safe HTML ----------
   The plan contains text from the web (Tavily results). DOMPurify removes
   scripts and event handlers before anything is put into the page. */
if (window.DOMPurify) {
  DOMPurify.addHook("afterSanitizeAttributes", (node) => {
    if (node.tagName === "A") {
      node.setAttribute("target", "_blank");
      node.setAttribute("rel", "noopener noreferrer");
    }
  });
}

function renderMarkdown(element, markdown) {
  const source = String(markdown || "");

  if (window.marked && window.DOMPurify) {
    element.innerHTML = DOMPurify.sanitize(marked.parse(source));
  } else {
    // Libraries failed to load: show plain text, never raw HTML.
    element.textContent = source;
    element.style.whiteSpace = "pre-wrap";
  }
}

/* ---------- Network ----------
   One helper for every POST: timeout, readable network errors, and a safe
   JSON parse (a proxy error page is HTML, not JSON). */
async function postJSON(url, body) {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);

  let response;
  try {
    response = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal: controller.signal,
    });
  } catch (error) {
    if (error.name === "AbortError") {
      throw new Error(
        "The planner took more than 3 minutes to answer. Try again, or make the request shorter."
      );
    }
    throw new Error(
      "Can't reach the AI Travel Agent server. Check that it is running, then try again."
    );
  } finally {
    clearTimeout(timeout);
  }

  let data = null;
  try {
    data = await response.json();
  } catch (error) {
    data = null;
  }

  if (!data) {
    throw new Error(
      `The server sent an unexpected answer (status ${response.status}). Try again in a moment.`
    );
  }

  if (!response.ok || !data.success) {
    const failure = new Error(data.error || "The request failed. Try again.");
    failure.status = response.status;
    throw failure;
  }

  return data;
}

/* =========================================================
   Drawing the page from the state
   ========================================================= */

/* Elapsed-time counter for the long-running steps */
function startTimer() {
  stopTimer();
  state.startedAt = Date.now();
  state.timer = setInterval(drawRouteStatus, 1000);
}

function stopTimer() {
  if (state.timer) {
    clearInterval(state.timer);
    state.timer = null;
  }
}

function setStop(name, stopState, note = "") {
  const stop = el.routeTrack.querySelector(`[data-stop="${name}"]`);
  if (stopState) {
    stop.dataset.state = stopState;
  } else {
    delete stop.dataset.state;
  }
  stop.querySelector(".stop-note").textContent = note;
}

function researchNote(data) {
  const used = (data?.selected_agents || []).filter((agent) => SPECIALISTS.includes(agent));
  return used.length ? used.map((agent) => AGENT_NAMES[agent]).join(", ") : "Not needed";
}

function drawRoute() {
  const { phase, data } = state;

  if (phase === "idle") {
    hide(el.routeSection);
    return;
  }
  show(el.routeSection);

  STOPS.forEach((stop) => setStop(stop, null));
  el.plane.className.baseVal = "plane";

  let progress = 0;
  const revision = data?.revision_count || 0;
  const research = researchNote(data);
  const researchState = research === "Not needed" ? "skipped" : "done";

  switch (phase) {
    case "planning":
      ["safety", "supervisor", "research", "draft"].forEach((stop) => setStop(stop, "active"));
      el.plane.className.baseVal = "plane flying-draft";
      break;

    case "blocked":
      setStop("safety", "blocked", "Blocked");
      break;

    case "review":
      setStop("safety", "done", "Passed");
      setStop("supervisor", "done");
      setStop("research", researchState, research);
      setStop("draft", "done", revision ? `Revision ${revision}` : "");
      setStop("review", "waiting", "Waiting for you");
      progress = 0.8;
      break;

    case "revising":
      setStop("safety", "done", "Passed");
      setStop("supervisor", "done");
      setStop("research", researchState, research);
      setStop("draft", "active", "Revising");
      setStop("review", "done", "Changes requested");
      progress = 0.6;
      el.plane.className.baseVal = "plane flying-revise";
      break;

    case "finalizing":
      setStop("safety", "done", "Passed");
      setStop("supervisor", "done");
      setStop("research", researchState, research);
      setStop("draft", "done", revision ? `Revision ${revision}` : "");
      setStop("review", "done", "Approved");
      setStop("final", "active", "Writing");
      progress = 0.8;
      el.plane.className.baseVal = "plane flying-final";
      break;

    case "final":
      setStop("safety", "done", "Passed");
      setStop("supervisor", "done");
      setStop("research", researchState, research);
      setStop("draft", "done", revision ? `Revision ${revision}` : "");
      setStop("review", "done", "Approved");
      setStop("final", "done", "Ready");
      progress = 1;
      break;
  }

  el.routeTrack.style.setProperty("--progress", progress);
  drawRouteStatus();
}

function drawRouteStatus() {
  const elapsed = formatElapsed(Date.now() - state.startedAt);

  const messages = {
    planning: `The agents are working (${elapsed}). A full plan usually takes 20 to 60 seconds.`,
    revising: `Revising the draft with your feedback (${elapsed}).`,
    finalizing: `Writing the final plan (${elapsed}).`,
    review: "The draft is ready. Read it, then approve it or request changes.",
    final: "Your final plan is ready.",
    blocked: "Stopped at the safety check.",
  };

  el.routeStatus.textContent = messages[state.phase] || "";
}

function drawTrip() {
  const { phase, data } = state;
  const hasTrip = data && ["review", "revising", "finalizing", "final"].includes(phase);

  if (!hasTrip) {
    hide(el.tripSection);
    return;
  }
  show(el.tripSection);

  // Trip strip
  const c = data.trip_constraints || {};
  el.tripOrigin.textContent = textOrDefault(c.origin);
  el.tripDestination.textContent = textOrDefault(c.destination);
  el.tripDuration.textContent = textOrDefault(c.duration);
  el.tripBudget.textContent = textOrDefault(c.budget);
  el.tripStyle.textContent = textOrDefault(c.travel_style);

  // Agents + reasoning
  el.agentChips.innerHTML = "";
  (data.selected_agents || []).forEach((agent) => {
    const chip = document.createElement("li");
    chip.textContent = AGENT_NAMES[agent] || agent;
    el.agentChips.appendChild(chip);
  });
  el.supervisorReasoning.textContent =
    data.supervisor_reasoning || "The supervisor did not explain its choice.";

  // The plan document
  const revision = data.revision_count || 0;

  if (phase === "final") {
    el.planTitle.textContent = "Your travel plan";
    el.planSub.textContent = "Approved and final";
  } else {
    el.planTitle.textContent = "Draft itinerary";
    el.planSub.textContent = revision
      ? `Revision ${revision}, waiting for your review`
      : "Waiting for your review";
  }

  const markdown = phase === "final" ? data.answer : (data.itinerary || data.answer);
  if (markdown !== state.markdown) {
    state.markdown = markdown || "";
    renderMarkdown(el.resultBox, state.markdown);
  }

  // Review panel vs done panel
  if (phase === "final") {
    hide(el.reviewPanel);
    show(el.donePanel);
  } else {
    show(el.reviewPanel);
    hide(el.donePanel);
    // First draft: short page copy. After a revision, the backend's message
    // ("Revision 2: your feedback has been applied...") says what happened.
    el.approvalRequest.textContent =
      revision && data.approval_request
        ? data.approval_request
        : "Approve it to get the final plan, or tell the agents what to change.";
    el.threadInfo.textContent = data.thread_id || "";
  }

  // Busy states for the review buttons
  const busy = phase === "revising" || phase === "finalizing";
  setButtonBusy(el.approveBtn, phase === "finalizing", "Writing final plan");
  setButtonBusy(el.reviseBtn, phase === "revising", "Revising draft");
  el.approveBtn.disabled = busy;
  el.reviseBtn.disabled = busy;
  el.feedback.disabled = busy;
  el.pdfBtn.disabled = busy;
  el.copyBtn.disabled = busy;

  el.jumpToReview.classList.toggle("hidden", phase !== "review");

  drawNotes();
}

function drawNotes() {
  const { data } = state;
  el.notesList.innerHTML = "";

  NOTE_SECTIONS.forEach(({ key, title }) => {
    const text = data[key];
    if (!text || !String(text).trim()) {
      return;
    }

    const details = document.createElement("details");
    details.className = "note";

    const summary = document.createElement("summary");
    summary.textContent = title;

    const body = document.createElement("div");
    body.className = "plan-body";
    renderMarkdown(body, String(text));

    details.append(summary, body);
    el.notesList.appendChild(details);
  });

  if (el.notesList.children.length) {
    show(el.notesSection);
  } else {
    hide(el.notesSection);
  }
}

function drawBlocked() {
  if (state.phase === "blocked") {
    el.blockedReason.textContent =
      state.data?.guardrail_reason ||
      state.data?.answer ||
      "The safety check did not allow this request.";
    show(el.blockedNotice);
  } else {
    hide(el.blockedNotice);
  }
}

function setButtonBusy(button, busy, busyLabel) {
  const label = button.querySelector(".btn-label");
  const spinner = button.querySelector(".spinner");

  if (!button.dataset.label) {
    button.dataset.label = label.textContent;
  }

  label.textContent = busy ? busyLabel : button.dataset.label;
  spinner.classList.toggle("hidden", !busy);
  button.setAttribute("aria-busy", busy ? "true" : "false");
}

function drawForm() {
  const planning = state.phase === "planning";
  const tripActive = state.phase !== "idle" && state.phase !== "planning";

  setButtonBusy(el.sendBtn, planning, "Planning");
  // While a draft is under review, "Approve" is the one main action on the
  // page; planning another trip waits until the draft is done or abandoned.
  el.sendBtn.disabled = planning || ["review", "revising", "finalizing"].includes(state.phase);
  el.input.disabled = planning;
  el.examples.forEach((button) => (button.disabled = planning));
  el.newTripBtn.classList.toggle("hidden", !tripActive);
}

/* Draw everything from the current state */
function render() {
  drawForm();
  drawRoute();
  drawBlocked();
  drawTrip();
  saveSession();
}

function setPhase(phase, data = state.data) {
  state.phase = phase;
  state.data = data;

  if (["planning", "revising", "finalizing"].includes(phase)) {
    startTimer();
  } else {
    stopTimer();
  }

  render();
}

/* =========================================================
   Actions
   ========================================================= */

/* What to show after the backend answers */
function phaseFromResponse(data) {
  if (data.guardrail_allowed === false) {
    return "blocked";
  }
  return data.requires_approval ? "review" : "final";
}

async function planTrip() {
  hideError();

  if (state.phase === "review") {
    showError(
      "A draft is waiting for your review. Approve it or request changes first, or start a new trip."
    );
    return;
  }

  const message = el.input.value.trim();
  if (!message) {
    showError("Describe your trip first, for example where you want to go and for how long.");
    el.input.focus();
    return;
  }

  const previous = { phase: state.phase, data: state.data };
  state.markdown = "";
  setPhase("planning", null);
  el.routeSection.scrollIntoView({ behavior: "smooth", block: "start" });

  try {
    // No thread_id: every new trip gets its own thread on the server.
    const data = await postJSON(API.plan, { message });
    setPhase(phaseFromResponse(data), data);
    scrollToResult();
  } catch (error) {
    setPhase(previous.phase, previous.data);
    showError(error.message);
  }
}

async function submitReview(approved) {
  hideError();

  if (state.phase !== "review" || !state.data?.thread_id) {
    showError("There is no draft waiting for review.");
    return;
  }

  const feedback = el.feedback.value.trim();
  if (!approved && !feedback) {
    showError("Write what should change before requesting changes.");
    el.feedback.focus();
    return;
  }

  setPhase(approved ? "finalizing" : "revising");

  try {
    const data = await postJSON(API.approve, {
      thread_id: state.data.thread_id,
      approved,
      feedback: approved ? "" : feedback,
    });

    el.feedback.value = "";
    updateCounter(el.feedback, el.feedbackCount);

    // Request changes → a revised draft comes back for review again.
    setPhase(phaseFromResponse(data), data);
    scrollToResult();
  } catch (error) {
    // 404 / 409: the server no longer has this draft waiting
    if (error.status === 404 || error.status === 409) {
      setPhase("idle", null);
    } else {
      setPhase("review");
    }
    showError(error.message);
  }
}

function startNewTrip() {
  if (state.phase === "review") {
    const leave = window.confirm("Leave this draft without approving it?");
    if (!leave) {
      return;
    }
  }

  hideError();
  state.markdown = "";
  el.feedback.value = "";
  updateCounter(el.feedback, el.feedbackCount);
  setPhase("idle", null);
  el.input.focus();
  window.scrollTo({ top: 0, behavior: "smooth" });
}

function scrollToResult() {
  const target = state.phase === "blocked" ? el.blockedNotice : el.tripSection;
  target.scrollIntoView({ behavior: "smooth", block: "start" });
}

/* ---------- Copy + PDF ---------- */
async function copyPlan() {
  if (!state.markdown) {
    return;
  }

  try {
    await navigator.clipboard.writeText(state.markdown);
    flashLabel(el.copyBtn, "Copied");
  } catch (error) {
    showError("Copying failed. Select the plan text and copy it by hand.");
  }
}

function flashLabel(button, text) {
  const original = button.textContent;
  button.textContent = text;
  setTimeout(() => {
    button.textContent = original;
  }, 1500);
}

function downloadPdf() {
  if (!state.markdown) {
    return;
  }

  if (typeof window.html2pdf === "undefined") {
    showError("The PDF tool didn't load. Check your internet connection and reload the page.");
    return;
  }

  const isFinal = state.phase === "final";
  const c = state.data?.trip_constraints || {};
  const destination = textOrDefault(c.destination, "your trip");

  // Build a clean document just for the PDF: title, trip details, plan.
  const doc = document.createElement("div");
  doc.className = "pdf-doc";

  const title = document.createElement("h1");
  title.className = "pdf-doc-title";
  title.textContent = `${isFinal ? "Travel plan" : "Draft itinerary"}: ${destination}`;

  const meta = document.createElement("p");
  meta.className = "pdf-doc-meta";
  meta.textContent = [
    c.origin && `From ${c.origin}`,
    c.duration && `Length: ${c.duration}`,
    c.budget && `Budget: ${c.budget}`,
    `Created ${new Date().toLocaleDateString()} with AI Travel Agent`,
  ]
    .filter(Boolean)
    .join("   |   ");

  const body = document.createElement("div");
  body.className = "plan-body";
  body.innerHTML = el.resultBox.innerHTML; // already sanitised

  doc.append(title, meta, body);

  const original = el.pdfBtn.textContent;
  el.pdfBtn.textContent = "Preparing PDF";
  el.pdfBtn.disabled = true;

  html2pdf()
    .set({
      margin: [12, 12, 14, 12], // mm
      filename: `ai-travel-agent-${slugify(destination)}-${isFinal ? "plan" : "draft"}.pdf`,
      image: { type: "jpeg", quality: 0.95 },
      html2canvas: { scale: 2, backgroundColor: "#ffffff" },
      jsPDF: { unit: "mm", format: "a4", orientation: "portrait" },
      // Break between blocks, never through a heading, row or list item
      pagebreak: { mode: ["css", "legacy"], avoid: ["h2", "h3", "tr", "li"] },
    })
    .from(doc)
    .save()
    .catch(() => showError("The PDF couldn't be created. Try again, or use Copy text."))
    .finally(() => {
      el.pdfBtn.textContent = original;
      el.pdfBtn.disabled = false;
    });
}

/* ---------- Health check ---------- */
async function checkHealth() {
  try {
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 5000);
    const response = await fetch(API.health, { signal: controller.signal });
    clearTimeout(timeout);

    if (!response.ok) {
      throw new Error("not ok");
    }
    el.healthPill.dataset.state = "online";
    el.healthText.textContent = "Planner online";
  } catch (error) {
    el.healthPill.dataset.state = "offline";
    el.healthText.textContent = "Planner offline";
  }
}

/* ---------- Character counters ---------- */
function updateCounter(textarea, counter) {
  counter.textContent = `${textarea.value.length} / ${textarea.maxLength}`;
}

/* =========================================================
   Wiring
   ========================================================= */

el.form.addEventListener("submit", (event) => {
  event.preventDefault();
  planTrip();
});

// Ctrl + Enter (Cmd + Enter on Mac) sends, but only from the trip box
el.input.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
    event.preventDefault();
    planTrip();
  }
});

el.input.addEventListener("input", () => updateCounter(el.input, el.inputCount));
el.feedback.addEventListener("input", () => updateCounter(el.feedback, el.feedbackCount));

el.examples.forEach((button) => {
  button.addEventListener("click", () => {
    el.input.value = button.dataset.prompt;
    updateCounter(el.input, el.inputCount);
    el.input.focus();
  });
});

el.approveBtn.addEventListener("click", () => submitReview(true));
el.reviseBtn.addEventListener("click", () => submitReview(false));
el.newTripBtn.addEventListener("click", startNewTrip);
el.newTripBtn2.addEventListener("click", startNewTrip);
el.copyBtn.addEventListener("click", copyPlan);
el.pdfBtn.addEventListener("click", downloadPdf);

/* ---------- Start ---------- */
(function init() {
  updateCounter(el.input, el.inputCount);
  updateCounter(el.feedback, el.feedbackCount);

  // Bring back a draft that was waiting for review before a reload
  const saved = loadSession();
  if (saved) {
    setPhase(saved.phase, saved.data);
  } else {
    render();
  }

  checkHealth();
  setInterval(checkHealth, HEALTH_INTERVAL_MS);
})();
