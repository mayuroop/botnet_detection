/**
 * detection.js - Botnet Detection Page Logic
 * Samples fetched from /api/samples endpoint (full precision, verified at training time).
 */

// ── Sample Data: fetched from server at page load ───────────────────
let SAMPLE_DATA = { botnet: null, normal: null };

async function loadSamples() {
  try {
    const resp = await fetch("/api/samples");
    if (resp.ok) {
      SAMPLE_DATA = await resp.json();
      console.log("Demo samples loaded from server.");
    }
  } catch (e) {
    console.warn("Could not load demo samples:", e);
  }
}

window.addEventListener("DOMContentLoaded", function () {
  loadSamples();
});

// ── Form submit ─────────────────────────────────────────────────────
document.getElementById("detectionForm") &&
  document
    .getElementById("detectionForm")
    .addEventListener("submit", async function (e) {
      e.preventDefault();
      await runDetection();
    });

async function runDetection() {
  var form = document.getElementById("detectionForm");
  var btn = document.getElementById("detectBtn");
  var btnText = document.querySelector(".btn-text");
  var spinner = document.getElementById("btnSpinner");

  btn.disabled = true;
  if (btnText) btnText.textContent = "Analyzing...";
  if (spinner) spinner.classList.remove("hidden");

  var inputs = form.querySelectorAll(".feat-input");
  var payload = {};
  inputs.forEach(function (inp) {
    payload[inp.name] = parseFloat(inp.value) || 0;
  });

  try {
    var resp = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    var result = await resp.json();
    if (resp.ok) {
      showResult(result);
    } else {
      showError(result.error || "Prediction failed.");
    }
  } catch (err) {
    showError("Network error: " + err.message);
  } finally {
    btn.disabled = false;
    if (btnText) btnText.textContent = "Detect Botnet";
    if (spinner) spinner.classList.add("hidden");
  }
}

// ── Show result ─────────────────────────────────────────────────────
function showResult(result) {
  var card = document.getElementById("resultCard");
  var placeholder = document.getElementById("resultPlaceholder");
  var errorCard = document.getElementById("errorCard");
  var badge = document.getElementById("resultBadge");
  var label = document.getElementById("resultLabel");
  var confBar = document.getElementById("confidenceBar");
  var confVal = document.getElementById("confidenceVal");
  var probBreak = document.getElementById("probBreakdown");

  if (placeholder) placeholder.classList.add("hidden");
  if (errorCard) errorCard.classList.add("hidden");
  if (card) {
    card.classList.remove("hidden", "botnet", "benign");
    card.classList.add(result.is_botnet ? "botnet" : "benign");
  }

  if (badge) badge.textContent = result.is_botnet ? "BOTNET" : "NORMAL";
  if (label) {
    label.textContent = result.label;
    label.style.color = result.is_botnet ? "var(--red)" : "var(--green)";
  }

  var conf = result.confidence || 0;
  if (confBar) {
    confBar.style.width = "0%";
    confBar.className =
      "confidence-bar " + (result.is_botnet ? "botnet-bar" : "benign-bar");
    setTimeout(function () {
      confBar.style.width = conf + "%";
    }, 50);
  }
  if (confVal) confVal.textContent = conf.toFixed(1) + "%";

  if (probBreak) {
    probBreak.innerHTML = "";
    var probs = result.probabilities || {};
    Object.entries(probs).forEach(function (entry) {
      var cls = entry[0],
        pct = entry[1];
      var isBot = cls.toUpperCase().includes("BOT");
      var color = isBot ? "var(--red)" : "var(--cyan)";
      probBreak.innerHTML +=
        '<div class="prob-item"><div class="prob-cls">' +
        cls +
        "</div>" +
        '<div class="prob-pct" style="color:' +
        color +
        '">' +
        pct.toFixed(1) +
        "%</div></div>";
    });
  }

  if (card) card.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

// ── Show error ──────────────────────────────────────────────────────
function showError(msg) {
  var card = document.getElementById("resultCard");
  var ph = document.getElementById("resultPlaceholder");
  var ec = document.getElementById("errorCard");
  var errMsg = document.getElementById("errorMsg");
  if (card) card.classList.add("hidden");
  if (ph) ph.classList.add("hidden");
  if (ec) ec.classList.remove("hidden");
  if (errMsg) errMsg.textContent = msg;
}

// ── Reset ───────────────────────────────────────────────────────────
function resetResult() {
  var card = document.getElementById("resultCard");
  var ec = document.getElementById("errorCard");
  var ph = document.getElementById("resultPlaceholder");
  if (card) card.classList.add("hidden");
  if (ec) ec.classList.add("hidden");
  if (ph) ph.classList.remove("hidden");
}

// ── Filter features ─────────────────────────────────────────────────
function filterFeatures(query) {
  var items = document.querySelectorAll(".feature-item");
  var q = query.toLowerCase().trim();
  items.forEach(function (item) {
    var name = item.getAttribute("data-name") || "";
    item.classList.toggle("hidden", q.length > 0 && !name.includes(q));
  });
}

// ── Fill sample (botnet or normal) ──────────────────────────────────
function fillSample(type) {
  var data = SAMPLE_DATA ? SAMPLE_DATA[type] || null : null;
  if (!data) {
    alert("Samples not yet loaded. Please wait a moment and try again.");
    return;
  }

  var inputs = document.querySelectorAll(".feat-input");
  var highlightColor = type === "normal" ? "var(--green)" : "var(--red)";

  var btnId = type === "normal" ? "fillNormalBtn" : "fillBotnetBtn";
  var clickedBtn = document.getElementById(btnId);
  if (clickedBtn) {
    clickedBtn.style.opacity = "0.4";
    setTimeout(function () {
      clickedBtn.style.opacity = "1";
    }, 300);
  }

  inputs.forEach(function (inp) {
    var key = inp.name;
    var val = 0;
    if (Object.prototype.hasOwnProperty.call(data, key)) {
      val = data[key];
    } else {
      var found = Object.keys(data).find(function (k) {
        return k.toLowerCase() === key.toLowerCase();
      });
      val = found !== undefined ? data[found] : 0;
    }
    inp.value = val;
    inp.style.borderColor = highlightColor;
    inp.style.transition = "border-color 0.1s";
    setTimeout(function () {
      inp.style.borderColor = "";
    }, 900);
  });

  resetResult();
}

// ── Clear form ──────────────────────────────────────────────────────
function clearForm() {
  document.querySelectorAll(".feat-input").forEach(function (inp) {
    inp.value = 0;
  });
  resetResult();
}
