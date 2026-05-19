const SEVERITY_LABELS = {
  1: { name: "Low", desc: "Minor impact — limited disruption expected." },
  2: { name: "Moderate", desc: "Noticeable impact — some delays likely." },
  3: { name: "High", desc: "Significant impact — substantial delays possible." },
  4: { name: "Severe", desc: "Critical impact — major disruption expected." },
};

const CHART_COLORS = {
  1: "rgba(34, 197, 94, 0.85)",
  2: "rgba(59, 130, 246, 0.85)",
  3: "rgba(245, 158, 11, 0.85)",
  4: "rgba(239, 68, 68, 0.85)",
};

function authHeaders() {
  const token = localStorage.getItem("access_token");
  const headers = { "Content-Type": "application/json" };
  if (token) headers.Authorization = `Bearer ${token}`;
  return headers;
}

window.authHeaders = authHeaders;

let severityProbaChart = null;

async function parseJsonResponse(response) {
  const text = await response.text();
  if (!text) return {};
  try {
    return JSON.parse(text);
  } catch {
    throw new Error("invalid_json");
  }
}

function chartDefaults() {
  Chart.defaults.color = "#94a3b8";
  Chart.defaults.borderColor = "rgba(148, 163, 184, 0.15)";
  Chart.defaults.font.family = '"Segoe UI", system-ui, -apple-system, sans-serif';
}

function renderSeverityProbabilities(probabilities, highlight) {
  const canvas = document.getElementById("severity-proba-chart");
  if (!canvas || typeof Chart === "undefined" || !probabilities) return;

  chartDefaults();
  const levels = [1, 2, 3, 4];
  const labels = levels.map((l) => `Level ${l}`);
  const data = levels.map((l) => (probabilities[String(l)] ?? 0) * 100);
  const colors = levels.map((l) =>
    l === highlight ? CHART_COLORS[l] : CHART_COLORS[l].replace("0.85", "0.35")
  );

  if (severityProbaChart) severityProbaChart.destroy();
  severityProbaChart = new Chart(canvas, {
    type: "bar",
    data: {
      labels,
      datasets: [
        {
          label: "Probability (%)",
          data,
          backgroundColor: colors,
          borderRadius: 6,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        y: {
          beginAtZero: true,
          max: 100,
          ticks: { callback: (v) => `${v}%` },
        },
      },
    },
  });
}

async function loadWeatherOptions() {
  const select = document.getElementById("weather");
  if (!select) return;
  try {
    const res = await fetch("/weather-options");
    if (!res.ok) return;
    const data = await parseJsonResponse(res);
    select.innerHTML = data.conditions
      .slice(0, 40)
      .map((c) => `<option value="${c}">${c}</option>`)
      .join("");
  } catch {
    /* keep defaults */
  }
}

loadWeatherOptions();

const form = document.getElementById("predict-form");
const placeholder = document.getElementById("result-placeholder");
const content = document.getElementById("result-content");
const errorEl = document.getElementById("result-error");
const badge = document.getElementById("severity-badge");
const level = document.getElementById("result-level");
const desc = document.getElementById("result-desc");

function showError(message) {
  if (!errorEl) return;
  errorEl.textContent = message;
  errorEl.classList.remove("hidden");
  placeholder?.classList.remove("hidden");
  content?.classList.add("hidden");
}

function hideError() {
  errorEl?.classList.add("hidden");
}

function showResult(prediction, probabilities) {
  hideError();
  const info = SEVERITY_LABELS[prediction] || {
    name: `Level ${prediction}`,
    desc: "Prediction from model.",
  };
  badge.textContent = `Severity ${prediction}`;
  badge.className = `severity-badge severity-${prediction}`;
  level.textContent = info.name;
  desc.textContent = info.desc;
  placeholder?.classList.add("hidden");
  content?.classList.remove("hidden");
  if (probabilities) {
    renderSeverityProbabilities(probabilities, prediction);
  }
}

if (form) {
  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    hideError();

    const payload = {
      temperature: parseFloat(document.getElementById("temperature").value),
      humidity: parseFloat(document.getElementById("humidity").value),
      visibility: parseFloat(document.getElementById("visibility").value),
      wind_speed: parseFloat(document.getElementById("wind_speed").value),
      precipitation: parseFloat(document.getElementById("precipitation")?.value || 0),
      pressure: parseFloat(document.getElementById("pressure")?.value || 29.9),
      distance: parseFloat(document.getElementById("distance")?.value || 0.1),
      hour: parseInt(document.getElementById("hour")?.value || 12, 10),
      dayofweek: parseInt(document.getElementById("dayofweek")?.value || 0, 10),
      state: document.getElementById("state")?.value || "CA",
      street: document.getElementById("street")?.value || "",
      weather_condition: document.getElementById("weather").value,
      sunrise_sunset: document.getElementById("sunrise_sunset")?.value || "Day",
      amenity: document.getElementById("amenity")?.checked || false,
      bump: document.getElementById("bump")?.checked || false,
      crossing: document.getElementById("crossing")?.checked || false,
      junction: document.getElementById("junction")?.checked || false,
      traffic_signal: document.getElementById("traffic_signal")?.checked || false,
    };

    form.classList.add("loading");

    try {
      const response = await fetch("/predict", {
        method: "POST",
        headers: authHeaders(),
        credentials: "include",
        body: JSON.stringify(payload),
      });

      let data;
      try {
        data = await parseJsonResponse(response);
      } catch {
        showError(
          response.ok
            ? "Unexpected server response."
            : `Server error (${response.status}). Please try again.`
        );
        return;
      }

      if (response.status === 401) {
        window.location.href = "/login";
        return;
      }

      if (!response.ok) {
        const detail = data.detail;
        showError(
          typeof detail === "string"
            ? detail
            : Array.isArray(detail)
              ? detail.map((d) => d.msg).join(", ")
              : "Prediction failed."
        );
        return;
      }

      showResult(data.prediction, data.probabilities);
    } catch {
      showError("Could not reach the server. Is the API running?");
    } finally {
      form.classList.remove("loading");
    }
  });
}
