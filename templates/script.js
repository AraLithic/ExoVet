async function checkHealth() {
  const pill = document.getElementById("health-pill");
  try {
    const res = await fetch("/health");
    const data = await res.json();
    if (data.status === "ok") {
      pill.textContent = "Models Online";
      pill.className = "health-pill ok";
    } else {
      pill.textContent = "Models Degraded";
      pill.className = "health-pill degraded";
    }
  } catch {
    pill.textContent = "API Offline";
    pill.className = "health-pill err";
  }
}

function renderMetrics(meta) {
  const grid = document.getElementById("model-info-grid");
  const cls = meta.classification || {};
  const reg = meta.temperature_regression || {};
  const clsM = cls.metrics || {};
  const regM = reg.metrics || {};

  const cmRows = (clsM.confusion_matrix || [])
    .map((row) => `<code>[${row.join(", ")}]</code>`)
    .join("<br />");

  grid.innerHTML = `
    <div class="metric-card">
      <strong>Classification — ${cls.algorithm || "XGBClassifier"}</strong>
      <div class="muted">Dataset: ${cls.dataset || "koi_cumulative.csv"} (n=${cls.test_rows ?? "?"} test)</div>
      <ul class="metric-list">
        <li>Accuracy: ${clsM.accuracy ?? "-"}</li>
        <li>ROC-AUC: ${clsM.roc_auc ?? "-"}</li>
        <li>Precision: ${clsM.precision ?? "-"}</li>
        <li>Recall: ${clsM.recall ?? "-"}</li>
        <li>F1-Score: ${clsM.f1_score ?? "-"}</li>
      </ul>
      <div class="muted" style="margin-top:0.5rem;">Confusion Matrix (FP, CONF):<br />${cmRows || "-"}</div>
    </div>
    <div class="metric-card">
      <strong>Temperature — ${reg.algorithm || "Regressor"}</strong>
      <div class="muted">Dataset: ${reg.dataset || "ps_composite.csv"} (n=${reg.test_rows ?? "?"} test)</div>
      <ul class="metric-list">
        <li>R²: ${regM.r2 ?? "-"}</li>
        <li>MAE: ${regM.mae ?? "-"} K</li>
        <li>RMSE: ${regM.rmse ?? "-"} K</li>
      </ul>
    </div>
  `;
}

async function loadModelInfo() {
  const grid = document.getElementById("model-info-grid");
  try {
    const res = await fetch("/model-info");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const meta = await res.json();
    renderMetrics(meta);
  } catch (err) {
    grid.innerHTML = `<p class="muted">Could not load model metadata: ${err.message}</p>`;
  }
}

function parseFormPayload(form) {
  const fd = new FormData(form);
  const payload = {};
  for (const [k, v] of fd.entries()) {
    const trimmed = String(v).trim();
    payload[k] = trimmed === "" ? null : Number(trimmed);
  }
  return payload;
}

document.getElementById("classification-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const box = document.getElementById("classification-result");
  box.className = "result-box";
  box.textContent = "Classifying...";

  try {
    const payload = parseFormPayload(e.target);
    const res = await fetch("/predict/classification", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);

    box.innerHTML = `
      <div><strong>Prediction:</strong> ${data.predicted_class}</div>
      <div><strong>CONFIRMED Probability:</strong> ${(data.confirmed_probability * 100).toFixed(2)}%</div>
      <div><strong>FALSE POSITIVE Probability:</strong> ${(data.false_positive_probability * 100).toFixed(2)}%</div>
    `;
  } catch (err) {
    box.className = "result-box error";
    box.textContent = `Error: ${err.message}`;
  }
});

document.getElementById("temperature-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const box = document.getElementById("temperature-result");
  box.className = "result-box";
  box.textContent = "Predicting equilibrium temperature...";

  try {
    const payload = parseFormPayload(e.target);
    const res = await fetch("/predict/temperature", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);

    box.innerHTML = `
      <div><strong>Estimated Equilibrium Temperature:</strong> ${data.predicted_temperature_kelvin} ${data.unit}</div>
      <div class="muted">Model: ${data.algorithm}</div>
    `;
  } catch (err) {
    box.className = "result-box error";
    box.textContent = `Error: ${err.message}`;
  }
});

document.getElementById("fill-cls-sample").addEventListener("click", () => {
  const f = document.getElementById("classification-form");
  const sample = {
    koi_period: 12.5, koi_impact: 0.25, koi_duration: 3.4, koi_depth: 850,
    koi_model_snr: 42, koi_steff: 5600, koi_slogg: 4.4, koi_srad: 1.0,
    koi_prad: 1.8, koi_teq: 820,
  };
  Object.entries(sample).forEach(([k, v]) => { if (f.elements[k]) f.elements[k].value = v; });
});

document.getElementById("fill-temp-sample").addEventListener("click", () => {
  const f = document.getElementById("temperature-form");
  f.elements.pl_orbsmax.value = 0.05;
  f.elements.st_teff.value = 5700;
  f.elements.st_rad.value = 1.05;
});

checkHealth();
loadModelInfo();