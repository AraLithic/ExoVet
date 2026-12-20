function formToNumbers(form) {
  const data = {};
  for (const [k, v] of new FormData(form).entries()) {
    data[k] = Number(v);
  }
  return data;
}

async function postJson(url, payload, outEl) {
  outEl.textContent = "loading...";
  try {
    const res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const text = await res.text();
    outEl.textContent = text;
  } catch (err) {
    outEl.textContent = String(err);
  }
}

document.getElementById("cls-form").addEventListener("submit", (e) => {
  e.preventDefault();
  postJson("/predict/classification", formToNumbers(e.target), document.getElementById("cls-out"));
});

document.getElementById("temp-form").addEventListener("submit", (e) => {
  e.preventDefault();
  postJson("/predict/temperature", formToNumbers(e.target), document.getElementById("temp-out"));
});

fetch("/health")
  .then((r) => r.json())
  .then((d) => {
    document.getElementById("health").textContent =
      `status: ${d.status} | cls: ${d.classifier_loaded} | temp: ${d.temperature_regressor_loaded}`;
  })
  .catch(() => {
    document.getElementById("health").textContent = "status: error";
  });

fetch("/model-info")
  .then((r) => r.json())
  .then((d) => {
    document.getElementById("info-out").textContent = JSON.stringify(d, null, 2);
  })
  .catch(() => {
    document.getElementById("info-out").textContent = "failed to load /model-info";
  });