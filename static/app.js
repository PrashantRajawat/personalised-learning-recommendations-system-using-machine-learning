async function postPrediction(formValues) {
  const response = await fetch("/predict", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify(formValues),
  });

  return response.json();
}

function renderPrediction(result) {
  const card = document.getElementById("prediction-card");
  const recommendationList = document.getElementById("recommendation-list");

  if (!card || !recommendationList) {
    return;
  }

  if (result.error) {
    card.className = "prediction-card risk";
    card.innerHTML = `
            <p class="prediction-status">Unable to predict</p>
            <p class="prediction-meta">${result.error}</p>
        `;
    recommendationList.innerHTML =
      "<li>Run the training script, then try again.</li>";
    return;
  }

  const cardClass = result.prediction === "At Risk" ? "risk" : "safe";
  const probabilityText =
    result.risk_probability !== null
      ? `Risk probability: ${(result.risk_probability * 100).toFixed(1)}%`
      : "Risk probability unavailable";

  card.className = `prediction-card ${cardClass}`;
  card.innerHTML = `
        <p class="prediction-status">${result.prediction}</p>
        <p class="prediction-meta">Best model: ${result.model_name}</p>
        <p class="prediction-meta">${probabilityText}</p>
    `;

  recommendationList.innerHTML = result.recommendations
    .map((recommendation) => `<li>${recommendation}</li>`)
    .join("");
}

function setupPredictionForm() {
  const form = document.getElementById("prediction-form");
  if (!form) {
    return;
  }

  form.addEventListener("submit", async (event) => {
    event.preventDefault();

    const formData = new FormData(form);
    const payload = Object.fromEntries(formData.entries());
    const result = await postPrediction(payload);
    renderPrediction(result);
  });
}

async function loadTeacherDashboard() {
  const chartNode = document.getElementById("risk-chart");
  const tableBody = document.querySelector("#metric-table tbody");
  const bestModelBox = document.getElementById("best-model-box");

  if (!chartNode || !tableBody || !bestModelBox) {
    return;
  }

  const response = await fetch("/api/dashboard");
  const payload = await response.json();

  if (payload.error) {
    bestModelBox.textContent = payload.error;
    return;
  }

  const metrics = payload.model_metrics;
  bestModelBox.textContent = `${payload.best_model} selected using the highest F1 score. Training rows: ${payload.training_rows_used.toLocaleString()}.`;

  tableBody.innerHTML = Object.entries(metrics)
    .map(
      ([modelName, values]) => `
            <tr>
                <td>${modelName}</td>
                <td>${values.accuracy}</td>
                <td>${values.precision}</td>
                <td>${values.recall}</td>
                <td>${values.f1}</td>
            </tr>
        `,
    )
    .join("");

  const distribution = payload.dashboard.risk_distribution;
  new Chart(chartNode, {
    type: "doughnut",
    data: {
      labels: Object.keys(distribution),
      datasets: [
        {
          data: Object.values(distribution),
          backgroundColor: ["#c44536", "#397367"],
          borderWidth: 0,
        },
      ],
    },
    options: {
      responsive: true,
      plugins: {
        legend: {
          position: "bottom",
        },
      },
    },
  });
}

setupPredictionForm();
loadTeacherDashboard();
