// ─── Shared ────────────────────────────────────────────────────────────────

const C = {
  accent:    '#b85c38',
  accentDark:'#8e4328',
  success:   '#397367',
  danger:    '#c44536',
  purple:    '#7b5ea7',
  gold:      '#c48a21',
  muted:     '#65584f',
};

if (typeof Chart !== 'undefined') {
  Chart.defaults.font.family = '"Source Sans 3", sans-serif';
  Chart.defaults.color = C.muted;
}

function makeChart(id, config) {
  const el = document.getElementById(id);
  return el ? new Chart(el, config) : null;
}

// ─── Student predictor ─────────────────────────────────────────────────────

async function postPrediction(formValues) {
  const res = await fetch('/predict', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(formValues),
  });
  return res.json();
}

function renderPrediction(result) {
  const card = document.getElementById('prediction-card');
  const list = document.getElementById('recommendation-list');
  if (!card || !list) return;

  if (result.error) {
    card.className = 'prediction-card risk';
    card.innerHTML = `
      <p class="prediction-status">Unable to predict</p>
      <p class="prediction-meta">${result.error}</p>`;
    list.innerHTML = '<li>Run the training script, then try again.</li>';
    return;
  }

  const cls = result.prediction === 'At Risk' ? 'risk' : 'safe';
  const prob = result.risk_probability !== null
    ? `Risk probability: ${(result.risk_probability * 100).toFixed(1)}%`
    : 'Risk probability unavailable';

  card.className = `prediction-card ${cls}`;
  card.innerHTML = `
    <p class="prediction-status">${result.prediction}</p>
    <p class="prediction-meta">Best model: ${result.model_name}</p>
    <p class="prediction-meta">${prob}</p>`;

  list.innerHTML = result.recommendations.map(r => `<li>${r}</li>`).join('');
}

function setupPredictionForm() {
  const form = document.getElementById('prediction-form');
  if (!form) return;
  form.addEventListener('submit', async (e) => {
    e.preventDefault();
    const payload = Object.fromEntries(new FormData(form).entries());
    renderPrediction(await postPrediction(payload));
  });
}

// ─── Teacher dashboard ─────────────────────────────────────────────────────

async function loadTeacherDashboard() {
  if (!document.getElementById('risk-chart')) return;

  const [dash, analytics] = await Promise.all([
    fetch('/api/dashboard').then(r => r.json()),
    fetch('/api/analytics').then(r => r.json()),
  ]);

  if (dash.error) {
    document.getElementById('best-model-box').textContent = dash.error;
    return;
  }

  // Best model summary
  document.getElementById('best-model-box').textContent =
    `${dash.best_model} selected (highest F1 score). Training rows: ${dash.training_rows_used.toLocaleString()}.`;

  // Model comparison table
  document.querySelector('#metric-table tbody').innerHTML =
    Object.entries(dash.model_metrics)
      .map(([name, m]) => `
        <tr>
          <td>${name}</td>
          <td>${m.accuracy}</td>
          <td>${m.precision}</td>
          <td>${m.recall}</td>
          <td>${m.f1}</td>
        </tr>`)
      .join('');

  // ── Risk distribution doughnut ───────────────────────────────────────────
  const dist = dash.dashboard.risk_distribution;
  makeChart('risk-chart', {
    type: 'doughnut',
    data: {
      labels: Object.keys(dist),
      datasets: [{ data: Object.values(dist), backgroundColor: [C.danger, C.success], borderWidth: 0 }],
    },
    options: { responsive: true, plugins: { legend: { position: 'bottom' } } },
  });

  // ── Class averages bar ───────────────────────────────────────────────────
  const avgs = dash.dashboard.class_averages;
  makeChart('averages-chart', {
    type: 'bar',
    data: {
      labels: ['Marks Average', 'Attendance (%)', 'Assignment Score', 'Participation (×10)'],
      datasets: [{
        label: 'Class Average',
        data: [avgs.marks_average, avgs.attendance, avgs.assignment_score, avgs.participation * 10],
        backgroundColor: [C.accent, C.success, C.purple, C.gold],
        borderRadius: 8,
        borderSkipped: false,
      }],
    },
    options: {
      responsive: true,
      plugins: { legend: { display: false } },
      scales: {
        y: { min: 0, max: 100, grid: { color: 'rgba(101,88,79,0.1)' } },
        x: { grid: { display: false } },
      },
    },
  });

  // ── Feature importance horizontal bar (best model) ───────────────────────
  const importances = analytics.feature_importances || {};
  const bestImp = importances[dash.best_model] || importances[Object.keys(importances)[0]];
  if (bestImp) {
    const fiLabels = Object.keys(bestImp).map(k =>
      k.replace(/_/g, ' ').replace(/\b\w/g, c => c.toUpperCase())
    );
    makeChart('importance-chart', {
      type: 'bar',
      data: {
        labels: fiLabels,
        datasets: [{
          label: `${dash.best_model} Importance`,
          data: Object.values(bestImp),
          backgroundColor: [C.accent, C.success, C.purple, C.gold],
          borderRadius: 6,
          borderSkipped: false,
        }],
      },
      options: {
        indexAxis: 'y',
        responsive: true,
        plugins: { legend: { display: false } },
        scales: {
          x: { min: 0, max: 1, grid: { color: 'rgba(101,88,79,0.1)' } },
          y: { grid: { display: false } },
        },
      },
    });
  }

  // ── Attendance vs marks scatter ──────────────────────────────────────────
  const scatter = analytics.scatter_sample || [];
  makeChart('scatter-chart', {
    type: 'scatter',
    data: {
      datasets: [
        {
          label: 'At Risk',
          data: scatter.filter(p => p.risk === 1).map(p => ({ x: p.x, y: p.y })),
          backgroundColor: 'rgba(196,69,54,0.55)',
          pointRadius: 4,
        },
        {
          label: 'Not At Risk',
          data: scatter.filter(p => p.risk === 0).map(p => ({ x: p.x, y: p.y })),
          backgroundColor: 'rgba(57,115,103,0.45)',
          pointRadius: 4,
        },
      ],
    },
    options: {
      responsive: true,
      plugins: { legend: { position: 'bottom' } },
      scales: {
        x: {
          title: { display: true, text: 'Attendance (%)' },
          min: 0, max: 100,
          grid: { color: 'rgba(101,88,79,0.1)' },
        },
        y: {
          title: { display: true, text: 'Marks Average' },
          min: 0, max: 100,
          grid: { color: 'rgba(101,88,79,0.1)' },
        },
      },
    },
  });

  // ── Grade distribution bar ───────────────────────────────────────────────
  const gradeDist = analytics.grade_distribution || {};
  const gradeColors = { A: C.success, B: '#5a8fa8', C: C.gold, D: C.accent, F: C.danger };
  makeChart('grade-chart', {
    type: 'bar',
    data: {
      labels: Object.keys(gradeDist),
      datasets: [{
        label: 'Students',
        data: Object.values(gradeDist),
        backgroundColor: Object.keys(gradeDist).map(g => gradeColors[g] || C.muted),
        borderRadius: 8,
        borderSkipped: false,
      }],
    },
    options: {
      responsive: true,
      plugins: { legend: { display: false } },
      scales: {
        y: { grid: { color: 'rgba(101,88,79,0.1)' } },
        x: { grid: { display: false } },
      },
    },
  });
}

// ─── History page ──────────────────────────────────────────────────────────

function makeTrendChart(id, labels, label, data, color) {
  return makeChart(id, {
    type: 'line',
    data: {
      labels,
      datasets: [{
        label,
        data,
        borderColor: color,
        backgroundColor: color + '22',
        borderWidth: 2.5,
        pointRadius: 4,
        fill: true,
        tension: 0.35,
      }],
    },
    options: {
      responsive: true,
      plugins: { legend: { display: false } },
      scales: {
        y: { grid: { color: 'rgba(101,88,79,0.1)' } },
        x: { grid: { display: false } },
      },
    },
  });
}

async function loadHistoryPage() {
  if (!document.getElementById('combined-trend-chart')) return;

  const data = await fetch('/api/history').then(r => r.json());
  if (data.error) {
    document.querySelector('main').innerHTML = `<p class="chart-sub" style="padding:24px">${data.error}</p>`;
    return;
  }

  const wkLabels = data.weeks.map(w => `Week ${w}`);
  const m = data.metrics;

  // Combined multi-series line chart
  makeChart('combined-trend-chart', {
    type: 'line',
    data: {
      labels: wkLabels,
      datasets: [
        { label: 'Marks Average',      data: m.marks_average,                  borderColor: C.accent,  backgroundColor: C.accent  + '18', borderWidth: 2.5, pointRadius: 3, fill: false, tension: 0.35 },
        { label: 'Attendance (%)',      data: m.attendance,                     borderColor: C.success, backgroundColor: C.success + '18', borderWidth: 2.5, pointRadius: 3, fill: false, tension: 0.35 },
        { label: 'Assignment Score',    data: m.assignment_score,               borderColor: C.purple,  backgroundColor: C.purple  + '18', borderWidth: 2.5, pointRadius: 3, fill: false, tension: 0.35 },
        { label: 'Participation (×10)', data: m.participation.map(v => v * 10), borderColor: C.gold,    backgroundColor: C.gold    + '18', borderWidth: 2.5, pointRadius: 3, fill: false, tension: 0.35 },
      ],
    },
    options: {
      responsive: true,
      plugins: { legend: { position: 'bottom' } },
      scales: {
        y: { min: 0, max: 100, grid: { color: 'rgba(101,88,79,0.1)' } },
        x: { grid: { display: false } },
      },
    },
  });

  // At-risk count area chart
  makeChart('atrisk-trend-chart', {
    type: 'line',
    data: {
      labels: wkLabels,
      datasets: [{
        label: 'At-Risk Students',
        data: data.at_risk_counts,
        borderColor: C.danger,
        backgroundColor: C.danger + '22',
        borderWidth: 2.5,
        pointRadius: 4,
        fill: true,
        tension: 0.35,
      }],
    },
    options: {
      responsive: true,
      plugins: { legend: { display: false } },
      scales: {
        y: { grid: { color: 'rgba(101,88,79,0.1)' } },
        x: { grid: { display: false } },
      },
    },
  });

  // Individual metric breakdowns
  makeTrendChart('marks-trend-chart',       wkLabels, 'Marks Average',   m.marks_average,   C.accent);
  makeTrendChart('attendance-trend-chart',  wkLabels, 'Attendance (%)',   m.attendance,      C.success);
  makeTrendChart('assignment-trend-chart',  wkLabels, 'Assignment Score', m.assignment_score, C.purple);
  makeTrendChart('participation-trend-chart', wkLabels, 'Participation',  m.participation,   C.gold);
}

// ─── Bootstrap ─────────────────────────────────────────────────────────────

setupPredictionForm();
loadTeacherDashboard();
loadHistoryPage();
