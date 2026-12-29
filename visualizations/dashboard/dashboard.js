const get = (id) => document.getElementById(id);
const integer = new Intl.NumberFormat();
const decimal = new Intl.NumberFormat(undefined, { maximumFractionDigits: 1 });
const utc = new Intl.DateTimeFormat(undefined, {
  timeZone: 'UTC', month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit', second: '2-digit', hourCycle: 'h23',
});
let recentScores = [];
let refreshing = false;

function metric(value, suffix) {
  return value === null || value === undefined ? '—' : `${decimal.format(value)} ${suffix}`;
}

function drawChart() {
  const canvas = get('risk-chart');
  const ratio = window.devicePixelRatio || 1;
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  canvas.width = Math.round(width * ratio);
  canvas.height = Math.round(height * ratio);
  const context = canvas.getContext('2d');
  context.scale(ratio, ratio);
  const left = 38;
  const right = width - 12;
  const top = 14;
  const bottom = height - 22;
  const y = (value) => bottom - (bottom - top) * value;
  const x = (index) => recentScores.length === 1
    ? (left + right) / 2
    : left + (right - left) * index / (recentScores.length - 1);
  context.font = '12px system-ui';
  [0, 0.25, 0.5, 0.75, 1].forEach((value) => {
    const row = y(value);
    context.strokeStyle = '#d9e2dd';
    context.beginPath();
    context.moveTo(left, row);
    context.lineTo(right, row);
    context.stroke();
    context.fillStyle = '#526562';
    context.fillText(value.toFixed(2), 0, row + 4);
  });
  if (recentScores.length === 0) {
    context.fillText('Failure scores appear after Spark processes a replay file.', left + 12, top + 22);
    return;
  }
  const plot = (field, color, dash) => {
    context.strokeStyle = color;
    context.lineWidth = 2;
    context.setLineDash(dash);
    context.beginPath();
    recentScores.forEach((row, index) => {
      if (index === 0) context.moveTo(x(index), y(row[field]));
      else context.lineTo(x(index), y(row[field]));
    });
    context.stroke();
    context.setLineDash([]);
  };
  plot('threshold', '#ab471b', [6, 4]);
  plot('probability', '#006b57', []);
  context.fillStyle = '#006b57';
  recentScores.forEach((row, index) => {
    context.beginPath();
    context.arc(x(index), y(row.probability), 2.4, 0, 2 * Math.PI);
    context.fill();
  });
  context.fillStyle = '#526562';
  const startTime = utc.format(new Date(recentScores[0].processing_time));
  context.fillText(startTime, left, bottom + 17);
  if (recentScores.length > 1 && width > 260) {
    const endTime = utc.format(new Date(recentScores.at(-1).processing_time));
    context.fillText(endTime, right - context.measureText(endTime).width, bottom + 17);
  }
}

function renderAlerts(alerts) {
  const table = get('alerts');
  const activeEvent = document.activeElement?.dataset.acknowledgement;
  let restoredFocus;
  table.replaceChildren();
  if (alerts.length === 0) {
    const cell = table.insertRow().insertCell();
    cell.colSpan = 8;
    cell.textContent = 'No events have met or exceeded the alert cutoff.';
  }
  for (const alert of alerts) {
    const row = table.insertRow();
    const values = [
      alert.event_id, utc.format(new Date(alert.event_time)), utc.format(new Date(alert.processing_time)),
      alert.probability.toFixed(6), alert.threshold.toFixed(6), alert.model_version, alert.alert_status,
    ];
    for (const value of values) row.insertCell().textContent = value;
    row.cells[1].title = alert.event_time;
    row.cells[2].title = alert.processing_time;
    row.cells[3].title = String(alert.probability);
    row.cells[4].title = String(alert.threshold);
    row.cells[6].dataset.status = alert.alert_status;
    const action = row.insertCell();
    if (alert.alert_status === 'open') {
      const button = document.createElement('button');
      button.textContent = 'Acknowledge';
      button.setAttribute('aria-label', `Acknowledge alert ${alert.event_id}`);
      button.dataset.acknowledgement = `${alert.event_id}/${alert.model_version}`;
      button.addEventListener('click', () => acknowledge(alert, button));
      action.append(button);
      if (activeEvent === button.dataset.acknowledgement) restoredFocus = button;
    } else {
      action.textContent = '—';
    }
  }
  restoredFocus?.focus();
}

async function acknowledge(alert, button) {
  button.disabled = true;
  try {
    const response = await fetch('/api/acknowledge', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ event_id: alert.event_id, model_version: alert.model_version }),
    });
    if (!response.ok) throw new Error('Action failed');
    await refresh();
  } catch {
    get('status').textContent = 'Acknowledgement failed. Try again.';
    button.disabled = false;
  }
}

async function refresh() {
  if (refreshing) return;
  refreshing = true;
  try {
    const response = await fetch('/api/dashboard', { cache: 'no-store' });
    if (!response.ok) throw new Error('Refresh failed');
    const snapshot = await response.json();
    get('status').textContent = `Updated ${utc.format(new Date())} UTC`;
    get('total-events').textContent = integer.format(snapshot.counts.predictions);
    get('open-alerts').textContent = integer.format(snapshot.counts.open_alerts);
    get('processing-rate').textContent = metric(snapshot.latest_batch?.processedRowsPerSecond, 'rows/s');
    get('latency').textContent = metric(snapshot.recent_p95_latency_ms, 'ms');
    if (snapshot.latest_batch) {
      const batch = snapshot.latest_batch;
      get('batch-summary').textContent = `Batch ${batch.batchId} · ${metric(batch.inputRowsPerSecond, 'rows/s in')} · ${metric(batch.batchDuration, 'ms')}`;
    }
    recentScores = snapshot.predictions.reverse();
    const latestScore = recentScores.at(-1);
    const cutoff = get('alert-cutoff');
    cutoff.textContent = latestScore
      ? `Alert cutoff (latest model): ${latestScore.threshold.toFixed(6)}`
      : 'Alert cutoff';
    cutoff.title = latestScore ? `${latestScore.model_version}: ${latestScore.threshold}` : '';
    drawChart();
    renderAlerts(snapshot.alerts);
  } catch {
    get('status').textContent = 'Dashboard refresh failed';
  } finally {
    refreshing = false;
  }
}

window.addEventListener('resize', drawChart);
refresh();
window.setInterval(refresh, 2000);
