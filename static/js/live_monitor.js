(function () {
  'use strict';

  const MAX_POINTS = 60;
  const MAX_ROWS = 80;

  let source = null;
  let running = false;

  const els = {
    feedBody: document.getElementById('feedBody'),
    toggleBtn: document.getElementById('toggleBtn'),
    clearBtn: document.getElementById('clearBtn'),
    streamDot: document.getElementById('streamDot'),
    streamStatus: document.getElementById('streamStatus'),
    kpiTotal: document.getElementById('kpiTotal'),
    kpiBot: document.getElementById('kpiBot'),
    kpiNormal: document.getElementById('kpiNormal'),
    kpiConf: document.getElementById('kpiConf'),
    lastLabel: document.getElementById('lastLabel'),
    probChart: document.getElementById('probChart'),
  };

  const state = {
    total: 0,
    bot: 0,
    normal: 0,
    lastConf: null,
    points: [],
    labels: [],
  };

  function setStatus(mode, text) {
    if (els.streamStatus) els.streamStatus.textContent = text;
    if (!els.streamDot) return;

    if (mode === 'alive') {
      els.streamDot.style.background = 'var(--green)';
      els.streamDot.style.boxShadow = '0 0 10px rgba(0,230,118,0.6)';
    } else if (mode === 'paused') {
      els.streamDot.style.background = 'var(--yellow)';
      els.streamDot.style.boxShadow = '0 0 10px rgba(255,215,64,0.5)';
    } else {
      els.streamDot.style.background = 'var(--text-3)';
      els.streamDot.style.boxShadow = 'none';
    }
  }

  function fmtTime(ts) {
    const d = new Date(ts * 1000);
    return d.toLocaleTimeString();
  }

  function clampPct(v) {
    if (!isFinite(v)) return 0;
    return Math.max(0, Math.min(100, v));
  }

  let chart = null;
  function initChart() {
    if (!els.probChart || typeof Chart === 'undefined') return;
    const ctx = els.probChart.getContext('2d');

    chart = new Chart(ctx, {
      type: 'line',
      data: {
        labels: state.labels,
        datasets: [
          {
            label: 'P(BOTNET) %',
            data: state.points,
            borderColor: CYBER_COLORS.red,
            backgroundColor: 'rgba(255,82,82,0.10)',
            tension: 0.35,
            fill: true,
            pointRadius: 0,
            borderWidth: 2,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: false,
        scales: {
          y: {
            min: 0,
            max: 100,
            ticks: { callback: (v) => v + '%' },
            grid: { color: 'rgba(255,255,255,0.05)' },
          },
          x: {
            grid: { display: false },
            ticks: { display: false },
          },
        },
        plugins: {
          legend: { display: false },
          tooltip: {
            callbacks: {
              label: (ctx) => ` P(BOTNET): ${ctx.raw.toFixed(1)}%`,
            },
          },
        },
      },
    });
  }

  function updateKPIs() {
    if (els.kpiTotal) els.kpiTotal.textContent = String(state.total);
    if (els.kpiBot) els.kpiBot.textContent = String(state.bot);
    if (els.kpiNormal) els.kpiNormal.textContent = String(state.normal);
    if (els.kpiConf) els.kpiConf.textContent = state.lastConf == null ? '–' : state.lastConf.toFixed(1) + '%';
  }

  function appendRow(event) {
    if (!els.feedBody) return;

    const pred = event.prediction || {};
    const label = (pred.label || '').toString();
    const isBot = !!pred.is_botnet;
    const conf = clampPct(Number(pred.confidence || 0));
    const thr = Number(pred.threshold_used || 0.5);

    const tr = document.createElement('tr');
    tr.style.borderBottom = '1px solid rgba(255,255,255,0.06)';

    const tdTime = document.createElement('td');
    tdTime.style.padding = '10px 12px';
    tdTime.style.color = 'var(--text-2)';
    tdTime.textContent = fmtTime(event.ts);

    const tdLabel = document.createElement('td');
    tdLabel.style.padding = '10px 12px';
    tdLabel.style.fontWeight = '800';
    tdLabel.style.color = isBot ? 'var(--red)' : 'var(--green)';
    tdLabel.textContent = label;

    const tdConf = document.createElement('td');
    tdConf.style.padding = '10px 12px';
    tdConf.style.fontFamily = "'Outfit', sans-serif";
    tdConf.style.color = 'var(--text-1)';
    tdConf.textContent = conf.toFixed(1) + '%';

    const tdThr = document.createElement('td');
    tdThr.style.padding = '10px 12px';
    tdThr.style.color = 'var(--text-2)';
    tdThr.textContent = thr.toFixed(2);

    tr.appendChild(tdTime);
    tr.appendChild(tdLabel);
    tr.appendChild(tdConf);
    tr.appendChild(tdThr);

    if (els.feedBody.firstChild) {
      els.feedBody.insertBefore(tr, els.feedBody.firstChild);
    } else {
      els.feedBody.appendChild(tr);
    }

    while (els.feedBody.children.length > MAX_ROWS) {
      els.feedBody.removeChild(els.feedBody.lastChild);
    }
  }

  function pushChartPoint(event) {
    const pred = event.prediction || {};
    const probs = pred.probabilities || {};

    let botPct = null;
    for (const [k, v] of Object.entries(probs)) {
      if (String(k).toUpperCase() === 'BOTNET') {
        botPct = Number(v);
      }
    }

    if (botPct == null) {
      // If probabilities are missing, approximate from confidence when predicted BOTNET.
      if (pred.is_botnet) botPct = clampPct(Number(pred.confidence || 0));
      else botPct = 100 - clampPct(Number(pred.confidence || 0));
    }

    state.points.push(clampPct(botPct));
    state.labels.push(String(event.seq || state.points.length));

    if (state.points.length > MAX_POINTS) {
      state.points.shift();
      state.labels.shift();
    }

    if (chart) chart.update('none');
  }

  function onEventMessage(msg) {
    let event;
    try {
      event = JSON.parse(msg.data);
    } catch (e) {
      return;
    }

    const pred = event.prediction || {};
    const isBot = !!pred.is_botnet;
    const conf = clampPct(Number(pred.confidence || 0));

    state.total += 1;
    if (isBot) state.bot += 1;
    else state.normal += 1;

    state.lastConf = conf;

    if (els.lastLabel) {
      els.lastLabel.textContent = pred.label || '–';
      els.lastLabel.style.color = isBot ? 'var(--red)' : 'var(--green)';
    }

    updateKPIs();
    appendRow(event);
    pushChartPoint(event);
  }

  function start() {
    if (running) return;
    running = true;

    setStatus('alive', 'Connected');
    if (els.toggleBtn) els.toggleBtn.textContent = 'Pause';

    source = new EventSource('/api/live-stream');

    source.onmessage = onEventMessage;

    source.onerror = function () {
      setStatus('down', 'Disconnected');
      if (els.toggleBtn) els.toggleBtn.textContent = 'Start';
      running = false;
      if (source) {
        source.close();
        source = null;
      }
    };
  }

  function pause() {
    if (!running) return;
    running = false;

    setStatus('paused', 'Paused');
    if (els.toggleBtn) els.toggleBtn.textContent = 'Start';

    if (source) {
      source.close();
      source = null;
    }
  }

  function toggle() {
    if (running) pause();
    else start();
  }

  function clearFeed() {
    if (els.feedBody) els.feedBody.innerHTML = '';

    state.total = 0;
    state.bot = 0;
    state.normal = 0;
    state.lastConf = null;

    state.points.length = 0;
    state.labels.length = 0;

    if (els.lastLabel) {
      els.lastLabel.textContent = '–';
      els.lastLabel.style.color = 'var(--text-2)';
    }

    updateKPIs();
    if (chart) chart.update('none');
  }

  function init() {
    initChart();
    updateKPIs();
    setStatus('down', 'Disconnected');

    if (els.toggleBtn) els.toggleBtn.addEventListener('click', toggle);
    if (els.clearBtn) els.clearBtn.addEventListener('click', clearFeed);
  }

  document.addEventListener('DOMContentLoaded', init);
})();
