const PATHS = {
  q2Input: "../Question2/Input.csv",
  q2Output: "../Question2/Output.csv",
  q3Task1: "../Question3/task1_results.csv",
  q3Task2: "../Question3/task2_results.csv",
  q3Task3: "../Question3/task3_results.csv",
  q3Task4: "../Question3/task4_results.csv",
  q3Task5: "../Question3/task5_results.csv",
};

const COLORS = ["#72e7ff", "#a78bfa", "#6ee7b7", "#fbbf24", "#fb7185", "#f472b6"];
const METHODS = ["Cash / Linear", "Cash / AQ", "Swap / Linear", "Swap / AQ"];
const TAUS = [5, 10, 15, 20, 25, 30];

const fmt = (value, digits = 2) =>
  Number(value).toLocaleString(undefined, {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });

async function fetchText(path) {
  const response = await fetch(path, { cache: "no-store" });
  if (!response.ok) {
    throw new Error(`Could not load ${path}: ${response.status}`);
  }
  return response.text();
}

function parseCsv(text, hasHeader = true) {
  const rows = text
    .replace(/^\uFEFF/, "")
    .trim()
    .split(/\r?\n/)
    .map((line) => line.split(",").map((cell) => cell.trim()));

  if (!hasHeader) return rows;
  const header = rows.shift();
  return rows.map((row) =>
    Object.fromEntries(
      header.map((key, index) => {
        const raw = row[index] ?? "";
        const numeric = Number(raw);
        return [key, raw !== "" && !Number.isNaN(numeric) ? numeric : raw];
      }),
    ),
  );
}

function parseQ2Input(text) {
  const rows = parseCsv(text, false);
  const n = Number(rows[0][0]);
  const quotes = rows.slice(1, n + 1).map((row) => ({
    maturity: row[0],
    cashRate: Number(row[1]),
    swapRate: Number(row[2]),
  }));
  const queryDays = Number(rows[n + 1][0]);
  const swap = rows[n + 2];
  return {
    quotes,
    queryDays,
    swap: {
      fixedRate: Number(swap[0]),
      maturity: swap[1],
      fixedFrequency: swap[2],
      floatingFrequency: swap[3],
    },
  };
}

function parseQ2Output(text) {
  const rows = parseCsv(text, false).map((row) => row.map(Number));
  return {
    discountFactors: rows[0],
    pvs: rows[1],
    parRates: rows[2].map((value) => value * 100),
    risks: rows.slice(3),
  };
}

function metricCard(label, value, note, tone = "") {
  return `
    <article class="metric-card ${tone}">
      <span>${label}</span>
      <strong>${value}</strong>
      <p>${note}</p>
    </article>
  `;
}

function renderMetrics(target, cards) {
  document.querySelector(target).innerHTML = cards.join("");
}

function showError(error) {
  const message = `
    <div class="error">
      <strong>Dashboard data could not be loaded.</strong><br />
      ${error.message}<br /><br />
      Run <code>python3 -m http.server 8080</code> from the repository root,
      then open <code>http://localhost:8080/frontend/</code>.
    </div>
  `;
  ["#q2-summary", "#q3-summary"].forEach((selector) => {
    document.querySelector(selector).innerHTML = message;
  });
}

function svgEl(width = 720, height = 330) {
  return {
    width,
    height,
    svg: `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="chart">`,
  };
}

function niceTicks(min, max, count = 5) {
  if (min === max) return [min];
  return Array.from({ length: count }, (_, index) => min + ((max - min) * index) / (count - 1));
}

function scaleLinear(domainMin, domainMax, rangeMin, rangeMax) {
  const span = domainMax - domainMin || 1;
  return (value) => rangeMin + ((value - domainMin) / span) * (rangeMax - rangeMin);
}

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function renderGroupedBars(target, groups, options = {}) {
  const { width, height, svg } = svgEl(760, options.height ?? 340);
  const margin = { top: 24, right: 22, bottom: 70, left: 58 };
  const innerW = width - margin.left - margin.right;
  const innerH = height - margin.top - margin.bottom;
  const values = groups.flatMap((group) => group.values.map((item) => item.value));
  const min = Math.min(0, ...values);
  const max = Math.max(0, ...values);
  const y = scaleLinear(min, max, margin.top + innerH, margin.top);
  const groupW = innerW / groups.length;
  const barGap = 4;
  const zeroY = y(0);
  let html = svg;

  for (const tick of niceTicks(min, max, 5)) {
    const ty = y(tick);
    html += `<line class="tick" x1="${margin.left}" y1="${ty}" x2="${width - margin.right}" y2="${ty}" />`;
    html += `<text class="tick-label" x="${margin.left - 10}" y="${ty + 4}" text-anchor="end">${fmt(tick, options.digits ?? 1)}</text>`;
  }

  groups.forEach((group, groupIndex) => {
    const x0 = margin.left + groupIndex * groupW + 8;
    const barW = Math.max(6, (groupW - 18 - barGap * (group.values.length - 1)) / group.values.length);
    group.values.forEach((item, itemIndex) => {
      const x = x0 + itemIndex * (barW + barGap);
      const yValue = y(item.value);
      const top = Math.min(yValue, zeroY);
      const h = Math.max(1, Math.abs(zeroY - yValue));
      html += `<rect x="${x}" y="${top}" width="${barW}" height="${h}" rx="5" fill="${item.color ?? COLORS[itemIndex % COLORS.length]}">
        <title>${escapeHtml(group.label)} · ${escapeHtml(item.label)}: ${fmt(item.value, options.digits ?? 2)}</title>
      </rect>`;
    });
    html += `<text class="tick-label" x="${x0 + groupW / 2 - 9}" y="${height - 36}" text-anchor="middle" transform="rotate(-35 ${x0 + groupW / 2 - 9} ${height - 36})">${escapeHtml(group.label)}</text>`;
  });

  html += `<line class="axis" x1="${margin.left}" y1="${zeroY}" x2="${width - margin.right}" y2="${zeroY}" />`;

  if (options.legend) {
    html += renderLegend(options.legend, margin.left, 16);
  }

  html += `</svg>`;
  document.querySelector(target).innerHTML = html;
}

function renderHorizontalBars(target, rows, options = {}) {
  const { width, height, svg } = svgEl(760, options.height ?? 340);
  const margin = { top: 28, right: 42, bottom: 30, left: 96 };
  const innerW = width - margin.left - margin.right;
  const rowH = (height - margin.top - margin.bottom) / rows.length;
  const values = rows.map((row) => row.value);
  const min = Math.min(0, ...values);
  const max = Math.max(0, ...values);
  const x = scaleLinear(min, max, margin.left, margin.left + innerW);
  const zeroX = x(0);
  let html = svg;

  for (const tick of niceTicks(min, max, 5)) {
    const tx = x(tick);
    html += `<line class="tick" x1="${tx}" y1="${margin.top - 8}" x2="${tx}" y2="${height - margin.bottom}" />`;
    html += `<text class="tick-label" x="${tx}" y="${height - 8}" text-anchor="middle">${fmt(tick, options.digits ?? 1)}</text>`;
  }

  rows.forEach((row, index) => {
    const y = margin.top + index * rowH + rowH * 0.18;
    const barX = Math.min(x(row.value), zeroX);
    const barW = Math.max(2, Math.abs(x(row.value) - zeroX));
    const color = row.value >= 0 ? (row.color ?? "#6ee7b7") : "#fb7185";
    html += `<text class="chart-label" x="${margin.left - 14}" y="${y + rowH * 0.43}" text-anchor="end">${escapeHtml(row.label)}</text>`;
    html += `<rect x="${barX}" y="${y}" width="${barW}" height="${rowH * 0.58}" rx="8" fill="${color}">
      <title>${escapeHtml(row.label)}: ${fmt(row.value, options.digits ?? 2)}</title>
    </rect>`;
    html += `<text class="tick-label" x="${row.value >= 0 ? barX + barW + 8 : barX - 8}" y="${y + rowH * 0.4}" text-anchor="${row.value >= 0 ? "start" : "end"}">${fmt(row.value, options.digits ?? 2)}</text>`;
  });

  html += `<line class="axis" x1="${zeroX}" y1="${margin.top - 8}" x2="${zeroX}" y2="${height - margin.bottom}" />`;
  html += `</svg>`;
  document.querySelector(target).innerHTML = html;
}

function renderLineChart(target, series, options = {}) {
  const { width, height, svg } = svgEl(820, options.height ?? 360);
  const margin = { top: 30, right: 34, bottom: 48, left: 58 };
  const innerW = width - margin.left - margin.right;
  const innerH = height - margin.top - margin.bottom;
  const xs = [...new Set(series.flatMap((s) => s.points.map((p) => p.x)))];
  const xIndex = new Map(xs.map((x, index) => [x, index]));
  const allY = series.flatMap((s) => s.points.map((p) => p.y));
  const minY = options.minY ?? Math.min(...allY);
  const maxY = options.maxY ?? Math.max(...allY);
  const x = (value) => margin.left + (xIndex.get(value) / Math.max(1, xs.length - 1)) * innerW;
  const y = scaleLinear(minY, maxY, margin.top + innerH, margin.top);
  let html = svg;

  for (const tick of niceTicks(minY, maxY, 5)) {
    const ty = y(tick);
    html += `<line class="tick" x1="${margin.left}" y1="${ty}" x2="${width - margin.right}" y2="${ty}" />`;
    html += `<text class="tick-label" x="${margin.left - 10}" y="${ty + 4}" text-anchor="end">${fmt(tick, options.digits ?? 1)}</text>`;
  }

  xs.forEach((label) => {
    const tx = x(label);
    html += `<text class="tick-label" x="${tx}" y="${height - 16}" text-anchor="middle">${escapeHtml(label)}</text>`;
  });

  series.forEach((item, index) => {
    const color = item.color ?? COLORS[index % COLORS.length];
    const points = item.points.map((p) => `${x(p.x)},${y(p.y)}`).join(" ");
    html += `<polyline points="${points}" fill="none" stroke="${color}" stroke-width="3" stroke-linecap="round" stroke-linejoin="round" />`;
    item.points.forEach((point) => {
      html += `<circle cx="${x(point.x)}" cy="${y(point.y)}" r="4" fill="${color}">
        <title>${escapeHtml(item.name)} · ${escapeHtml(point.x)}: ${fmt(point.y, options.digits ?? 2)}</title>
      </circle>`;
    });
  });

  html += renderLegend(series.map((s, index) => ({ label: s.name, color: s.color ?? COLORS[index % COLORS.length] })), margin.left, 14);
  html += `</svg>`;
  document.querySelector(target).innerHTML = html;
}

function renderLegend(items, x, y) {
  let html = `<g class="legend">`;
  let cursor = x;
  items.forEach((item) => {
    html += `<circle cx="${cursor}" cy="${y}" r="5" fill="${item.color}" />`;
    html += `<text x="${cursor + 10}" y="${y + 4}">${escapeHtml(item.label)}</text>`;
    cursor += Math.max(92, String(item.label).length * 8 + 28);
  });
  html += `</g>`;
  return html;
}

function renderHeatmap(target, rows, cols, valueFn) {
  const { width, height, svg } = svgEl(760, 340);
  const margin = { top: 46, right: 18, bottom: 28, left: 58 };
  const cellW = (width - margin.left - margin.right) / cols.length;
  const cellH = (height - margin.top - margin.bottom) / rows.length;
  let html = svg;

  cols.forEach((col, i) => {
    html += `<text class="tick-label" x="${margin.left + i * cellW + cellW / 2}" y="24" text-anchor="middle">${escapeHtml(col)}</text>`;
  });

  rows.forEach((row, r) => {
    html += `<text class="chart-label" x="${margin.left - 16}" y="${margin.top + r * cellH + cellH / 2 + 5}" text-anchor="end">${escapeHtml(row)}</text>`;
    cols.forEach((col, c) => {
      const value = valueFn(row, col);
      const intensity = Math.max(0, Math.min(1, value));
      const color = `rgba(${Math.round(114 + 53 * intensity)}, ${Math.round(231 - 92 * intensity)}, 255, ${0.18 + 0.62 * intensity})`;
      const x = margin.left + c * cellW + 4;
      const y = margin.top + r * cellH + 4;
      html += `<rect x="${x}" y="${y}" width="${cellW - 8}" height="${cellH - 8}" rx="10" fill="${color}" stroke="rgba(255,255,255,0.1)">
        <title>${escapeHtml(row)} · τ=${escapeHtml(col)}: θ=${fmt(value, 2)}</title>
      </rect>`;
      html += `<text class="chart-label" x="${x + cellW / 2 - 4}" y="${y + cellH / 2 + 5}" text-anchor="middle">${fmt(value, 2)}</text>`;
    });
  });

  html += `</svg>`;
  document.querySelector(target).innerHTML = html;
}

function renderQ2(q2Input, q2Output) {
  document.querySelector("#q2-query").textContent = q2Input.queryDays;

  const bestDfIndex = q2Output.discountFactors.indexOf(Math.max(...q2Output.discountFactors));
  const leastNegativePvIndex = q2Output.pvs.indexOf(Math.max(...q2Output.pvs));
  const maxRisk = Math.max(...q2Output.risks.flat().map(Math.abs));

  renderMetrics("#q2-summary", [
    metricCard("Curve nodes", q2Input.quotes.length, "Maturities calibrated from 1D to 40Y."),
    metricCard("Query DF winner", METHODS[bestDfIndex], `Highest DF at ${q2Input.queryDays} days.`),
    metricCard("Best PV case", METHODS[leastNegativePvIndex], `Least negative fixed-payer PV: ${fmt(q2Output.pvs[leastNegativePvIndex], 2)}.`),
    metricCard("Largest absolute risk", fmt(maxRisk, 2), "Peak quote-level PV sensitivity."),
  ]);

  renderGroupedBars(
    "#q2-input-chart",
    q2Input.quotes.map((quote) => ({
      label: quote.maturity,
      values: [
        { label: "Cash", value: quote.cashRate, color: COLORS[0] },
        { label: "Swap", value: quote.swapRate, color: COLORS[1] },
      ],
    })),
    {
      digits: 1,
      legend: [
        { label: "Cash rate", color: COLORS[0] },
        { label: "Par swap rate", color: COLORS[1] },
      ],
    },
  );

  renderGroupedBars(
    "#q2-df-chart",
    METHODS.map((method, index) => ({
      label: method.replace(" / ", "\n"),
      values: [{ label: "DF", value: q2Output.discountFactors[index], color: COLORS[index] }],
    })),
    { minY: 0, digits: 4 },
  );

  renderHorizontalBars(
    "#q2-pv-chart",
    METHODS.map((method, index) => ({
      label: method,
      value: q2Output.pvs[index],
      color: COLORS[index],
    })),
    { digits: 2, height: 250 },
  );

  renderGroupedBars(
    "#q2-par-chart",
    METHODS.map((method, index) => ({
      label: method.replace(" / ", "\n"),
      values: [{ label: "Par rate", value: q2Output.parRates[index], color: COLORS[index] }],
    })),
    { digits: 2, height: 230 },
  );

  const riskSeries = METHODS.map((method, methodIndex) => ({
    name: method,
    color: COLORS[methodIndex],
    points: q2Input.quotes.map((quote, rowIndex) => ({
      x: quote.maturity,
      y: q2Output.risks[rowIndex][methodIndex],
    })),
  }));
  renderLineChart("#q2-risk-chart", riskSeries, { digits: 1, height: 360 });
}

function renderQ3(task1, task2, task3, task4, task5) {
  const tau30Key = "tau_30";
  const mostAdverse = [...task1].sort((a, b) => b[tau30Key] - a[tau30Key])[0];
  const costly = task2.filter((row) => row.classification === "costly");
  const testRows = task3.filter((row) => row.split === "test");
  const summary = task5.find((row) => row.date === "SUMMARY");
  const avgAccuracy = testRows.reduce((sum, row) => sum + row.accuracy, 0) / testRows.length;

  renderMetrics("#q3-summary", [
    metricCard("Most adverse client", mostAdverse.client, `${fmt(mostAdverse[tau30Key], 2)}% adverse at 30s.`),
    metricCard("Costly clients", costly.map((row) => row.client).join(", "), "Require positive half-spread add-ons."),
    metricCard("Avg test accuracy", fmt(avgAccuracy * 100, 2) + "%", "Across all six horizons."),
    metricCard("Task 5 total PnL", fmt(summary.daily_pnl, 2), `Max drawdown: ${fmt(summary.max_drawdown, 2)}.`),
  ]);

  renderLineChart(
    "#q3-adversity-chart",
    task1.map((row, index) => ({
      name: `Client ${row.client}`,
      color: COLORS[index % COLORS.length],
      points: TAUS.map((tau) => ({ x: `${tau}s`, y: row[`tau_${tau}`] })),
    })),
    { digits: 1, height: 360 },
  );

  renderHorizontalBars(
    "#q3-profit-chart",
    task2.map((row, index) => ({
      label: `Client ${row.client}`,
      value: row.expected_aggregate_pnl,
      color: row.classification === "profitable" ? COLORS[index % COLORS.length] : "#fb7185",
    })),
    { digits: 3 },
  );

  renderLineChart(
    "#q3-model-chart",
    [
      {
        name: "Accuracy",
        color: COLORS[0],
        points: testRows.map((row) => ({ x: `${row.tau}s`, y: row.accuracy * 100 })),
      },
      {
        name: "Precision",
        color: COLORS[1],
        points: testRows.map((row) => ({ x: `${row.tau}s`, y: row.precision * 100 })),
      },
      {
        name: "Recall",
        color: COLORS[2],
        points: testRows.map((row) => ({ x: `${row.tau}s`, y: row.recall * 100 })),
      },
    ],
    { minY: 0, maxY: 100, digits: 0, height: 360 },
  );

  const clients = [...new Set(task4.map((row) => row.client))];
  const tauLabels = TAUS.map((tau) => `${tau}`);
  const thresholdLookup = new Map(task4.map((row) => [`${row.client}:${row.tau}`, row.theta_star]));
  renderHeatmap("#q3-threshold-chart", clients, tauLabels, (client, tau) => thresholdLookup.get(`${client}:${Number(tau)}`) ?? 0);

  const daily = task5.filter((row) => row.date !== "SUMMARY");
  let cumulative = 0;
  const pnlSeries = daily.map((row) => {
    cumulative += Number(row.daily_pnl);
    return { x: row.date.slice(5), y: cumulative };
  });
  renderLineChart(
    "#q3-backtest-chart",
    [
      { name: "Cumulative PnL", color: COLORS[0], points: pnlSeries },
      { name: "Daily PnL", color: COLORS[4], points: daily.map((row) => ({ x: row.date.slice(5), y: row.daily_pnl })) },
    ],
    { digits: 0, height: 380 },
  );
}

async function init() {
  try {
    const [q2InputText, q2OutputText, t1Text, t2Text, t3Text, t4Text, t5Text] = await Promise.all([
      fetchText(PATHS.q2Input),
      fetchText(PATHS.q2Output),
      fetchText(PATHS.q3Task1),
      fetchText(PATHS.q3Task2),
      fetchText(PATHS.q3Task3),
      fetchText(PATHS.q3Task4),
      fetchText(PATHS.q3Task5),
    ]);

    renderQ2(parseQ2Input(q2InputText), parseQ2Output(q2OutputText));
    renderQ3(
      parseCsv(t1Text),
      parseCsv(t2Text),
      parseCsv(t3Text),
      parseCsv(t4Text),
      parseCsv(t5Text),
    );
  } catch (error) {
    showError(error);
    console.error(error);
  }
}

init();
