"use strict";

document.addEventListener("DOMContentLoaded", () => {
  const dataElement = document.getElementById("evaluation-chart-data");
  if (!dataElement || !window.Chart) return;

  let data;
  try {
    data = JSON.parse(dataElement.textContent);
  } catch (_error) {
    return;
  }
  const axisFont = { family: "Inter, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif" };
  const colors = ["#5576b8", "#30a477", "#d39439"];
  const baseOptions = {
    responsive: true,
    maintainAspectRatio: false,
    plugins: {
      legend: { position: "bottom", labels: { usePointStyle: true, boxWidth: 8, font: axisFont } },
      tooltip: { intersect: false, mode: "index" },
    },
    scales: {
      x: { grid: { display: false }, ticks: { font: axisFont } },
      y: { beginAtZero: true, ticks: { font: axisFont } },
    },
  };

  const makeDataset = (label, values, color, counts) => ({
    label,
    data: values.map((value, index) => value === null ? null : value),
    backgroundColor: `${color}cc`,
    borderColor: color,
    borderWidth: 1,
    borderRadius: 6,
    maxBarThickness: 50,
    ...(counts ? { counts } : {}),
  });
  const scoreOptions = (label) => ({
    ...baseOptions,
    scales: {
      ...baseOptions.scales,
      y: { ...baseOptions.scales.y, min: 1, max: 5, title: { display: true, text: "Mean score (1–5)" } },
    },
    plugins: {
      ...baseOptions.plugins,
      tooltip: {
        ...baseOptions.plugins.tooltip,
        callbacks: {
          afterLabel(context) {
            const counts = context.dataset.counts;
            return counts ? `Reviewed answers: ${counts[context.dataIndex]}` : "";
          },
        },
      },
    },
  });
  const chart = (id, type, datasets, options = baseOptions) => {
    const canvas = document.getElementById(id);
    if (!canvas) return;
    new window.Chart(canvas, { type, data: { labels: data.labels, datasets }, options });
  };

  chart("qualityChart", "bar", [
    makeDataset("Correctness", data.quality.correctness_score.values, colors[0], data.quality.correctness_score.counts),
    makeDataset("Answer relevance", data.quality.relevance_score.values, colors[1], data.quality.relevance_score.counts),
    makeDataset("Completeness", data.quality.completeness_score.values, colors[2], data.quality.completeness_score.counts),
  ], scoreOptions("quality"));

  chart("groundednessChart", "bar", [
    makeDataset("RAG context groundedness", data.groundedness.values, colors[1], data.groundedness.counts),
  ], scoreOptions("groundedness"));

  const percentOptions = {
    ...baseOptions,
    scales: {
      ...baseOptions.scales,
      y: { ...baseOptions.scales.y, min: 0, max: 100, title: { display: true, text: "Percent (%)" } },
    },
  };
  chart("unsupportedChart", "bar", [
    makeDataset("Unsupported claims", data.unsupported_claim_rate.values, colors[2], data.unsupported_claim_rate.denominators),
  ], {
    ...percentOptions,
    plugins: {
      ...percentOptions.plugins,
      tooltip: {
        ...percentOptions.plugins.tooltip,
        callbacks: {
          afterLabel(context) {
            const n = context.dataset.counts?.[context.dataIndex];
            return n ? `Evaluated claims: ${n}` : "No reviewed claim denominator";
          },
        },
      },
    },
  });

  chart("citationValidityChart", "bar", [
    makeDataset("Valid cited identifiers", data.citation_identifier_validity.values, colors[0], data.citation_identifier_validity.sample_counts),
  ], {
    ...baseOptions,
    scales: {
      ...baseOptions.scales,
      y: { ...baseOptions.scales.y, min: 0, max: 100, title: { display: true, text: "Identifier validity (%)" } },
    },
    plugins: {
      ...baseOptions.plugins,
      tooltip: {
        ...baseOptions.plugins.tooltip,
        callbacks: {
          afterLabel(context) {
            const n = context.dataset.counts?.[context.dataIndex];
            return n !== undefined ? `Applicable/reviewed answers: ${n}` : "Not applicable";
          },
        },
      },
    },
  });
  chart("citationSupportChart", "bar", [
    makeDataset("Citation support", data.citation_support.values, colors[1], data.citation_support.counts),
  ], scoreOptions("citation support"));

  chart("latencyChart", "bar", [
    makeDataset("Mean (ms)", data.latency_ms.mean, colors[0], data.latency_ms.sample_counts),
    makeDataset("Median (ms)", data.latency_ms.median, colors[1], data.latency_ms.sample_counts),
    makeDataset("p95 (ms; n ≥ 20)", data.latency_ms.p95, colors[2], data.latency_ms.sample_counts),
  ], {
    ...baseOptions,
    scales: {
      ...baseOptions.scales,
      y: { ...baseOptions.scales.y, title: { display: true, text: "Response time (ms)" } },
    },
  });
});
