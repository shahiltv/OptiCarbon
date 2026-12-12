(function () {
  "use strict";

  function initializeHistoricalChart() {
    const canvas = document.getElementById("historyChart");
    const dataElement = document.getElementById("chart-data");

    // This script may also load on pages without the historical chart.
    if (!canvas || !dataElement) {
      return;
    }

    // Chart.js must be loaded before this script.
    if (typeof Chart === "undefined") {
      console.error(
        "Chart.js is unavailable. Check the Chart.js CDN connection.",
      );
      return;
    }

    let chartData;

    try {
      chartData = JSON.parse(dataElement.textContent);
    } catch (error) {
      console.error("Could not parse historical chart data:", error);
      return;
    }

    if (
      !Array.isArray(chartData.labels) ||
      !Array.isArray(chartData.energy) ||
      !Array.isArray(chartData.co2)
    ) {
      console.error("Historical chart data is missing required arrays.");
      return;
    }

    // Destroy an existing chart before recreating it.
    const existingChart = Chart.getChart(canvas);

    if (existingChart) {
      existingChart.destroy();
    }

    new Chart(canvas, {
      type: "line",

      data: {
        labels: chartData.labels,

        datasets: [
          {
            label: "Energy (kWh)",
            data: chartData.energy,
            borderColor: "#67e8f9",
            backgroundColor: "rgba(103, 232, 249, 0.10)",
            borderWidth: 2,
            pointRadius: 2,
            pointHoverRadius: 5,
            tension: 0.35,
            fill: true,
            yAxisID: "y",
          },
          {
            label: "CO₂ (kg)",
            data: chartData.co2,
            borderColor: "#a78bfa",
            backgroundColor: "rgba(167, 139, 250, 0.08)",
            borderWidth: 2,
            pointRadius: 2,
            pointHoverRadius: 5,
            tension: 0.35,
            fill: false,
            yAxisID: "y1",
          },
        ],
      },

      options: {
        responsive: true,
        maintainAspectRatio: false,

        interaction: {
          mode: "index",
          intersect: false,
        },

        plugins: {
          legend: {
            display: false,
          },

          tooltip: {
            backgroundColor: "#211f29",
            titleColor: "#f5f5f5",
            bodyColor: "#d8d3e3",
            borderColor: "#514a60",
            borderWidth: 1,
            padding: 12,
          },
        },

        scales: {
          x: {
            grid: {
              color: "rgba(180, 170, 200, 0.08)",
            },

            ticks: {
              color: "#aaa5b8",
              maxRotation: 0,
              autoSkip: true,
              maxTicksLimit: 7,

              font: {
                size: 10,
              },
            },

            border: {
              display: false,
            },
          },

          y: {
            type: "linear",
            position: "left",
            beginAtZero: true,

            grid: {
              color: "rgba(180, 170, 200, 0.08)",
            },

            ticks: {
              color: "#67e8f9",

              font: {
                size: 10,
              },
            },

            border: {
              display: false,
            },
          },

          y1: {
            type: "linear",
            position: "right",
            beginAtZero: true,

            grid: {
              drawOnChartArea: false,
            },

            ticks: {
              color: "#a78bfa",

              font: {
                size: 10,
              },
            },

            border: {
              display: false,
            },
          },
        },
      },
    });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initializeHistoricalChart);
  } else {
    initializeHistoricalChart();
  }
})();
