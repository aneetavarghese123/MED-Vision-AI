from pathlib import Path
from datetime import datetime
import re
path = Path("myapp/templates/performance.html")
if not path.exists():
    raise FileNotFoundError("performance.html not found")
content = path.read_text(encoding="utf-8-sig")
backup = path.with_name(
    "performance_backup_" +
    datetime.now().strftime("%Y%m%d_%H%M%S") +
    ".html"
)
backup.write_text(content, encoding="utf-8")
# Remove Markdown fences if accidentally copied
content = re.sub(r"^\s*```(?:html)?\s*\n", "", content)
content = re.sub(r"\n```\s*$", "", content)
# Locate the page-specific JavaScript
block_start = content.index("{% block extra_js %}")
script_start = content.index("<script>", block_start)
script_end = content.index("</script>", script_start)
javascript = content[script_start + len("<script>"):script_end]
# Correct duplicate variable scope
if not re.match(r"\s*\(function\s*\(\)\s*\{", javascript):
    javascript = """
(function () {
    "use strict";
""" + javascript + """
})();
"""
# Handle unavailable numerical values
javascript = javascript.replace(
    'cell.textContent = value;',
    'cell.textContent = value ?? "Not available";'
)
# Prevent malformed arrays from breaking the page
javascript = javascript.replace(
    'const value = JSON.parse(element.textContent);',
    '''
    let value = JSON.parse(element.textContent);
    if (typeof value === "string") {
        try {
            value = JSON.parse(value);
        } catch (error) {
            console.error("Invalid JSON:", id, error);
            return fallback;
        }
    }
    '''
)
# Replace the existing chart creation function
pattern = r"function\s+createChart\s*\([\s\S]*?(?=// GENERATE ALL INTERACTIVE CHARTS)"
replacement = """
function showChartMessage(canvas, message) {
    if (!canvas) {
        return;
    }
    canvas.style.display = "none";
    const parent = canvas.parentElement;
    if (!parent) {
        return;
    }
    const oldMessage = parent.querySelector(".chart-fallback");
    if (oldMessage) {
        oldMessage.remove();
    }
    const notice = document.createElement("div");
    notice.className = "chart-fallback";
    notice.innerHTML = `
        <i class="fa-solid fa-chart-column"></i>
        <strong>Chart unavailable</strong>
        <p></p>
    `;
    notice.querySelector("p").textContent = message;
    parent.appendChild(notice);
}
function createChart(id, type, labels, datasets, options) {
    const canvas = document.getElementById(id);
    if (!canvas) {
        console.warn("Canvas not found:", id);
        return;
    }
    if (typeof Chart === "undefined") {
        showChartMessage(
            canvas,
            "Chart.js could not be loaded. Check the static JavaScript file."
        );
        return;
    }
    if (!Array.isArray(labels) || labels.length === 0) {
        showChartMessage(
            canvas,
            "No experimental labels are available."
        );
        return;
    }
    if (!Array.isArray(datasets)) {
        showChartMessage(
            canvas,
            "Experimental datasets are unavailable."
        );
        return;
    }
    const validData = datasets.some(dataset => {
        return Array.isArray(dataset.data) &&
            dataset.data.some(value => {
                return value !== null &&
                    value !== undefined &&
                    value !== "" &&
                    Number.isFinite(Number(value));
            });
    });
    if (!validData) {
        showChartMessage(
            canvas,
            "No valid numerical results were found in the saved research data."
        );
        return;
    }
    try {
        const existingChart = Chart.getChart(canvas);
        if (existingChart) {
            existingChart.destroy();
        }
        canvas.style.display = "block";
        new Chart(canvas, {
            type: type,
            data: {
                labels: labels,
                datasets: datasets
            },
            options: options
        });
    } catch (error) {
        console.error("Chart error:", id, error);
        showChartMessage(
            canvas,
            "Unable to render this chart: " + error.message
        );
    }
}
"""
javascript, count = re.subn(
    pattern,
    lambda match: replacement,
    javascript,
    count=1
)
if count != 1:
    raise RuntimeError("Original chart function could not be located.")
# Display messages for empty tables and result sections
fallback_code = """
    // CHECK EMPTY RESULT SECTIONS
    document.querySelectorAll(
        ".performance-table-wrapper tbody, #agreementHeatmapBody"
    ).forEach(function (body) {
        if (body.children.length === 0) {
            const table = body.closest("table");
            const row = document.createElement("tr");
            const cell = document.createElement("td");
            cell.colSpan = table
                ? Math.max(1, table.querySelectorAll("thead th").length)
                : 1;
            cell.textContent = "Experimental data is unavailable.";
            cell.style.textAlign = "center";
            cell.style.padding = "25px";
            cell.style.color = "#64748b";
            row.appendChild(cell);
            body.appendChild(row);
        }
    });
    [
        "modelPerformanceCards",
        "confusionMatrixGrid",
        "researchGallery"
    ].forEach(function (id) {
        const element = document.getElementById(id);
        if (element && element.children.length === 0) {
            const message = document.createElement("div");
            message.className = "chart-fallback";
            message.textContent =
                "No saved experimental results are available for this section.";
            element.appendChild(message);
        }
    });
    document.querySelectorAll(".chart-container canvas")
        .forEach(function (canvas) {
            if (typeof Chart === "undefined") {
                showChartMessage(
                    canvas,
                    "Chart.js is unavailable. Check the static file configuration."
                );
            }
        });
    console.log("Research Performance Dashboard initialized.");
"""
closing = javascript.rfind("})();")
if closing == -1:
    raise RuntimeError("JavaScript wrapper could not be located.")
javascript = (
    javascript[:closing] +
    fallback_code +
    javascript[closing:]
)
content = (
    content[:script_start] +
    "<script>\n" +
    javascript +
    "\n</script>" +
    content[script_end + len("</script>"):]
)
# Add professional fallback styling
css = """
.chart-fallback {
    min-height: 220px;
    width: 100%;
    display: flex;
    flex-direction: column;
    justify-content: center;
    align-items: center;
    text-align: center;
    padding: 25px;
    gap: 12px;
    background: #f8fafc;
    border: 1px dashed #cbd5e1;
    border-radius: 14px;
    color: #64748b;
    box-sizing: border-box;
}
.chart-fallback i {
    font-size: 38px;
    color: #0d9488;
}
.chart-fallback strong {
    font-size: 15px;
    color: #172b42;
}
.chart-fallback p {
    font-size: 12px;
    line-height: 1.8;
    max-width: 350px;
}
.performance-chart-grid > .card {
    min-width: 0;
    overflow: hidden;
}
.chart-container {
    position: relative;
    width: 100%;
    height: 330px;
    min-width: 0;
}
.chart-container canvas {
    max-width: 100%;
}
@media (max-width: 550px) {
    .chart-container {
        height: 280px;
    }
}
"""
content = content.replace(
    "</style>",
    css + "\n</style>",
    1
)
path.write_text(content, encoding="utf-8")
print("=" * 60)
print("PERFORMANCE TEMPLATE UPDATED")
print("=" * 60)
print("Updated file:", path)
print("Backup file:", backup)
print("Existing research graphs preserved")
print("Existing experimental results preserved")
print("JavaScript scope corrected")
print("Chart error handling added")
print("Empty result handling added")
print("=" * 60)
