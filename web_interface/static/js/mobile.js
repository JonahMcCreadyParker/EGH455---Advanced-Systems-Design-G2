const UPDATE_MS = 1000;

/* ---------- helpers ---------- */

function formatTime(ts) {
    return new Date(ts * 1000).toLocaleTimeString([], {
        hour: "2-digit", minute: "2-digit", second: "2-digit"
    });
}

function setText(id, text) {
    const el = document.getElementById(id);
    if (el) el.textContent = text;
}

/* ---------- live sensor readings ---------- */

async function updateSensors() {
    const status = document.getElementById("systemStatus");

    try {
        const response = await fetch("/api/sensors", { cache: "no-store" });
        if (!response.ok) throw new Error("HTTP " + response.status);
        const data = await response.json();

        setText("tempValue", Number(data.temperature).toFixed(1));
        setText("humValue", Number(data.humidity).toFixed(1));
        setText("pressureValue", Number(data.pressure).toFixed(1));
        setText("lightValue", Number(data.light).toFixed(0));
        setText("gasValue", Number(data.gas).toFixed(0));
        setText("lastUpdate", "Updated " + formatTime(data.timestamp));

        status.textContent = "● System Online";
        status.style.color = "#cfe7d3";
    } catch (error) {
        console.error("Sensor error:", error);
        status.textContent = "● Connection Lost";
        status.style.color = "#ff9b9b";
    }
}

/* ---------- detected targets ---------- */

function targetCard(target) {
    const image = target.image
        ? `<img src="${target.image}?v=${encodeURIComponent(target.last_seen_iso || "")}" alt="Target capture">`
        : "";
    const seen = `<div><strong>Last seen:</strong> ${target.last_seen_iso || "Unknown"}</div>`;

    if (target.type === "valve") {
        return `<div class="target-card"><strong>Valve</strong>${image}
            <div class="target-info">
                <div><strong>State:</strong> ${target.state || "Unknown"}</div>
                ${seen}
            </div></div>`;
    }

    if (target.type === "gauge") {
        const bar = target.pressure_bar != null
            ? Number(target.pressure_bar).toFixed(2) + " bar" : "Unknown";
        return `<div class="target-card"><strong>Pressure Gauge</strong>${image}
            <div class="target-info">
                <div><strong>Pressure:</strong> ${bar}</div>
                ${seen}
            </div></div>`;
    }

    // otherwise: ArUco marker
    return `<div class="target-card"><strong>ArUco ${target.marker_id}</strong>${image}
        <div class="target-info">
            <div><strong>Position:</strong>
                X ${Number(target.x_m).toFixed(2)} m,
                Y ${Number(target.y_m).toFixed(2)} m,
                Z ${Number(target.z_m).toFixed(2)} m</div>
            ${seen}
        </div></div>`;
}

let lastTargetState = "";

async function updateTargets() {
    const container = document.getElementById("targets");

    try {
        const response = await fetch("/api/targets", { cache: "no-store" });
        if (!response.ok) throw new Error("HTTP " + response.status);
        const targets = await response.json();
        const state = JSON.stringify(targets);
        if (state === lastTargetState) return;
        lastTargetState = state;        

        container.innerHTML = targets.length
            ? targets.map(targetCard).join("")
            : "No targets detected yet";
    } catch (error) {
        console.error("Targets error:", error);
    }
}

/* ---------- start ---------- */

updateSensors();
updateTargets();
setInterval(updateSensors, UPDATE_MS);
setInterval(updateTargets, UPDATE_MS);
