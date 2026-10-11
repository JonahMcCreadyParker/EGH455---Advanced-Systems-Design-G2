/* =========================================================
   PAYLOAD WEB INTERFACE
   dashboard.js
========================================================= */


/* =========================================================
   CONFIGURATION
========================================================= */

const UPDATE_INTERVAL_MS = 1000;

const ARUCO_UPDATE_INTERVAL_MS = 500;

const TARGET_UPDATE_INTERVAL_MS = 1000;

const MAX_POINTS = 60;


/* =========================================================
   STATE
========================================================= */

let currentView = "gas";

let latestData = null;

let lastReadingId = null;

let latestArucoDetections = [];

const history = {

    gas: [],

    gas_reducing: [],

    gas_nh3: [],

    temperature: [],

    humidity: [],

    pressure: [],

    light: []

};


const timestamps = [];

const logs = [];


/* Gas views show the estimated ppm fields instead of raw resistance. */

const GAS_PPM_KEYS = {
    gas: "gas_no2_ppm",
    gas_reducing: "gas_co_ppm",
    gas_nh3: "gas_nh3_ppm"
}

function sourceKey(key) {
    return GAS_PPM_KEYS[key] || key
}


/* =========================================================
   SENSOR CONFIGURATION
========================================================= */

const sensorConfig = {

    gas: {

        title:
            "NO2 (oxidising)",

        unit:
            "ppm",

        min:
            0,

        max:
            10

    },


    gas_reducing: {
        title: "CO (reducing)",
        unit: "ppm"
    },


    gas_nh3: {
        title: "NH3",
        unit: "ppm"
    },


    temperature: {

        title:
            "Temperature",

        unit:
            "°C",

        min:
            15,

        max:
            40

    },


    humidity: {

        title:
            "Humidity",

        unit:
            "%",

        min:
            20,

        max:
            100

    },


    pressure: {

        title:
            "Atmospheric Pressure",

        unit:
            "hPa",

        min:
            950,

        max:
            1050

    },


    light: {

        title:
            "Ambient Light",

        unit:
            "",

        min:
            0,

        max:
            1000

    }

};


/* =========================================================
   CHART
========================================================= */

const chartCanvas =
    document.getElementById(
        "sensorChart"
    );


const chartContext =
    chartCanvas.getContext(
        "2d"
    );


const sensorChart =
    new Chart(

        chartContext,

        {

            type:
                "line",


            data: {

                labels: [],


                datasets: [

                    {

                        label:
                            "Gas Sensor Reading",

                        data:
                            [],

                        borderWidth:
                            2,

                        pointRadius:
                            0,

                        pointHoverRadius:
                            4,

                        tension:
                            0.25,

                        fill:
                            false

                    }

                ]

            },


            options: {

                responsive:
                    true,

                maintainAspectRatio:
                    false,

                animation:
                    false,


                interaction: {

                    intersect:
                        false,

                    mode:
                        "index"

                },


                plugins: {

                    legend: {

                        display:
                            true

                    }

                },


                scales: {

                    x: {

                        title: {

                            display:
                                true,

                            text:
                                "Time"

                        }

                    },


                    y: {

                        title: {

                            display:
                                true,

                            text:
                                "Reading"

                        }

                    }

                }

            }

        }

    );


/* =========================================================
   TAB EVENTS
========================================================= */

document
    .querySelectorAll(".tab")
    .forEach(button => {

        button.addEventListener("click", async function () {

            document
                .querySelectorAll(".tab")
                .forEach(tab => {
                    tab.classList.remove("active");
                });

            this.classList.add("active");

            currentView = this.dataset.view;

            console.log(
                "Selected tab:",
                currentView
            );

            // Update browser content
            updateView();

            // Historical Data is web-only.
            if (currentView !== "historical") {
                await setPhysicalDisplay(
                    currentView
                );
            }
        });

    });

/* =========================================================
   UPDATE TAB VIEW
========================================================= */

function updateView() {


    const canvas =
        document.getElementById(
            "sensorChart"
        );


    const special =
        document.getElementById(
            "specialView"
        );


    const title =
        document.getElementById(
            "graphTitle"
        );


    const liveDashboard = document.getElementById("liveDashboardView");
    const historicalDashboard = document.getElementById("historicalDashboardView");

    if (currentView === "historical") {
        liveDashboard.style.display = "none";
        historicalDashboard.classList.add("active");
        loadHistoricalVideos();
        return;
    }

    liveDashboard.style.display = "grid";
    historicalDashboard.classList.remove("active");


    /* -----------------------------------------------------
       SENSOR GRAPH
    ----------------------------------------------------- */

    if (
        sensorConfig[currentView]
    ) {


        canvas.style.display =
            "block";


        special.style.display =
            "none";


        const config =
            sensorConfig[currentView];


        title.textContent =
            config.title;


        sensorChart.data.labels =
            timestamps;


        sensorChart
            .data
            .datasets[0]
            .data =
            history[currentView];


        sensorChart
            .data
            .datasets[0]
            .label =
            config.title;


        sensorChart
            .options
            .scales
            .y
            .min =
            config.min;


        sensorChart
            .options
            .scales
            .y
            .max =
            config.max;


        sensorChart
            .options
            .scales
            .y
            .title
            .text =

            config.unit

                ? `${config.title} (${config.unit})`

                : config.title;


        sensorChart.update();


        return;

    }


    /* -----------------------------------------------------
       SPECIAL VIEW
    ----------------------------------------------------- */

    canvas.style.display =
        "none";


    special.style.display =
        "block";


    /* -----------------------------------------------------
       POSITION
    ----------------------------------------------------- */

    if (
        currentView ===
        "position"
    ) {


        title.textContent =
            "Target Position";


        renderPositionView();


        return;

    }


    /* -----------------------------------------------------
       LOGS
    ----------------------------------------------------- */

    if (
        currentView ===
        "logs"
    ) {


        title.textContent =
            "System Logs";


        renderLogs();


        return;

    }

}


/* =========================================================
   POSITION VIEW
========================================================= */

async function setPhysicalDisplay(view) {

    try {

        const response = await fetch(
            `/api/display/${view}`,
            {
                method: "POST"
            }
        );

        if (!response.ok) {
            throw new Error(
                `Display request failed: ${response.status}`
            );
        }

        console.log(
            `Physical display changed to: ${view}`
        );

    } catch (error) {

        console.error(
            "Physical display error:",
            error
        );

    }
}

function renderPositionView() {


    const special =
        document.getElementById(
            "specialView"
        );


    /*
     * If an ArUco target is visible and pose estimation
     * is available, show its position.
     */

    if (
        latestArucoDetections.length > 0
    ) {


        const target =
            latestArucoDetections[0];


        const hasPosition =

            target.x_m !== null &&
            target.x_m !== undefined &&

            target.y_m !== null &&
            target.y_m !== undefined &&

            target.z_m !== null &&
            target.z_m !== undefined;


        if (
            hasPosition
        ) {


            special.innerHTML = `

                <div class="position-display">


                    <div class="position-item">

                        <div class="position-label">

                            Marker ID

                        </div>

                        <div class="position-value">

                            ArUco ${target.marker_id}

                        </div>

                    </div>


                    <div class="position-item">

                        <div class="position-label">

                            X Position

                        </div>

                        <div class="position-value">

                            ${formatCoordinate(target.x_m)}

                        </div>

                    </div>


                    <div class="position-item">

                        <div class="position-label">

                            Y Position

                        </div>

                        <div class="position-value">

                            ${formatCoordinate(target.y_m)}

                        </div>

                    </div>


                    <div class="position-item">

                        <div class="position-label">

                            Z Position

                        </div>

                        <div class="position-value">

                            ${formatCoordinate(target.z_m)}

                        </div>

                    </div>


                    <div class="position-note">

                        Coordinates are relative to the camera.
                        X is horizontal, Y is vertical and Z
                        represents distance forward from the
                        camera.

                    </div>


                </div>

            `;


            return;

        }


        /*
         * Marker detected but no pose information.
         */

        special.innerHTML = `

            <div class="position-display">


                <div class="position-item">

                    <div class="position-label">

                        Marker ID

                    </div>

                    <div class="position-value">

                        ArUco ${target.marker_id}

                    </div>

                </div>


                <div class="position-item">

                    <div class="position-label">

                        Detection

                    </div>

                    <div class="position-value">

                        Marker Visible

                    </div>

                </div>


                <div class="position-note">

                    Marker detection is working, but
                    pose data is not currently available.
                    Camera calibration and marker size are
                    required for X/Y/Z position estimation.

                </div>


            </div>

        `;


        return;

    }


    /*
     * Nothing currently visible.
     */

    special.innerHTML = `

        <div class="position-display">


            <div class="position-item">

                <div class="position-label">

                    ArUco Target

                </div>

                <div class="position-value">

                    No Target Visible

                </div>

            </div>


            <div class="position-item">

                <div class="position-label">

                    Camera Source

                </div>

                <div class="position-value">

                    Pi Camera 3

                </div>

            </div>


            <div class="position-note">

                Present an ArUco marker to the camera
                to display its target position.

            </div>


        </div>

    `;

}


/* =========================================================
   LOGS
========================================================= */

function renderLogs() {


    const special =
        document.getElementById(
            "specialView"
        );


    if (
        logs.length === 0
    ) {


        special.innerHTML = `

            <div class="log-entry">

                Waiting for system data...

            </div>

        `;


        return;

    }


    special.innerHTML =

        logs
            .slice()
            .reverse()
            .map(

                log => `

                    <div class="log-entry">

                        ${log}

                    </div>

                `

            )
            .join("");

}


/* =========================================================
   HELPERS
========================================================= */

function clamp(
    value,
    minimum,
    maximum
) {


    return Math.min(

        maximum,

        Math.max(
            minimum,
            value
        )

    );

}


function setGaugeText(id, value, decimals) {
    const element = document.getElementById(id)

    if (!element) {
        return
    }

    element.textContent =
        value === null || value === undefined
            ? "--"
            : Number(value).toFixed(decimals)
}

function setText(id, text) {
    const element = document.getElementById(id)

    if (element) {
        element.textContent = text
    }
}

function ppmText(ppm) {
    return ppm === null || ppm === undefined
        ? "--"
        : Number(ppm).toFixed(2)
}

function updateGasChannels(data) {

    setGaugeText("gasReducingValue", data.gas_co_ppm, 2)
    setGaugeText("gasNh3Value", data.gas_nh3_ppm, 2)

    const reducingFill = document.getElementById("gasReducingFill")
    const nh3Fill = document.getElementById("gasNh3Fill")

    if (reducingFill) {
        reducingFill.style.height =
            clamp(data.gas_co_ppm / 1000 * 100, 0, 100) + "%"
    }

    if (nh3Fill) {
        nh3Fill.style.height =
            clamp(data.gas_nh3_ppm / 300 * 100, 0, 100) + "%"
    }

}


function formatTimestamp(
    timestamp
) {


    const date =
        new Date(
            timestamp * 1000
        );


    return date.toLocaleTimeString(

        [],

        {

            hour:
                "2-digit",

            minute:
                "2-digit",

            second:
                "2-digit"

        }

    );

}


/*
 * Formats an ArUco coordinate.
 */

function formatCoordinate(
    value
) {


    if (
        value === null ||
        value === undefined
    ) {

        return "—";

    }


    const number =
        Number(value);


    if (
        Number.isNaN(number)
    ) {

        return "—";

    }


    return (
        number >= 0
            ? "+"
            : ""
    ) +
    number.toFixed(3) +
    " m";

}


/* =========================================================
   SENSOR GAUGES
========================================================= */

function updateGauges(
    data
) {


    document
        .getElementById(
            "gasValue"
        )
        .textContent =

        ppmText(data.gas_no2_ppm);


    document
        .getElementById(
            "tempValue"
        )
        .textContent =

        Number(
            data.temperature
        ).toFixed(1);


    document
        .getElementById(
            "humValue"
        )
        .textContent =

        Number(
            data.humidity
        ).toFixed(1);


    document
        .getElementById(
            "pressureValue"
        )
        .textContent =

        Number(
            data.pressure
        ).toFixed(1);


    document
        .getElementById(
            "lightValue"
        )
        .textContent =

        Number(
            data.light
        ).toFixed(0);


    /* -----------------------------------------------------
       GAS
    ----------------------------------------------------- */

    document
        .getElementById(
            "gasFill"
        )
        .style
        .height =

        clamp(

            data.gas_no2_ppm /
            10 *
            100,

            0,

            100

        ) + "%";


    /* -----------------------------------------------------
       TEMPERATURE
    ----------------------------------------------------- */

    document
        .getElementById(
            "tempFill"
        )
        .style
        .height =

        clamp(

            data.temperature /
            40 *
            100,

            0,

            100

        ) + "%";


    /* -----------------------------------------------------
       HUMIDITY
    ----------------------------------------------------- */

    document
        .getElementById(
            "humFill"
        )
        .style
        .height =

        clamp(

            data.humidity,

            0,

            100

        ) + "%";


    /* -----------------------------------------------------
       PRESSURE
    ----------------------------------------------------- */

    document
        .getElementById(
            "pressureFill"
        )
        .style
        .height =

        clamp(

            (
                (
                    data.pressure -
                    950
                )
                /
                100
            )
            *
            100,

            0,

            100

        ) + "%";


    /* -----------------------------------------------------
       LIGHT
    ----------------------------------------------------- */

    document
        .getElementById(
            "lightFill"
        )
        .style
        .height =

        clamp(

            data.light /
            1000 *
            100,

            0,

            100

        ) + "%";


    updateGasChannels(data);

}


/* =========================================================
   STORE SENSOR READING
========================================================= */

function storeReading(
    data
) {


    /*
     * Prevent duplicate database readings.
     */

    if (
        data.id !== undefined &&
        data.id !== null
    ) {


        if (
            data.id ===
            lastReadingId
        ) {

            return false;

        }


        lastReadingId =
            data.id;

    }


    timestamps.push(

        formatTimestamp(
            data.timestamp
        )

    );


    Object.keys(history).forEach(key => {
        history[key].push(
            data[sourceKey(key)] === null || data[sourceKey(key)] === undefined
                ? null
                : Number(data[sourceKey(key)])
        )
    })


    /*
     * Database keeps everything.
     *
     * Browser graph only displays the newest
     * MAX_POINTS samples.
     */

    while (
        timestamps.length >
        MAX_POINTS
    ) {


        timestamps.shift();


        Object
            .values(
                history
            )
            .forEach(

                sensorHistory => {

                    sensorHistory.shift();

                }

            );

    }


    return true;

}


/* =========================================================
   SENSOR LOG
========================================================= */

function addSensorLog(
    data
) {


    const time =
        formatTimestamp(
            data.timestamp
        );


    const entry =

        `[${time}] SENSOR | ` +

        `T=${Number(data.temperature).toFixed(1)}°C | ` +

        `H=${Number(data.humidity).toFixed(1)}% | ` +

        `P=${Number(data.pressure).toFixed(1)} hPa | ` +

        `NO2=${ppmText(data.gas_no2_ppm)} ppm | ` +

        `Light=${Number(data.light).toFixed(0)}`;


    logs.push(
        entry
    );


    trimLogs();

}


/* =========================================================
   ARUCO LOG
========================================================= */

function addArucoLog(
    detections
) {


    if (
        detections.length === 0
    ) {

        return;

    }


    const time =
        new Date()
            .toLocaleTimeString();


    const markerList =
        detections
            .map(

                target =>
                    target.marker_id

            )
            .join(", ");


    logs.push(

        `[${time}] ARUCO | Visible marker(s): ${markerList}`

    );


    trimLogs();

}


/* =========================================================
   TRIM LOG
========================================================= */

function trimLogs() {


    while (
        logs.length >
        100
    ) {

        logs.shift();

    }

}


/* =========================================================
   LAST SENSOR UPDATE
========================================================= */

function updateTimestamp(
    timestamp
) {


    document
        .getElementById(
            "lastUpdate"
        )
        .textContent =

        "Updated " +
        formatTimestamp(
            timestamp
        );

}


/* =========================================================
   LOAD SENSOR HISTORY
========================================================= */

async function loadSensorHistory() {


    try {


        const response =
            await fetch(

                "/api/sensors/history",

                {

                    cache:
                        "no-store"

                }

            );


        if (
            !response.ok
        ) {


            throw new Error(

                "Unable to load sensor history"

            );

        }


        const data =
            await response.json();


        timestamps.length =
            0;


        Object
            .values(
                history
            )
            .forEach(

                sensorHistory => {

                    sensorHistory.length =
                        0;

                }

            );


        lastReadingId =
            null;


        data.forEach(

            reading => {


                timestamps.push(

                    formatTimestamp(
                        reading.timestamp
                    )

                );


                Object.keys(history).forEach(key => {
                    history[key].push(
                        reading[sourceKey(key)] === null || reading[sourceKey(key)] === undefined
                            ? null
                            : Number(reading[sourceKey(key)])
                    )
                })


                addSensorLog(
                    reading
                );


                if (
                    reading.id !== undefined &&
                    reading.id !== null
                ) {

                    lastReadingId =
                        reading.id;

                }

            }

        );


        while (
            timestamps.length >
            MAX_POINTS
        ) {


            timestamps.shift();


            Object
                .values(
                    history
                )
                .forEach(

                    sensorHistory => {

                        sensorHistory.shift();

                    }

                );

        }


        if (
            data.length > 0
        ) {


            latestData =
                data[
                    data.length - 1
                ];


            updateGauges(
                latestData
            );


            updateTimestamp(
                latestData.timestamp
            );

        }


        updateView();


        console.log(

            `Loaded ${data.length} retained sensor readings`

        );

    }


    catch (
        error
    ) {


        console.error(

            "Sensor history error:",

            error

        );

    }

}


/* =========================================================
   LATEST SENSOR DATA
========================================================= */

async function updateSensors() {


    try {


        const response =
            await fetch(

                "/api/sensors",

                {

                    cache:
                        "no-store"

                }

            );


        if (
            !response.ok
        ) {


            throw new Error(

                "Sensor API unavailable"

            );

        }


        const data =
            await response.json();


        latestData =
            data;


        const added =
            storeReading(
                data
            );


        updateGauges(
            data
        );


        updateTimestamp(
            data.timestamp
        );


        if (
            added
        ) {

            addSensorLog(
                data
            );

        }


        /* -------------------------------------------------
           SYSTEM ONLINE
        ------------------------------------------------- */

        const status =
            document.getElementById(
                "systemStatus"
            );


        status.textContent =
            "● System Online";


        status.style.color =
            "#cfe7d3";


        /* -------------------------------------------------
           UPDATE ACTIVE VIEW
        ------------------------------------------------- */

        if (
            sensorConfig[
                currentView
            ]
        ) {

            updateView();

        }


        if (
            currentView ===
            "logs"
        ) {

            renderLogs();

        }

    }


    catch (
        error
    ) {


        console.error(

            "Sensor API error:",

            error

        );


        const status =
            document.getElementById(
                "systemStatus"
            );


        status.textContent =
            "● Sensor Connection Lost";


        status.style.color =
            "#ff9b9b";

    }

}


/* =========================================================
   GET CURRENT ARUCO DETECTIONS
========================================================= */

async function updateArucoTargets() {


    try {


        const response =
            await fetch(

                "/api/aruco",

                {

                    cache:
                        "no-store"

                }

            );


        if (
            !response.ok
        ) {


            throw new Error(

                "ArUco API unavailable"

            );

        }


        const detections =
            await response.json();


        latestArucoDetections =
            detections;


        renderTargetTable(
            detections
        );


        /*
         * If Position tab is open,
         * update it immediately.
         */

        if (
            currentView ===
            "position"
        ) {

            renderPositionView();

        }


        const status =
            document.getElementById(
                "arucoStatus"
            );


        status.textContent =
            "Active";


        status.style.color =
            "#2ba84a";


        document
            .getElementById(
                "arucoLastUpdate"
            )
            .textContent =

            detections.length > 0

                ? `${detections.length} target(s) visible`

                : "No target visible";

    }


    catch (
        error
    ) {


        console.error(

            "ArUco API error:",

            error

        );


        const status =
            document.getElementById(
                "arucoStatus"
            );


        status.textContent =
            "Offline";


        status.style.color =
            "#d64545";


        document
            .getElementById(
                "arucoLastUpdate"
            )
            .textContent =
            "ArUco unavailable";

    }

}


/* =========================================================
   MOTION STATUS
========================================================= */

async function updateMotionStatus() {

    const status =
        document.getElementById("motionStatus");

    if (!status) {
        return;
    }

    try {

        const response =
            await fetch(
                "/api/taip/motion",
                {
                    cache: "no-store"
                }
            );

        if (!response.ok) {
            throw new Error(
                `Motion API unavailable: ${response.status}`
            );
        }

        const data =
            await response.json();

        console.log("Motion status:", data);

        /*
         * Accept several possible response formats
         * from the TAIP motion subsystem.
         */

        const motion =
            data.motion ??
            data.moving ??
            data.status;

        if (
            motion === true ||
            motion === "true" ||
            motion === "moving" ||
            motion === "Moving"
        ) {

            status.textContent = "Moving";
            status.style.color = "#2ba84a";

        } else if (
            motion === false ||
            motion === "false" ||
            motion === "stationary" ||
            motion === "Stationary"
        ) {

            status.textContent = "Stationary";
            status.style.color = "#2ba84a";

        } else {

            /*
             * If TAIP returns something such as
             * "Active", "Idle", etc., display that.
             */

            status.textContent =
                String(motion ?? "Active");

            status.style.color = "#2ba84a";
        }

    } catch (error) {

        console.error(
            "Motion API error:",
            error
        );

        status.textContent =
            "Offline";

        status.style.color =
            "#d64545";
    }
}


/* =========================================================
   TARGET TABLE
========================================================= */

function renderTargetTable(
    detections
) {


    const table =
        document.getElementById(
            "targetTableBody"
        );


    if (
        detections.length === 0
    ) {


        table.innerHTML = `

            <tr>

                <td
                    colspan="5"
                    class="empty-table"
                >

                    No ArUco targets currently visible

                </td>

            </tr>

        `;


        return;

    }


    table.innerHTML =
        detections
            .map(

                detection => `

                    <tr>


                        <td class="marker-id">

                            ArUco ${detection.marker_id}

                        </td>


                        <td class="coordinate">

                            ${formatCoordinate(detection.x_m)}

                        </td>


                        <td class="coordinate">

                            ${formatCoordinate(detection.y_m)}

                        </td>


                        <td class="coordinate">

                            ${formatCoordinate(detection.z_m)}

                        </td>


                        <td>

                            <span class="detected-status">

                                Visible

                            </span>

                        </td>


                    </tr>

                `

            )
            .join("");

}


/* =========================================================
   LOAD CAPTURED TARGET IMAGES
========================================================= */

let lastTargetState = "";

async function updateTargetImages() {

    const container = document.getElementById("targetImages");
    const countElement = document.getElementById("targetCount");

    if (!container) {
        console.error("Could not find #targetImages");
        return;
    }

    try {

        const response = await fetch("/api/targets", {
            cache: "no-store"
        });

        if (!response.ok) {
            throw new Error(`HTTP ${response.status}`);
        }

        const targets = await response.json();

        console.log("Detected targets:", targets);


        // =====================================================
        // TARGET COUNT
        // =====================================================

        if (countElement) {
            countElement.textContent = targets.length;
        }


        // =====================================================
        // NO TARGETS
        // =====================================================

        if (!targets || targets.length === 0) {

            container.innerHTML = `
                <div class="target-empty">
                    No targets detected yet.
                </div>
            `;

            lastTargetState = "";

            return;
        }


        // =====================================================
        // ONLY REDRAW WHEN DETECTIONS CHANGE
        // =====================================================

        const state = JSON.stringify(
            targets.map(target => ({
                type: target.type,
                id: target.marker_id,
                last_seen: target.last_seen || target.last_seen_iso
            }))
        );

        if (state === lastTargetState) {
            return;
        }

        lastTargetState = state;


        // =====================================================
        // BUILD TARGET CARDS
        // =====================================================

        container.innerHTML = targets.map(target => {

            // -------------------------------------------------
            // ARUCO
            // -------------------------------------------------

            if (target.type === "aruco" || target.marker_id !== undefined) {

                const markerId = target.marker_id;

                const x = Number(target.x_m).toFixed(3);
                const y = Number(target.y_m).toFixed(3);
                const z = Number(target.z_m).toFixed(3);

                const imageUrl =
                    `${target.image}?v=${target.last_seen}`;

                return `
                    <div class="target-card">

                        <div class="target-card-header">
                            <strong>ArUco ${markerId}</strong>
                        </div>

                        <img
                            class="target-capture"
                            src="${imageUrl}"
                            alt="ArUco ${markerId} detection"
                        >

                        <div class="target-info">

                            <div>
                                <strong>Last seen:</strong>
                                ${target.last_seen_iso || "Unknown"}
                            </div>

                            <div>
                                <strong>Position:</strong>
                                X ${x} m,
                                Y ${y} m,
                                Z ${z} m
                            </div>

                        </div>

                    </div>
                `;
            }


            // -------------------------------------------------
            // VALVE
            // -------------------------------------------------

            if (target.type === "valve") {

                const confidence =
                    target.confidence != null
                        ? `${(target.confidence * 100).toFixed(1)}%`
                        : "Unknown";

                const state =
                    target.state
                        ? target.state.charAt(0).toUpperCase() +
                          target.state.slice(1)
                        : "Unknown";

                const imageUrl =
                    `${target.image}?v=${encodeURIComponent(
                        target.last_seen_iso || ""
                    )}`;

                return `
                    <div class="target-card">

                        <div class="target-card-header">
                            <strong>Valve</strong>
                        </div>

                        <img
                            class="target-capture"
                            src="${imageUrl}"
                            alt="Valve detection"
                        >

                        <div class="target-info">

                            <div>
                                <strong>State:</strong>
                                ${state}
                            </div>

                            <div>
                                <strong>Confidence:</strong>
                                ${confidence}
                            </div>

                            <div>
                                <strong>Last seen:</strong>
                                ${target.last_seen_iso || "Unknown"}
                            </div>

                        </div>

                    </div>
                `;
            }


            // -------------------------------------------------
            // PRESSURE GAUGE
            // -------------------------------------------------

            if (target.type === "gauge") {

                const pressure =
                    target.pressure_bar != null
                        ? `${Number(target.pressure_bar).toFixed(2)} bar`
                        : "Unknown";

                const confidence =
                    target.confidence != null
                        ? `${(target.confidence * 100).toFixed(1)}%`
                        : "Unknown";

                const imageUrl =
                    `${target.image}?v=${encodeURIComponent(
                        target.last_seen_iso || ""
                    )}`;

                return `
                    <div class="target-card">

                        <div class="target-card-header">
                            <strong>Pressure Gauge</strong>
                        </div>

                        <img
                            class="target-capture"
                            src="${imageUrl}"
                            alt="Pressure gauge detection"
                        >

                        <div class="target-info">

                            <div>
                                <strong>Pressure:</strong>
                                ${pressure}
                            </div>

                            <div>
                                <strong>Confidence:</strong>
                                ${confidence}
                            </div>

                            <div>
                                <strong>Last seen:</strong>
                                ${target.last_seen_iso || "Unknown"}
                            </div>

                        </div>

                    </div>
                `;
            }


            return "";

        }).join("");


    } catch (error) {

        console.error(
            "Target image API error:",
            error
        );

    }
}


function formatLastSeen(timestamp) {
    if (!timestamp) {
        return "--";
    }

    return new Date(timestamp * 1000).toLocaleTimeString();
}


/* =========================================================
   RENDER CAPTURED TARGET IMAGES
========================================================= */

function renderTargetImages(
    targets
) {


    const container =
        document.getElementById(
            "targetImages"
        );


    const count =
        document.getElementById(
            "targetCount"
        );


    count.textContent =
        targets.length;


    if (
        targets.length === 0
    ) {


        container.innerHTML = `

            <div class="no-targets">

                No targets captured

            </div>

        `;


        return;

    }


    container.innerHTML =
        targets
            .map(

                target => `

                    <div class="target-capture">


                        ${target.image ? `
                            <img
                                src="${target.image}?v=${target.last_seen || target.marker_id}"
                                alt="ArUco ${target.marker_id}"
                            >
                        ` : `
                            <div class="target-capture-placeholder">
                                Detection recorded
                            </div>
                        `}


                        <div class="target-capture-info">


                            <span class="target-capture-id">

                                ArUco ${target.marker_id}

                            </span>


                            <span class="target-capture-status">

                                Last seen ${formatLastSeen(target.last_seen)}

                            </span>


                        </div>

                        <div class="target-capture-position">
                            X ${formatCoordinate(target.x_m)} &nbsp;
                            Y ${formatCoordinate(target.y_m)} &nbsp;
                            Z ${formatCoordinate(target.z_m)}
                        </div>

                    </div>

                `

            )
            .join("");

}



/* =========================================================
   HISTORICAL DATA
========================================================= */
let historicalVideos = [];
let selectedHistoricalVideo = null;
let historicalChart = null;
let historicalSensorRequestTimer = null;

function historicalDate(ts) {
    if (!ts) return "--";
    const d = new Date(ts);
    return Number.isNaN(d.getTime()) ? ts : d.toLocaleString();
}

function historicalClock(ts) {
    if (!ts) return "--:--:--";
    const d = new Date(ts);
    return Number.isNaN(d.getTime()) ? "--:--:--" : d.toLocaleTimeString();
}

function historicalValue(v, decimals=1) {
    return v === null || v === undefined || Number.isNaN(Number(v))
        ? "--" : Number(v).toFixed(decimals);
}

async function loadHistoricalVideos() {
    const select = document.getElementById("historicalRecordingSelect");
    const status = document.getElementById("historicalStatus");

    try {
        const response = await fetch("/api/history/videos", {cache:"no-store"});
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        historicalVideos = await response.json();

        if (!historicalVideos.length) {
            select.innerHTML = '<option value="">No completed recordings available</option>';
            status.textContent = "No recordings available";
            return;
        }

        const old = select.value;
        select.innerHTML = historicalVideos.map(v =>
            `<option value="${v.id}">${historicalDate(v.start_timestamp)} (${Number(v.duration).toFixed(0)} s)</option>`
        ).join("");

        if (historicalVideos.some(v => String(v.id) === String(old))) select.value = old;

        const video = historicalVideos.find(v => String(v.id) === String(select.value));
        if (!selectedHistoricalVideo || !video || selectedHistoricalVideo.id !== video.id) {
            await selectHistoricalVideo(video);
        }

        status.textContent = `${historicalVideos.length} recording(s) available`;
    } catch (error) {
        console.error("Historical video list error:", error);
        status.textContent = "Unable to load recordings";
    }
}

async function selectHistoricalVideo(video) {
    if (!video) return;
    selectedHistoricalVideo = video;

    document.getElementById("historicalStartTime").textContent = historicalDate(video.start_timestamp);
    document.getElementById("historicalEndTime").textContent = historicalDate(video.end_timestamp);
    document.getElementById("historicalPlaybackTime").textContent = historicalDate(video.start_timestamp);
    document.getElementById("historicalCurrentTimestamp").textContent = historicalClock(video.start_timestamp);

    const player = document.getElementById("historicalVideo");
    player.pause();
    player.src = video.url;
    player.load();

    await loadHistoricalSensorRange(video);
    await updateHistoricalSensorForPlayback();
}

async function loadHistoricalSensorRange(video) {
    try {
        const response = await fetch(
            `/api/history/sensors?start=${encodeURIComponent(video.start_timestamp)}&end=${encodeURIComponent(video.end_timestamp)}`,
            {cache:"no-store"}
        );
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        const readings = await response.json();
        renderHistoricalChart(readings);
        document.getElementById("historicalRangeLabel").textContent =
            `${readings.length} sensor sample(s)`;
    } catch (error) {
        console.error("Historical sensor range error:", error);
        document.getElementById("historicalRangeLabel").textContent = "Sensor history unavailable";
    }
}

function renderHistoricalChart(readings) {
    const canvas = document.getElementById("historicalSensorChart");
    const labels = readings.map(r => historicalClock(r.timestamp));
    const datasets = [
        ["Temperature (°C)","temperature"],
        ["Humidity (%)","humidity"],
        ["Pressure (hPa)","pressure"],
        ["Light","light"],
        ["NO2 (ppm)","gas_no2_ppm"],
        ["CO (ppm)","gas_co_ppm"],
        ["NH3 (ppm)","gas_nh3_ppm"]
    ].map(([label,key]) => ({
        label,
        data: readings.map(r => r[key]),
        borderWidth:2,
        pointRadius:0,
        tension:.2,
        fill:false
    }));

    if (historicalChart) historicalChart.destroy();
    historicalChart = new Chart(canvas.getContext("2d"), {
        type:"line",
        data:{labels,datasets},
        options:{
            responsive:true,
            maintainAspectRatio:false,
            animation:false,
            interaction:{intersect:false,mode:"index"},
            scales:{
                x:{title:{display:true,text:"Time"}},
                y:{title:{display:true,text:"Sensor Reading"}}
            }
        }
    });
}

function historicalPlaybackTimestamp() {
    if (!selectedHistoricalVideo) return null;
    const start = new Date(selectedHistoricalVideo.start_timestamp);
    if (Number.isNaN(start.getTime())) return null;
    const player = document.getElementById("historicalVideo");
    return new Date(start.getTime() + player.currentTime * 1000);
}

async function updateHistoricalSensorForPlayback() {
    const playback = historicalPlaybackTimestamp();
    if (!playback) return;

    // Keep timestamp in local-time-shaped ISO form to match SQLite records.
    const pad = n => String(n).padStart(2,"0");
    const timestamp =
        `${playback.getFullYear()}-${pad(playback.getMonth()+1)}-${pad(playback.getDate())}` +
        `T${pad(playback.getHours())}:${pad(playback.getMinutes())}:${pad(playback.getSeconds())}`;

    document.getElementById("historicalPlaybackTime").textContent = historicalDate(timestamp);
    document.getElementById("historicalCurrentTimestamp").textContent = historicalClock(timestamp);

    try {
        const response = await fetch(
            `/api/history/sensors/at?timestamp=${encodeURIComponent(timestamp)}`,
            {cache:"no-store"}
        );
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        const r = await response.json();

        document.getElementById("historicalTemperature").textContent = historicalValue(r.temperature);
        document.getElementById("historicalPressure").textContent = historicalValue(r.pressure);
        document.getElementById("historicalHumidity").textContent = historicalValue(r.humidity);
        document.getElementById("historicalLight").textContent = historicalValue(r.light);
        document.getElementById("historicalGas").textContent = historicalValue(r.gas_no2_ppm);
        document.getElementById("historicalSensorTimestamp").textContent =
            `Reading ${historicalClock(r.timestamp)}`;
    } catch (error) {
        console.error("Historical playback sensor error:", error);
        document.getElementById("historicalSensorTimestamp").textContent = "Sensor reading unavailable";
    }
}

function scheduleHistoricalPlaybackUpdate() {
    clearTimeout(historicalSensorRequestTimer);
    historicalSensorRequestTimer = setTimeout(updateHistoricalSensorForPlayback, 120);
}

document.getElementById("historicalRecordingSelect")?.addEventListener("change", async e => {
    const video = historicalVideos.find(v => String(v.id) === String(e.target.value));
    await selectHistoricalVideo(video);
});

document.getElementById("refreshHistoricalRecordings")?.addEventListener("click", loadHistoricalVideos);

const historicalVideoElement = document.getElementById("historicalVideo");
historicalVideoElement?.addEventListener("timeupdate", scheduleHistoricalPlaybackUpdate);
historicalVideoElement?.addEventListener("seeked", updateHistoricalSensorForPlayback);
historicalVideoElement?.addEventListener("loadedmetadata", updateHistoricalSensorForPlayback);


/* =========================================================
   START DASHBOARD
========================================================= */

async function startDashboard() {


    /*
     * Load historical sensor data first.
     */

    await loadSensorHistory();


    /*
     * Get latest sensor state.
     */

    await updateSensors();


    /*
     * Get current ArUco detections.
     */

    await updateArucoTargets();
    await updateMotionStatus();

    /*
     * Load retained last-seen target detections.
     */

    await updateTargetImages();

    /*
     * Sensor updates.
     */

    setInterval(

        updateSensors,

        UPDATE_INTERVAL_MS

    );


    /*
     * ArUco detection updates.
     */

    setInterval(

        updateArucoTargets,

        ARUCO_UPDATE_INTERVAL_MS

    );

    setInterval(
    updateMotionStatus,
    500
    );

    /*
     * Refresh retained target cards.
     */

    setInterval(

        updateTargetImages,

        TARGET_UPDATE_INTERVAL_MS

    );

    document.addEventListener("DOMContentLoaded", () => {

    updateTargetImages();

    setInterval(updateTargetImages, 1000);

});
}


/* =========================================================
   START
========================================================= */

startDashboard();