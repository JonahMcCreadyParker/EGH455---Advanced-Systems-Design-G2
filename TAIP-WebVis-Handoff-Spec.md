# TAIP → Web-Visualisation Handoff Specification

**Subsystem:** Target Acquisition and Image Processing (TAIP)  
**Interface version:** 1.0  
**Runtime entry point:** `python run_taip.py`  
**Default port:** `5000`

## 1. Purpose

This document defines the interface between the TAIP subsystem and the Web-Visualisation subsystem.

Web-Vis should treat TAIP as a standalone service. It does **not** need to know how YOLO, ArUco pose estimation, valve confirmation, gauge calibration, or other internal TAIP processing works.

The three integration interfaces are:

- `GET /api/health` — TAIP service/camera health.
- `GET /api/taip` — current processed target information.
- `GET /video_feed` — annotated MJPEG camera stream.

Diagnostic endpoints are also available, but Web-Vis should not depend on them.

---

## 2. Starting TAIP

From the repository root on the Raspberry Pi:

```bash
source .venv/bin/activate
python run_taip.py
```

TAIP listens on:

```text
0.0.0.0:5000
```

Therefore another device on the same LAN should access it using the Raspberry Pi's IP address:

```text
http://<PI-IP>:5000
```

Example:

```text
http://192.168.1.50:5000/api/taip
```

The actual Pi IP address may change between networks, so Web-Vis should not hard-code an example address unless the deployment network guarantees it.

---

## 3. Official Web-Vis Endpoints

### 3.1 Health

```http
GET /api/health
```

Example response:

```json
{
  "service": "TAIP",
  "status": "ok",
  "camera_active": true,
  "fps": 13.74,
  "last_frame_age_seconds": 0.04
}
```

### Field meanings

| Field | Meaning |
|---|---|
| `service` | Always identifies this service as `TAIP`. |
| `status` | `starting`, `ok`, `stale`, or `error`. |
| `camera_active` | `true` when current camera processing is healthy. |
| `fps` | Current TAIP processing frame rate. |
| `last_frame_age_seconds` | Age of the most recently processed frame. |

Web-Vis can use this endpoint to distinguish **"TAIP is running but sees no targets"** from **"TAIP itself is unavailable/stale"**.

---

### 3.2 Live TAIP Data

```http
GET /api/taip
```

This is the **main data endpoint** Web-Vis should consume.

Example response:

```json
{
  "schema_version": "1.0",
  "timestamp": "2026-10-01T00:45:12.481+00:00",

  "system": {
    "status": "ok",
    "fps": 13.74
  },

  "valve": {
    "currently_visible": true,
    "state": "closed",
    "state_confirmed": true,
    "confidence": 0.91,
    "last_seen_timestamp": "2026-10-01T00:45:12.430+00:00"
  },

  "gauge": {
    "currently_visible": true,
    "reading_valid": true,
    "pressure_bar": 2.96,
    "unit": "bar",
    "needle_angle_deg": 158.4,
    "confidence": 0.46,
    "last_seen_timestamp": "2026-10-01T00:45:12.435+00:00"
  },

  "aruco": {
    "currently_visible_count": 1,
    "markers": [
      {
        "marker_id": 1,
        "x_m": 0.14,
        "y_m": -0.08,
        "z_m": 1.35,
        "currently_visible": true,
        "timestamp": "2026-10-01T00:45:12.420+00:00"
      }
    ]
  }
}
```

---

## 4. `/api/taip` Field Semantics

### System

| Field | Type | Meaning |
|---|---|---|
| `schema_version` | string | Public interface version. Current version: `1.0`. |
| `timestamp` | ISO-8601 string | UTC time when the API payload was generated. |
| `system.status` | string | Current TAIP health state. |
| `system.fps` | number | Current processing rate. |

### Valve

| Field | Type | Meaning |
|---|---|---|
| `currently_visible` | boolean | Whether TAIP currently sees a valid valve detection. |
| `state` | `"open"`, `"closed"` or `null` | Last confirmed valve state. |
| `state_confirmed` | boolean | Whether a stable state has been confirmed. |
| `confidence` | number or `null` | Confidence associated with the confirmed state. |
| `last_seen_timestamp` | string or `null` | Time the valve was most recently detected. |

**Important:** a valve may have:

```json
{
  "currently_visible": false,
  "state": "closed",
  "state_confirmed": true
}
```

This means **the last confirmed state was closed, but the valve is not currently visible**.

---

### Pressure Gauge

| Field | Type | Meaning |
|---|---|---|
| `currently_visible` | boolean | Whether a valid centre + needle-tip pair is currently visible. |
| `reading_valid` | boolean | Whether `pressure_bar` should be treated as a current live reading. |
| `pressure_bar` | number or `null` | Latest confirmed pressure reading. |
| `unit` | string | Pressure unit. Currently `bar`. |
| `needle_angle_deg` | number or `null` | Confirmed needle angle used by TAIP. Mostly diagnostic for Web-Vis. |
| `confidence` | number or `null` | Combined confidence for the confirmed gauge reading. |
| `last_seen_timestamp` | string or `null` | Time the gauge was most recently detected. |

**Important:** Web-Vis should use `reading_valid` before presenting `pressure_bar` as a current live measurement.

For example:

```json
{
  "currently_visible": false,
  "reading_valid": false,
  "pressure_bar": 2.96
}
```

means **2.96 bar was the last confirmed reading, but it is not currently valid as a live measurement**.

---

### ArUco

| Field | Type | Meaning |
|---|---|---|
| `currently_visible_count` | integer | Number of currently visible markers. |
| `markers` | array | Currently visible ArUco markers only. |
| `marker_id` | integer | ArUco marker ID. |
| `x_m` | number | Marker translation X coordinate in metres, relative to the camera frame. |
| `y_m` | number | Marker translation Y coordinate in metres, relative to the camera frame. |
| `z_m` | number | Marker translation Z coordinate in metres, relative to the camera frame. |
| `timestamp` | string | Time the marker result was generated. |

TAIP camera-frame convention:

```text
+X = camera right
+Y = camera down
+Z = forward from camera
```

If no markers are visible:

```json
{
  "currently_visible_count": 0,
  "markers": []
}
```

---

## 5. Annotated Video

```http
GET /video_feed
```

This is an MJPEG stream containing the live annotated TAIP camera feed.

It may contain overlays for:

- raw YOLO bounding boxes and confidence;
- confirmed valve state;
- pressure gauge reading and angle;
- ArUco ID, pose axes, and localisation;
- TAIP frame rate.

For a basic HTML frontend:

```html
<img src="http://<PI-IP>:5000/video_feed" alt="TAIP live video">
```

---

## 6. Browser Access / CORS

TAIP currently returns:

```http
Access-Control-Allow-Origin: *
```

This allows a browser-based Web-Vis frontend hosted on another device/port to request TAIP data during project integration.

Example Web-Vis JavaScript:

```javascript
const TAIP_BASE_URL = "http://<PI-IP>:5000";

async function getTaipData() {
    const response = await fetch(`${TAIP_BASE_URL}/api/taip`);

    if (!response.ok) {
        throw new Error(`TAIP HTTP error: ${response.status}`);
    }

    return await response.json();
}

async function updateTaipDisplay() {
    try {
        const data = await getTaipData();

        console.log("Valve:", data.valve.state);

        if (data.gauge.reading_valid) {
            console.log(
                `Gauge: ${data.gauge.pressure_bar} ${data.gauge.unit}`
            );
        }

        console.log(
            "Visible ArUco markers:",
            data.aruco.markers
        );
    } catch (error) {
        console.error("Unable to retrieve TAIP data:", error);
    }
}
```

Web-Vis may poll `/api/taip` at an appropriate interval. The frontend should avoid assuming that every target is visible on every request.

---

## 7. Diagnostic Endpoints

These are useful for TAIP development and debugging, but Web-Vis should **not build its normal interface around them**.

```text
GET /api/valve
GET /api/gauge
GET /api/aruco/markers
GET /api/yolo/detections
```

These endpoints contain implementation-specific fields that may change without changing the public `/api/taip` schema.

---

## 8. Recommended Web-Vis Behaviour

Web-Vis should:

1. Check `/api/health` to determine whether TAIP is operational.
2. Read `/api/taip` for current target information.
3. Use `/video_feed` for live annotated imagery.
4. Check `currently_visible` and `reading_valid` rather than assuming stored values are current.
5. Handle `null` values safely.
6. Handle an empty ArUco `markers` array.
7. Avoid depending on TAIP diagnostic endpoints.
8. Treat `schema_version: "1.0"` as the current interface contract.

---

## 9. Current Interface Summary

```text
TAIP service
│
├── GET /api/health
│      Service and camera health
│
├── GET /api/taip
│      Official structured Web-Vis target data
│
└── GET /video_feed
       Annotated live MJPEG imagery
```

The TAIP subsystem currently provides Web-Vis with:

- valve visibility and confirmed open/closed state;
- pressure-gauge visibility, validity, pressure in bar, and confidence;
- currently visible ArUco marker IDs and XYZ localisation;
- runtime health and processing frame rate;
- annotated live imagery.

---

## 10. TAIP Contact / Integration Notes

If the public interface needs to change, update `schema_version` and coordinate the change between TAIP and Web-Vis rather than having Web-Vis depend on internal TAIP fields.

For normal integration, Web-Vis should require only:

```text
/api/health
/api/taip
/video_feed
```
