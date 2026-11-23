#!/usr/bin/env python3
"""Browser GUI for Liaoluo Bay, Kinmen: a finless porpoise active-space map and a DAQ playback transmitter."""

from __future__ import annotations

import argparse
import base64
import csv
import datetime as dt
import importlib.util
import io
import json
import math
import secrets
import threading
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import folium
import numpy as np
from folium.plugins import MeasureControl
from matplotlib import rcParams
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


# Approximate positions read from the two map screenshots on slide 7 of ~/Documents/kinmen_PAM/水下聲學儀器佈放參考圖資/料羅灣露脊鼠海豚.pptx
# The screenshots were fitted to Esri World Imagery at six harbour-wall corners (RMS 7-8 m). These are not surveyed positions.
HYDROPHONES = [
    {"name": "A-tag 1", "group": "offshore", "latitude": 24.42611, "longitude": 118.40889},
    {"name": "A-tag 2", "group": "offshore", "latitude": 24.41688, "longitude": 118.41869},
    {"name": "Xinhu harbour breakwater tip", "group": "shore", "latitude": 24.42702, "longitude": 118.40854},
    {"name": "Liaoluo west wall (middle of circled stretch)", "group": "shore", "latitude": 24.41309, "longitude": 118.42399},
    {"name": "Liaoluo port breakwater tip", "group": "shore", "latitude": 24.40846, "longitude": 118.42317},
]
LAYOUTS = {"all": "All planned sites", "offshore": "Offshore anchored (A-tags)", "shore": "Shore-fixed"}
DEFAULT_LAYOUT = "all"

# Assumptions, not from the planning documents: one depth for every hydrophone and the default porpoise depth of 2 m.
HYDROPHONE_DEPTH = 3.0

ESRI_TILES = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
ESRI_ATTRIBUTION = "Esri, Maxar, Earthstar Geographics, and the GIS User Community"
NLSC_TILES = "https://wmts.nlsc.gov.tw/wmts/PHOTO2/default/GoogleMapsCompatible/{z}/{y}/{x}"
NLSC_ATTRIBUTION = "National Land Surveying and Mapping Center, Taiwan"
METRES_PER_DEGREE = 111_320.0

# Local frame: x is metres east and y is metres north of this point southwest of the bay.
ORIGIN_LATITUDE = 24.395
ORIGIN_LONGITUDE = 118.395
PORPOISE_X_LIMITS = (0, 4500)
PORPOISE_Y_LIMITS = (0, 4000)
# The dolphin position (海豚位置) drawn on slide 7
SLIDE_PORPOISE_LATITUDE = 24.42149
SLIDE_PORPOISE_LONGITUDE = 118.40798

# Transmit tab. MAX_PEAK_VOLTS is at the DAQ output, before any amplifier: set it from the 4013 and amplifier limits.
MAX_PEAK_VOLTS = 1.0
MAX_TRANSMIT_SECONDS = 10.0
MAX_SAMPLE_RATE = 5_000_000.0
PLAYBACK_LOG_PATH = Path(__file__).with_name("20261123__kinmen_playback_log.csv")
TRANSMIT_FIELDS = {
    "sample_rate": {"label": "Sample rate (Hz)", "default": 1_000_000},
    "frequency_khz": {"label": "Click frequency (kHz)", "default": 125},
    "duration_us": {"label": "Click duration (µs)", "default": 100},
    "interval_ms": {"label": "Interval between clicks (ms)", "default": 50},
    "count": {"label": "Number of clicks", "default": 20},
    "peak_volts": {"label": "Peak voltage at DAQ (V)", "default": 0.1},
}


def coordinate_to_local(latitude: float, longitude: float) -> tuple[float, float]:
    local_x = (longitude - ORIGIN_LONGITUDE) * METRES_PER_DEGREE * math.cos(math.radians(ORIGIN_LATITUDE))
    local_y = (latitude - ORIGIN_LATITUDE) * METRES_PER_DEGREE
    return local_x, local_y


def read_transmit_settings(request: dict) -> dict:
    settings = {}
    for name in TRANSMIT_FIELDS:
        settings[name] = float(request[name])
        if not math.isfinite(settings[name]) or settings[name] <= 0:
            raise ValueError(f"{TRANSMIT_FIELDS[name]['label']} must be a positive number")
    if settings["count"] != int(settings["count"]):
        raise ValueError("Number of clicks must be a whole number")
    settings["count"] = int(settings["count"])
    if settings["peak_volts"] > MAX_PEAK_VOLTS:
        raise ValueError(f"Peak voltage is above the {MAX_PEAK_VOLTS:g} V limit")
    if settings["sample_rate"] > MAX_SAMPLE_RATE:
        raise ValueError(f"Sample rate is above {MAX_SAMPLE_RATE:g} Hz")
    if settings["sample_rate"] <= 2 * settings["frequency_khz"] * 1e3:
        raise ValueError("Sample rate must be more than twice the click frequency")
    if settings["duration_us"] * 1e-6 >= settings["interval_ms"] * 1e-3:
        raise ValueError("Click duration must be shorter than the interval between clicks")
    if settings["duration_us"] * 1e-6 * settings["sample_rate"] < 8:
        raise ValueError("Click duration must cover at least 8 samples")
    if settings["interval_ms"] * 1e-3 * settings["count"] > MAX_TRANSMIT_SECONDS:
        raise ValueError(f"Click train is longer than {MAX_TRANSMIT_SECONDS:g} s")
    return settings


def make_click(settings: dict) -> np.ndarray:
    # Hann-windowed tone burst: an approximation of a porpoise click, not a recorded one
    click_samples = int(round(settings["duration_us"] * 1e-6 * settings["sample_rate"]))
    time = np.arange(click_samples) / settings["sample_rate"]
    return settings["peak_volts"] * np.hanning(click_samples) * np.sin(2 * np.pi * settings["frequency_khz"] * 1e3 * time)


def make_click_train(settings: dict) -> np.ndarray:
    click = make_click(settings)
    period_samples = int(round(settings["interval_ms"] * 1e-3 * settings["sample_rate"]))
    waveform = np.zeros(period_samples * settings["count"])
    for i in range(settings["count"]):
        start = i * period_samples
        waveform[start:start + click.size] = click
    return waveform


def render_preview(settings: dict) -> str:
    click = make_click(settings)
    time_us = 1e6 * np.arange(click.size) / settings["sample_rate"]
    nfft = max(4096, click.size)
    spectrum = np.abs(np.fft.rfft(click, n=nfft))
    spectrum_db = 20 * np.log10(spectrum / spectrum.max() + 1e-6)
    frequencies_khz = np.fft.rfftfreq(nfft, d=1 / settings["sample_rate"]) / 1e3
    fig = Figure(figsize=(9, 3.2), dpi=150)
    FigureCanvasAgg(fig)
    ax1, ax2 = fig.subplots(1, 2)
    ax1.plot(time_us, click, color="royalblue", linewidth=2)
    ax1.set_xlabel("Time (µs)", fontsize=rcParams["font.size"])
    ax1.set_ylabel("DAQ output (V)", fontsize=rcParams["font.size"])
    ax1.set_title("One click", fontsize=rcParams["font.size"] + 2)
    ax2.plot(frequencies_khz, spectrum_db, color="royalblue", linewidth=2)
    ax2.axvspan(115, 145, color="orange", alpha=0.3, label="Porpoise band (115-145 kHz)")
    ax2.set_xlim(0, min(250, settings["sample_rate"] / 2e3))
    ax2.set_ylim(-60, 3)
    ax2.set_xlabel("Frequency (kHz)", fontsize=rcParams["font.size"])
    ax2.set_ylabel("Level (dB re peak)", fontsize=rcParams["font.size"])
    ax2.set_title("Spectrum of drive signal", fontsize=rcParams["font.size"] + 2)
    ax2.legend(fontsize=rcParams["font.size"] - 2, loc="lower right")
    fig.tight_layout()
    image_buffer = io.BytesIO()
    fig.savefig(image_buffer, format="png", facecolor="white")
    return "data:image/png;base64," + base64.b64encode(image_buffer.getvalue()).decode("ascii")


def list_devices() -> dict:
    if importlib.util.find_spec("nidaqmx") is None:
        return {"devices": [], "message": "The nidaqmx package is not installed in this Python environment. Preview works, but transmitting is disabled."}
    from nidaqmx.system import System
    devices = []
    for device in System.local().devices:
        channels = []
        for channel in device.ao_physical_chans:
            channels.append(channel.name)
        if channels:
            devices.append({"name": device.name, "product": device.product_type, "simulated": bool(device.is_simulated), "max_rate": device.ao_max_rate, "channels": channels})
    message = f"Found {len(devices)} NI device(s) with analog output."
    return {"devices": devices, "message": message}


class Transmitter:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.thread = None
        self.state = "Idle"

    def is_running(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    def status(self) -> dict:
        return {"running": self.is_running(), "state": self.state}

    def start(self, channel: str, settings: dict) -> None:
        with self.lock:
            if self.is_running():
                raise ValueError("A transmission is already running")
            channels = []
            for device in list_devices()["devices"]:
                channels.extend(device["channels"])
            if channel not in channels:
                raise ValueError("Choose an analog output channel on a connected NI device")
            self.stop_event.clear()
            self.state = "Starting"
            self.thread = threading.Thread(target=self._run, args=(channel, settings))
            self.thread.start()

    def stop(self) -> None:
        self.stop_event.set()

    def shut_down(self) -> None:
        self.stop()
        if self.thread is not None:
            self.thread.join()

    def _run(self, channel: str, settings: dict) -> None:
        # Hardware errors have to reach the browser, and the output must return to 0 V even after an error
        try:
            try:
                outcome = self._transmit(channel, settings)
            finally:
                self._zero_output(channel)
            self.state = outcome
        except Exception as exc:
            traceback.print_exc()
            self.state = f"Error: {exc}"

    def _transmit(self, channel: str, settings: dict) -> str:
        import nidaqmx
        from nidaqmx.constants import AcquisitionType
        waveform = make_click_train(settings)
        with nidaqmx.Task() as task:
            task.ao_channels.add_ao_voltage_chan(channel, min_val=-MAX_PEAK_VOLTS, max_val=MAX_PEAK_VOLTS)
            task.timing.cfg_samp_clk_timing(settings["sample_rate"], sample_mode=AcquisitionType.FINITE, samps_per_chan=waveform.size)
            actual_rate = task.timing.samp_clk_rate
            if abs(actual_rate / settings["sample_rate"] - 1) > 0.001:
                raise ValueError(f"The DAQ would use {actual_rate:g} Hz instead of {settings['sample_rate']:g} Hz, which shifts the click frequency. Enter a rate it supports.")
            task.write(waveform, auto_start=False)
            if self.stop_event.is_set():
                return "Stopped before output started"
            start_time = dt.datetime.now(dt.timezone.utc).isoformat()
            task.start()
            self.state = "Transmitting"
            outcome = "Finished"
            while not task.is_task_done():
                if self.stop_event.wait(0.05):
                    outcome = "Stopped early"
                    break
            task.stop()
        self._write_log(start_time, channel, actual_rate, settings, outcome)
        return outcome

    def _zero_output(self, channel: str) -> None:
        # Stopping mid-click can hold the last voltage
        import nidaqmx
        with nidaqmx.Task() as task:
            task.ao_channels.add_ao_voltage_chan(channel, min_val=-MAX_PEAK_VOLTS, max_val=MAX_PEAK_VOLTS)
            task.write(0.0)

    def _write_log(self, start_time: str, channel: str, actual_rate: float, settings: dict, outcome: str) -> None:
        is_new = not PLAYBACK_LOG_PATH.exists()
        with PLAYBACK_LOG_PATH.open("a", newline="") as log_file:
            writer = csv.writer(log_file)
            if is_new:
                writer.writerow(["start_time_utc", "channel", "actual_sample_rate"] + list(settings) + ["outcome"])
            writer.writerow([start_time, channel, actual_rate] + list(settings.values()) + [outcome])


def build_page(token: str) -> str:
    mics = []
    latitudes = []
    longitudes = []
    for hydrophone in HYDROPHONES:
        local_x, local_y = coordinate_to_local(hydrophone["latitude"], hydrophone["longitude"])
        latitudes.append(hydrophone["latitude"])
        longitudes.append(hydrophone["longitude"])
        mics.append({"label": hydrophone["name"], "group": hydrophone["group"], "x": local_x, "y": local_y, "z": HYDROPHONE_DEPTH, "latlng": [hydrophone["latitude"], hydrophone["longitude"]]})
    layout_options = ""
    for layout, layout_label in LAYOUTS.items():
        layout_options += f'<option value="{layout}">{layout_label}</option>'
    porpoise_x, porpoise_y = coordinate_to_local(SLIDE_PORPOISE_LATITUDE, SLIDE_PORPOISE_LONGITUDE)
    default_state = {"x": porpoise_x, "y": porpoise_y, "z": 2.0, "radius": 60.0}

    bay_map = folium.Map(location=[SLIDE_PORPOISE_LATITUDE, SLIDE_PORPOISE_LONGITUDE], zoom_start=15, control_scale=True, max_zoom=24, tiles=None)
    folium.TileLayer(tiles="https://tile.openstreetmap.org/{z}/{x}/{y}.png", attr="© OpenStreetMap contributors", name="OpenStreetMap", max_native_zoom=19, max_zoom=24, show=False).add_to(bay_map)
    folium.TileLayer(tiles=NLSC_TILES, attr=NLSC_ATTRIBUTION, name="Taiwan NLSC orthophoto (land and nearshore only)", max_native_zoom=19, max_zoom=24, show=False).add_to(bay_map)
    folium.TileLayer(tiles=ESRI_TILES, attr=ESRI_ATTRIBUTION, name="Esri World Imagery", max_native_zoom=18, max_zoom=24, show=True).add_to(bay_map)
    folium.LayerControl(position="topright").add_to(bay_map)
    MeasureControl(position="topleft", primary_length_unit="meters", secondary_length_unit="feet").add_to(bay_map)

    bounds = [[min(latitudes), min(longitudes)], [max(latitudes), max(longitudes)]]
    frame = {"latitude": ORIGIN_LATITUDE, "longitude": ORIGIN_LONGITUDE, "metresPerDegree": METRES_PER_DEGREE}
    transmit_fields = ""
    for name, field in TRANSMIT_FIELDS.items():
        transmit_fields += f'<label for="tx-{name}">{field["label"]}</label><input id="tx-{name}" type="number" step="any" min="0" value="{field["default"]}">'
    replacements = {
        "__TRANSMIT_FIELDS__": transmit_fields,
        "__TRANSMIT_NAMES__": json.dumps(list(TRANSMIT_FIELDS)),
        "__MAX_PEAK_VOLTS__": f"{MAX_PEAK_VOLTS:g}",
        "__TOKEN__": json.dumps(token),
        "__MAP_NAME__": bay_map.get_name(),
        "__MICS__": json.dumps(mics).replace("<", "\\u003c"),
        "__BOUNDS__": json.dumps(bounds),
        "__FRAME__": json.dumps(frame),
        "__DEFAULTS__": json.dumps(default_state),
        "__X_MIN__": str(PORPOISE_X_LIMITS[0]),
        "__X_MAX__": str(PORPOISE_X_LIMITS[1]),
        "__Y_MIN__": str(PORPOISE_Y_LIMITS[0]),
        "__Y_MAX__": str(PORPOISE_Y_LIMITS[1]),
        "__LAYOUT_OPTIONS__": layout_options,
        "__DEFAULT_LAYOUT__": json.dumps(DEFAULT_LAYOUT),
    }
    controls = CONTROLS_TEMPLATE
    for placeholder, value in replacements.items():
        controls = controls.replace(placeholder, value)
    page = bay_map.get_root().render()
    return page.replace("</html>", controls + "</html>")


CONTROLS_TEMPLATE = """
<title>Kinmen Porpoise Active Space Simulator</title>
<style>
    .folium-map { position: absolute !important; left: 270px !important; top: 42px !important; width: calc(100% - 270px) !important; height: calc(100% - 42px) !important; }
    #controls { position: absolute; left: 0; top: 42px; bottom: 0; width: 270px; box-sizing: border-box; padding: 16px; overflow-y: auto; background: #f6f6f6; color: #222; font: 14px sans-serif; }
    #tabs { position: absolute; left: 0; right: 0; top: 0; height: 42px; box-sizing: border-box; display: flex; gap: 4px; padding: 6px 10px 0; background: #263238; }
    #tabs button { border: 0; border-radius: 6px 6px 0 0; padding: 0 22px; background: #455a64; color: white; font: 15px sans-serif; cursor: pointer; }
    #tabs button[aria-selected=true] { background: #f6f6f6; color: #222; }
    #transmit { position: absolute; left: 0; right: 0; top: 42px; bottom: 0; z-index: 2000; box-sizing: border-box; padding: 20px; overflow: auto; background: #f6f6f6; color: #222; font: 14px sans-serif; }
    #transmit[hidden] { display: none; }
    #transmit .columns { display: flex; flex-wrap: wrap; gap: 28px; }
    #transmit .settings { display: grid; grid-template-columns: 210px 170px; gap: 10px; align-items: center; align-content: start; }
    #transmit input, #transmit select, #transmit button { padding: 5px; font: inherit; min-width: 0; }
    #transmit .buttons { display: flex; gap: 8px; margin: 16px 0; }
    #transmit img { max-width: 100%; border: 1px solid #ccc; }
    #transmit .output { flex: 1 1 420px; min-width: 0; }
    #controls h3 { font-size: 16px; margin: 12px 0 6px; }
    #controls .slider { display: grid; grid-template-columns: 1fr 80px; gap: 4px; margin-bottom: 12px; }
    #controls .slider input[type=range] { grid-column: 1 / 3; width: 100%; }
    #controls .check { display: block; margin: 6px 0; }
    #controls button { width: 100%; margin-top: 12px; padding: 6px; }
    #controls select { width: 100%; padding: 4px; }
    #status { margin-top: 16px; line-height: 1.5; overflow-wrap: anywhere; }
    .porpoise { box-sizing: border-box; border: 2px solid black; border-radius: 50%; background: yellow; cursor: grab; }
    .porpoise:active { cursor: grabbing; }
    .mic svg { display: block; overflow: visible; }
    .distance { white-space: nowrap; color: white; font: 12px sans-serif; text-shadow: 0 0 3px black, 0 0 3px black; pointer-events: none; }
</style>
<div id="tabs" role="tablist">
    <button id="tab-map" role="tab" aria-selected="true" aria-controls="controls">Map</button>
    <button id="tab-transmit" role="tab" aria-selected="false" aria-controls="transmit">Transmit</button>
</div>
<div id="transmit" role="tabpanel" aria-labelledby="tab-transmit" hidden>
    <div class="columns">
        <div>
            <div class="settings">
                <label for="tx-channel">Output channel</label><select id="tx-channel"></select>
                __TRANSMIT_FIELDS__
            </div>
            <div class="buttons">
                <button id="tx-refresh">Refresh devices</button>
                <button id="tx-preview">Preview</button>
                <button id="tx-start" disabled>Transmit</button>
                <button id="tx-stop">Stop</button>
            </div>
            <div>Voltage limit at the DAQ output: __MAX_PEAK_VOLTS__ V peak</div>
        </div>
        <div class="output">
            <p id="tx-devices" role="status"></p>
            <p id="tx-status" role="status">Idle</p>
            <p id="tx-message" role="alert"></p>
            <img id="tx-image" alt="Waveform and spectrum of one click" hidden>
        </div>
    </div>
</div>
<script>
window.addEventListener("load", function () {
    const token = __TOKEN__;
    const names = __TRANSMIT_NAMES__;
    const tabs = {map: document.getElementById("tab-map"), transmit: document.getElementById("tab-transmit")};
    const panel = document.getElementById("transmit");
    const channel = document.getElementById("tx-channel");
    const startButton = document.getElementById("tx-start");
    const message = document.getElementById("tx-message");
    const status = document.getElementById("tx-status");
    let running = false;

    function showTab(name) {
        panel.hidden = name !== "transmit";
        tabs.map.setAttribute("aria-selected", String(name === "map"));
        tabs.transmit.setAttribute("aria-selected", String(name === "transmit"));
        document.getElementById("controls").inert = name !== "map";
        document.querySelector(".folium-map").inert = name !== "map";
        if (name === "transmit") refreshDevices();
    }
    async function call(path, body) {
        const response = await fetch(path, {method: "POST", headers: {"Content-Type": "application/json", "X-Token": token}, body: JSON.stringify(body || {})});
        const result = await response.json();
        if (!response.ok) throw new Error(result.error);
        return result;
    }
    async function attempt(action) {
        message.textContent = "";
        try {
            await action();
        } catch (error) {
            message.textContent = error.message;
        }
    }
    function settings() {
        const values = {};
        names.forEach(function (name) {
            values[name] = document.getElementById("tx-" + name).value;
        });
        return values;
    }
    function updateStart() {
        startButton.disabled = running || !channel.value;
    }
    function refreshDevices() {
        return attempt(async function () {
            const previous = channel.value;
            const result = await call("/devices");
            channel.replaceChildren();
            result.devices.forEach(function (device) {
                device.channels.forEach(function (name) {
                    const option = document.createElement("option");
                    option.value = name;
                    option.textContent = name + " (" + device.product + (device.simulated ? ", simulated" : "") + ", max " + device.max_rate + " Hz)";
                    channel.appendChild(option);
                    if (name === previous) option.selected = true;
                });
            });
            document.getElementById("tx-devices").textContent = result.message;
            updateStart();
        });
    }
    function preview() {
        return attempt(async function () {
            const result = await call("/preview", settings());
            const image = document.getElementById("tx-image");
            image.src = result.image;
            image.hidden = false;
        });
    }
    async function poll() {
        const result = await call("/status");
        running = result.running;
        status.textContent = result.state;
        updateStart();
        if (running) setTimeout(function () { attempt(poll); }, 300);
    }
    function transmit() {
        return attempt(async function () {
            const values = settings();
            if (!window.confirm("Transmit " + values.count + " clicks at " + values.frequency_khz + " kHz, " + values.peak_volts + " V peak, on " + channel.value + "?")) return;
            running = true;
            updateStart();
            try {
                await call("/transmit", Object.assign({channel: channel.value}, values));
            } finally {
                await poll();
            }
        });
    }
    tabs.map.addEventListener("click", function () { showTab("map"); });
    tabs.transmit.addEventListener("click", function () { showTab("transmit"); });
    channel.addEventListener("change", updateStart);
    document.getElementById("tx-refresh").addEventListener("click", refreshDevices);
    document.getElementById("tx-preview").addEventListener("click", preview);
    startButton.addEventListener("click", transmit);
    document.getElementById("tx-stop").addEventListener("click", function () { attempt(async function () { await call("/stop"); await poll(); }); });
    attempt(poll);
});
</script>
<div id="controls" role="tabpanel" aria-labelledby="tab-map">
    <h3><label for="layout">Hydrophone Layout</label></h3>
    <select id="layout" autocomplete="off">__LAYOUT_OPTIONS__</select>
    <h3>Porpoise Position</h3>
    <div class="slider"><label for="x">x (m)</label><input id="x" type="number" step="1"><input id="x-range" type="range" min="__X_MIN__" max="__X_MAX__" step="0.1" aria-label="x slider"></div>
    <div class="slider"><label for="y">y (m)</label><input id="y" type="number" step="1"><input id="y-range" type="range" min="__Y_MIN__" max="__Y_MAX__" step="0.1" aria-label="y slider"></div>
    <div class="slider"><label for="z">depth z (m)</label><input id="z" type="number" min="0" max="20" step="0.5"><input id="z-range" type="range" min="0" max="20" step="0.5" aria-label="z slider"></div>
    <h3>Active Space</h3>
    <div class="slider"><label for="radius">detection radius (m)</label><input id="radius" type="number" min="10" max="2000" step="10"><input id="radius-range" type="range" min="10" max="2000" step="10" aria-label="radius slider"></div>
    <label class="check"><input id="show-distances" type="checkbox" checked> Show distances</label>
    <label class="check"><input id="show-inactive" type="checkbox" checked> Show inactive hydrophones</label>
    <button id="reset">Reset</button>
    <div id="status"></div>
</div>
<script>
window.addEventListener("load", function () {
    const bayMap = __MAP_NAME__;
    const mics = __MICS__;
    const frame = __FRAME__;
    const defaults = __DEFAULTS__;
    const state = Object.assign({}, defaults);
    const metresPerLongitudeDegree = frame.metresPerDegree * Math.cos(frame.latitude * Math.PI / 180);
    const defaultLayout = __DEFAULT_LAYOUT__;
    const layoutSelect = document.getElementById("layout");
    const showDistances = document.getElementById("show-distances");
    const showInactive = document.getElementById("show-inactive");

    function localToLatLng(x, y) {
        return [frame.latitude + y / frame.metresPerDegree, frame.longitude + x / metresPerLongitudeDegree];
    }
    function setPorpoiseFromLatLng(latlng) {
        state.x = (latlng.lng - frame.longitude) * metresPerLongitudeDegree;
        state.y = (latlng.lat - frame.latitude) * frame.metresPerDegree;
    }
    function starIcon(color) {
        return L.divIcon({className: "mic", iconSize: [24, 24], iconAnchor: [12, 12], html: '<svg width="24" height="24" viewBox="0 0 24 24"><path d="M12 1l3.1 7.2 7.9.7-6 5.2 1.8 7.7L12 17.7l-6.8 4.1L7 14.1 1 8.9l7.9-.7z" fill="' + color + '" stroke="black" stroke-width="1.5"/></svg>'});
    }
    const activeIcon = starIcon("limegreen");
    const inactiveIcon = starIcon("#a6a6a6");

    bayMap.invalidateSize();
    bayMap.fitBounds(__BOUNDS__, {padding: [25, 25]});
    layoutSelect.value = defaultLayout;
    const activeSpace = L.circle(localToLatLng(state.x, state.y), {radius: state.radius, color: "yellow", weight: 2, fillColor: "yellow", fillOpacity: 0.18, interactive: false}).addTo(bayMap);
    mics.forEach(function (mic) {
        mic.line = L.polyline([mic.latlng, mic.latlng], {interactive: false, dashArray: "8 6"});
        mic.marker = L.marker(mic.latlng, {icon: inactiveIcon}).bindTooltip(mic.label);
        mic.text = L.marker(mic.latlng, {interactive: false, icon: L.divIcon({className: "distance", iconSize: null, html: ""})});
    });
    const porpoiseIcon = L.divIcon({className: "porpoise", iconSize: [26, 26], iconAnchor: [13, 13]});
    const porpoise = L.marker(localToLatLng(state.x, state.y), {icon: porpoiseIcon, draggable: true, autoPan: true, zIndexOffset: 2000}).addTo(bayMap).bindTooltip("Drag the porpoise");

    function setVisible(layer, visible) {
        if (visible) {
            layer.addTo(bayMap);
        } else {
            layer.remove();
        }
    }
    function update() {
        const porpoiseLatLng = localToLatLng(state.x, state.y);
        let activeCount = 0;
        let layoutCount = 0;
        activeSpace.setLatLng(porpoiseLatLng);
        activeSpace.setRadius(state.radius);
        mics.forEach(function (mic) {
            const inLayout = layoutSelect.value === "all" || mic.group === layoutSelect.value;
            const distance = Math.sqrt((mic.x - state.x) ** 2 + (mic.y - state.y) ** 2 + (mic.z - state.z) ** 2);
            const isActive = inLayout && distance <= state.radius;
            const visible = isActive || (inLayout && showInactive.checked);
            if (inLayout) layoutCount += 1;
            if (isActive) activeCount += 1;
            mic.line.setLatLngs([porpoiseLatLng, mic.latlng]);
            mic.line.setStyle({color: isActive ? "limegreen" : "#595959", weight: isActive ? 2 : 1, opacity: isActive ? 0.9 : 0.45});
            if (mic.isActive !== isActive) mic.marker.setIcon(isActive ? activeIcon : inactiveIcon);
            mic.isActive = isActive;
            setVisible(mic.line, visible);
            setVisible(mic.marker, visible);
            setVisible(mic.text, isActive && showDistances.checked);
            mic.text.setLatLng([(porpoiseLatLng[0] + mic.latlng[0]) / 2, (porpoiseLatLng[1] + mic.latlng[1]) / 2]);
            if (mic.text.getElement()) mic.text.getElement().textContent = distance.toFixed(1) + " m";
        });
        Object.keys(state).forEach(function (name) {
            const input = document.getElementById(name);
            if (document.activeElement !== input) input.value = state[name].toFixed(1);
            document.getElementById(name + "-range").value = state[name];
        });
        document.getElementById("status").innerHTML = "Porpoise=(" + state.x.toFixed(1) + ", " + state.y.toFixed(1) + ", " + state.z.toFixed(1) + ") m<br>Lat, lon: " + porpoiseLatLng[0].toFixed(6) + ", " + porpoiseLatLng[1].toFixed(6) + "<br>Hydrophones in range: " + activeCount + "/" + layoutCount + "<br>Detection radius: " + state.radius.toFixed(1) + " m";
    }

    porpoise.on("dragstart", function () {
        if (document.activeElement) document.activeElement.blur();
        porpoise.closeTooltip();
    });
    porpoise.on("drag", function () {
        setPorpoiseFromLatLng(porpoise.getLatLng());
        update();
    });
    Object.keys(state).forEach(function (name) {
        [document.getElementById(name), document.getElementById(name + "-range")].forEach(function (input) {
            input.addEventListener("input", function () {
                if (!Number.isFinite(input.valueAsNumber)) return;
                state[name] = input.valueAsNumber;
                porpoise.setLatLng(localToLatLng(state.x, state.y));
                update();
            });
            input.addEventListener("blur", update);
        });
    });
    layoutSelect.addEventListener("change", update);
    showDistances.addEventListener("change", update);
    showInactive.addEventListener("change", update);
    document.getElementById("reset").addEventListener("click", function () {
        Object.assign(state, defaults);
        layoutSelect.value = defaultLayout;
        showDistances.checked = true;
        showInactive.checked = true;
        porpoise.setLatLng(localToLatLng(state.x, state.y));
        update();
    });
    update();
});
</script>
"""


class RequestHandler(BaseHTTPRequestHandler):
    page_html: str
    token: str
    transmitter: Transmitter
    protocol_version = "HTTP/1.1"

    def do_GET(self) -> None:
        if urlparse(self.path).path != "/":
            self.send_error(404)
            return
        self._respond(200, "text/html; charset=utf-8", self.page_html)

    def do_POST(self) -> None:
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        # The token is only in this page, so other websites cannot drive the DAQ
        if not secrets.compare_digest(self.headers.get("X-Token", ""), self.token):
            self._respond(403, "application/json", json.dumps({"error": "Reload this page: it belongs to an earlier session"}))
            return
        # Report errors in the Transmit tab as well as the terminal
        try:
            result = self._run_action(urlparse(self.path).path, json.loads(body))
        except Exception as exc:
            if not isinstance(exc, ValueError):
                traceback.print_exc()
            self._respond(400, "application/json", json.dumps({"error": str(exc)}))
            return
        self._respond(200, "application/json", json.dumps(result))

    def _run_action(self, path: str, request: dict) -> dict:
        if path == "/devices":
            return list_devices()
        if path == "/status":
            return self.transmitter.status()
        if path == "/preview":
            return {"image": render_preview(read_transmit_settings(request))}
        if path == "/transmit":
            self.transmitter.start(request["channel"], read_transmit_settings(request))
            return self.transmitter.status()
        if path == "/stop":
            self.transmitter.stop()
            return self.transmitter.status()
        raise ValueError(f"Unknown action {path}")

    def _respond(self, code: int, content_type: str, content: str) -> None:
        payload = content.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format_string: str, *args) -> None:
        if self.path not in {"/favicon.ico", "/status"}:
            super().log_message(format_string, *args)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Open a browser GUI for Kinmen finless porpoise active space and DAQ playback.")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--no-browser", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    token = secrets.token_hex(16)
    RequestHandler.token = token
    RequestHandler.transmitter = Transmitter()
    RequestHandler.page_html = build_page(token)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), RequestHandler)
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"[server] Open {url}", flush=True)
    print("[server] Press Control-C in this terminal to stop the application.", flush=True)
    if not args.no_browser:
        threading.Timer(0.4, webbrowser.open, args=[url]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[server] Stopped.", flush=True)
    finally:
        RequestHandler.transmitter.shut_down()
        server.server_close()


if __name__ == "__main__":
    main()
