#!/usr/bin/env python3
"""Browser-based Folium map for exploring Carp Pond simulated bird active space."""

from __future__ import annotations

import argparse
import csv
import json
import math
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import folium
from folium.plugins import MeasureControl


DEFAULT_CSV_PATH = Path(__file__).with_name("20261123__deployment_log_8_19.csv")
POST_CENTER_SOURCES = {"garmin": "Garmin", "phyphox": "phyphox"}
DEFAULT_POST_CENTER_SOURCE = "garmin"
METRES_PER_INCH = 0.0254

# Same imagery as 20260903__deployment_map_spectrogram_GUI.py
KING_COUNTY_TILES = "https://gismaps.kingcounty.gov/arcgis/rest/services/BaseMaps/KingCo_Aerial_2025/MapServer/tile/{z}/{y}/{x}"
KING_COUNTY_ATTRIBUTION = "EagleView Technologies, Inc., King County"
METRES_PER_DEGREE = 111_320.0

# Local frame for bird x and y: the centroid of the 27 KML names (local x, y in metres) is placed on the centroid of the 27 KML pins (longitude, latitude).
# Local x is treated as east and local y as north, with no rotation or scaling.
LOCAL_CENTROID_X = 96.0
LOCAL_CENTROID_Y = -85.962963
CENTROID_LATITUDE = 47.65497184887
CENTROID_LONGITUDE = -122.29543960975

# Bird x and y stay in the display frame of the original GUI: local x + 70, local y + 220.
MIC_DISPLAY_OFFSET_X = 70
MIC_DISPLAY_OFFSET_Y = 220
BIRD_X_LIMITS = (0, 380)
BIRD_Y_LIMITS = (0, 260)
DEFAULT_STATE = {"x": 160.0, "y": 80.0, "z": 2.0, "radius": 60.0}


def find_column(header: list[str], words: tuple[str, ...]) -> int:
    for index, value in enumerate(header):
        matches = True
        for word in words:
            if word not in value:
                matches = False
        if matches:
            return index
    raise ValueError(f"No CSV column contains {words}")


def read_posts(csv_path: Path) -> list[dict]:
    with csv_path.expanduser().open(newline="", encoding="utf-8-sig") as source_file:
        rows = list(csv.reader(source_file))
    header = []
    for value in rows[0]:
        header.append(value.replace("\n", " ").strip().lower())
    post_col = find_column(header, ("location", "post"))
    side_col = find_column(header, ("left/right",))
    height_col = find_column(header, ("height from ground",))
    audiomoth_col = find_column(header, ("audiomoth",))
    posts = {}
    for row in rows[2:]:
        # Only deployed recorders have a post and a left/right side
        if row[side_col].strip() not in {"L", "R"}:
            continue
        name = row[post_col].strip()
        if name not in posts:
            posts[name] = {"name": name, "audiomoths": [], "heights": [], "latlng": {}}
            for source in POST_CENTER_SOURCES:
                latitude_col = find_column(header, ("post center", "latitude", source))
                longitude_col = find_column(header, ("post center", "longitude", source))
                posts[name]["latlng"][source] = [float(row[latitude_col]), float(row[longitude_col])]
        posts[name]["audiomoths"].append(row[audiomoth_col].strip())
        posts[name]["heights"].append(float(row[height_col]) * METRES_PER_INCH)
    return list(posts.values())


def coordinate_to_display(latitude: float, longitude: float) -> tuple[float, float]:
    local_x = LOCAL_CENTROID_X + (longitude - CENTROID_LONGITUDE) * METRES_PER_DEGREE * math.cos(math.radians(CENTROID_LATITUDE))
    local_y = LOCAL_CENTROID_Y + (latitude - CENTROID_LATITUDE) * METRES_PER_DEGREE
    return local_x + MIC_DISPLAY_OFFSET_X, local_y + MIC_DISPLAY_OFFSET_Y


def build_page(posts: list[dict]) -> str:
    mics = []
    latitudes = []
    longitudes = []
    for post in posts:
        # Both AudioMoths share the post center, so each post is one position at their mean case height above ground.
        # No ground elevation is in the deployment log, so the ground is treated as flat.
        mic = {"label": f"Post {post['name']}: AudioMoths {', '.join(post['audiomoths'])}", "z": sum(post["heights"]) / len(post["heights"]), "centers": {}}
        for source, (latitude, longitude) in post["latlng"].items():
            display_x, display_y = coordinate_to_display(latitude, longitude)
            mic["centers"][source] = {"x": display_x, "y": display_y, "latlng": [latitude, longitude]}
            latitudes.append(latitude)
            longitudes.append(longitude)
        mics.append(mic)
    source_options = ""
    for source, source_label in POST_CENTER_SOURCES.items():
        source_options += f'<option value="{source}">{source_label}</option>'

    pond_map = folium.Map(location=[CENTROID_LATITUDE, CENTROID_LONGITUDE], zoom_start=18, control_scale=True, max_zoom=24, tiles=None)
    folium.TileLayer(tiles="https://tile.openstreetmap.org/{z}/{x}/{y}.png", attr="© OpenStreetMap contributors", name="OpenStreetMap", max_native_zoom=19, max_zoom=24, show=False).add_to(pond_map)
    folium.TileLayer(tiles=KING_COUNTY_TILES, attr=KING_COUNTY_ATTRIBUTION, name="King County Aerial 2025", max_native_zoom=20, max_zoom=21, show=True).add_to(pond_map)
    folium.LayerControl(position="topright").add_to(pond_map)
    MeasureControl(position="topleft", primary_length_unit="meters", secondary_length_unit="feet").add_to(pond_map)

    bounds = [[min(latitudes), min(longitudes)], [max(latitudes), max(longitudes)]]
    frame = {"offsetX": MIC_DISPLAY_OFFSET_X, "offsetY": MIC_DISPLAY_OFFSET_Y, "centroidX": LOCAL_CENTROID_X, "centroidY": LOCAL_CENTROID_Y, "latitude": CENTROID_LATITUDE, "longitude": CENTROID_LONGITUDE, "metresPerDegree": METRES_PER_DEGREE}
    replacements = {
        "__MAP_NAME__": pond_map.get_name(),
        "__MICS__": json.dumps(mics).replace("<", "\\u003c"),
        "__BOUNDS__": json.dumps(bounds),
        "__FRAME__": json.dumps(frame),
        "__DEFAULTS__": json.dumps(DEFAULT_STATE),
        "__X_MIN__": str(BIRD_X_LIMITS[0]),
        "__X_MAX__": str(BIRD_X_LIMITS[1]),
        "__Y_MIN__": str(BIRD_Y_LIMITS[0]),
        "__Y_MAX__": str(BIRD_Y_LIMITS[1]),
        "__SOURCE_OPTIONS__": source_options,
        "__DEFAULT_SOURCE__": json.dumps(DEFAULT_POST_CENTER_SOURCE),
    }
    controls = CONTROLS_TEMPLATE
    for placeholder, value in replacements.items():
        controls = controls.replace(placeholder, value)
    page = pond_map.get_root().render()
    return page.replace("</html>", controls + "</html>")


CONTROLS_TEMPLATE = """
<title>Carp Pond Active Space Simulator</title>
<style>
    .folium-map { position: absolute !important; left: 270px !important; width: calc(100% - 270px) !important; height: 100% !important; }
    #controls { position: absolute; left: 0; top: 0; bottom: 0; width: 270px; box-sizing: border-box; padding: 16px; overflow-y: auto; background: #f6f6f6; color: #222; font: 14px sans-serif; }
    #controls h3 { font-size: 16px; margin: 12px 0 6px; }
    #controls .slider { display: grid; grid-template-columns: 1fr 80px; gap: 4px; margin-bottom: 12px; }
    #controls .slider input[type=range] { grid-column: 1 / 3; width: 100%; }
    #controls .check { display: block; margin: 6px 0; }
    #controls button { width: 100%; margin-top: 12px; padding: 6px; }
    #controls select { width: 100%; padding: 4px; }
    #status { margin-top: 16px; line-height: 1.5; overflow-wrap: anywhere; }
    .bird { box-sizing: border-box; border: 2px solid black; border-radius: 50%; background: yellow; cursor: grab; }
    .bird:active { cursor: grabbing; }
    .mic svg { display: block; overflow: visible; }
    .distance { white-space: nowrap; color: white; font: 12px sans-serif; text-shadow: 0 0 3px black, 0 0 3px black; pointer-events: none; }
</style>
<div id="controls">
    <h3><label for="post-center-source">Post Centers</label></h3>
    <select id="post-center-source" autocomplete="off">__SOURCE_OPTIONS__</select>
    <h3>Bird Position</h3>
    <div class="slider"><label for="x">x (m)</label><input id="x" type="number" step="1"><input id="x-range" type="range" min="__X_MIN__" max="__X_MAX__" step="0.1" aria-label="x slider"></div>
    <div class="slider"><label for="y">y (m)</label><input id="y" type="number" step="1"><input id="y-range" type="range" min="__Y_MIN__" max="__Y_MAX__" step="0.1" aria-label="y slider"></div>
    <div class="slider"><label for="z">z (m)</label><input id="z" type="number" min="0" max="50" step="0.5"><input id="z-range" type="range" min="0" max="50" step="0.5" aria-label="z slider"></div>
    <h3>Active Space</h3>
    <div class="slider"><label for="radius">radius (m)</label><input id="radius" type="number" min="5" max="150" step="1"><input id="radius-range" type="range" min="5" max="150" step="1" aria-label="radius slider"></div>
    <label class="check"><input id="show-distances" type="checkbox" checked> Show distances</label>
    <label class="check"><input id="show-inactive" type="checkbox" checked> Show inactive posts</label>
    <button id="reset">Reset</button>
    <div id="status"></div>
</div>
<script>
window.addEventListener("load", function () {
    const pondMap = __MAP_NAME__;
    const mics = __MICS__;
    const frame = __FRAME__;
    const defaults = __DEFAULTS__;
    const state = Object.assign({}, defaults);
    const metresPerLongitudeDegree = frame.metresPerDegree * Math.cos(frame.latitude * Math.PI / 180);
    const defaultSource = __DEFAULT_SOURCE__;
    const postCenterSource = document.getElementById("post-center-source");
    const showDistances = document.getElementById("show-distances");
    const showInactive = document.getElementById("show-inactive");

    function displayToLatLng(x, y) {
        const localX = x - frame.offsetX;
        const localY = y - frame.offsetY;
        return [frame.latitude + (localY - frame.centroidY) / frame.metresPerDegree, frame.longitude + (localX - frame.centroidX) / metresPerLongitudeDegree];
    }
    function setBirdFromLatLng(latlng) {
        state.x = (latlng.lng - frame.longitude) * metresPerLongitudeDegree + frame.centroidX + frame.offsetX;
        state.y = (latlng.lat - frame.latitude) * frame.metresPerDegree + frame.centroidY + frame.offsetY;
    }
    function starIcon(color) {
        return L.divIcon({className: "mic", iconSize: [24, 24], iconAnchor: [12, 12], html: '<svg width="24" height="24" viewBox="0 0 24 24"><path d="M12 1l3.1 7.2 7.9.7-6 5.2 1.8 7.7L12 17.7l-6.8 4.1L7 14.1 1 8.9l7.9-.7z" fill="' + color + '" stroke="black" stroke-width="1.5"/></svg>'});
    }
    const activeIcon = starIcon("limegreen");
    const inactiveIcon = starIcon("#a6a6a6");

    pondMap.invalidateSize();
    pondMap.fitBounds(__BOUNDS__, {padding: [25, 25]});
    postCenterSource.value = defaultSource;
    const activeSpace = L.circle(displayToLatLng(state.x, state.y), {radius: state.radius, color: "yellow", weight: 2, fillColor: "yellow", fillOpacity: 0.18, interactive: false}).addTo(pondMap);
    mics.forEach(function (mic) {
        const center = mic.centers[defaultSource];
        mic.line = L.polyline([center.latlng, center.latlng], {interactive: false, dashArray: "8 6"});
        mic.marker = L.marker(center.latlng, {icon: inactiveIcon}).bindTooltip(mic.label);
        mic.text = L.marker(center.latlng, {interactive: false, icon: L.divIcon({className: "distance", iconSize: null, html: ""})});
    });
    const birdIcon = L.divIcon({className: "bird", iconSize: [26, 26], iconAnchor: [13, 13]});
    const bird = L.marker(displayToLatLng(state.x, state.y), {icon: birdIcon, draggable: true, autoPan: true, zIndexOffset: 2000}).addTo(pondMap).bindTooltip("Drag the bird");

    function setVisible(layer, visible) {
        if (visible) {
            layer.addTo(pondMap);
        } else {
            layer.remove();
        }
    }
    function update() {
        const birdLatLng = displayToLatLng(state.x, state.y);
        let activeCount = 0;
        activeSpace.setLatLng(birdLatLng);
        activeSpace.setRadius(state.radius);
        mics.forEach(function (mic) {
            const center = mic.centers[postCenterSource.value];
            const distance = Math.sqrt((center.x - state.x) ** 2 + (center.y - state.y) ** 2 + (mic.z - state.z) ** 2);
            const isActive = distance <= state.radius;
            const visible = isActive || showInactive.checked;
            if (isActive) activeCount += 1;
            mic.marker.setLatLng(center.latlng);
            mic.line.setLatLngs([birdLatLng, center.latlng]);
            mic.line.setStyle({color: isActive ? "limegreen" : "#595959", weight: isActive ? 2 : 1, opacity: isActive ? 0.9 : 0.45});
            if (mic.isActive !== isActive) mic.marker.setIcon(isActive ? activeIcon : inactiveIcon);
            mic.isActive = isActive;
            setVisible(mic.line, visible);
            setVisible(mic.marker, visible);
            setVisible(mic.text, isActive && showDistances.checked);
            mic.text.setLatLng([(birdLatLng[0] + center.latlng[0]) / 2, (birdLatLng[1] + center.latlng[1]) / 2]);
            if (mic.text.getElement()) mic.text.getElement().textContent = distance.toFixed(1) + " m";
        });
        Object.keys(state).forEach(function (name) {
            const input = document.getElementById(name);
            if (document.activeElement !== input) input.value = state[name].toFixed(1);
            document.getElementById(name + "-range").value = state[name];
        });
        document.getElementById("status").innerHTML = "Bird=(" + state.x.toFixed(1) + ", " + state.y.toFixed(1) + ", " + state.z.toFixed(1) + ") m<br>Lat, lon: " + birdLatLng[0].toFixed(6) + ", " + birdLatLng[1].toFixed(6) + "<br>Active posts: " + activeCount + "/" + mics.length + "<br>Plan-view radius: " + state.radius.toFixed(1) + " m";
    }

    bird.on("dragstart", function () {
        if (document.activeElement) document.activeElement.blur();
        bird.closeTooltip();
    });
    bird.on("drag", function () {
        setBirdFromLatLng(bird.getLatLng());
        update();
    });
    Object.keys(state).forEach(function (name) {
        [document.getElementById(name), document.getElementById(name + "-range")].forEach(function (input) {
            input.addEventListener("input", function () {
                if (!Number.isFinite(input.valueAsNumber)) return;
                state[name] = input.valueAsNumber;
                bird.setLatLng(displayToLatLng(state.x, state.y));
                update();
            });
            input.addEventListener("blur", update);
        });
    });
    postCenterSource.addEventListener("change", update);
    showDistances.addEventListener("change", update);
    showInactive.addEventListener("change", update);
    document.getElementById("reset").addEventListener("click", function () {
        Object.assign(state, defaults);
        postCenterSource.value = defaultSource;
        showDistances.checked = true;
        showInactive.checked = true;
        bird.setLatLng(displayToLatLng(state.x, state.y));
        update();
    });
    update();
});
</script>
"""


class RequestHandler(BaseHTTPRequestHandler):
    page_html: str
    protocol_version = "HTTP/1.1"

    def do_GET(self) -> None:
        if urlparse(self.path).path != "/":
            self.send_error(404)
            return
        payload = self.page_html.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format_string: str, *args) -> None:
        if self.path != "/favicon.ico":
            super().log_message(format_string, *args)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Open a browser map for Carp Pond bird active-space simulation.")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV_PATH, help="Path to the deployment log containing post centers.")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--no-browser", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    posts = read_posts(args.csv)
    RequestHandler.page_html = build_page(posts)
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
        server.server_close()


if __name__ == "__main__":
    main()
