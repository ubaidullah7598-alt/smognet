function markerIcon(color) {
  return L.divIcon({
    className: 'smognet-marker',
    html: `<span style="background:${color};"></span>`,
    iconSize: [24, 24],
    iconAnchor: [12, 12]
  });
}

function baseMap(elementId, center, zoom) {
  const map = L.map(elementId, { scrollWheelZoom: true }).setView([center.lat, center.lon], zoom);
  L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
    maxZoom: 19,
    attribution: '&copy; OpenStreetMap contributors'
  }).addTo(map);
  setTimeout(() => map.invalidateSize(), 150);
  return map;
}

function renderCityMap(elementId, marker) {
  const element = document.getElementById(elementId);
  if (!element || !marker || typeof L === 'undefined') return;
  const map = baseMap(elementId, { lat: marker.lat, lon: marker.lon }, 8);
  L.marker([marker.lat, marker.lon], { icon: markerIcon(marker.color || '#2563eb') })
    .addTo(map)
    .bindPopup(`
      <strong>${marker.city}</strong><br>
      Status: ${marker.status}<br>
      Risk: ${marker.risk_level}<br>
      PM2.5: ${marker.pm25}<br>
      PM10: ${marker.pm10}<br>
      Source: ${marker.probable_source || 'Unknown'}<br>
      <small>${marker.alert || ''}</small>
    `)
    .openPopup();
}

function renderDatasetMap(elementId, payload) {
  const element = document.getElementById(elementId);
  if (!element || !payload || typeof L === 'undefined') return;
  const map = baseMap(elementId, payload.center || { lat: 30.3753, lon: 69.3451 }, 5);
  (payload.markers || []).forEach((marker) => {
    L.circleMarker([marker.lat, marker.lon], {
      radius: Math.max(8, Math.min(24, (marker.pm25 || 50) / 18)),
      color: marker.color,
      fillColor: marker.color,
      fillOpacity: 0.78,
      weight: 2
    }).addTo(map).bindPopup(`
      <strong>${marker.city}</strong><br>
      Pollution: ${marker.status}<br>
      PM2.5 avg: ${marker.pm25}<br>
      PM10 avg: ${marker.pm10}<br>
      CO avg: ${marker.co ?? 'N/A'}<br>
      NO2 avg: ${marker.no2 ?? 'N/A'}
    `);
  });
}
