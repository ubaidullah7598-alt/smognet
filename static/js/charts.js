function renderPlotlyChart(elementId, figure) {
  const element = document.getElementById(elementId);
  if (!element || !figure || typeof Plotly === 'undefined') return;
  const spec = typeof figure === 'string' ? JSON.parse(figure) : figure;
  const layout = Object.assign({}, spec.layout || {}, {
    autosize: true,
    margin: Object.assign({ l: 40, r: 20, t: 55, b: 40 }, (spec.layout || {}).margin || {}),
    paper_bgcolor: 'rgba(0,0,0,0)',
    plot_bgcolor: 'rgba(0,0,0,0)'
  });
  Plotly.newPlot(element, spec.data || [], layout, { responsive: true, displayModeBar: false });
}
