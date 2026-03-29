/**
 * charts.js – Shared Chart.js utility helpers
 * Used across all pages for consistent styling.
 */

const CYBER_COLORS = {
  cyan:   '#00d4ff',
  green:  '#00e676',
  blue:   '#448aff',
  purple: '#b388ff',
  yellow: '#ffd740',
  red:    '#ff5252',
  orange: '#ff9100',
};

// Default Chart.js global defaults for dark theme
if (typeof Chart !== 'undefined') {
  Chart.defaults.color = '#8b9dc3';
  Chart.defaults.borderColor = 'rgba(255,255,255,0.06)';
  Chart.defaults.font.family = "'Outfit', sans-serif";
}

/**
 * Create a gradient fill for line / area charts.
 */
function createGradient(ctx, colorTop, colorBot) {
  const grad = ctx.createLinearGradient(0, 0, 0, 300);
  grad.addColorStop(0, colorTop);
  grad.addColorStop(1, colorBot);
  return grad;
}
