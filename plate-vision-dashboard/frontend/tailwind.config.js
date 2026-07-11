/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        'cyber-bg': '#0a0e17',
        'cyber-primary': '#00d4ff',
        'cyber-warning': '#ff6b35',
        'cyber-text': '#e0e6ed',
        'cyber-card': '#141b2d',
        'cyber-border': '#1f2937',
      },
      fontFamily: {
        'mono': ['JetBrains Mono', 'Fira Code', 'monospace'],
      },
    },
  },
  plugins: [],
}
