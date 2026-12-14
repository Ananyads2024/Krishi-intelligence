/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        forest: {
          DEFAULT: '#1A6B3C',
          dark: '#13512D',
          light: '#23884D',
          subtle: '#E8F5EC',
        },
        gold: {
          DEFAULT: '#F5A623',
          dark: '#D98F18',
          light: '#F8B953',
          subtle: '#FEF6E8',
        },
        krishi: {
          bg: '#FAFAF8',
          text: '#1C1C1E',
          muted: '#6E6E73',
          border: '#E5E5E0',
          card: '#FFFFFF',
        },
      },
      borderRadius: {
        'card': '16px',
      },
      boxShadow: {
        'soft': '0 4px 20px -2px rgba(0, 0, 0, 0.05), 0 2px 6px -1px rgba(0, 0, 0, 0.02)',
        'soft-lg': '0 10px 25px -3px rgba(0, 0, 0, 0.06), 0 4px 10px -2px rgba(0, 0, 0, 0.03)',
      },
    },
  },
  plugins: [],
}
