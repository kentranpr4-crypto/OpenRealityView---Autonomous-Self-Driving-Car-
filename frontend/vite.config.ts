import { defineConfig } from 'vite';

// Dev server proxies the API to the Python demo server (scripts/run_demo.py, default 127.0.0.1:8765).
// Production: `npm run build` writes frontend/dist, which the FastAPI app serves at "/".
export default defineConfig({
  base: '/',
  build: {
    outDir: 'dist',
    emptyOutDir: true,
    sourcemap: false,
    target: 'es2022',
    chunkSizeWarningLimit: 1200,
    rollupOptions: {
      // showcase.html: the JEPA Drive page (data from scripts/p6_export_showcase.py in public/showcase)
      input: { index: 'index.html', showcase: 'showcase.html' }, // 'index' keeps the main bundle name tests look for
    },
  },
  server: {
    host: '127.0.0.1',
    port: 5173,
    proxy: {
      '/api': { target: 'http://127.0.0.1:8765', changeOrigin: false, ws: true },
    },
  },
});
