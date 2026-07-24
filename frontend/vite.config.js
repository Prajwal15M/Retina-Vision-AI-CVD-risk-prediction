import { defineConfig } from 'vite';

// https://vitejs.dev/config/
export default defineConfig({
  server: {
    allowedHosts: [
      // Allow all subdomains of trycloudflare.com
      '.trycloudflare.com'
    ]
  }
});