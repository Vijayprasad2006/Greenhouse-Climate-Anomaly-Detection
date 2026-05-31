import http.server
import socketserver
import os
import sys

PORT = 8000

class DashboardHTTPRequestHandler(http.server.SimpleHTTPRequestHandler):
    def translate_path(self, path):
        # Strip query parameters or anchors
        path = path.split('?', 1)[0].split('#', 1)[0]
        
        # Route root requests to index.html
        if path == '/' or path == '/index.html':
            return os.path.abspath('public/index.html')
        
        # Route top-level assets directly to the public folder
        if path in ['/styles.css', '/app.js']:
            return os.path.abspath(f'public{path}')
            
        # Route nested /public or /data requests
        if path.startswith('/data/') or path.startswith('/public/'):
            # Strip leading slash and convert to local absolute path
            cleaned_path = path.lstrip('/')
            return os.path.abspath(cleaned_path)
            
        # Fallback to standard request handler translation
        return super().translate_path(path)

    def end_headers(self):
        # Enable CORS and prevent caching for development simplicity
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Cache-Control', 'no-store, no-cache, must-revalidate')
        super().end_headers()

def start_server():
    # Set current directory to the project workspace root
    project_root = os.path.dirname(os.path.abspath(__file__))
    os.chdir(project_root)
    
    # Ensure dataset is generated before dashboard runs
    if not os.path.exists('data/results.csv') or not os.path.exists('data/metrics.json'):
        print("⚠️ Warning: Data files not found. Running ML pipeline first to generate them...")
        import subprocess
        subprocess.run([sys.executable, 'src/run_pipeline.py'])
        
    handler = DashboardHTTPRequestHandler
    
    print("==================================================")
    print("      Greenhouse IoT Anomaly Dashboard Server     ")
    print("==================================================")
    print(f"Server is running on: http://localhost:{PORT}")
    print("To stop the server, press Ctrl+C or kill the task.")
    print("==================================================")
    
    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.TCPServer(("", PORT), handler) as httpd:
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nShutting down dashboard server...")
            httpd.server_close()
            sys.exit(0)

if __name__ == '__main__':
    start_server()
