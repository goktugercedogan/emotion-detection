"""Open the verified application through Colab's authenticated port preview."""
from pathlib import Path
import json
import os
import socket
import subprocess
import sys
import time

import requests
from google.colab import output

ROOT = Path('/content/drive/MyDrive/GPT_SER_PROJECT')
delivery = json.loads((ROOT / 'status/application_delivery.json').read_text())
assert delivery['state'] == 'offline_verified_mac_launch_pending'
winner = delivery['selected_run']
bundle = ROOT / 'portable' / winner
assert json.loads((ROOT / 'status/portable_export_verification.json').read_text())['state'] == 'passed'
try:
    response = requests.get('http://127.0.0.1:8765/api/model', timeout=2)
    assert response.status_code == 200 and response.json()['model'] == winner
except requests.ConnectionError:
    log = (ROOT / 'status/application_preview.log').open('a')
    server = subprocess.Popen([sys.executable, 'launch.py'], cwd=bundle,
        env={**os.environ, 'OMP_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '2'},
        stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    for _ in range(120):
        if server.poll() is not None:
            raise RuntimeError('Application server stopped; read status/application_preview.log')
        try:
            response = requests.get('http://127.0.0.1:8765/api/model', timeout=2)
            if response.status_code == 200:
                assert response.json()['model'] == winner
                break
        except requests.ConnectionError:
            pass
        time.sleep(1)
    else:
        raise RuntimeError('Application startup timed out; read status/application_preview.log')
    (ROOT / 'status/application_preview_process.json').write_text(json.dumps({
        'host': socket.gethostname(), 'pid': server.pid, 'model': winner,
        'device': 'Colab CPU', 'port': 8765, 'public_tunnel': False}, indent=2))
print('VERIFIED_APPLICATION_READY', response.json())
print('Bu bağlantı Colab oturumu açıkken kullanılabilir. Kalıcı Mac paketi Drive portable/ klasöründe.')
output.serve_kernel_port_as_window(8765, anchor_text='Ses duygu uygulamasını aç')
